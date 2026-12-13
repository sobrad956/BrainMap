"""Exploratory paired spike/LF screens. Run from the lfpspk project root.

  python diffusion_pilot.py --self-test
  python diffusion_pilot.py --pilot --submit --online --seed 1
  python diffusion_pilot.py --pilot --list-jobs

The submitter queues CPU extraction -> GPU array -> verified mouse summaries.
No submission/network access by default. Trusted local BehaviorRes pickles only.
Legacy pickles are resolved under BrainMap/BehaviorRes (stale
Desktop/BehaviorRes or a broken LFPSPK_LEGACY_ROOT is skipped when the
trials table is missing). For offline extraction,
data_cache/diffusion_raw/<eid>/<probe>/ contains voltage.npy (samples x raw
channels, volts), fs.npy (scalar Hz), rawInd.npy (sorted channel -> raw index),
and sync.npy (monotonic pairs of probe seconds, session seconds).

Pilot: an exploratory subset, NOT the exact previously reported fold. Block
numbers are assigned before capping trials. E7/E8 use the parent cohort's
wheel_paws labels, not independently validated bilateral kinematics. E8 uses
an earlier session; E9/E10 test a novel mouse. Other pilots use blocked LTO.
--full removes pilot caps; --split and --fold select one outer fold per run.
The data are labeled with retrospective behavioral events. Only neural/task
prefixes enter forecasting. Synthetic data and repeated draws are not mice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import shlex
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from lfpspk import provenance as pv
from lfpspk.config import AppConfig, cache_path, load_data_settings, repo_root, run_id_for
from lfpspk.io.one_access import get_one
from scipy import signal
from torch import nn

ROOT = repo_root()
SCRIPT = Path(__file__).resolve()


def _behavior_res() -> Path:
    """Resolve BrainMap/BehaviorRes; ignore a stale Desktop/BehaviorRes env path."""
    marker = Path("ModelDataRightContra") / "trials.parquet"
    candidates: list[Path] = []
    env = os.environ.get("LFPSPK_LEGACY_ROOT")
    if env:
        candidates.append(Path(env).expanduser())
    # diffusion_pilot.py lives at BrainMap/lfpspk/diffusion_pilot.py
    candidates.append(SCRIPT.parents[1] / "BehaviorRes")
    parent = ROOT.parent
    if parent.name == "BrainMap":
        candidates.append(parent / "BehaviorRes")
    else:
        candidates.append(parent / "BrainMap" / "BehaviorRes")
    candidates.extend(
        (
            Path("/common/users/so504/Desktop/BrainMap/BehaviorRes"),
            Path("/Users/Stefan/Desktop/BrainMap/BehaviorRes"),
        )
    )
    ordered: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        path = candidate.resolve()
        if path in seen:
            continue
        seen.add(path)
        ordered.append(path)
    for path in ordered:
        if (path / marker).is_file():
            return path
    for path in ordered:
        if path.name == "BehaviorRes" and "BrainMap" in path.parts:
            return path
    return ordered[0]


DATA = _behavior_res()
DT = 0.020
BANDS = ((0.5, 4), (4, 8), (8, 13), (13, 30), (30, 55), (65, 100))
POWER = len(BANDS)
VOLT = 5  # signed samples at +4, +8, +12, +16 and +20 ms
PAWS = ("right", "left", "both")
JOBS = (
    "conditional_residuals",
    "unit_sampling",
    "forecast",
    "phase_replacement",
    "contrast_latency",
    "delay_types",
    "effector",
    "strategy_transfer",
    "virtual_insertions",
    "canonical_transfer",
    "recording_budget",
    "trajectory_clock",
    "field_components",
    "augmentation",
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_lock():
    # Until a sanctioned development-cohort adapter exists, fail closed on lock.
    if any((ROOT / "registry").glob("*lock*")):
        raise RuntimeError("Locked cohort detected; no locked access in this runner")


def sessions(args):
    check_lock()
    table = DATA / "ModelDataRightContra" / "trials.parquet"
    frame = pd.read_parquet(table, columns=["eid", "mouse_id", "n_bins"])
    frame = frame.loc[frame.n_bins >= 13]
    size = frame.groupby(["mouse_id", "eid"]).size()
    size = size[size >= 20]
    result = []
    # Prefer repeated sessions for E8 without selecting on a model or outcome.
    groups = sorted(size.groupby(level=0), key=lambda pair: (-len(pair[1]), str(pair[0])))
    for mouse, group in groups[: args.mice or None]:
        for _, eid in group.index[: 2 if args.pilot else None]:
            result.append((str(mouse), str(eid)))
    if not result:
        raise ValueError(f"No eligible sessions in {table}")
    return result


def lf_features(volts, fs, indices):
    """Filter native-rate LF before subsampling. No Hilbert/centered operations.

    indices are the latest native sample no later than each 4 ms edge.
    Keep acquisition reference so hidden electrodes never enter a common mean.
    """
    if fs < 250 or indices.min() < 1 or indices.max() >= len(volts):
        raise ValueError("Insufficient LF support or sample rate")
    x = np.asarray(volts, dtype=np.float64) * 1e6
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite LF voltage")
    x = x - x[:1]

    def filtered(lo, hi):
        sos = signal.butter(4, [lo, hi], fs=fs, btype="bandpass", output="sos")
        return signal.sosfilt(sos, x, axis=0)

    # Anti-alias before retaining five samples, not one 50-Hz voltage per bin.
    low = signal.butter(8, 90, fs=fs, output="sos")
    v = signal.sosfilt(low, filtered(0.1, 49), axis=0)[indices].transpose(0, 2, 1)
    edges = indices[:, -1]
    starts = np.r_[indices[0, 0] - round(fs / 250), edges[:-1]]
    powers = []
    for lo, hi in BANDS:
        sums = np.cumsum(filtered(lo, hi) ** 2, axis=0)
        p = (sums[edges] - sums[starts]) / (edges - starts)[:, None]
        powers.append(np.log1p(p.clip(min=0)))
    return np.concatenate([np.stack(powers, -1), v], -1).astype("f4")


def check_layout(ap, lf, raw):
    """Only transfer sorting indices when the AP and LF disk layouts agree."""
    n = int(ap["snsApLfSy"][0])
    if n <= 0 or n != int(lf["snsApLfSy"][1]):
        raise ValueError("AP and LF neural channel counts differ")
    for key in ("imDatPrb_sn", "imProbeSN"):
        if key in ap and key in lf and ap[key] != lf[key]:
            raise ValueError("AP and LF probe serial numbers differ")
    # Compare native site order, not reader-sorted geometry or synthetic defaults.
    for key in ("snsGeomMap", "snsShankMap"):
        if ap.get(key) and lf.get(key):
            a, b = str(ap[key]).split(")(")[1:], str(lf[key]).split(")(")[1:]
            if len(a) == len(b) == n:
                if a != b:
                    raise ValueError("AP and LF site order differs")
                break
    else:
        # A matching IMRO table suffices only for two complete probe banks.
        bank = str(ap.get("imroTbl", ""))
        if bank != str(lf.get("imroTbl", "")) or bank.count(")(") != n:
            raise ValueError("Cannot establish AP/LF site correspondence from metadata")
    indices = np.asarray(raw).reshape(-1)
    if (
        not len(indices)
        or not np.isfinite(indices).all()
        or (indices != np.floor(indices)).any()
        or indices.min() < 0
        or indices.max() >= n
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError("Invalid sorting-to-probe channel mapping")


def open_probe(one, eid, probe, stack):
    folder = cache_path() / "diffusion_raw" / eid / probe
    if (folder / "voltage.npy").exists():
        v = np.load(folder / "voltage.npy", mmap_mode="r")
        fs, raw, sync = [np.load(folder / name) for name in ("fs.npy", "rawInd.npy", "sync.npy")]
        source = {name: digest(folder / name) for name in ("fs.npy", "rawInd.npy", "sync.npy")}
        source["voltage.npy"] = digest(folder / "voltage.npy")
        return v, float(fs), raw, sync, source
    if one is None:
        raise FileNotFoundError(f"Missing {folder}; stage raw arrays or submit --online")
    import spikeglx

    collection = f"raw_ephys_data/{probe}"
    names = one.list_datasets(eid, collection=collection)
    source = {}

    def download(suffix):
        matches = sorted(
            {
                Path(str(p)).name
                for p in names
                if str(p).endswith(suffix) and "ephysData" in Path(str(p)).name
            }
        )
        if len(matches) != 1:
            raise ValueError(f"{eid}/{probe}: expected one {suffix}, found {matches}")
        path = Path(
            one.load_dataset(
                eid, matches[0], collection=collection, revision=None, download_only=True
            )
        )
        source[matches[0]] = digest(path)
        return path

    raw = one.load_dataset(eid, "channels.rawInd.npy", collection=f"alf/{probe}/pykilosort")
    source["rawInd"] = hashlib.sha256(np.asarray(raw).tobytes()).hexdigest()
    ap = spikeglx.read_meta_data(download(".ap.meta"))
    lf = spikeglx.read_meta_data(download(".lf.meta"))
    check_layout(ap, lf, raw)
    if any("ephysData" in str(p) and str(p).endswith(".sync.npy") for p in names):
        sync = np.load(download(".sync.npy"))
    else:
        sync = np.load(download(".timestamps.npy")).astype(float)
        # SpikeGLX timestamps are AP sample number -> session seconds.
        sync[:, 0] /= float(ap["imSampRate"])
    download(".lf.ch")
    reader = spikeglx.Reader(download(".lf.cbin"), sort=False)
    stack.callback(reader.close)
    return reader, float(reader.fs), raw, sync, source


def read_voltage(probe, channel, stim, n):
    v, fs, raw, sync, _ = probe
    sync = np.asarray(sync, float)
    if (
        sync.ndim != 2
        or sync.shape[1] != 2
        or len(sync) < 2
        or not np.isfinite(sync).all()
        or (np.diff(sync, axis=0) <= 0).any()
    ):
        raise ValueError("Bad LF clock mapping")
    edges = stim + np.arange(1, n * VOLT + 1) / 250
    if not np.isfinite(stim):
        return None
    if len(sync) == 2:
        # IBL linear/identity maps have two anchors, not acquisition bounds.
        ratio = (sync[1, 0] - sync[0, 0]) / (sync[1, 1] - sync[0, 1])
        clock = sync[0, 0] + (edges - sync[0, 1]) * ratio
    else:
        if stim < sync[0, 1] or edges[-1] > sync[-1, 1]:
            return None
        clock = np.interp(edges, sync[:, 1], sync[:, 0])
    idx = np.floor(clock * fs).astype(int)
    # Warm up the 0.1 Hz high-pass well before the stimulus.
    lo = int(idx[0] - np.ceil(20 * fs))
    if lo < 0 or idx[-1] >= (v.ns if hasattr(v, "ns") else len(v)):
        return None
    raw = np.asarray(raw).reshape(-1)
    if min(channel) < 0 or max(channel) >= len(raw):
        raise ValueError("Sorted unit channel outside rawInd mapping")
    cols = raw[channel].astype(int)
    if min(cols) < 0 or max(cols) >= (v.nc - v.nsync if hasattr(v, "nc") else v.shape[1]):
        raise ValueError("Invalid raw channel indices")
    block = np.asarray(v[lo : int(idx[-1]) + 1, :])[:, cols]
    return lf_features(block, fs, (idx - lo).reshape(n, VOLT))


def pose(rec):
    for key in ("lp", "dlc"):
        y = np.asarray(rec.get(f"{key}_speed", []), dtype=float).reshape(-1)
        if np.isfinite(y).sum() >= 13:
            return y
    return np.array([])


def trial_rows(eid, args):
    right = DATA / "ModelDataRightContra" / "sessions" / f"{eid}.pkl"
    parent = DATA / "ModelData" / "sessions" / f"{eid}.pkl"
    inputs = {"right": digest(right)}
    with right.open("rb") as fh:
        payload = pickle.load(fh)
    units = payload["units"].reset_index(drop=True)
    motor = units[units.brain_area.str.startswith(("MOp", "MOs"))].copy()
    motor = motor.dropna(subset=["allen_x", "allen_y", "allen_z", "channel"])
    motor = motor.sort_values(["probe_name", "axial_um", "channel"])
    if args.pilot and len(motor) > 24:
        motor = motor.iloc[np.linspace(0, len(motor) - 1, 24).round().astype(int)]
    if len(motor) < 2:
        raise ValueError(f"Not enough anatomically registered motor units in {eid}")
    sources = [(payload, motor.index.to_numpy(), ("right",))]
    if parent.exists():
        inputs["parent"] = digest(parent)
        with parent.open("rb") as fh:
            extra = pickle.load(fh)
        uuids = pd.Index(extra["units"].uuid.astype(str))
        cols = uuids.get_indexer(motor.uuid.astype(str))
        if (cols < 0).any():
            raise ValueError(f"Parent unit UUID mismatch in {eid}")
        sources.append((extra, cols, ("left", "both")))
    rows = []
    for src, cols, allowed in sources:
        if str(src["eid"]) != eid or str(src["mouse_id"]) != str(payload["mouse_id"]):
            raise ValueError("Session identity mismatch")
        for r in src["trials"]:
            paw = r.get("wheel_paws")
            if paw not in allowed or (paw == "right" and r.get("used_paw") != "right"):
                continue
            y = pose(r)
            wheel = np.asarray(r["wheel_velocity"], float).reshape(-1)
            counts = np.asarray(r["spike_counts"])
            n = min(len(y), len(wheel), len(counts), 128)
            if n < 13 or np.isfinite(y[:n]).sum() < 13:
                continue
            n = int(np.flatnonzero(np.isfinite(y[:n]))[-1]) + 1
            if n < 13:
                continue
            if not np.allclose(r["t_bin_right"][:n], DT * np.arange(1, n + 1), atol=1e-6):
                raise ValueError("Unexpected input clock")
            s = counts[:n, cols].astype("f4")
            if not np.isfinite(s).all() or (s < 0).any() or (s != s.round()).any():
                raise ValueError("Expected integer spike counts")
            rows.append(
                dict(
                    eid=eid,
                    mouse=str(src["mouse_id"]),
                    date=str(src["session_date"]),
                    trial=int(r["trial_index"]),
                    paw=paw,
                    stim=float(r["stimOn_times"]),
                    contrast=float(r["brightness"]),
                    side=str(r["stim_side"]),
                    prior=float(r["block_prior"]),
                    s=s,
                    y=y[:n],
                    wheel=wheel[:n],
                )
            )
    rows.sort(key=lambda r: r["trial"])
    if len({r["trial"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate trial in {eid}")
    keep = []
    for paws in [("right",), PAWS]:
        group = [r for r in rows if r["paw"] in paws]
        k = len(group) // 20
        key = "block" if len(paws) == 1 else "mixed_block"
        for i, r in enumerate(group):
            r[key] = i // k if k and i < 20 * k else -1
        if not args.pilot:
            continue
        hold = [r for r in group if r[key] == args.fold]
        rest = [r for r in group if r[key] != args.fold]
        rng = np.random.default_rng(71)
        keep.extend(r["trial"] for r in hold)
        keep.extend(rest[i]["trial"] for i in rng.permutation(len(rest))[:48])
    return motor, [r for r in rows if not args.pilot or r["trial"] in keep], inputs


def prepare_session(eid, args, one):
    units, rows, inputs = trial_rows(eid, args)
    # One voltage trace per distinct site; retain individual neurons separately.
    sites = units.drop_duplicates(["probe_name", "channel"]).reset_index(drop=True)
    ids = {(r.probe_name, r.channel): i for i, r in sites.iterrows()}
    mapping = np.array([ids[r.probe_name, r.channel] for _, r in units.iterrows()])
    geo = dict(
        xyz=sites[["allen_x", "allen_y", "allen_z"]].to_numpy("f4") * 1000,
        area=sites.brain_area.astype(str).to_numpy(),
        probe=sites.probe_name.to_numpy(),
        site=mapping,
        unit_id=units.uuid.astype(str).tolist(),
        channel=sites.channel.tolist(),
    )
    complete = []
    with ExitStack() as stack:
        probes = {}
        for name, group in sites.groupby("probe_name", sort=False):
            stream = open_probe(one, eid, name, stack)
            inputs[name] = stream[-1]
            probes[name] = stream, group.channel.to_numpy(int)
        for r in rows:
            parts = [
                read_voltage(stream, ch, r["stim"], len(r["y"])) for stream, ch in probes.values()
            ]
            if all(p is not None for p in parts):
                complete.append(dict(**r, **geo, f=np.concatenate(parts, axis=1)))
    if not complete:
        raise ValueError(f"No usable clock-aligned LF in {eid}")
    inputs["excluded_no_support"] = len(rows) - len(complete)
    return complete, inputs


def cache_dir(args):
    key = dict(
        script=digest(SCRIPT),
        cohort=str(DATA),
        pilot=args.pilot,
        mice=args.mice,
        fold=args.fold if args.pilot else None,
        pins=load_data_settings().model_dump(),
    )
    return cache_path() / "diffusion" / hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]


def prepare(args):
    cohort = sessions(args)
    folder = cache_dir(args)
    folder.mkdir(parents=True, exist_ok=True)
    one = get_one("online") if args.online else None
    for mouse, eid in cohort:
        dest = folder / f"{eid}.pkl"
        if dest.exists():
            continue
        print("Preparing", mouse, eid, flush=True)
        rows, sources = prepare_session(eid, args, one)
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            pickle.dump((rows, sources), tmp, protocol=5)
        try:
            os.link(tmp.name, dest)
        finally:
            Path(tmp.name).unlink()
    print("Ready:", folder)


class Unsupported(Exception):
    """The required independent observations are absent, not a negative result."""


def protocol(args, job):
    if args.split != "auto":
        return args.split
    return {8: "lso", 9: "lmo", 10: "lmo"}.get(job, "lto")


def split(rows, args, job):
    mode = protocol(args, job)
    mixed = job in (7, 8)
    rows = [r for r in rows if mixed or r["paw"] == "right"]
    if mixed and len({r["paw"] for r in rows}) < 2:
        raise Unsupported("Needs matched ModelData parent trials with multiple strategies")
    mice = sorted({r["mouse"] for r in rows})
    if mode == "lto":
        key = "mixed_block" if mixed else "block"
        test = [r[key] == args.fold for r in rows]
    elif mode == "lmo":
        if args.outer >= len(mice):
            raise Unsupported("No such mouse fold")
        test = [r["mouse"] == mice[args.outer] for r in rows]
    else:
        visits = {m: sorted({(r["date"], r["eid"]) for r in rows if r["mouse"] == m}) for m in mice}
        held = {v[-1][1] for v in visits.values() if len(v) > 1 and v[0][0] < v[-1][0]}
        if job == 8:
            rows = [r for r in rows if any(e in held for _, e in visits[r["mouse"]])]
            rows = [r for r in rows if r["eid"] in held or r["date"] < visits[r["mouse"]][-1][0]]
        else:
            choices = sorted(e for v in visits.values() if len(v) > 1 for _, e in v)
            held = set(choices[args.outer : args.outer + 1])
        test = [r["eid"] in held for r in rows]
    if job == 8 and mode != "lso":
        raise Unsupported("Strategy transfer requires earlier and later sessions")
    train = [i for i, flag in enumerate(test) if not flag]
    valid = [i for i, flag in enumerate(test) if flag]
    if len(train) < 4 or not valid:
        raise Unsupported(f"No usable {mode} split")
    return rows, train, valid


def cat(*xs):
    return torch.cat(xs, dim=-1)


def normalized(x, mask, train):
    fit = x[train][mask[train]]
    mu, sd = fit.mean(0), fit.std(0, unbiased=False).clamp_min(1e-5)
    return ((x - mu) / sd).masked_fill(~mask[..., None], 0), mu, sd


class Batch:
    """Separate unit/site axes; xyz in mm. No held-out normalization."""

    def __init__(self, rows, args, job, device):
        rows, train, test = split(rows, args, job)
        self.rows, self.args, self.job = rows, args, job
        self.tr, self.te = np.array(train), np.array(test)
        self.log = []
        n, t = len(rows), max(len(r["y"]) for r in rows)
        u, e = max(r["s"].shape[1] for r in rows), max(len(r["xyz"]) for r in rows)
        f = np.zeros((n, t, e, POWER + VOLT), "f4")
        s = np.zeros((n, t, u), "f4")
        site = np.zeros((n, u), int)
        xyz = np.zeros((n, e, 3), "f4")
        y = np.full((n, t), np.nan, "f4")
        wheel = y.copy()
        valid, units, sites = [np.zeros((n, k), bool) for k in (t, u, e)]
        for i, r in enumerate(rows):
            a, b = r["s"].shape
            c = len(r["xyz"])
            s[i, :a, :b], site[i, :b] = r["s"], r["site"]
            f[i, :a, :c], xyz[i, :c] = r["f"], r["xyz"]
            y[i, :a], wheel[i, :a] = r["y"], r["wheel"]
            valid[i, :a] = units[i, :b] = sites[i, :c] = True

        def tensor(a):
            return torch.as_tensor(a, device=device)

        self.time, self.units, self.sites = map(tensor, (valid, units, sites))
        self.xyz, self.site, self.count = map(tensor, (xyz, site, s))
        self.f, _, _ = normalized(tensor(f), self.time[:, :, None] & self.sites[:, None], train)
        if args.features == "voltage":
            self.f = self.f[..., POWER:]
        elif args.features == "bands":
            self.f = self.f[..., :POWER]
        self.ok = tensor(valid & np.isfinite(y))
        self.y, self.ym, self.ys = normalized(tensor(y[..., None]), self.ok, train)
        self.wok = tensor(valid & np.isfinite(wheel))
        self.w, _, _ = normalized(tensor(wheel[..., None]), self.wok, train)
        self.y0, self.w0 = tensor(y), tensor(wheel)
        self.t = torch.arange(t, device=device)[None].expand(n, -1)
        self.on = onset(self.y0)
        self.wo = onset(self.w0.abs(), 0.15)
        self.on_ms = ((self.on.cpu().numpy() + 1) * 20).astype(float)
        self.on_ms[self.on_ms > t * 20] = np.nan
        self.paw = tensor([PAWS.index(r["paw"]) for r in rows])
        self.strategy = F.one_hot(self.paw, 3).float()
        cov = np.array(
            [[r["contrast"], float(r["side"] == "right"), r["prior"]] for r in rows], "f4"
        )
        if not np.isfinite(cov).all():
            raise ValueError("Missing task covariates")
        self.context = cat(self.expand(tensor(cov)), self.t[..., None].float() * DT)
        self.s, self.field = self.pool()
        self.joint = cat(self.s, self.field)
        if not torch.isfinite(self.joint).all():
            raise ValueError("Invalid neural inputs")

    def expand(self, x):
        return x[:, None].expand(-1, self.time.shape[1], -1)

    def pool(self, units=None, sites=None, f=None):
        # Permutation invariant summaries preserve within-population dispersion.
        units = self.units if units is None else units
        sites = self.sites if sites is None else sites
        f = self.f if f is None else f
        s = self.count.log1p()
        us = units[:, None].float()
        es = sites[:, None, :, None].float()
        mean = (s * us).sum(2, keepdim=True) / us.sum(2, keepdim=True).clamp_min(1)
        second = (s.square() * us).sum(2, keepdim=True) / us.sum(2, keepdim=True).clamp_min(1)
        field = (f * es).sum(2) / es.sum(2).clamp_min(1)
        rms = ((f.square() * es).sum(2) / es.sum(2).clamp_min(1)).sqrt()
        return cat(mean, second), cat(field, rms)

    def record(self, arm, metric, value, mask=None, idx=None, **meta):
        idx = self.te if idx is None else idx
        value = value.detach().float()
        if value.ndim > 1:
            mask = (
                torch.ones_like(value, dtype=torch.bool) if mask is None else mask.expand_as(value)
            )
            if not torch.isfinite(value[mask]).all():
                raise ValueError(f"Nonfinite metric: {arm}/{metric}")
            value = value.masked_fill(~mask, 0).flatten(1).sum(1) / mask.flatten(1).sum(1)
        vals = value.cpu().numpy()
        for i in idx:
            if not np.isfinite(vals[i]):
                continue
            r = self.rows[i]
            self.log.append(
                dict(
                    experiment=self.job,
                    arm=arm,
                    metric=metric,
                    value=float(vals[i]),
                    mouse=r["mouse"],
                    eid=r["eid"],
                    trial=r["trial"],
                    paw=r["paw"],
                    contrast=r["contrast"],
                    onset_ms=self.on_ms[i],
                    **meta,
                )
            )


def onset(y, threshold=150.0):
    moving = y >= threshold
    hit = moving[:, :-1] & moving[:, 1:]
    return torch.where(hit.any(1), hit.int().argmax(1), y.shape[1])


class SpatialAE(nn.Module):
    """Small shared/private LDNS-style front end, with causal GRUs instead of S4.

    Each view independently estimates common coordinates and a private stream.
    The split is an inductive bias, not evidence of identifiable physiological factors.
    """

    def __init__(self, nf):
        super().__init__()

        def mlp(a, b):
            return nn.Sequential(nn.Linear(a, 32), nn.SiLU(), nn.Linear(32, b))

        self.unit = mlp(4, 16)
        self.electrode = mlp(nf + 3, 16)
        self.spike_rnn = nn.GRU(16, 16, batch_first=True)
        self.field_rnn = nn.GRU(16, 16, batch_first=True)
        self.log_rate = mlp(19, 1)
        self.voltage_power = mlp(19, nf)

    def forward(self, d, ix):
        xyz = d.xyz[ix]
        loc = xyz.gather(1, d.site[ix, :, None].expand(-1, -1, 3))
        counts, fields = d.count[ix], d.f[ix]

        def embed(x, positions, live, encoder, temporal):
            valid = live[:, None, :] & d.time[ix, :, None]
            hide = (torch.rand_like(x[..., 0]) < 0.2) & valid if self.training else valid
            shown = valid & ~hide if self.training else valid
            message = encoder(cat(x, positions[:, None].expand(*x.shape[:3], 3)))
            pooled = (message * shown[..., None]).sum(2) / shown.sum(2, keepdim=True).clamp_min(1)
            shared, private = temporal(pooled)[0].chunk(2, dim=-1)
            return shared, private, hide

        ss, ps, ms = embed(counts.log1p()[..., None], loc, d.units[ix], self.unit, self.spike_rnn)
        sf, pf, mf = embed(fields, xyz, d.sites[ix], self.electrode, self.field_rnn)
        common = (ss + sf) / 2
        if not self.training:
            return common, ps, pf, ss, sf

        def query(priv, pos):
            z = cat(common, priv)
            return cat(
                z[:, :, None].expand(-1, -1, pos.size(1), -1),
                pos[:, None].expand(-1, z.size(1), -1, -1),
            )

        log_rate = self.log_rate(query(ps, loc)).squeeze(-1)
        estimate = self.voltage_power(query(pf, xyz))
        nll = F.poisson_nll_loss(log_rate, counts, reduction="none")
        rate_loss = (nll * ms).sum() / ms.sum().clamp_min(1)
        field_loss = ((estimate - fields).square().mean(-1) * mf).sum() / mf.sum().clamp_min(1)
        consistency = ((ss - sf).square().mean(-1) * d.time[ix]).sum() / d.time[ix].sum()
        return rate_loss + field_loss + 0.05 * consistency


def latent_views(d):
    torch.manual_seed(d.args.seed)
    model = SpatialAE(d.f.size(-1)).to(d.s.device)
    optim = torch.optim.AdamW(model.parameters(), lr=0.003)
    train = torch.as_tensor(d.tr, device=d.s.device)
    for _ in range(d.args.epochs):
        for ix in train[torch.randperm(len(train), device=train.device)].split(16):
            optim.zero_grad(set_to_none=True)
            loss = model(d, ix)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
    model.eval()
    with torch.no_grad():
        chunks = [model(d, ix) for ix in torch.arange(len(d.rows), device=train.device).split(32)]
        return [normalized(torch.cat(parts), d.time, d.tr)[0] for parts in zip(*chunks)]


class Network(nn.Module):
    """Causal GRU or static baseline. The gate sees neither state labels nor RT."""

    def __init__(self, ins, outs, kind, width):
        super().__init__()
        self.kind = kind
        if kind == "linear":
            self.out = nn.Linear(ins, outs)
        else:
            if kind == "gate":
                self.gate = nn.Linear(ins, 1)
            self.gru = nn.GRU(ins, width, batch_first=True)
            self.out = nn.Linear(width, outs)

    def forward(self, x):
        if self.kind == "gate":
            a = self.gate(x).sigmoid()
            x = cat(a * x[..., :2], (1 - a) * x[..., 2:])
        if self.kind != "linear":
            x = self.gru(x)[0]
        return self.out(x)


def fit(d, x, target, mask, kind="gru", train=None, objective="mse"):
    """For diffusion predict clean x0 from noisy trajectories at random cosine times."""
    train = d.tr if train is None else train
    args = d.args
    torch.manual_seed(args.seed)
    width = 32 if args.pilot else 64
    dim = target.size(-1)
    net = Network(x.size(-1) + (dim + 2 if kind == "diff" else 0), dim, kind, width).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    if mask.ndim == 2:
        mask = mask[..., None]
    if not mask[train].any():
        raise Unsupported("No training labels for " + objective)
    for _ in range(args.epochs):
        order = torch.as_tensor(train, device=x.device)[torch.randperm(len(train), device=x.device)]
        for ix in order.split(32):
            xb, yb, mb = x[ix], target[ix], mask[ix]
            if kind == "diff":
                theta = torch.rand((len(ix), 1, 1), device=x.device) * (np.pi / 2)
                a, b = theta.cos().expand_as(yb[..., :1]), theta.sin().expand_as(yb[..., :1])
                xb = cat(xb, a * yb + b * torch.randn_like(yb), a, b)
            pred = net(xb)
            if objective == "binary":
                cost = F.binary_cross_entropy_with_logits(pred, yb, reduction="none")
            elif objective == "class":
                cost = -(yb * pred.log_softmax(-1)).sum(-1, keepdim=True)
            elif objective == "poisson":
                cost = F.poisson_nll_loss(pred, yb, reduction="none")
            else:
                cost = (pred - yb).square()
            w = mb.expand_as(cost)
            loss = ((cost * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp_min(1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, x):
    return torch.cat([net(part) for part in x.split(128)])


@torch.no_grad()
def sample(net, x, draws, steps=8):
    """DDIM draws. No clean targets or test-trial lengths are inputs."""
    output = []
    dim = net.out.out_features
    for part in x.split(max(1, 128 // draws)):
        cond = part.repeat_interleave(draws, 0)
        z = torch.randn((*cond.shape[:2], dim), device=x.device)
        times = np.linspace(np.pi / 2, 0, steps + 1)
        for t, prev in zip(times, times[1:]):
            a, b = np.cos(t), np.sin(t)
            ab = z.new_tensor([a, b]).expand(*z.shape[:2], 2)
            clean = net(cat(cond, z, ab)).clamp(-8, 8)
            eps = (z - a * clean) / b
            z = np.cos(prev) * clean + np.sin(prev) * eps
        output.append(z.reshape(len(part), draws, *z.shape[1:]))
    return torch.cat(output)


def generate(d, x, y, mask=None, crossfit=False):
    """Use inner split fits for every synthetic training covariate."""
    mask = d.time if mask is None else mask
    result = y.new_zeros((len(x), d.args.draws, *y.shape[1:]))
    folds = [(d.tr, d.te)]
    if crossfit:
        order = np.random.default_rng(d.args.seed).permutation(d.tr)
        for held in np.array_split(order, 2):
            folds.append((np.setdiff1d(d.tr, held), held))
    for train, test in folds:
        net = fit(d, x, y, mask, "diff", train)
        result[test] = sample(net, x[test], d.args.draws)
    return result


def reconstruction(d, arm, z, kind="gru", pred=None, train=None, test=None):
    if pred is None:
        pred = predict(fit(d, z, d.y, d.ok, kind, train), z)
    speed = (pred * d.ys + d.ym).squeeze(-1)
    diff = (speed - d.y0).abs()
    before = d.t < d.on[:, None]
    d.record(arm, "speed_mae", diff, d.ok, test)
    d.record(arm, "waiting_mae", diff, d.ok & before, test)
    d.record(arm, "execution_mae", diff, d.ok & ~before, test)
    real = d.on < d.time.size(1)
    est = onset(speed.masked_fill(~d.ok, 0))
    # Missing predictions are penalized at end of observed support, not deleted.
    err = (torch.minimum(est, d.time.sum(1)) - d.on).abs().float() * 20
    d.record(arm, "onset_error_capped_ms", err.masked_fill(~real, torch.nan), idx=test)
    d.record(arm, "miss", (est == d.time.size(1)).float().masked_fill(~real, torch.nan), idx=test)
    return pred


def residuals(d):
    shared, ps, pf, ss, sf = latent_views(d)
    for name, x in (
        ("common", shared),
        ("spike_private", ps),
        ("field_private", pf),
        ("all", cat(shared, ps, pf)),
    ):
        reconstruction(d, "latent/" + name, x)
    # Neither conditional source uses a common latent computed from BOTH modalities.
    for label, x, y in (("field", cat(ss, ps), cat(sf, pf)), ("spikes", cat(sf, pf), cat(ss, ps))):
        pred = generate(d, cat(x, d.context), y, crossfit=True).mean(1)
        for name, z in (
            ("source", x),
            ("generated", cat(x, pred)),
            ("innovation", cat(x, y - pred)),
            ("paired", cat(x, y)),
        ):
            reconstruction(d, f"latent_{label}/{name}", cat(z, d.context))
    for name, source, target in (("field", d.s, d.field), ("spike_summary", d.field, d.s)):
        x = cat(source, d.context)
        draws = generate(d, x, target, crossfit=True)
        expected = draws.mean(1)
        residual = target - expected
        for arm, z in (
            ("source", source),
            ("target", target),
            ("mean", expected),
            ("residual", residual),
            ("source_mean", cat(source, expected)),
            ("source_residual", cat(source, residual)),
            ("source_draw", cat(source, draws[:, 0])),
            ("real", cat(source, target)),
            ("shift_control", cat(source, F.pad(residual[:, :-3], (0, 0, 3, 0)))),
        ):
            reconstruction(d, name + "/" + arm, cat(z, d.context))
        d.record(name, "signal_mse", residual.square(), d.time[..., None])
        for kind in ("linear", "gru"):
            predicted = predict(fit(d, x, target, d.time, kind), x)
            d.record(
                name + "/" + kind, "signal_mse", (target - predicted).square(), d.time[..., None]
            )


def subsampling(d):
    reconstruction(d, "field_only", d.field)
    for rep in range(2 if d.args.pilot else 5):
        # Shared nested ranking for every trial from the same probe population.
        rng = np.random.default_rng(d.args.seed + rep)
        ranks = {
            eid: rng.permutation(d.units.shape[1]) for eid in sorted({r["eid"] for r in d.rows})
        }
        perm = torch.as_tensor(np.stack([ranks[r["eid"]] for r in d.rows]), device=d.s.device)
        rank = perm.masked_fill(~d.units, d.units.size(1)).argsort(1).argsort(1)
        for k in (5, 10, 20, 40, None):
            if k and not (d.units[d.te].sum(1) >= k).any():
                continue
            eligible = d.units.sum(1) >= (k or 1)
            test = d.te[eligible[d.te].cpu().numpy()]
            sel = d.units if not k else (rank < k) & d.units
            s, f = d.pool(units=sel)
            tag = f"repeat{rep}/units{k or 'all'}"
            reconstruction(d, tag + "/spikes", s, test=test)
            reconstruction(d, tag + "/fused", cat(s, f), test=test)
            cond = cat(s, d.context)
            pred = generate(d, cond, f, crossfit=True).mean(1)
            reconstruction(d, tag + "/predicted", cat(s, pred), test=test)
            reconstruction(d, tag + "/residual", cat(s, f - pred), test=test)
        sel = (rank < (d.units.sum(1, keepdim=True) + 1) // 2) & d.units
        s, f = d.pool(units=sel)
        hidden = d.units & ~sel
        idx = hidden.int().argmax(1)
        i = torch.arange(len(idx), device=idx.device)
        xyz = d.expand(d.xyz[i, d.site[i, idx]])
        count = d.count[i, :, idx][..., None]
        for tag, cond in (("s", s), ("sf", cat(s, f))):
            x = cat(cond, xyz, d.context)
            rate = predict(fit(d, x, count, d.time, objective="poisson"), x)
            d.record(
                f"repeat{rep}/{tag}",
                "withheld_unit_nll",
                F.poisson_nll_loss(rate, count, reduction="none"),
                d.time[..., None],
            )
            latent = generate(d, x, count.log1p()).clamp_min(0)
            lam = latent.expm1().mean(1).clamp_min(1e-4)
            d.record(
                f"repeat{rep}/{tag}/diff",
                "withheld_unit_nll",
                lam - count * lam.log(),
                d.time[..., None],
            )


def forecast(d):
    # At each prefix, predict the joint future speed vector, never append future input.
    lengths = (2, 5, 10)
    h = max(lengths) + 1  # confirm two consecutive threshold crossings
    future = F.pad(d.y.squeeze(-1), (0, h)).unfold(1, h + 1, 1)[..., 1:]
    support = F.pad(d.ok, (0, h)).unfold(1, h + 1, 1)[..., 1:].cumprod(-1).bool()
    risk = (d.t < d.on[:, None]) & d.ok.cumprod(1).bool()
    labels, known = [], []
    for length in lengths:
        event = (d.on[:, None] < d.time.shape[1]) & (d.on[:, None] <= d.t + length)
        labels.append(event.float())
        known.append(
            risk
            & (
                support[..., length]
                | (
                    event
                    & d.ok.cumprod(1)
                    .bool()
                    .gather(1, (d.on[:, None] + 1).clamp_max(d.time.shape[1] - 1))
                    .expand_as(risk)
                )
            )
        )
    labels, known = torch.stack(labels, -1), torch.stack(known, -1)
    shared, ps, pf, ss, sf = latent_views(d)
    for name, x in (
        ("clock", d.context[..., -1:]),
        ("task", d.context),
        ("s", cat(d.s, d.context)),
        ("f", cat(d.field, d.context)),
        ("sf", cat(d.joint, d.context)),
        ("latent_s", cat(ss, ps, d.context)),
        ("latent_f", cat(sf, pf, d.context)),
        ("latent_sf", cat(shared, ps, pf, d.context)),
    ):
        for kind in ("linear", "gru", "diff"):
            if kind == "diff":
                values = generate(d, x, future, support & risk[..., None]) * d.ys + d.ym
                move = values >= 150
                hits = move[..., 1:] & move[..., :-1]
                prob = torch.stack(
                    [hits[..., :stop].any(-1).float().mean(1) for stop in lengths], -1
                )
            else:
                prob = predict(fit(d, x, labels, known, kind, objective="binary"), x).sigmoid()
            for j, length in enumerate(lengths):
                p, y, mask = prob[..., j].clamp(1e-5, 1 - 1e-5), labels[..., j], known[..., j]
                arm = f"{name}/{kind}/{20 * length}ms"
                d.record(arm, "brier", (p - y).square(), mask)
                d.record(arm, "log_loss", F.binary_cross_entropy(p, y, reduction="none"), mask)
                d.record(arm, "calibration_bias", p - y, mask)
                d.record(arm, "false_alarm", (p >= 0.5).float(), mask & (y == 0))
                d.record(arm, "miss", (p < 0.5).float(), mask & (y == 1))


def phases(d):
    net = fit(d, d.joint, d.y, d.ok)
    reconstruction(d, "static", d.joint, pred=predict(net, d.joint))
    reconstruction(d, "gate", d.joint, "gate")
    reconstruction(d, "spikes", d.s)
    reconstruction(d, "field", d.field)
    # True phase is used ONLY for this retrospective replacement diagnostic.
    pre = d.t < d.on[:, None]
    for name, target, other in (("s", d.s, d.field), ("f", d.field, d.s)):
        draws = generate(d, cat(other, d.context), target)
        for phase, mask in (("wait", pre), ("execution", ~pre)):
            z = torch.where(mask[..., None], draws.mean(1), target)
            x = cat(z, other) if name == "s" else cat(other, z)
            reconstruction(d, name + "/" + phase, x, pred=predict(net, x))
        if name == "f":
            # Out-of-fold uncertainties for adaptive readout training.
            std = generate(d, cat(other, d.context), target, crossfit=True).std(1, unbiased=False)
            reconstruction(d, "uncertainty_gate", cat(d.joint, std), "gate")


def conditional_score(d, arm, z, target, mask=None, train=None):
    """Energy score on the joint feature vector at each observed time."""
    mask = d.time if mask is None else mask
    net = fit(d, z, target, mask, "diff", train)
    draws = sample(net, z, d.args.draws)
    error = torch.linalg.vector_norm(draws - target[:, None], dim=-1).mean(1)
    spread = torch.linalg.vector_norm(draws - draws.roll(1, 1), dim=-1).mean(1)
    d.record(arm, "energy", error - 0.5 * spread, mask)
    d.record(arm, "mse", (draws.mean(1) - target).square(), mask[..., None])
    return net, draws.mean(1)


def contrast(d):
    c = d.context
    rt = d.expand(torch.stack([(d.on + 1) * DT, (d.on == d.time.shape[1]).float()], 1))
    for name, x in (
        ("task_no_contrast", c[..., 1:]),
        ("task", c),
        ("rt_no_contrast", cat(c[..., 1:], rt)),
        ("task_rt", cat(c, rt)),
        ("task_rt_behavior", cat(c, rt, d.y, d.w)),
    ):
        net, _ = conditional_score(d, name, x, d.joint, d.ok & d.wok)
    # Conditional sensitivity, not a causal stimulus intervention. Restrict to
    # observed contrast range within matching side and RT stratum in training.
    for direction in ("low", "high"):
        changed = x.clone()
        eligible = torch.zeros_like(d.time)
        for i in d.te:
            match = (c[d.tr, 0, 1] == c[i, 0, 1]) & ((rt[d.tr, 0, 0] - rt[i, 0, 0]).abs() <= 0.1)
            choices = c[d.tr, 0, 0][match]
            if len(choices.unique()) > 1:
                changed[i, :, 0] = choices.min() if direction == "low" else choices.max()
                eligible[i] = d.ok[i] & d.wok[i]
        torch.manual_seed(d.args.seed)
        alt = sample(net, changed, d.args.draws).mean(1)
        d.record(direction, "conditional_neural_mse", (alt - d.joint).square(), eligible[..., None])
    reconstruction(d, "task_spikes", cat(d.s, c))
    reconstruction(d, "task_fused", cat(d.joint, c))


def classify(d, arm, x, target, mask, train=None):
    if not mask[d.tr if train is None else train].any():
        return
    scores = predict(fit(d, x, target, mask, train=train, objective="class"), x)
    d.record(arm, "log_loss", -(target * scores.log_softmax(-1)).sum(-1), mask)
    d.record(arm, "accuracy", (target.argmax(-1) == scores.argmax(-1)).float(), mask)


def delays(d):
    # First sustained wheel speed crossing is distinct from BWM firstMovement.
    valid = d.ok & d.wok
    paw, wheel = d.y0 >= 150, d.w0.abs() >= 0.15
    state = paw.long() + 2 * wheel.long()  # still, paw only, wheel only, simultaneous
    label = F.one_hot(state, 4).float()
    horizon = 5
    future = label.roll(-horizon, 1)
    mask = (
        valid & valid.roll(-horizon, 1) & (d.t + horizon < d.time.size(1)) & (d.t < d.wo[:, None])
    )
    for name, z in (
        ("task", d.context),
        ("spikes", cat(d.s, d.context)),
        ("field", cat(d.field, d.context)),
        ("joint", cat(d.joint, d.context)),
    ):
        classify(d, name, z, future, mask)
        conditional_score(d, name, z, future, mask)
        if name != "task":
            pred = reconstruction(d, name, z)
            err = ((pred * d.ys + d.ym).squeeze(-1) - d.y0).abs()
            for j, phase in enumerate(("still", "paw_only", "wheel_only", "simultaneous")):
                d.record(name + "/" + phase, "speed_mae", err, valid & (state == j))
    detected = (d.on < d.time.size(1)) & (d.wo < d.time.size(1))
    d.record(
        "timing", "paw_to_wheel_ms", ((d.wo - d.on).float() * 20).masked_fill(~detected, torch.nan)
    )


def strategy(d):
    if d.strategy[d.tr].sum(0).gt(0).sum() < 2:
        raise Unsupported("Multiple training strategies required")
    base = cat(d.context, d.w)
    with_paw = cat(base, d.expand(d.strategy))
    conditional_score(d, "wheel", base, d.joint, d.wok)
    net, _ = conditional_score(d, "wheel_paw", with_paw, d.joint, d.wok)
    for k, paw in enumerate(PAWS):
        idx = d.tr[(d.paw[d.tr] == k).cpu().numpy()]
        if not len(idx):
            continue
        alt = with_paw.clone()
        alt[..., -3:] = d.strategy[idx[0]]
        torch.manual_seed(d.args.seed)
        p = sample(net, alt, d.args.draws).mean(1)
        d.record(f"query_{paw}", "neural_mse", (p - d.joint).square(), d.wok[..., None])
        for name, z in (("s", d.s), ("f", d.field), ("joint", d.joint)):
            if d.wok[idx].any():
                pred = predict(fit(d, z, d.w, d.wok, train=idx), z)
                for j, other in enumerate(PAWS):
                    d.record(
                        f"{name}/{paw}_to_{other}",
                        "wheel_z_mae",
                        (pred - d.w).abs(),
                        (d.wok & (d.paw[:, None] == j))[..., None],
                    )
    # The stored signal is the selected paw, not necessarily the first of both.
    mask = d.ok & (d.t < torch.minimum(d.on, d.wo)[:, None])
    for name, z in (("task", d.context), ("spikes", d.s), ("field", d.field), ("joint", d.joint)):
        classify(
            d, "pre_selected_paw/" + name, cat(z, d.context[..., -1:]), d.expand(d.strategy), mask
        )


def profiles(d):
    # Reserve first part of earlier visits for the profile, never fit on test labels.
    profile = torch.zeros_like(d.strategy)
    train = []
    mice = sorted({r["mouse"] for r in d.rows})
    if len(mice) < 2:
        raise Unsupported("Need multiple mice with repeated sessions")
    for mouse in mice:
        indices = [i for i in d.tr if d.rows[i]["mouse"] == mouse]
        indices.sort(key=lambda i: (d.rows[i]["date"], d.rows[i]["trial"]))
        a = len(indices) // 2
        if a < 1:
            raise Unsupported("No prior strategy profile")
        train.extend(indices[a:])
        sel = [i for i, r in enumerate(d.rows) if r["mouse"] == mouse]
        profile[sel] = d.strategy[indices[:a]].mean(0)
    anatomy = d.expand(d.xyz.sum(1) / d.sites.sum(1, keepdim=True))
    behavior = cat(d.context, d.w, d.y)
    for tag, x in (
        ("anatomy", anatomy),
        ("behavior", behavior),
        ("both", cat(anatomy, behavior)),
        ("history", cat(anatomy, behavior, d.expand(profile))),
    ):
        conditional_score(d, tag, x, d.joint, d.ok & d.wok, np.array(train))
    for name, x in (("task", d.context), ("history", cat(d.context, d.expand(profile)))):
        classify(d, name, x, d.expand(d.strategy), d.t == 0, np.array(train))


def spatial_mask(d, mode):
    hide = torch.zeros_like(d.sites)
    for i, r in enumerate(d.rows):
        area = np.asarray(r["area"], str)
        n = len(area)
        center = (r["trial"] * 17 + d.args.seed) % n
        if mode == "single":
            hide[i, center] = True
        elif mode == "depth":
            size = max(1, n // 4)
            start = min(center, n - size)
            hide[i, start : start + size] = True
        else:
            if mode == "layer":
                group = np.array([a[3:] for a in area])
                if not group[center]:
                    continue
            elif mode == "region":
                group = np.array([a[:3] for a in area])
            else:
                group = np.asarray(r["probe"])
            hide[i, :n] = torch.as_tensor(group == group[center], device=hide.device)
    return hide & (d.sites & ~hide).any(1, keepdim=True)


def spatial(d):
    for mode in ("single", "depth", "layer", "region", "probe"):
        hide = spatial_mask(d, mode)
        if not hide[d.tr].any() or not hide[d.te].any():
            d.record(mode, "eligible", hide.any(1).float())
            continue
        seen = d.sites & ~hide
        units = d.units & seen.gather(1, d.site)
        s, f = d.pool(units, seen)
        # Random query in the withheld block; never use any unit from the block.
        q = torch.rand_like(hide.float()).masked_fill(~hide, -1).argmax(1)
        idx = torch.arange(len(q), device=q.device)
        xyz = d.xyz[idx, q]
        dist = torch.linalg.vector_norm(d.xyz - xyz[:, None], dim=-1).masked_fill(~seen, torch.inf)
        nearest = d.f[idx, :, dist.argmin(1)]
        weights = (-dist / 0.25).softmax(1)
        smooth = torch.einsum("ne,ntef->ntf", weights, d.f)
        target = d.f[idx, :, q]
        valid = d.time & hide.any(1)[:, None]
        x = cat(d.context, d.expand(xyz), s, f, smooth)
        gru = predict(fit(d, x, target, valid), x)
        draws = generate(d, x, target, valid)
        for label, out in (
            ("nearest", nearest),
            ("spatial", smooth),
            ("gru", gru),
            ("diff", draws.mean(1)),
        ):
            d.record(mode + "/" + label, "site_mse", (target - out).square(), valid[..., None])
        lo, hi = draws.amin(1), draws.amax(1)
        d.record(
            mode,
            "sample_range_coverage",
            ((target >= lo) & (target <= hi)).float(),
            valid[..., None],
        )
        d.record(mode, "nearest_mm", dist.amin(1).masked_fill(~hide.any(1), torch.nan))
        q_unit = ((d.site == q[:, None]) & d.units).int().argmax(1)
        count = d.count[idx, :, q_unit][..., None]
        lograte = predict(fit(d, x, count, valid, objective="poisson"), x)
        d.record(mode, "site_poisson_nll", lograte.exp() - count * lograte, valid[..., None])


def canonical(d):
    # Train-only anatomical landmarks. Randomly hide measured sites for training.
    from sklearn.cluster import KMeans

    points = d.xyz[d.tr][d.sites[d.tr]].cpu().numpy()
    km = KMeans(
        n_clusters=min(4, len(np.unique(points, axis=0))), n_init=3, random_state=d.args.seed
    ).fit(points)
    anchors = d.xyz.new_tensor(km.cluster_centers_)
    hide = spatial_mask(d, "single")
    seen = d.sites & ~hide
    s, f = d.pool(d.units & seen.gather(1, d.site), seen)
    idx = torch.arange(len(s), device=s.device)
    q = hide.int().argmax(1)
    train_x = cat(s, f, d.expand(d.xyz[idx, q]))
    y = d.f[idx, :, q]
    net = fit(d, train_x, y, d.time & hide.any(1)[:, None], "diff")
    fixed, generated, uncertainty = [], [], []
    for a in anchors:
        delta = torch.linalg.vector_norm(d.xyz - a, dim=-1).masked_fill(~d.sites, torch.inf)
        fixed.append(torch.einsum("ne,ntef->ntf", (-delta / 0.25).softmax(1), d.f))
        query = cat(d.joint, a.expand(*s.shape[:2], 3))
        draws = sample(net, query, d.args.draws)
        generated.append(draws.mean(1))
        uncertainty.append(draws.std(1, unbiased=False))
    for name, x in (
        ("observed", d.joint),
        ("spatial", cat(*fixed)),
        ("canonical", cat(*generated)),
        ("uncertainty", cat(*generated, *uncertainty)),
        ("combined", cat(d.joint, *generated)),
    ):
        reconstruction(d, name, x)


def budget(d):
    # Select a policy by predictive variance on inner validation trials only.
    tr, va = np.array_split(np.random.default_rng(d.args.seed).permutation(d.tr), 2)
    policies = {}
    for mode in ("random", "distributed", "shallow", "deep", "MOp", "MOs"):
        seen = torch.zeros_like(d.sites)
        for i, r in enumerate(d.rows):
            n = len(r["area"])
            k = max(1, n // 3)
            if mode == "random":
                order = np.random.default_rng(d.args.seed).permutation(n)
            elif mode == "distributed":
                order = np.linspace(0, n - 1, k).round().astype(int)
            elif mode in ("MOp", "MOs"):
                order = np.argsort([not a.startswith(mode) for a in r["area"]], kind="stable")
            else:
                order = np.argsort(r["xyz"][:, 2])
                if mode == "shallow":
                    order = order[::-1]
            seen[i, order[:k].copy()] = True
        s, f = d.pool(d.units & seen.gather(1, d.site), seen)
        z = cat(s, f)
        net = fit(d, z, d.y, d.ok, "diff", tr)
        samples = sample(net, z[va], d.args.draws)
        score = samples.var(1, unbiased=False).squeeze(-1)[d.ok[va]].mean()
        policies[mode] = (float(score), z)
        reconstruction(d, mode, z)
    winner = min(policies, key=lambda p: policies[p][0])
    reconstruction(d, "selected_" + winner, policies[winner][1])


def clock(d):
    # Retrospective: compare trained population templates on held-out trajectories.
    t = d.t.float()
    rt = d.on.clamp_min(1)[:, None]
    detected = d.on < t.size(1)
    if not detected[d.tr].any() or not detected[d.te].any():
        raise Unsupported("No detected onsets on both sides")
    typical = rt[d.tr][detected[d.tr]].float().median()
    m = d.time & detected[:, None]
    clocks = {
        "stimulus": t,
        "offset": t - rt,
        "warp": t * typical / rt,
        "wait_execute": (t - rt).clamp_min(-1),
    }
    shared, ps, pf, ss, sf = latent_views(d)
    for name, z in (("s", cat(ss, ps)), ("f", cat(sf, pf)), ("joint", cat(shared, ps, pf))):
        for label, times in clocks.items():
            bins = times.round().long().clamp(-t.size(1), t.size(1)) + t.size(1)
            ix = bins[d.tr][m[d.tr]]
            x = z[d.tr][m[d.tr]]
            totals = z.new_zeros(2 * t.size(1) + 1, z.size(-1)).index_add_(0, ix, x)
            counts = torch.bincount(ix, minlength=len(totals))
            template = torch.where(
                counts[:, None] > 0, totals / counts[:, None].clamp_min(1), x.mean(0)
            )
            d.record(name + "/" + label, "mse", (template[bins] - z).square(), m[..., None])
        conditional_score(
            d, name + "/diff", cat(t[..., None] * DT, d.expand(rt.float() * DT)), z, m
        )


def components(d):
    reconstruction(d, "spikes", d.s)
    net = fit(d, d.joint, d.y, d.ok)
    reconstruction(d, "all", d.joint, pred=predict(net, d.joint))
    bands = list(range(POWER))
    voltage = list(range(POWER, POWER + VOLT))
    groups = {f"band_{lo}_{hi}": [i] for i, (lo, hi) in enumerate(BANDS)}
    groups.update(power=bands, voltage=voltage)
    if d.args.features == "bands":
        del groups["voltage"]
    elif d.args.features == "voltage":
        groups = {"voltage": list(range(VOLT))}
    nf = d.f.size(-1)
    if d.args.features != "voltage":
        # Operational beta events: trailing three bins above the train-only
        # threshold. This is a power proxy, not detection of individual cycles.
        beta = d.f[..., 3]
        valid = d.time[:, :, None] & d.sites[:, None]
        high = (beta > torch.quantile(beta[d.tr][valid[d.tr]], 0.75)) & valid
        event = F.pad(high.transpose(1, 2), (2, 0)).unfold(2, 3, 1).all(-1).transpose(1, 2)
        frac = event.float().sum(2, keepdim=True) / d.sites.sum(1)[:, None, None]
        reconstruction(d, "beta_event_fraction", cat(d.s, frac))
        colocated = beta.gather(2, d.site[:, None].expand(-1, beta.size(1), -1))
        coupling = (d.count * colocated).sum(2, keepdim=True) / d.units.sum(1)[:, None, None]
        reconstruction(d, "local_spike_beta_product", cat(d.s, frac, coupling))
    if d.args.features != "bands":
        # Use only adjacent retained sites on the same insertion for differences.
        v = d.f[..., -VOLT:]
        same = torch.zeros_like(d.sites)
        for i, row in enumerate(d.rows):
            p = row["probe"]
            same[i, 1 : len(p)] = torch.as_tensor(p[1:] == p[:-1], device=v.device)
        if same[d.tr].any() and same[d.te].any():
            delta = (v - v.roll(1, 2)) * same[:, None, :, None]
            grad = delta.square().sum(2) / same.sum(1)[:, None, None].clamp_min(1)
            reconstruction(
                d,
                "adjacent_voltage_difference",
                cat(d.s, grad.sqrt()),
                test=d.te[same[d.te].any(1).cpu().numpy()],
            )
    for label, cols in groups.items():
        target = cols + [j + nf for j in cols]
        remain = [j for j in range(2 * nf) if j not in target]
        x = cat(d.s, d.field[..., remain])
        reconstruction(d, "without_" + label, x)
        draws = generate(d, cat(x, d.context), d.field[..., target])
        pred = []
        for k in range(d.args.draws):
            swapped = d.field.clone()
            swapped[..., target] = draws[:, k]
            pred.append(predict(net, cat(d.s, swapped)))
        reconstruction(d, "replace_" + label, d.joint, pred=torch.stack(pred).mean(0))


def augmentation(d):
    tr = d.tr
    detected = d.on[tr] < d.time.size(1)
    if not detected.any():
        raise Unsupported("No training onsets")
    cutoff = torch.quantile(d.on[tr][detected].float(), 0.75)
    long = tr[(detected & (d.on[tr] >= cutoff)).cpu().numpy()]
    x = cat(d.y, d.context)
    net = fit(d, x, d.joint, d.ok, "diff")
    syn = sample(net, x[long], 1).squeeze(1)
    reconstruction(d, "original", d.joint)
    # Joint draws include their own speed targets; never pair random neural
    # activity conditional only on RT with an unrelated real speed trajectory.
    timing = d.expand(torch.stack([(d.on + 1) * DT, (d.on < d.time.size(1)).float()], dim=1))
    condition = cat(d.context, timing)
    joint = fit(d, condition, cat(d.joint, d.y), d.ok, "diff")
    paired = sample(joint, condition[long], 1).squeeze(1)
    for arm, extra, labels in (
        ("oversample", d.joint[long], d.y[long]),
        ("jitter", d.joint[long] + 0.05 * torch.randn_like(syn), d.y[long]),
        ("trajectory_conditional", syn, d.y[long]),
        ("joint_rt", paired[..., :-1], paired[..., -1:]),
    ):
        train = np.arange(len(tr) + len(long))
        decoder = fit(
            d,
            torch.cat([d.joint[tr], extra]),
            torch.cat([d.y[tr], labels]),
            torch.cat([d.ok[tr], d.ok[long]]),
            train=train,
        )
        reconstruction(d, arm, d.joint, pred=predict(decoder, d.joint))


RUNNERS = (
    residuals,
    subsampling,
    forecast,
    phases,
    contrast,
    delays,
    strategy,
    profiles,
    spatial,
    canonical,
    budget,
    clock,
    components,
    augmentation,
)


def fixture():
    rng = np.random.default_rng(37)
    rows = []
    for mouse in ("m0", "m1", "m2"):
        for visit in range(2):
            for trial in range(24):
                n, e = 17 + trial % 6, 6 + visit
                y = np.zeros(n)
                y[4 + trial % 10 :] = 210
                rows.append(
                    dict(
                        mouse=mouse,
                        eid=f"{mouse}_{visit}",
                        date=str(visit),
                        trial=trial,
                        paw=PAWS[trial % 3],
                        y=y,
                        wheel=np.roll(y / 500, 1),
                        s=rng.poisson(0.2, (n, e + 1)),
                        site=np.arange(e + 1) % e,
                        f=rng.normal(size=(n, e, POWER + VOLT)),
                        xyz=rng.normal(size=(e, 3)),
                        probe=np.arange(e) % 2,
                        area=(["MOp5", "MOs6a"] * 4)[:e],
                        contrast=0.25 if trial % 2 else 1,
                        side="right",
                        prior=0.5,
                        block=trial // 3,
                        mixed_block=trial % 8,
                    )
                )
    return rows


def self_test(args):
    torch.set_num_threads(1)
    args.pilot, args.epochs, args.draws = True, 1, 2
    args.split, args.outer, args.fold = "auto", 0, 5
    torch.manual_seed(args.seed)
    fs = 1000
    geometry = "(1,2,1)(0:0:0:1)(0:1:0:1)"
    ap = dict(snsApLfSy=[2, 0, 1], snsShankMap=geometry)
    lf = dict(snsApLfSy=[0, 2, 1], snsShankMap=geometry)
    check_layout(ap, lf, [1, 0])
    with np.testing.assert_raises(ValueError):
        check_layout(ap, lf, [0, 2])  # sync channel
    with np.testing.assert_raises(ValueError):
        check_layout(ap, dict(lf, snsShankMap="(1,2,1)(0:1:0:1)(0:0:0:1)"), [0, 1])
    v = np.random.default_rng(5).normal(size=(24000, 3)) * 1e-5
    stream = (v, fs, np.array([2, 1, 0]), np.array([[0, 1], [1, 2]]), {})
    f = read_voltage(stream, [0, 1], 22.0, 20)
    assert f.shape == (20, 2, 11)
    v[21201:] += 1
    future = read_voltage(stream, [0, 1], 22.0, 20)
    np.testing.assert_allclose(f[:10], future[:10], atol=1e-6)
    assert not np.allclose(f[11:], future[11:])
    rows = fixture()
    for job, runner in enumerate(RUNNERS, 1):
        d = Batch(rows, args, job, "cpu")
        assert not set(d.tr).intersection(d.te)
        if protocol(args, job) == "lmo":
            assert {d.rows[i]["mouse"] for i in d.tr}.isdisjoint(d.rows[i]["mouse"] for i in d.te)
        runner(d)
        assert d.log and all(np.isfinite(r["value"]) for r in d.log)
        assert all(
            (r["eid"], r["trial"]) in {(d.rows[i]["eid"], d.rows[i]["trial"]) for i in d.te}
            for r in d.log
        )
        print("PASS", job, JOBS[job - 1], flush=True)
    z = d.joint[:2]
    net = fit(d, d.joint, d.y, d.ok, "diff")
    torch.manual_seed(12)
    p = sample(net, z, 2)
    torch.manual_seed(12)
    changed = z.clone()
    changed[:, 6:] += 100
    torch.testing.assert_close(p[:, :, :6], sample(net, changed, 2)[:, :, :6])
    print("PASS: voltage and decoder prefix invariance. No data downloads or result writes.")


def config(args, job):
    settings = dict(
        pilot=args.pilot,
        mice=args.mice,
        features=args.features,
        epochs=args.epochs,
        draws=args.draws,
        fold=args.fold,
        outer=args.outer,
        split=args.split,
        job=job,
        script_sha256=digest(SCRIPT),
        cache=cache_dir(args).name,
        implementation=pv.snapshot_code_tree()[1],
    )
    return AppConfig(
        experiment="diffusion" if job else "diffusion_summary",
        data=load_data_settings(),
        extras=settings,
    )


def run_path(args, job):
    cfg = config(args, job)
    return ROOT / "results" / cfg.experiment / run_id_for(cfg, args.seed)


def save(args, job, files):
    cfg = config(args, job)
    with pv.begin_run(cfg, args.seed) as run:
        pv.write_run_file(
            run.directory,
            "settings.json",
            cfg.model_dump_json(indent=2),
            reason="Freeze exploratory design and executable hash",
        )
        for name, content in files.items():
            pv.write_run_file(run.directory, name, content, reason="Preliminary screen")
    print(run.directory)


def run(args):
    job = args.job
    if run_path(args, job).exists():
        raise FileExistsError("Run already exists. Keep it intact; use a fresh seed.")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("GPU job requires CUDA; no CPU fallback")
        torch.set_float32_matmul_precision("high")
        print("GPU", torch.cuda.get_device_name())
    torch.manual_seed(args.seed)
    rows, inputs = [], {}
    for mouse, eid in sessions(args):
        path = cache_dir(args) / f"{eid}.pkl"
        with path.open("rb") as file:
            batch, sources = pickle.load(file)
        if not all(r["mouse"] == mouse and r["eid"] == eid for r in batch):
            raise ValueError("Unexpected cache identity")
        inputs[eid] = dict(sources=sources, sha256=digest(path))
        rows.extend(batch)
    files = {"sources.json": json.dumps(inputs, sort_keys=True)}
    status = dict(
        job=job,
        name=JOBS[job - 1],
        protocol=protocol(args, job),
        state="scored",
        slurm=os.environ.get("SLURM_JOB_ID"),
        device=args.device,
    )
    try:
        d = Batch(rows, args, job, args.device)
        RUNNERS[job - 1](d)
        if not d.log:
            raise Unsupported("No scorable endpoints")
        results = pd.DataFrame(d.log)
        results["protocol"] = status["protocol"]
        files["trial_metrics.csv"] = results.to_csv(index=False)
        ids = [
            dict(
                eid=d.rows[i]["eid"],
                mouse=d.rows[i]["mouse"],
                trial=d.rows[i]["trial"],
                partition=part,
            )
            for part, indices in (("train", d.tr), ("test", d.te))
            for i in indices
        ]
        files["split.csv"] = pd.DataFrame(ids).to_csv(index=False)
    except Unsupported as exc:
        status.update(state="unsupported", reason=str(exc))
    files["status.json"] = json.dumps(status)
    print(status)
    save(args, job, files)


def paired_changes(df):
    """Selected comparisons on identical held-out trials. Positive means lower loss."""
    controls = {
        4: "spikes",
        5: "task_spikes",
        6: "spikes",
        10: "observed",
        11: "random",
        13: "spikes",
        14: "original",
    }
    keys = ["experiment", "protocol", "metric", "mouse", "eid", "trial", "latency"]
    matched = []
    losses = [
        "onset_error_capped_ms",
        "speed_mae",
        "miss",
        "waiting_mae",
        "execution_mae",
        "brier",
        "log_loss",
        "false_alarm",
    ]
    for job, group in df[df.metric.isin(losses)].groupby("experiment"):
        if job == 1:
            reference = group.arm.str.split("/").str[0] + "/source"
        elif job == 3:
            group = group[group.arm.str.startswith(("sf/", "latent_sf/", "s/", "latent_s/"))]
            reference = group.arm.str.replace(r"^((?:latent_)?s)f/", r"\1/", regex=True)
        elif job == 2:
            group = group[group.arm.str.contains("/units")]
            reference = group.arm.str.rsplit("/", n=1).str[0] + "/spikes"
        elif job in controls:
            reference = controls[job]
        else:
            continue
        pairs = group.assign(reference=reference).merge(
            group[keys + ["arm", "value"]].rename(columns={"arm": "reference", "value": "base"}),
            on=keys + ["reference"],
            validate="many_to_one",
        )
        pairs = pairs[pairs.arm != pairs.reference]
        matched.append(pairs.assign(reduction=pairs.base - pairs.value))
    by = ["experiment", "protocol", "metric", "reference", "arm", "latency", "mouse"]
    if not matched:
        return pd.DataFrame(columns=by + ["reduction", "trials"])
    data = pd.concat(matched, ignore_index=True)
    return data.groupby(by).reduction.agg(reduction="mean", trials="size").reset_index()


def aggregate(args):
    frames, statuses = [], []
    source = None
    for job in range(1, len(JOBS) + 1):
        path = run_path(args, job)
        info = pv.verify_run(path)
        if (
            info["outcome"] != "completed"
            or info["superseded_by"]
            or info["amendment_errors"]
            or any(v != "OK" for v in info["files"].values())
        ):
            raise ValueError(f"Incomplete, invalid or superseded: {path}")
        fingerprint = digest(path / "sources.json")
        if source is not None and source != fingerprint:
            raise ValueError("Array jobs did not use the same cache")
        source = fingerprint
        status = json.loads((path / "status.json").read_text())
        statuses.append(dict(**status, run_id=path.name, manifest=digest(path / "manifest.json")))
        if status["state"] == "scored":
            frames.append(pd.read_csv(path / "trial_metrics.csv"))
    if not frames:
        raise ValueError("No scored experiments; inspect task status.json files")
    df = pd.concat(frames, ignore_index=True)
    by = ["experiment", "protocol", "arm", "metric"]
    per_mouse = df.groupby(by + ["mouse"], as_index=False).value.mean()
    summary = per_mouse.groupby(by).value.agg(mouse_mean="mean", mice="count")
    trial = df.groupby(by).value.agg(trial_mean="mean", trials="count")
    df["latency"] = np.select(
        [df.onset_ms.isna(), df.onset_ms > 400], ["undetected", "delayed"], default="typical"
    )
    strata = []
    for dimension in ("latency", "contrast", "paw"):
        key = by + [dimension]
        means = df.groupby(key + ["mouse"]).value.mean().reset_index()
        grouped = means.groupby(key).value.agg(mouse_mean="mean", mice="size")
        grouped["trials"] = df.groupby(key).size()
        strata.append(
            grouped.reset_index().rename(columns={dimension: "level"}).assign(stratum=dimension)
        )
    # Descriptive pilot only; no fold- or trial-level pseudo-replication.
    save(
        args,
        0,
        {
            "summary.csv": summary.join(trial).reset_index().to_csv(index=False),
            "mouse.csv": per_mouse.to_csv(index=False),
            "paired_mouse.csv": paired_changes(df).to_csv(index=False),
            "strata.csv": pd.concat(strata, ignore_index=True).to_csv(index=False),
            "tasks.csv": pd.DataFrame(statuses).to_csv(index=False),
        },
    )


def submit(args):
    cohort = sessions(args)
    for j in range(len(JOBS) + 1):
        if run_path(args, j).exists():
            raise FileExistsError(f"{run_path(args, j)} already exists; use a fresh seed")
    logs = cache_path() / "diffusion_logs"
    if not args.dry_run:
        logs.mkdir(parents=True, exist_ok=True)
    common = [
        sys.executable,
        "-u",
        str(SCRIPT),
        "--pilot" if args.pilot else "--full",
        "--seed",
        str(args.seed),
        "--fold",
        str(args.fold),
        "--outer",
        str(args.outer),
        "--split",
        args.split,
        "--epochs",
        str(args.epochs),
        "--draws",
        str(args.draws),
        "--mice",
        str(args.mice),
        "--features",
        args.features,
    ]

    def queue(label, cmd, flags, previous=None):
        call = [
            "sbatch",
            "--parsable",
            f"--job-name=lf_{label}",
            f"--chdir={ROOT}",
            f"--output={logs}/%x_%A_%a.log",
            "--time=12:00:00",
            "--mem=32G",
            *flags,
        ]
        if previous:
            call.extend([f"--dependency=afterok:{previous}", "--kill-on-invalid-dep=yes"])
        call += ["--wrap", cmd]
        if args.dry_run:
            print(shlex.join(call))
            return "12345"
        number = subprocess.check_output(call, text=True).strip().split(";")[0]
        print(label, number, flush=True)
        return number

    missing = [eid for _, eid in cohort if not (cache_dir(args) / f"{eid}.pkl").exists()]
    dep = None
    if missing:
        if args.online and not os.getenv(load_data_settings().password_env) and not args.dry_run:
            raise RuntimeError(f"Export {load_data_settings().password_env} for raw LF preparation")
        dep = queue(
            "prepare",
            shlex.join(common + ["--prepare"] + (["--online"] if args.online else [])),
            [],
        )
    array = queue(
        "screen",
        shlex.join(common + ["--device", "cuda"]) + ' --job "$SLURM_ARRAY_TASK_ID"',
        ["--gpus=1", f"--array=1-{len(JOBS)}%{args.concurrent}"],
        dep,
    )
    queue("summary", shlex.join(common + ["--aggregate"]), [], array)
    print("Summary when complete:", run_path(args, 0) / "summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument("--pilot", action="store_true")
    scale.add_argument("--full", action="store_true")
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("self-test", "list-jobs", "submit", "prepare", "aggregate"):
        modes.add_argument("--" + name, action="store_true")
    modes.add_argument("--job", type=int, choices=range(1, len(JOBS) + 1))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--fold", type=int, choices=range(20), default=5)
    parser.add_argument("--outer", type=int, default=0)
    parser.add_argument("--split", choices=["auto", "lto", "lso", "lmo"], default="auto")
    parser.add_argument("--features", choices=["both", "voltage", "bands"], default="both")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--mice", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--draws", type=int)
    parser.add_argument("--concurrent", type=int, default=12)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.pilot = not args.full
    if args.mice is None:
        args.mice = 3 if args.pilot else 0
    if args.epochs is None:
        args.epochs = 6 if args.pilot else 30
    if args.draws is None:
        args.draws = 8 if args.pilot else 32
    if (
        min(args.epochs, args.concurrent) < 1
        or args.draws < 2
        or min(args.mice, args.outer, args.seed) < 0
    ):
        parser.error("Bad limits: epochs/concurrency >=1, draws >=2, indices and caps >=0")
    if args.dry_run and not args.submit:
        parser.error("--dry-run applies only to --submit")
    if args.self_test:
        self_test(args)
    elif args.list_jobs:
        for i, name in enumerate(JOBS, 1):
            print(i, name, protocol(args, i))
    elif args.prepare:
        prepare(args)
    elif args.submit:
        submit(args)
    elif args.aggregate:
        aggregate(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
