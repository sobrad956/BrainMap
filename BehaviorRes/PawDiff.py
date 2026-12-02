"""Conditional DDPM for probabilistic paw-speed forecasting.

Reuses ExperimentsClean corpus, LTO/LSO/LMO splits, frozen DualSetSequence
encoders, LFP attach/bind, and sticky-onset labels. Existing scripts are not
modified.

Hypothesis: LFP carries complementary information about movement initiation
that spikes miss, especially during long waiting periods.

Local:
  python PawDiff.py --self-test
  python PawDiff.py --dummy --device auto
  python PawDiff.py --pilot --list-jobs
  python PawDiff.py --pilot --job 0 --device auto

Cluster (do not submit from this machine unless asked):
  bash slurm/submit_pawdiff.sh --pilot
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ExperimentsClean as ec
import Modelv1 as mv
import slurm_utils

CONFIG_PATH = ROOT / "pawdiff_config.json"
INPUTS = ("spikes", "lfp", "spike_lfp")
SET_ENCODERS = ("attn_a1_gru", "attn_a1_transformer", "attn_anat_transformer")
INPUT_LABEL = {"spikes": "spikes", "lfp": "LFP", "spike_lfp": "spikes+LFP"}
METHODS = ("diffusion", "det_mlp", "gauss_mlp", "hazard", "decoder_last", "persist")
BRIER_MS_DEFAULT = (100, 250, 500)
C_TRUE = "#111111"
C_MED = "#d95f02"
C_SAMP = "#bdbdbd"
C_INPUT = {"spikes": "#1b9e77", "lfp": "#7570b3", "spike_lfp": "#e7298a"}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def load_defaults():
    cfg = {
        "encoder": "attn_a1_gru",
        "encoder_objective": "trace",
        "encoder_loss": "mse",
        "inputs": list(INPUTS),
        "evals": ["LTO"],
        "bin_ms": 20,
        "ctx_ms": 500,
        "horizon_ms": 1000,
        "n_train_cuts": 4,
        "eval_stride": 5,
        "hidden": 64,
        "n_res_blocks": 4,
        "diff_steps": 100,
        "ddim_steps": 20,
        "n_samples": 32,
        "epochs": 40,
        "patience": 6,
        "batch": 32,
        "lr": 2e-4,
        "baseline_lr": 1e-3,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "onset_thr": 150.0,
        "onset_sticky": 2,
        "brier_ms": list(BRIER_MS_DEFAULT),
        "pi_lo": 0.05,
        "pi_hi": 0.95,
        "residual_diffusion": True,
        "residual_z_clip": 5.0,
        "pilot_n_sessions": 8,
        "pilot_epochs": 20,
        "pilot_patience": 6,
        "pilot_n_train_cuts": 6,
        "pilot_eval_stride": 2,
        "pilot_encoder_epochs": 12,
        "pilot_holdout_frac": 0.25,
        "seed": 0,
    }
    if CONFIG_PATH.exists():
        blob = json.loads(CONFIG_PATH.read_text())
        notes = blob.pop("notes", None)
        for k, v in blob.items():
            if k in cfg or k in ("encoder",):
                cfg[k] = v
        cfg["notes"] = notes
    return cfg


def bins_of(ms, bin_ms):
    return int(round(float(ms) / float(bin_ms)))


def apply_pilot(cfg, pilot):
    out = dict(cfg)
    if not pilot:
        out["pilot"] = False
        return out
    out["pilot"] = True
    out["epochs"] = int(cfg.get("pilot_epochs", 8))
    out["patience"] = int(cfg.get("pilot_patience", 3))
    out["n_train_cuts"] = int(cfg.get("pilot_n_train_cuts", 6))
    out["eval_stride"] = int(cfg.get("pilot_eval_stride", 2))
    out["pilot_holdout_frac"] = float(cfg.get("pilot_holdout_frac", 0.25))
    return out


def json_ready(obj):
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def log(msg):
    mv.log(msg)


def configure_out(pilot=False, dummy=False):
    root = ROOT / "PawDiff"
    if dummy:
        out = root / "dummy"
    elif pilot:
        out = root / "paw_speed" / "pilot"
    else:
        out = root / "paw_speed" / "full"
    out.mkdir(parents=True, exist_ok=True)
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# Diffusion
# ---------------------------------------------------------------------------


def cosine_alpha_bar(n_steps, s=0.008):
    """Nichol & Dhariwal cosine schedule, length n_steps, t = 0 .. n_steps-1."""
    n_steps = int(n_steps)
    t = np.arange(n_steps + 1, dtype=np.float64)
    f = np.cos(((t / n_steps) + s) / (1.0 + s) * math.pi / 2.0) ** 2
    ab = f / f[0]
    ab = np.clip(ab[1:], 1e-8, 1.0)
    return ab.astype(np.float32)


def timestep_embedding(t, dim, max_period=10000.0):
    half = dim // 2
    dev, dtype = t.device, torch.float32
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, device=dev, dtype=dtype) / max(half, 1)
    )
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv1 = nn.Conv1d(ch, ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv1d(ch, ch, 3, padding=1)
        self.to_gb = nn.Linear(ch, 2 * ch)

    def forward(self, x, cond):
        gam, bet = self.to_gb(cond).unsqueeze(-1).chunk(2, dim=1)
        h = self.conv1(F.gelu(self.norm1(x)))
        h = h * (1.0 + gam) + bet
        h = self.conv2(F.gelu(self.norm2(h)))
        return x + h


class CondDenoiser(nn.Module):
    """Lightweight conditional 1D CNN: 64 channels, 4 residual blocks."""

    def __init__(self, ctx_dim=64, hidden=64, n_blocks=4):
        super().__init__()
        self.hidden = int(hidden)
        self.in_conv = nn.Conv1d(1, hidden, 1)
        self.t_mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.c_mlp = nn.Sequential(nn.Linear(ctx_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(int(n_blocks))])
        self.out_norm = nn.GroupNorm(8, hidden)
        self.out_conv = nn.Conv1d(hidden, 1, 1)

    def forward(self, x, t, ctx):
        # x: (B, H) noisy future in z-space
        h = self.in_conv(x.unsqueeze(1))
        cond = self.t_mlp(timestep_embedding(t, self.hidden)) + self.c_mlp(ctx)
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_conv(F.gelu(self.out_norm(h))).squeeze(1)


class GaussHead(nn.Module):
    def __init__(self, ctx_dim, horizon, hidden=128):
        super().__init__()
        self.horizon = int(horizon)
        self.net = nn.Sequential(nn.Linear(ctx_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.mu = nn.Linear(hidden, horizon)
        self.log_std = nn.Linear(hidden, horizon)

    def forward(self, ctx):
        h = self.net(ctx)
        return self.mu(h), self.log_std(h).clamp(-6.0, 2.0)


class DetHead(nn.Module):
    def __init__(self, ctx_dim, horizon, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ctx_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, horizon),
        )

    def forward(self, ctx):
        return self.net(ctx)


class HazardHead(nn.Module):
    def __init__(self, ctx_dim, horizon, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ctx_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, horizon),
        )

    def forward(self, ctx):
        return self.net(ctx)


class TensorWindowDS(Dataset):
    def __init__(self, ctx, yz, mask, onset_bin, decoder_last_z=None, persist_z=None):
        self.ctx = torch.as_tensor(ctx, dtype=torch.float32)
        self.yz = torch.as_tensor(yz, dtype=torch.float32)
        self.mask = torch.as_tensor(mask, dtype=torch.bool)
        self.onset_bin = torch.as_tensor(onset_bin, dtype=torch.long)
        self.decoder_last_z = (
            None if decoder_last_z is None else torch.as_tensor(decoder_last_z, dtype=torch.float32)
        )
        self.persist_z = None if persist_z is None else torch.as_tensor(persist_z, dtype=torch.float32)

    def __len__(self):
        return int(self.ctx.size(0))

    def __getitem__(self, i):
        item = {
            "ctx": self.ctx[i],
            "yz": self.yz[i],
            "mask": self.mask[i],
            "onset_bin": self.onset_bin[i],
        }
        if self.decoder_last_z is not None:
            item["decoder_last_z"] = self.decoder_last_z[i]
        if self.persist_z is not None:
            item["persist_z"] = self.persist_z[i]
        return item


def masked_mse(pred, target, mask):
    w = mask.to(pred.dtype)
    return ((pred - target).pow(2) * w).sum() / w.sum().clamp(min=1.0)


def gauss_nll(mu, log_std, y, mask):
    var = (2.0 * log_std).exp()
    nll = 0.5 * ((y - mu).pow(2) / var.clamp(min=1e-8) + math.log(2 * math.pi) + 2.0 * log_std)
    w = mask.to(nll.dtype)
    return (nll * w).sum() / w.sum().clamp(min=1.0)


def ddim_times(n_train, n_ddim):
    t = np.linspace(0, int(n_train) - 1, int(n_ddim)).round().astype(int)
    t = np.unique(t)
    return t[::-1].copy()


@torch.no_grad()
def ddim_sample(model, ctx, mask, alpha_bar, n_samples, ddim_steps, horizon, z_clip=5.0):
    model.eval()
    b = ctx.size(0)
    dev = ctx.device
    z_clip = float(z_clip)
    ctx_r = ctx.repeat_interleave(n_samples, 0)
    x = torch.randn(b * n_samples, horizon, device=dev)
    times = ddim_times(len(alpha_bar), ddim_steps)
    ab = alpha_bar.to(dev)
    for i, t in enumerate(times):
        t_prev = int(times[i + 1]) if i + 1 < len(times) else -1
        t_b = torch.full((x.size(0),), int(t), device=dev, dtype=torch.long)
        eps = model(x, t_b, ctx_r)
        abar_t = ab[int(t)].clamp(min=1e-8)
        x0 = (x - (1.0 - abar_t).sqrt() * eps) / abar_t.sqrt()
        x0 = x0.clamp(-z_clip, z_clip)
        if t_prev < 0:
            x = x0
        else:
            abar_p = ab[t_prev].clamp(min=1e-8)
            x = abar_p.sqrt() * x0 + (1.0 - abar_p).sqrt() * eps
    x = x.clamp(-z_clip, z_clip).view(b, n_samples, horizon)
    return x


# ---------------------------------------------------------------------------
# Encoder embeddings (frozen, context window only)
# ---------------------------------------------------------------------------


def flatten_rates(stats):
    stats = dict(stats or {})
    rates = dict(stats.get("rates") or {})
    for eid, r in list(rates.items()):
        r = np.asarray(r, dtype=np.float32)
        if r.ndim > 1:
            rates[eid] = r.mean(axis=-1).astype(np.float32)
    stats["rates"] = rates
    return stats


def freeze_module(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


@torch.no_grad()
def encode_last(model, batch, dev):
    x = batch["x"].to(dev)
    xyz = batch["xyz"].to(dev)
    area = batch["area"].to(dev)
    rate = batch["rate"].to(dev)
    mask_n = batch["mask_n"].to(dev)
    mask_t = batch["mask_t"].to(dev)
    lengths = batch["lengths"]
    e = model.enc(x, xyz, area, rate, mask_n)
    h = model.pool(e, mask_n) * mask_t.unsqueeze(-1)
    if getattr(model, "use_pack", False):
        packed = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = model.rnn(packed)
        t_len = x.shape[2]
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=t_len)
    else:
        out = model.rnn(h, mask_t)
    idx = (lengths.to(out.device) - 1).clamp(min=0)
    last = out[torch.arange(out.size(0), device=out.device), idx]
    pred = model.head(out)
    last_pred = pred[torch.arange(pred.size(0), device=pred.device), idx, 0]
    return last, last_pred


def valid_cutoffs(n_bins, ctx, min_future=1):
    lo = int(ctx) - 1
    hi = int(n_bins) - 1 - int(min_future)
    if hi < lo:
        return np.zeros(0, dtype=np.int64)
    return np.arange(lo, hi + 1, dtype=np.int64)


def train_cutoffs(n_bins, ctx, rng, n_cuts):
    v = valid_cutoffs(n_bins, ctx)
    if v.size == 0:
        return v
    n = min(int(n_cuts), int(v.size))
    return np.sort(rng.choice(v, size=n, replace=False))


def eval_cutoffs(n_bins, ctx, stride):
    v = valid_cutoffs(n_bins, ctx)
    if v.size == 0:
        return v
    stride = max(int(stride), 1)
    picked = v[::stride]
    if picked[-1] != v[-1]:
        picked = np.concatenate([picked, v[-1:]])
    return picked


def future_onset_bin(onset_s, k, horizon, binsize):
    if onset_s is None or not np.isfinite(onset_s):
        return -1
    on_bin = int(round(float(onset_s) / float(binsize)))
    rel = on_bin - (int(k) + 1)
    if rel < 0:
        return 0
    if rel >= int(horizon):
        return -1
    return int(rel)


def collate_contexts(rows, feat_dim):
    """Pad a list of context spike arrays into a TrialDS-like batch."""
    spikes, xyzs, areas, rates, ys = zip(*rows)
    b = len(rows)
    t_len = max(s.shape[0] for s in spikes)
    n = max(s.shape[1] for s in spikes)
    f = int(feat_dim)
    x = torch.zeros(b, n, t_len, f, dtype=torch.float32)
    xyz = torch.zeros(b, n, 3, dtype=torch.float32)
    area = torch.zeros(b, n, dtype=torch.long)
    rate = torch.zeros(b, n, dtype=torch.float32)
    mask_t = torch.zeros(b, t_len, dtype=torch.bool)
    mask_n = torch.zeros(b, n, dtype=torch.bool)
    lengths = torch.zeros(b, dtype=torch.long)
    y_last = torch.zeros(b, dtype=torch.float32)
    for i, (s, zi, ai, ri, yi) in enumerate(zip(spikes, xyzs, areas, rates, ys)):
        nn_, tt = s.shape[1], s.shape[0]
        if s.ndim == 2:
            x[i, :nn_, :tt, 0] = torch.from_numpy(np.asarray(s.T, dtype=np.float32))
        else:
            x[i, :nn_, :tt] = torch.from_numpy(np.transpose(s, (1, 0, 2)).astype(np.float32))
        xyz[i, :nn_] = torch.from_numpy(np.asarray(zi, dtype=np.float32))
        area[i, :nn_] = torch.from_numpy(np.asarray(ai, dtype=np.int64))
        ri = np.asarray(ri, dtype=np.float32).reshape(-1)
        rate[i, : min(nn_, ri.size)] = torch.from_numpy(ri[:nn_])
        mask_t[i, :tt] = True
        mask_n[i, :nn_] = True
        lengths[i] = tt
        y_last[i] = float(yi)
    if f == 1:
        x = x[..., 0]
    return {
        "x": x,
        "xyz": xyz,
        "area": area,
        "rate": rate,
        "mask_t": mask_t,
        "mask_n": mask_n,
        "lengths": lengths,
        "y_last": y_last,
    }


def extract_split_windows(
    encoder,
    trials,
    idx,
    stats,
    y_mean,
    y_std,
    ctx,
    horizon,
    binsize,
    feat_dim,
    cut_fn,
    dev,
    enc_y_mean,
    enc_y_std,
):
    encoder.eval()
    recs = []
    ctx_rows = []
    y_mean = float(np.asarray(y_mean).reshape(-1)[0])
    y_std = float(np.asarray(y_std).reshape(-1)[0])
    enc_y_mean = float(np.asarray(enc_y_mean).reshape(-1)[0])
    enc_y_std = float(np.asarray(enc_y_std).reshape(-1)[0])
    y_std = max(y_std, 1e-6)
    enc_y_std = max(enc_y_std, 1e-6)

    def flush():
        if not ctx_rows:
            return
        batch = collate_contexts([r[0] for r in ctx_rows], feat_dim)
        hidden, last_pred = encode_last(encoder, batch, dev)
        hidden = hidden.detach().cpu().numpy()
        last_pred = last_pred.detach().cpu().numpy()
        y_last = batch["y_last"].detach().cpu().numpy()
        last_z = ((y_last - y_mean) / y_std).astype(np.float32)
        for j, meta in enumerate(r[1] for r in ctx_rows):
            h = hidden[j].astype(np.float32)
            meta["ctx"] = np.concatenate([h, np.array([last_z[j]], dtype=np.float32)])
            dec = float(last_pred[j]) * enc_y_std + enc_y_mean
            meta["decoder_last_raw"] = np.full(horizon, dec, dtype=np.float32)
            recs.append(meta)
        ctx_rows.clear()

    with torch.no_grad():
        for i in np.asarray(idx, dtype=int).reshape(-1):
            t = trials[int(i)]
            spk = np.asarray(t["spikes"], dtype=np.float32)
            y = np.asarray(t["y"], dtype=np.float32).reshape(-1)
            valid = np.asarray(t.get("y_valid", np.isfinite(y)), dtype=bool).reshape(-1)
            n_bins = int(min(spk.shape[0], y.size, valid.size))
            cuts = np.asarray(cut_fn(n_bins), dtype=np.int64)
            if cuts.size == 0:
                continue
            xyz = (np.asarray(t["xyz"], dtype=np.float32) - stats["xyz_mean"]) / stats["xyz_std"]
            xyz = np.nan_to_num(xyz, nan=0.0).astype(np.float32)
            areas = mv.encode_areas(t["areas"], stats["vocab"])
            rate = np.asarray(stats["rates"][t["eid"]], dtype=np.float32).reshape(-1)
            onset_s = t.get("onset_s")
            mouse = str(t.get("mouse_id"))
            eid = str(t["eid"])
            trial_index = t.get("trial_index")
            for k in cuts:
                k = int(k)
                start = k - ctx + 1
                assert start >= 0, (k, ctx, n_bins)
                ctx_spk = spk[start : k + 1]
                fut_sl = slice(k + 1, min(k + 1 + horizon, n_bins))
                y_fut = y[fut_sl]
                v_fut = valid[fut_sl]
                h_obs = int(y_fut.size)
                if h_obs < 1:
                    continue
                y_pad = np.zeros(horizon, dtype=np.float32)
                m_pad = np.zeros(horizon, dtype=bool)
                y_pad[:h_obs] = np.where(v_fut, y_fut, 0.0)
                m_pad[:h_obs] = v_fut
                y_last = float(y[k]) if np.isfinite(y[k]) else 0.0
                persist = np.full(horizon, y_last, dtype=np.float32)
                meta = {
                    "eid": eid,
                    "mouse_id": mouse,
                    "trial_index": trial_index,
                    "cutoff": k,
                    "cutoff_s": float(k) * float(binsize),
                    "n_future": h_obs,
                    "y_raw": y_pad,
                    "mask": m_pad,
                    "persist_raw": persist,
                    "onset_s": float(onset_s) if onset_s is not None and np.isfinite(onset_s) else float("nan"),
                    "onset_bin": future_onset_bin(onset_s, k, horizon, binsize),
                    "already_moving": bool(
                        onset_s is not None and np.isfinite(onset_s) and float(onset_s) <= float(k) * float(binsize)
                    ),
                }
                ctx_rows.append(((ctx_spk, xyz, areas, rate, y_last), meta))
                if len(ctx_rows) >= 64:
                    flush()
        flush()

    if not recs:
        return None
    ctx_arr = np.stack([r["ctx"] for r in recs], axis=0)
    y_raw = np.stack([r["y_raw"] for r in recs], axis=0)
    mask = np.stack([r["mask"] for r in recs], axis=0)
    persist_raw = np.stack([r["persist_raw"] for r in recs], axis=0)
    decoder_raw = np.stack([r["decoder_last_raw"] for r in recs], axis=0)
    yz = (y_raw - y_mean) / y_std
    persist_z = (persist_raw - y_mean) / y_std
    decoder_z = (decoder_raw - y_mean) / y_std
    onset_bin = np.array([r["onset_bin"] for r in recs], dtype=np.int64)
    meta = pd.DataFrame(
        [
            {
                "eid": r["eid"],
                "mouse_id": r["mouse_id"],
                "trial_index": r["trial_index"],
                "cutoff": r["cutoff"],
                "cutoff_s": r["cutoff_s"],
                "n_future": r["n_future"],
                "onset_s": r["onset_s"],
                "onset_bin": r["onset_bin"],
                "already_moving": r["already_moving"],
            }
            for r in recs
        ]
    )
    pack = {
        "ctx": ctx_arr.astype(np.float32),
        "yz": yz.astype(np.float32),
        "y_raw": y_raw.astype(np.float32),
        "mask": mask,
        "persist_z": persist_z.astype(np.float32),
        "persist_raw": persist_raw.astype(np.float32),
        "decoder_last_z": decoder_z.astype(np.float32),
        "decoder_last_raw": decoder_raw.astype(np.float32),
        "onset_bin": onset_bin,
        "meta": meta,
        "y_mean": y_mean,
        "y_std": y_std,
    }
    return pack


def residual_scale_px(pack, floor=10.0):
    """Std of (future − persist) on valid train bins, in px/s."""
    r = np.asarray(pack["y_raw"]) - np.asarray(pack["persist_raw"])
    m = np.asarray(pack["mask"], dtype=bool)
    v = r[m]
    if v.size < 8:
        return float(floor)
    return float(max(np.std(v), floor))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _erf(z):
    z = np.asarray(z, dtype=np.float64)
    return np.vectorize(math.erf)(z)


def crps_gaussian(mu, sig, y):
    sig = np.maximum(np.asarray(sig, dtype=np.float64), 1e-6)
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    z = (y - mu) / sig
    phi = np.exp(-0.5 * z ** 2) / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + _erf(z / math.sqrt(2.0)))
    return sig * (z * (2.0 * cdf - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))


def crps_ensemble(samples, y):
    """Fair CRPS of a 1-d ensemble vs scalar y. samples: (S,)."""
    s = np.sort(np.asarray(samples, dtype=np.float64).reshape(-1))
    y = float(y)
    n = int(s.size)
    if n < 1 or not np.isfinite(y):
        return float("nan")
    mae = np.mean(np.abs(s - y))
    if n == 1:
        return float(mae)
    i = np.arange(1, n + 1, dtype=np.float64)
    spread = np.sum((2.0 * i - n - 1.0) * s) / (n * (n - 1))
    return float(mae - spread)


def sticky_onset_s(y, thr, sticky, binsize):
    return mv.sticky_onset_s(y, thr, sticky=int(sticky), binsize=float(binsize))


def onset_from_samples(samples, mask, thr, sticky, binsize):
    """samples (S, H) in px/s. NaN if no onset inside the valid horizon."""
    out = np.full(samples.shape[0], np.nan, dtype=np.float64)
    h = int(np.asarray(mask, dtype=bool).sum())
    if h < sticky:
        return out
    for s in range(samples.shape[0]):
        out[s] = sticky_onset_s(samples[s, :h], thr, sticky, binsize)
    return out


def bin_metrics(y, pred, mask):
    yt = np.asarray(y, dtype=np.float64)[mask]
    yp = np.asarray(pred, dtype=np.float64)[mask]
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    if yt.size < 2:
        return {"rmse": float("nan"), "r2": float("nan"), "n": int(yt.size)}
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    r2 = float(r2_score(yt, yp)) if yt.size >= 8 else float("nan")
    return {"rmse": rmse, "r2": r2, "n": int(yt.size)}


def rt_quartile_edges(onset_s):
    x = np.asarray(onset_s, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return None
    return np.quantile(x, [0.25, 0.5, 0.75])


def assign_rt_q(onset_s, edges):
    if edges is None or not np.isfinite(onset_s):
        return "none"
    if onset_s <= edges[0]:
        return "Q1"
    if onset_s <= edges[1]:
        return "Q2"
    if onset_s <= edges[2]:
        return "Q3"
    return "Q4"


def summarize_windows(df, prefix=""):
    def col(name):
        return f"{prefix}{name}" if prefix else name

    row = {"n_windows": int(len(df))}
    if df.empty:
        return row
    for key in ("rmse", "r2", "crps", "pi_cover", "pi_width", "onset_mae_s"):
        if key in df.columns:
            row[col(key)] = float(np.nanmean(df[key])) if np.isfinite(df[key]).any() else float("nan")
    for c in df.columns:
        if c.startswith("brier_") or c.startswith("wait_brier_"):
            row[col(c)] = float(np.nanmean(df[c]))
    if "waiting_fp" in df.columns and "is_waiting_no_onset" in df.columns:
        wait = df[df["is_waiting_no_onset"].astype(bool)]
        row[col("wait_fp_rate")] = float(wait["waiting_fp"].mean()) if len(wait) else float("nan")
        row[col("n_waiting_no_onset")] = int(len(wait))
    if "onset_hit" in df.columns:
        row[col("onset_hit_rate")] = float(np.nanmean(df["onset_hit"]))
    if "onset_mae_s" in df.columns:
        row[col("n_onset_mae")] = int(np.isfinite(df["onset_mae_s"]).sum())
    if "already_moving" in df.columns:
        row[col("n_already_moving")] = int(df["already_moving"].astype(bool).sum())
    if "early_fp_100ms" in df.columns and "already_moving" in df.columns:
        still = ~df["already_moving"].astype(bool)
        row[col("early_fp_100ms")] = float(df.loc[still, "early_fp_100ms"].mean()) if still.any() else float("nan")
        row[col("n_pre_onset")] = int(still.sum())
    if "frac_onset_at_0" in df.columns:
        row[col("frac_onset_at_0")] = float(np.nanmean(df["frac_onset_at_0"]))
    return row


def score_pack(pack, samples_raw, gauss_mu_raw, gauss_std_raw, det_raw, hazard_p, cfg):
    """Per-window metrics for diffusion (and point baselines)."""
    y = pack["y_raw"]
    mask = pack["mask"]
    meta = pack["meta"].copy()
    thr = float(cfg["onset_thr"])
    sticky = int(cfg["onset_sticky"])
    binsize = float(cfg["bin_ms"]) / 1000.0
    horizon = int(samples_raw.shape[-1])
    pi_lo, pi_hi = float(cfg["pi_lo"]), float(cfg["pi_hi"])
    brier_ms = [int(x) for x in cfg["brier_ms"]]
    n = y.shape[0]
    rmse = np.full(n, np.nan)
    r2 = np.full(n, np.nan)
    crps = np.full(n, np.nan)
    cover = np.full(n, np.nan)
    width = np.full(n, np.nan)
    onset_mae = np.full(n, np.nan)
    onset_hit = np.zeros(n, dtype=bool)
    waiting_fp = np.zeros(n, dtype=bool)
    is_wait = np.zeros(n, dtype=bool)
    early_fp = np.zeros(n, dtype=bool)
    frac_at0 = np.full(n, np.nan)
    med_onset = np.full(n, np.nan)
    true_rel = np.full(n, np.nan)
    p_on = {ms: np.full(n, np.nan) for ms in brier_ms}
    y_on = {ms: np.zeros(n, dtype=np.float64) for ms in brier_ms}
    brier = {ms: np.full(n, np.nan) for ms in brier_ms}
    median = np.median(samples_raw, axis=1)
    lo = np.quantile(samples_raw, pi_lo, axis=1)
    hi = np.quantile(samples_raw, pi_hi, axis=1)
    for i in range(n):
        m = np.asarray(mask[i], dtype=bool)
        met = bin_metrics(y[i], median[i], m)
        rmse[i], r2[i] = met["rmse"], met["r2"]
        if m.any():
            crps_i = [crps_ensemble(samples_raw[i, :, t], y[i, t]) for t in np.flatnonzero(m)]
            crps[i] = float(np.nanmean(crps_i))
            inside = (y[i, m] >= lo[i, m]) & (y[i, m] <= hi[i, m])
            cover[i] = float(np.mean(inside))
            width[i] = float(np.mean(hi[i, m] - lo[i, m]))
        samp_on = onset_from_samples(samples_raw[i], m, thr, sticky, binsize)
        med_onset[i] = float(np.nanmedian(samp_on)) if np.isfinite(samp_on).any() else float("nan")
        true_on = sticky_onset_s(y[i, m], thr, sticky, binsize)
        true_rel[i] = true_on
        has_true = np.isfinite(true_on)
        has_pred = np.isfinite(med_onset[i])
        already = bool(meta.iloc[i]["already_moving"])
        onset_hit[i] = bool((not already) and has_true and has_pred)
        if onset_hit[i]:
            onset_mae[i] = abs(med_onset[i] - true_on)
        no_true_in_h = not has_true
        is_wait[i] = (not already) and no_true_in_h
        waiting_fp[i] = bool(is_wait[i] and has_pred)
        finite_samp = samp_on[np.isfinite(samp_on)]
        frac_at0[i] = float(np.mean(np.abs(finite_samp) < 1e-9)) if finite_samp.size else float("nan")
        still_waiting = (not already) and ((not has_true) or true_on > 0.10)
        early_fp[i] = bool(still_waiting and has_pred and med_onset[i] <= 0.10)
        for ms in brier_ms:
            tau = float(ms) / 1000.0
            p = float(np.mean(np.isfinite(samp_on) & (samp_on <= tau)))
            yt = 1.0 if (has_true and true_on <= tau) else 0.0
            p_on[ms][i] = p
            y_on[ms][i] = yt
            brier[ms][i] = (p - yt) ** 2
    meta["rmse"] = rmse
    meta["r2"] = r2
    meta["crps"] = crps
    meta["pi_cover"] = cover
    meta["pi_width"] = width
    meta["onset_mae_s"] = onset_mae
    meta["onset_hit"] = onset_hit
    meta["pred_onset_s"] = med_onset
    meta["true_rel_onset_s"] = true_rel
    meta["is_waiting_no_onset"] = is_wait
    meta["waiting_fp"] = waiting_fp
    meta["early_fp_100ms"] = early_fp
    meta["frac_onset_at_0"] = frac_at0
    already_arr = meta["already_moving"].astype(bool).to_numpy()
    for ms in brier_ms:
        meta[f"brier_{ms}ms"] = brier[ms]
        meta[f"p_onset_{ms}ms"] = p_on[ms]
        meta[f"y_onset_{ms}ms"] = y_on[ms]
        wait_b = np.array(brier[ms], dtype=np.float64)
        wait_b[already_arr] = np.nan
        meta[f"wait_brier_{ms}ms"] = wait_b
    # point / gaussian extras on the same windows
    det_rmse = np.full(n, np.nan)
    gauss_rmse = np.full(n, np.nan)
    gauss_crps = np.full(n, np.nan)
    persist_rmse = np.full(n, np.nan)
    decoder_rmse = np.full(n, np.nan)
    persist = pack["persist_raw"]
    decoder = pack["decoder_last_raw"]
    for i in range(n):
        m = np.asarray(mask[i], dtype=bool)
        det_rmse[i] = bin_metrics(y[i], det_raw[i], m)["rmse"]
        gauss_rmse[i] = bin_metrics(y[i], gauss_mu_raw[i], m)["rmse"]
        persist_rmse[i] = bin_metrics(y[i], persist[i], m)["rmse"]
        decoder_rmse[i] = bin_metrics(y[i], decoder[i], m)["rmse"]
        if m.any() and gauss_mu_raw is not None:
            gauss_crps[i] = float(
                np.nanmean(crps_gaussian(gauss_mu_raw[i, m], gauss_std_raw[i, m], y[i, m]))
            )
    meta["det_rmse"] = det_rmse
    meta["gauss_rmse"] = gauss_rmse
    meta["gauss_crps"] = gauss_crps
    meta["persist_rmse"] = persist_rmse
    meta["decoder_last_rmse"] = decoder_rmse
    if hazard_p is not None:
        # discrete-time survival → P(onset by tau bins)
        haz = np.clip(np.asarray(hazard_p, dtype=np.float64), 1e-6, 1 - 1e-6)
        surv = np.cumprod(1.0 - haz, axis=1)
        cdf = 1.0 - np.concatenate([np.ones((n, 1)), surv[:, :-1]], axis=1) * (1.0 - haz)
        # cdf[t] = P(onset at or before bin t)
        for ms in brier_ms:
            tb = min(max(int(round((ms / 1000.0) / binsize)) - 1, 0), horizon - 1)
            p = cdf[:, tb]
            yt = meta[f"y_onset_{ms}ms"].to_numpy()
            meta[f"hazard_brier_{ms}ms"] = (p - yt) ** 2
            meta[f"hazard_p_onset_{ms}ms"] = p
    return meta


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------


def make_loader_pack(pack, shuffle, batch, seed):
    ds = TensorWindowDS(
        pack["ctx"],
        pack["yz"],
        pack["mask"],
        pack["onset_bin"],
        decoder_last_z=pack.get("decoder_last_z"),
        persist_z=pack.get("persist_z"),
    )
    g = torch.Generator()
    g.manual_seed(int(seed))
    pin = torch.cuda.is_available()
    return DataLoader(
        ds,
        batch_size=int(batch),
        shuffle=bool(shuffle),
        generator=g if shuffle else None,
        drop_last=False,
        num_workers=0,
        pin_memory=pin,
    )


def amp_enabled(dev):
    return dev.type == "cuda"


def _diff_target(y, persist, y_std, res_scale, residual):
    if not residual:
        return y
    return (y - persist) * float(y_std) / float(max(res_scale, 1e-6))


def train_diffusion(model, loaders, cfg, alpha_bar, dev, y_std=1.0, res_scale=1.0):
    residual = bool(cfg.get("residual_diffusion", True))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    use_amp = amp_enabled(dev)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (TypeError, AttributeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    best, bad, best_state = math.inf, 0, None
    hist = {"train": [], "val": [], "best_epoch": 0, "residual": residual, "res_scale_px": float(res_scale)}
    n_steps = int(cfg["diff_steps"])
    ab = torch.as_tensor(alpha_bar, device=dev)
    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        total, n = 0.0, 0
        for batch in loaders["train"]:
            ctx = batch["ctx"].to(dev)
            y = batch["yz"].to(dev)
            mask = batch["mask"].to(dev)
            persist = batch["persist_z"].to(dev)
            target = _diff_target(y, persist, y_std, res_scale, residual)
            bsz, h = target.shape
            t = torch.randint(0, n_steps, (bsz,), device=dev)
            eps = torch.randn_like(target)
            abar = ab[t][:, None]
            x_t = abar.sqrt() * target + (1.0 - abar).sqrt() * eps
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                pred = model(x_t, t, ctx)
                loss = masked_mse(pred, eps, mask)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
                opt.step()
            total += float(loss.item()) * bsz
            n += bsz
        tr = total / max(n, 1)
        model.eval()
        vtot, vn = 0.0, 0
        with torch.no_grad():
            for batch in loaders["val"]:
                ctx = batch["ctx"].to(dev)
                y = batch["yz"].to(dev)
                mask = batch["mask"].to(dev)
                persist = batch["persist_z"].to(dev)
                target = _diff_target(y, persist, y_std, res_scale, residual)
                bsz = target.size(0)
                t = torch.randint(0, n_steps, (bsz,), device=dev)
                eps = torch.randn_like(target)
                abar = ab[t][:, None]
                x_t = abar.sqrt() * target + (1.0 - abar).sqrt() * eps
                with torch.autocast(device_type="cuda", enabled=use_amp):
                    pred = model(x_t, t, ctx)
                    loss = masked_mse(pred, eps, mask)
                vtot += float(loss.item()) * bsz
                vn += bsz
        va = vtot / max(vn, 1)
        hist["train"].append(tr)
        hist["val"].append(va)
        log(f"    diffusion {epoch:02d}  train={tr:.4f}  val={va:.4f}")
        slurm_utils.write_status(state="training", stage="diffusion", epoch=epoch, train=tr, val=va)
        if va + 1e-5 < best:
            best, bad = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            hist["best_epoch"] = epoch
        else:
            bad += 1
        if bad >= int(cfg["patience"]):
            log(f"    diffusion early stop at epoch {epoch}")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist


def train_point_heads(det, gauss, hazard, loaders, cfg, dev):
    params = list(det.parameters()) + list(gauss.parameters()) + list(hazard.parameters())
    opt = torch.optim.AdamW(params, lr=float(cfg["baseline_lr"]), weight_decay=float(cfg["weight_decay"]))
    best, bad, best_state = math.inf, 0, None
    hist = {"train": [], "val": [], "best_epoch": 0}
    for epoch in range(1, int(cfg["epochs"]) + 1):
        det.train()
        gauss.train()
        hazard.train()
        total, n = 0.0, 0
        for batch in loaders["train"]:
            ctx = batch["ctx"].to(dev)
            y = batch["yz"].to(dev)
            mask = batch["mask"].to(dev)
            onb = batch["onset_bin"].to(dev)
            opt.zero_grad(set_to_none=True)
            mu, log_std = gauss(ctx)
            loss = masked_mse(det(ctx), y, mask) + gauss_nll(mu, log_std, y, mask)
            loss = loss + ec.event_time_nll(hazard(ctx).unsqueeze(-1), onb, mask)
            loss.backward()
            nn.utils.clip_grad_norm_(params, float(cfg["grad_clip"]))
            opt.step()
            total += float(loss.item()) * ctx.size(0)
            n += ctx.size(0)
        tr = total / max(n, 1)
        det.eval()
        gauss.eval()
        hazard.eval()
        vtot, vn = 0.0, 0
        with torch.no_grad():
            for batch in loaders["val"]:
                ctx = batch["ctx"].to(dev)
                y = batch["yz"].to(dev)
                mask = batch["mask"].to(dev)
                onb = batch["onset_bin"].to(dev)
                mu, log_std = gauss(ctx)
                loss = masked_mse(det(ctx), y, mask) + gauss_nll(mu, log_std, y, mask)
                loss = loss + ec.event_time_nll(hazard(ctx).unsqueeze(-1), onb, mask)
                vtot += float(loss.item()) * ctx.size(0)
                vn += ctx.size(0)
        va = vtot / max(vn, 1)
        hist["train"].append(tr)
        hist["val"].append(va)
        log(f"    baselines {epoch:02d}  train={tr:.4f}  val={va:.4f}")
        if va + 1e-5 < best:
            best, bad = va, 0
            best_state = {
                "det": {k: v.detach().cpu().clone() for k, v in det.state_dict().items()},
                "gauss": {k: v.detach().cpu().clone() for k, v in gauss.state_dict().items()},
                "hazard": {k: v.detach().cpu().clone() for k, v in hazard.state_dict().items()},
            }
            hist["best_epoch"] = epoch
        else:
            bad += 1
        if bad >= int(cfg["patience"]):
            log(f"    baselines early stop at epoch {epoch}")
            break
    if best_state is not None:
        det.load_state_dict(best_state["det"])
        gauss.load_state_dict(best_state["gauss"])
        hazard.load_state_dict(best_state["hazard"])
    return hist


@torch.no_grad()
def predict_all(diff, det, gauss, hazard, pack, cfg, alpha_bar, dev):
    diff.eval()
    det.eval()
    gauss.eval()
    hazard.eval()
    ctx = torch.as_tensor(pack["ctx"], device=dev)
    n = ctx.size(0)
    h = pack["yz"].shape[1]
    batch = int(cfg["batch"])
    n_samp = int(cfg["n_samples"])
    samples_z = np.zeros((n, n_samp, h), dtype=np.float32)
    det_z = np.zeros((n, h), dtype=np.float32)
    mu_z = np.zeros((n, h), dtype=np.float32)
    std_z = np.zeros((n, h), dtype=np.float32)
    haz = np.zeros((n, h), dtype=np.float32)
    ab = torch.as_tensor(alpha_bar, device=dev)
    residual = bool(cfg.get("residual_diffusion", True))
    z_clip = float(cfg.get("residual_z_clip", 5.0))
    persist = torch.as_tensor(pack["persist_z"], device=dev)
    y_std = float(pack["y_std"])
    res_scale = float(pack.get("res_scale", y_std))
    for i0 in range(0, n, batch):
        sl = slice(i0, min(i0 + batch, n))
        c = ctx[sl]
        samp = ddim_sample(
            diff, c, None, ab, n_samp, int(cfg["ddim_steps"]), h, z_clip=z_clip
        )
        if residual:
            samp = persist[sl].unsqueeze(1) + samp * (res_scale / max(y_std, 1e-6))
        samples_z[sl] = samp.cpu().numpy()
        det_z[sl] = det(c).cpu().numpy()
        mu, log_std = gauss(c)
        mu_z[sl] = mu.cpu().numpy()
        std_z[sl] = log_std.exp().cpu().numpy()
        haz[sl] = torch.sigmoid(hazard(c)).cpu().numpy()
    y_mean, y_std = pack["y_mean"], pack["y_std"]
    samples_raw = samples_z * y_std + y_mean
    samples_raw = np.maximum(samples_raw, 0.0)
    det_raw = det_z * y_std + y_mean
    mu_raw = mu_z * y_std + y_mean
    std_raw = std_z * y_std
    return samples_raw, det_raw, mu_raw, std_raw, haz, samples_z


# ---------------------------------------------------------------------------
# Figures (deterministic window selection; never ranked by score)
# ---------------------------------------------------------------------------


def _setup_mpl():
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "figure.dpi": 120,
        }
    )


def pick_example_windows(meta, n_per_q=1):
    """First windows per RT quartile by (eid, trial_index, cutoff). Not by error."""
    if "rt_q" not in meta.columns or meta.empty:
        return []
    rows = []
    ordered = meta.sort_values(["eid", "trial_index", "cutoff"], kind="mergesort")
    for q in ("Q1", "Q2", "Q3", "Q4"):
        sub = ordered[ordered["rt_q"] == q]
        if sub.empty:
            continue
        rows.extend(sub.head(int(n_per_q)).index.tolist())
    return rows


def save_fig(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_examples(pack, samples_raw, meta, cfg, out_dir, input_name):
    idx = pick_example_windows(meta)
    if not idx:
        return
    binsize = float(cfg["bin_ms"]) / 1000.0
    n = len(idx)
    fig, axes = plt.subplots(n, 1, figsize=(6.2, 1.9 * n), sharex=True, constrained_layout=True)
    if n == 1:
        axes = [axes]
    t = np.arange(samples_raw.shape[-1]) * binsize
    y = pack["y_raw"]
    mask = pack["mask"]
    med = np.median(samples_raw, axis=1)
    for ax, i in zip(axes, idx):
        m = np.asarray(mask[i], dtype=bool)
        for s in range(samples_raw.shape[1]):
            ax.plot(t[m], samples_raw[i, s, m], color=C_SAMP, lw=0.6, alpha=0.35, zorder=1)
        ax.plot(t[m], med[i, m], color=C_MED, lw=1.8, zorder=3, label="predictive median")
        ax.plot(t[m], y[i, m], color=C_TRUE, lw=1.6, zorder=4, label="held-out paw speed")
        rec = meta.loc[i]
        q = rec["rt_q"]
        eid = str(rec["eid"])[:8]
        ax.set_ylabel("px/s")
        ax.set_title(
            f"{INPUT_LABEL.get(input_name, input_name)}  {q}  eid={eid}  "
            f"trial={rec['trial_index']}  cutoff={rec['cutoff_s']:.2f}s",
            loc="left",
        )
        ax.axhline(cfg["onset_thr"], color="#888888", ls="--", lw=0.7)
    axes[0].legend(frameon=False, loc="upper right")
    axes[-1].set_xlabel("time from cutoff (s)")
    save_fig(fig, out_dir / "fig_examples")


def fig_onset_hist(meta, samples_onsets, cfg, out_dir, input_name):
    fig, ax = plt.subplots(figsize=(5.2, 3.4), constrained_layout=True)
    true = meta["true_rel_onset_s"].to_numpy()
    true = true[np.isfinite(true)]
    pred = samples_onsets.reshape(-1)
    pred = pred[np.isfinite(pred)]
    bins = np.linspace(0, cfg["horizon_ms"] / 1000.0, 21)
    if pred.size:
        ax.hist(pred, bins=bins, density=True, alpha=0.55, color=C_INPUT.get(input_name, "#444"), label="sampled onsets")
    if true.size:
        ax.hist(true, bins=bins, density=True, histtype="step", color=C_TRUE, lw=1.6, label="true onsets")
    ax.set_xlabel("movement onset after cutoff (s)")
    ax.set_ylabel("density")
    ax.set_title(f"Onset distribution  {INPUT_LABEL.get(input_name, input_name)}", loc="left")
    ax.legend(frameon=False)
    save_fig(fig, out_dir / "fig_onset_hist")


def fig_mae_by_rtq(meta, out_dir, input_name):
    fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=True)
    qs = ["Q1", "Q2", "Q3", "Q4"]
    vals, ns = [], []
    for q in qs:
        sub = meta.loc[meta["rt_q"] == q, "onset_mae_s"]
        vals.append(float(np.nanmean(sub)) if sub.size and np.isfinite(sub).any() else np.nan)
        ns.append(int(np.isfinite(sub).sum()) if sub.size else 0)
    ax.bar(qs, vals, color=C_INPUT.get(input_name, "#444"))
    for i, (v, n) in enumerate(zip(vals, ns)):
        if np.isfinite(v):
            ax.text(i, v, f"n={n}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("onset MAE (s)")
    ax.set_title(f"Onset MAE by RT quartile  {INPUT_LABEL.get(input_name, input_name)}", loc="left")
    save_fig(fig, out_dir / "fig_mae_by_rtq")


def fig_brier_calib(meta, cfg, out_dir, input_name):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), constrained_layout=True)
    ms_list = [int(x) for x in cfg["brier_ms"]]
    brier_vals = [float(np.nanmean(meta[f"brier_{ms}ms"])) for ms in ms_list]
    axes[0].bar([str(ms) for ms in ms_list], brier_vals, color=C_INPUT.get(input_name, "#444"))
    axes[0].set_xlabel("horizon (ms)")
    axes[0].set_ylabel("Brier")
    axes[0].set_title("Brier (onset within τ)", loc="left")
    ms = 500 if 500 in ms_list else ms_list[-1]
    p = meta[f"p_onset_{ms}ms"].to_numpy()
    y = meta[f"y_onset_{ms}ms"].to_numpy()
    edges = np.linspace(0, 1, 11)
    xs, ys, ns = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (p >= a) & (p < b if b < 1 else p <= b)
        if sel.sum() < 5:
            continue
        xs.append(0.5 * (a + b))
        ys.append(float(y[sel].mean()))
        ns.append(int(sel.sum()))
    axes[1].plot([0, 1], [0, 1], color="#888", lw=0.8)
    if xs:
        axes[1].plot(xs, ys, marker="o", color=C_INPUT.get(input_name, "#444"))
    axes[1].set_xlabel(f"predicted P(onset ≤ {ms} ms)")
    axes[1].set_ylabel("observed frequency")
    axes[1].set_title("Calibration", loc="left")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    save_fig(fig, out_dir / "fig_brier_calib")


def fig_by_mouse(meta, out_dir, input_name, held_out):
    fig, ax = plt.subplots(figsize=(6.0, 3.4), constrained_layout=True)
    mice = sorted(meta["mouse_id"].astype(str).unique())
    rmse = [float(np.nanmean(meta.loc[meta["mouse_id"].astype(str) == m, "rmse"])) for m in mice]
    ax.bar(range(len(mice)), rmse, color=C_INPUT.get(input_name, "#444"))
    ax.set_xticks(range(len(mice)))
    ax.set_xticklabels(mice, rotation=45, ha="right")
    ax.set_ylabel("paw-speed RMSE (px/s)")
    title = "Held-out mice" if held_out else "RMSE by mouse (mice not held out)"
    ax.set_title(f"{title}  {INPUT_LABEL.get(input_name, input_name)}", loc="left")
    save_fig(fig, out_dir / "fig_by_mouse")


def write_job_figures(pack, samples_raw, meta, cfg, jdir, input_name, eval_name):
    _setup_mpl()
    figdir = Path(jdir) / "figures"
    fig_examples(pack, samples_raw, meta, cfg, figdir, input_name)
    # per-window sample onsets for the histogram
    binsize = float(cfg["bin_ms"]) / 1000.0
    n, s, h = samples_raw.shape
    on = np.full((n, s), np.nan)
    for i in range(n):
        on[i] = onset_from_samples(samples_raw[i], pack["mask"][i], cfg["onset_thr"], cfg["onset_sticky"], binsize)
    fig_onset_hist(meta, on, cfg, figdir, input_name)
    fig_mae_by_rtq(meta, figdir, input_name)
    fig_brier_calib(meta, cfg, figdir, input_name)
    fig_by_mouse(meta, figdir, input_name, held_out=eval_name == "LMO")
    np.savez_compressed(Path(jdir) / "sample_onsets.npz", onset_s=on.astype(np.float32))


def fig_compare_onset(jobs_root, out_dir, wanted=None):
    """Spikes-only vs fused onset histograms on matched windows."""
    spikes = lfp = fused = None
    for p in sorted(Path(jobs_root).glob("*")):
        w = p / "windows.csv"
        so = p / "sample_onsets.npz"
        if not w.exists() or not so.exists():
            continue
        df = pd.read_csv(w)
        if wanted and "eval" in df.columns and str(df["eval"].iloc[0]) not in wanted:
            continue
        on = np.load(so)["onset_s"]
        inp = str(df["input"].iloc[0]) if "input" in df.columns else p.name
        if "spike_lfp" in p.name or inp == "spike_lfp":
            fused = (df, on)
        elif inp == "lfp" or p.name.endswith("_lfp") or "_lfp_" in p.name:
            lfp = (df, on)
        elif inp == "spikes" or "_spikes" in p.name:
            spikes = (df, on)
    if spikes is None and fused is None:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.4), constrained_layout=True)
    bins = np.linspace(0, 1.0, 21)
    for lab, blob, col in (
        ("spikes", spikes, C_INPUT["spikes"]),
        ("LFP", lfp, C_INPUT["lfp"]),
        ("spikes+LFP", fused, C_INPUT["spike_lfp"]),
    ):
        if blob is None:
            continue
        pred = blob[1].reshape(-1)
        pred = pred[np.isfinite(pred)]
        if pred.size:
            ax.hist(pred, bins=bins, density=True, histtype="step", lw=1.6, color=col, label=lab)
    ax.set_xlabel("sampled movement onset after cutoff (s)")
    ax.set_ylabel("density")
    ax.set_title("Predicted onset: spikes vs fused", loc="left")
    ax.legend(frameon=False)
    save_fig(fig, Path(out_dir) / "fig_onset_spikes_vs_fused")


def fig_compare_mae(scores, out_dir):
    if scores.empty or "onset_mae_s" not in scores.columns:
        return
    fig, ax = plt.subplots(figsize=(5.4, 3.4), constrained_layout=True)
    sub = scores[scores.get("method", "diffusion") == "diffusion"] if "method" in scores.columns else scores
    if "input" not in sub.columns:
        return
    order = [x for x in INPUTS if x in set(sub["input"])]
    if not order:
        return
    means = [float(sub.loc[sub["input"] == inp, "onset_mae_s"].mean()) for inp in order]
    ax.bar([INPUT_LABEL[i] for i in order], means, color=[C_INPUT[i] for i in order])
    ax.set_ylabel("onset MAE (s)")
    ax.set_title("Movement-onset MAE", loc="left")
    save_fig(fig, Path(out_dir) / "fig_mae_compare")


# ---------------------------------------------------------------------------
# Encoder load / data
# ---------------------------------------------------------------------------


def causality_record(cfg, encoder_name, input_name):
    return {
        "context": (
            f"{cfg['ctx_ms']} ms of neural activity ending at cutoff bin k; "
            "encoder is called on that slice only."
        ),
        "future": f"targets are paw speed in bins k+1 .. k+{bins_of(cfg['horizon_ms'], cfg['bin_ms'])}; never in the conditioner.",
        "cutoffs": "train: uniform among valid k independent of onset; eval: fixed stride, also independent of onset.",
        "normalization": "y scaler, LFP scaler, unit CCF/rate stats fit on training trials only. Diffusion residual scale is the train std of (future − persist).",
        "encoder": f"{encoder_name} frozen; last hidden of the context window, concatenated with last observed paw speed (bin k, causal).",
        "residual_diffusion": bool(cfg.get("residual_diffusion", True)),
        "lfp_source_leak": (
            "Stored LFP bandpower was built with sosfiltfilt / Hilbert in "
            "build_lfp_features.py, which is noncausal on the original voltage. "
            "This experiment reuses those arrays and still slices bins <= k. "
            "It does not re-filter LFP."
        ),
        "paw": "paw_speed is the stored wheel-coupled right-paw trace; future paw is not fed to the model.",
        "input": input_name,
        "pilot": bool(cfg.get("pilot")),
    }


def restrict_pilot_sessions(trials, n_sessions):
    eids = []
    seen = set()
    for t in trials:
        eid = str(t["eid"])
        if eid in seen:
            continue
        if ec.trial_has_lfp(t):
            seen.add(eid)
            eids.append(eid)
    eids = sorted(eids)[: int(n_sessions)]
    keep = set(eids)
    out = [t for t in trials if str(t["eid"]) in keep]
    log(f"pilot sessions ({len(eids)}): {eids}")
    return out, eids


def load_or_train_encoder(cfg, trials, tr_idx, va_idx, y_mean, y_std, stats, eval_name, fold_id, input_name, seed):
    name = cfg["encoder"]
    if name not in SET_ENCODERS:
        raise SystemExit(f"PawDiff encoder must be a DualSetSequence model, got {name}")
    blob, hist = ec.train_neural(
        name,
        trials,
        tr_idx,
        va_idx,
        y_mean,
        y_std,
        stats,
        cfg["encoder_objective"],
        cfg["encoder_loss"],
        eval_name,
        fold_id,
        seed,
        None,
        None,
        input_name=input_name,
    )
    st = ec.merge_eval_stats(blob.get("stats"), stats, trials, np.concatenate([tr_idx, va_idx]))
    st["feat_dim"] = int(blob.get("feat_dim") or ec.feat_dim_of(input_name))
    st["input"] = input_name
    st = flatten_rates(st)
    model = ec.build_neural(name, st, trials, tr_idx, cfg["encoder_objective"], input_name=input_name)
    model.load_state_dict(blob["state_dict"], strict=False)
    freeze_module(model)
    return model, blob, hist, st


def session_tail_spec(trials, frac=0.25):
    """Last `frac` of each session in trial order. Pilot holdout, not LTO 5%."""
    df = mv.trial_frame(trials)
    test, train = [], []
    for eid in sorted(df.eid.unique()):
        order = np.asarray(ec._session_order(df, eid), dtype=int)
        n = int(order.size)
        k = max(1, int(round(n * float(frac))))
        if k >= n:
            k = max(1, n // 5)
        test.extend(int(i) for i in order[-k:])
        train.extend(int(i) for i in order[:-k])
    frac_pct = int(round(100 * float(frac)))
    return {
        "eval": "PILOT",
        "fold": 0,
        "fold_id": f"tail{frac_pct:02d}",
        "train": np.asarray(train, dtype=int),
        "test": np.asarray(test, dtype=int),
        "note": f"last {frac:.0%} of each session in trial order (n_test={len(test)})",
    }


def job_grid(trials, evals, inputs, encoder, fold=None, single_fold=False, pilot=False, holdout_frac=0.25):
    if pilot:
        specs = [session_tail_spec(trials, holdout_frac)]
        log(f"  pilot split: {specs[0]['note']}")
    else:
        specs = ec.keep_fold(ec.all_folds(trials, evals=evals), fold=fold, single_fold=single_fold)
    configs = []
    for spec in specs:
        for inp in inputs:
            configs.append(
                {
                    "eval": spec["eval"],
                    "fold": int(spec["fold"]),
                    "fold_id": spec["fold_id"],
                    "input": inp,
                    "encoder": encoder,
                }
            )
    return configs, specs


def list_jobs_fast(evals, inputs, encoder, single_fold, pilot, holdout_frac=0.25):
    """Pilot and LTO --single-fold do not need the corpus to enumerate jobs."""
    if pilot:
        frac_pct = int(round(100 * float(holdout_frac)))
        return [
            {
                "eval": "PILOT",
                "fold": 0,
                "fold_id": f"tail{frac_pct:02d}",
                "input": inp,
                "encoder": encoder,
            }
            for inp in inputs
        ]
    if tuple(evals) != ("LTO",) or not single_fold:
        return None
    return [
        {
            "eval": "LTO",
            "fold": int(ec.SINGLE_LTO_FOLD),
            "fold_id": f"lto{int(ec.SINGLE_LTO_FOLD):02d}",
            "input": inp,
            "encoder": encoder,
        }
        for inp in inputs
    ]


# ---------------------------------------------------------------------------
# One job
# ---------------------------------------------------------------------------


def run_config(cfg_job, trials, specs, hyp, out_root):
    spec = ec.spec_for(specs, cfg_job)
    input_name = cfg_job["input"]
    encoder_name = cfg_job["encoder"]
    eval_name = spec["eval"]
    fold_id = spec["fold_id"]
    ctx = bins_of(hyp["ctx_ms"], hyp["bin_ms"])
    horizon = bins_of(hyp["horizon_ms"], hyp["bin_ms"])
    binsize = float(hyp["bin_ms"]) / 1000.0
    seed = int(hyp["seed"]) + 17 * int(spec["fold"])
    mv.set_seed(seed)
    rng = np.random.default_rng(seed)

    ec.bind_objective(trials, "trace")
    train_full = mv.usable_idx(trials, spec["train"], min_bins=ctx + 2)
    test_idx = mv.usable_idx(trials, spec["test"], min_bins=ctx + 2)
    if input_name != "spikes":
        train_full = ec.lfp_idx(trials, train_full)
        test_idx = ec.lfp_idx(trials, test_idx)
    if len(train_full) < 8 or len(test_idx) < 1:
        log(f"  skip {cfg_job}: too few trials")
        return None
    tr_idx, va_idx = mv.train_val_split(train_full, seed=seed)
    tr_idx, va_idx = mv.usable_idx(trials, tr_idx), mv.usable_idx(trials, va_idx)
    if input_name != "spikes":
        tr_idx = ec.lfp_idx(trials, tr_idx)
        va_idx = ec.lfp_idx(trials, va_idx)
        test_idx = ec.lfp_idx(trials, test_idx)
    if len(tr_idx) < 4:
        log(f"  skip {cfg_job}: empty train")
        return None

    lfp_mean, lfp_std = (
        ec.fit_lfp_scaler(trials, tr_idx)
        if input_name != "spikes"
        else (np.zeros(ec.N_LFP_BANDS, np.float32), np.ones(ec.N_LFP_BANDS, np.float32))
    )
    ec.bind_input(trials, input_name, lfp_mean, lfp_std)
    y_mean, y_std = mv.y_scaler_from(trials, tr_idx)
    fallback = np.unique(np.concatenate([tr_idx, va_idx, test_idx]))
    stats = mv.fit_unit_stats(trials, tr_idx, fallback)
    stats = ec.ensure_session_rates(stats, trials, test_idx)
    stats = flatten_rates(stats)
    stats["feat_dim"] = ec.feat_dim_of(input_name)
    stats["input"] = input_name

    prev_cap = ec.MAX_EPOCHS_CAP
    if hyp.get("pilot"):
        cap = int(hyp.get("pilot_encoder_epochs", 8))
        ec.MAX_EPOCHS_CAP = cap if prev_cap is None else min(int(prev_cap), cap)

    log(f"  encoder {encoder_name}  input={input_name}  n_train={len(tr_idx)} n_val={len(va_idx)} n_test={len(test_idx)}")
    slurm_utils.write_status(state="encoder", n_train=int(len(tr_idx)), n_test=int(len(test_idx)))
    try:
        encoder, blob, enc_hist, stats = load_or_train_encoder(
            hyp, trials, tr_idx, va_idx, y_mean, y_std, stats, eval_name, fold_id, input_name, seed
        )
    finally:
        ec.MAX_EPOCHS_CAP = prev_cap
    encoder = encoder.to(slurm_utils.device_of())
    feat_dim = int(stats.get("feat_dim") or ec.feat_dim_of(input_name))

    def cuts_train(n_bins):
        return train_cutoffs(n_bins, ctx, rng, hyp["n_train_cuts"])

    def cuts_eval(n_bins):
        return eval_cutoffs(n_bins, ctx, hyp["eval_stride"])

    log("  extracting frozen context embeddings")
    slurm_utils.write_status(state="embed")
    packs = {}
    for split, idx, fn in (
        ("train", tr_idx, cuts_train),
        ("val", va_idx, cuts_eval),
        ("test", test_idx, cuts_eval),
    ):
        packs[split] = extract_split_windows(
            encoder,
            trials,
            idx,
            stats,
            y_mean,
            y_std,
            ctx,
            horizon,
            binsize,
            feat_dim,
            fn,
            slurm_utils.device_of(),
            blob["y_mean"],
            blob["y_std"],
        )
        n_w = 0 if packs[split] is None else len(packs[split]["meta"])
        log(f"    {split} windows={n_w}")
    del encoder
    if slurm_utils.device_of().type == "cuda":
        torch.cuda.empty_cache()
    if packs["train"] is None or packs["val"] is None or packs["test"] is None:
        log("  skip: no valid forecasting windows")
        return None

    res_scale = residual_scale_px(packs["train"])
    for split in packs:
        packs[split]["res_scale"] = res_scale
    log(f"  residual scale={res_scale:.1f} px/s  y_std={float(np.asarray(y_std).reshape(-1)[0]):.1f}")

    ctx_dim = int(packs["train"]["ctx"].shape[1])
    dev = slurm_utils.device_of()
    alpha_bar = cosine_alpha_bar(hyp["diff_steps"])
    diff = CondDenoiser(ctx_dim=ctx_dim, hidden=int(hyp["hidden"]), n_blocks=int(hyp["n_res_blocks"])).to(dev)
    det = DetHead(ctx_dim, horizon).to(dev)
    gauss = GaussHead(ctx_dim, horizon).to(dev)
    hazard = HazardHead(ctx_dim, horizon).to(dev)
    loaders = {
        "train": make_loader_pack(packs["train"], True, hyp["batch"], seed),
        "val": make_loader_pack(packs["val"], False, hyp["batch"], seed),
    }
    log("  training diffusion")
    hist_d = train_diffusion(
        diff,
        loaders,
        hyp,
        alpha_bar,
        dev,
        y_std=float(np.asarray(y_std).reshape(-1)[0]),
        res_scale=res_scale,
    )
    log("  training det / gaussian / hazard baselines")
    hist_b = train_point_heads(det, gauss, hazard, loaders, hyp, dev)

    log("  sampling test trajectories")
    slurm_utils.write_status(state="sample")
    samples_raw, det_raw, mu_raw, std_raw, haz, samples_z = predict_all(
        diff, det, gauss, hazard, packs["test"], hyp, alpha_bar, dev
    )
    meta = score_pack(packs["test"], samples_raw, mu_raw, std_raw, det_raw, haz, hyp)
    trial_rt = meta.drop_duplicates(["eid", "trial_index"])["onset_s"]
    edges = rt_quartile_edges(trial_rt)
    meta["rt_q"] = [assign_rt_q(v, edges) for v in meta["onset_s"].to_numpy()]
    meta["eval"] = eval_name
    meta["fold_id"] = fold_id
    meta["input"] = input_name
    meta["encoder"] = encoder_name
    meta["method"] = "diffusion"

    jdir = slurm_utils.job_dir()
    meta.to_csv(jdir / "windows.csv", index=False)
    np.savez_compressed(
        jdir / "predictions.npz",
        y_raw=packs["test"]["y_raw"],
        mask=packs["test"]["mask"],
        samples=samples_raw.astype(np.float32),
        det=det_raw.astype(np.float32),
        gauss_mu=mu_raw.astype(np.float32),
        gauss_std=std_raw.astype(np.float32),
        hazard=haz.astype(np.float32),
        persist=packs["test"]["persist_raw"],
        decoder_last=packs["test"]["decoder_last_raw"],
        ctx=packs["test"]["ctx"],
        y_mean=np.array(packs["test"]["y_mean"]),
        y_std=np.array(packs["test"]["y_std"]),
        res_scale=np.array(res_scale),
        alpha_bar=alpha_bar,
    )
    write_job_figures(packs["test"], samples_raw, meta, hyp, jdir, input_name, eval_name)

    torch.save(
        {
            "diffusion": {k: v.detach().cpu() for k, v in diff.state_dict().items()},
            "det": {k: v.detach().cpu() for k, v in det.state_dict().items()},
            "gauss": {k: v.detach().cpu() for k, v in gauss.state_dict().items()},
            "hazard": {k: v.detach().cpu() for k, v in hazard.state_dict().items()},
            "ctx_dim": ctx_dim,
            "horizon": horizon,
            "alpha_bar": alpha_bar,
            "y_mean": y_mean,
            "y_std": y_std,
            "lfp_mean": lfp_mean,
            "lfp_std": lfp_std,
        },
        jdir / "forecast_heads.pt",
    )
    (jdir / "history.json").write_text(
        json.dumps({"diffusion": hist_d, "baselines": hist_b, "encoder": enc_hist}, indent=2, default=str)
    )
    dump = {
        **hyp,
        **cfg_job,
        "ctx_bins": ctx,
        "horizon_bins": horizon,
        "binsize_s": binsize,
        "n_train_windows": int(len(packs["train"]["meta"])),
        "n_val_windows": int(len(packs["val"]["meta"])),
        "n_test_windows": int(len(meta)),
        "res_scale_px": res_scale,
        "n_test_trials": int(len(test_idx)),
    }
    (jdir / "config.json").write_text(json.dumps(json_ready(dump), indent=2))
    (jdir / "causality.json").write_text(json.dumps(causality_record(hyp, encoder_name, input_name), indent=2))

    summary = summarize_windows(meta)
    if int(summary.get("n_waiting_no_onset") or 0) == 0:
        log(
            "  WARNING: 0 waiting-no-onset windows; wait FP is undefined. "
            "Early-FP (onset predicted within 100 ms while still waiting) is the waiting diagnostic."
        )
    if float(summary.get("frac_onset_at_0") or 0) > 0.8:
        log(
            f"  WARNING: {summary.get('frac_onset_at_0'):.2f} of sampled onsets fire at t=0; "
            "diffusion is still collapsing to immediate movement."
        )
    det_row = {
        "rmse": float(np.nanmean(meta["det_rmse"])),
        "crps": float("nan"),
        "onset_mae_s": float("nan"),
    }
    rows = []
    base = {
        "eval": eval_name,
        "fold": int(spec["fold"]),
        "fold_id": fold_id,
        "input": input_name,
        "encoder": encoder_name,
        "n_train_trials": int(len(tr_idx)),
        "n_val_trials": int(len(va_idx)),
        "n_test_trials": int(len(test_idx)),
        "n_test_windows": int(len(meta)),
        "pilot": bool(hyp.get("pilot")),
        "device": str(dev),
    }
    rows.append({**base, "method": "diffusion", **summary})
    rows.append(
        {
            **base,
            "method": "det_mlp",
            "n_windows": int(len(meta)),
            "rmse": float(np.nanmean(meta["det_rmse"])),
            "r2": float("nan"),
        }
    )
    rows.append(
        {
            **base,
            "method": "gauss_mlp",
            "n_windows": int(len(meta)),
            "rmse": float(np.nanmean(meta["gauss_rmse"])),
            "crps": float(np.nanmean(meta["gauss_crps"])),
        }
    )
    haz_cols = [c for c in meta.columns if c.startswith("hazard_brier_")]
    hrow = {**base, "method": "hazard", "n_windows": int(len(meta))}
    for c in haz_cols:
        hrow[c.replace("hazard_", "")] = float(np.nanmean(meta[c]))
    rows.append(hrow)
    rows.append(
        {
            **base,
            "method": "decoder_last",
            "n_windows": int(len(meta)),
            "rmse": float(np.nanmean(meta["decoder_last_rmse"])),
        }
    )
    rows.append(
        {
            **base,
            "method": "persist",
            "n_windows": int(len(meta)),
            "rmse": float(np.nanmean(meta["persist_rmse"])),
        }
    )
    # stratifications
    strat = []
    for key, col in (("rt_q", "rt_q"), ("session", "eid"), ("mouse", "mouse_id")):
        for val, sub in meta.groupby(col):
            s = summarize_windows(sub)
            strat.append({**base, "method": "diffusion", "stratum": key, "stratum_id": str(val), **s})
    pd.DataFrame(strat).to_csv(jdir / "strata.csv", index=False)
    pd.DataFrame(rows).to_csv(jdir / "scores.csv", index=False)

    # compact report for humans; includes negatives
    report = {
        "job": cfg_job,
        "n_test_windows": int(len(meta)),
        "diffusion": summary,
        "det_mlp_rmse": det_row["rmse"],
        "gauss_mlp_rmse": float(np.nanmean(meta["gauss_rmse"])),
        "decoder_last_rmse": float(np.nanmean(meta["decoder_last_rmse"])),
        "persist_rmse": float(np.nanmean(meta["persist_rmse"])),
        "wait_fp_rate": summary.get("wait_fp_rate"),
        "note": (
            "Example figures use the first window in each RT quartile after sorting "
            "by (eid, trial_index, cutoff). Windows are not selected by model error."
        ),
    }
    (jdir / "report.json").write_text(json.dumps(json_ready(report), indent=2))
    slurm_utils.write_status(state="done", n_windows=int(len(meta)), rmse=summary.get("rmse"))
    log(f"  done  rmse={summary.get('rmse')}  crps={summary.get('crps')}  onset_mae={summary.get('onset_mae_s')}")
    return rows


# ---------------------------------------------------------------------------
# Dummy / self-test / main
# ---------------------------------------------------------------------------


def fake_trials(n_mice=2, n_sess=2, n_per=24, t_len=48):
    rng = np.random.default_rng(0)
    trials = []
    for m in range(n_mice):
        for s in range(n_sess):
            eid = f"E{m}{s}aaaaaaaa"
            n_u = 8
            xyz = np.zeros((n_u, 3), dtype=np.float32)
            xyz[:, 1] = rng.uniform(-0.0006, 0.0006, n_u)
            xyz[:, 2] = np.linspace(0.0, 0.0012, n_u)
            areas = np.array(["MOp"] * 4 + ["MOs"] * 4)
            for k in range(n_per):
                spk = rng.standard_normal((t_len, n_u)).astype(np.float32)
                paw = np.zeros(t_len, dtype=np.float32)
                on = 16 + (k % 12)
                paw[on:] = 200 + 80 * np.sin(np.linspace(0, 3, t_len - on))
                wheel = np.zeros(t_len, dtype=np.float32)
                wheel[on:] = (1 if k % 2 == 0 else -1) * 0.4
                n_ch = 4
                trials.append(
                    {
                        "eid": eid,
                        "mouse_id": f"M{m}",
                        "trial_index": k,
                        "spikes": spk,
                        "xyz": xyz,
                        "areas": areas,
                        "unit_spikes": spk,
                        "unit_xyz": xyz,
                        "unit_areas": areas,
                        "lfp": rng.standard_normal((t_len, n_ch, ec.N_LFP_BANDS)).astype(np.float32) * 0.4 + 1.0,
                        "lfp_xyz": xyz[::2].copy(),
                        "lfp_areas": areas[::2].copy(),
                        "unit_to_ch": np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32),
                        "behaviors": {
                            "paw_speed": paw,
                            "wheel_signed": wheel,
                            "wheel_speed": np.abs(wheel),
                        },
                    }
                )
    return trials


def run_self_test():
    ab = cosine_alpha_bar(100)
    assert ab.shape == (100,)
    assert ab[0] > ab[-1]
    model = CondDenoiser(ctx_dim=64, hidden=64, n_blocks=4)
    x = torch.randn(3, 50)
    ctx = torch.randn(3, 64)
    t = torch.tensor([0, 50, 99])
    y = model(x, t, ctx)
    assert y.shape == (3, 50)
    loss = masked_mse(y, torch.zeros_like(y), torch.ones(3, 50, dtype=torch.bool))
    loss.backward()
    samp = ddim_sample(model, ctx, None, torch.as_tensor(ab), 4, 20, 50, z_clip=5.0)
    assert samp.shape == (3, 4, 50)
    assert torch.isfinite(samp).all()
    assert float(samp.abs().max()) <= 5.0 + 1e-5
    on = sticky_onset_s(np.array([0, 0, 160, 160, 20], dtype=float), 150.0, 2, 0.02)
    assert np.isfinite(on) and abs(on - 0.04) < 1e-9
    none = sticky_onset_s(np.zeros(50), 150.0, 2, 0.02)
    assert not np.isfinite(none)
    cr = crps_ensemble(np.array([1.0, 2.0, 3.0]), 2.0)
    assert cr >= 0
    cg = float(crps_gaussian(0.0, 1.0, 0.0))
    assert np.isfinite(cg)
    v = valid_cutoffs(80, 25)
    assert v[0] == 24 and v[-1] == 78
    rng = np.random.default_rng(0)
    c1 = train_cutoffs(80, 25, rng, 4)
    assert c1.size == 4 and set(c1).issubset(set(v))
    # encoder context isolation
    net = ec.DualSetSequence(4, pool="attn", use_anatomy=False, temporal="gru", feat_dim=1)
    freeze_module(net)
    B, N, T = 2, 5, 25
    batch = {
        "x": torch.randn(B, N, T),
        "xyz": torch.zeros(B, N, 3),
        "area": torch.zeros(B, N, dtype=torch.long),
        "rate": torch.zeros(B, N),
        "mask_n": torch.ones(B, N, dtype=torch.bool),
        "mask_t": torch.ones(B, T, dtype=torch.bool),
        "lengths": torch.tensor([T, T]),
    }
    h, p = encode_last(net, batch, torch.device("cpu"))
    assert h.shape == (2, 64)
    assert p.shape == (2,)
    trials = fake_trials()
    ec.annotate_trials(trials)
    ec.bind_objective(trials, "trace")
    folds = ec.lto_folds(trials)
    assert folds
    tail = session_tail_spec(trials, 0.25)
    assert tail["eval"] == "PILOT" and tail["test"].size >= 1
    assert np.intersect1d(tail["train"], tail["test"]).size == 0
    log("self-test ok")


def run_dummy(device="auto"):
    hyp = apply_pilot(load_defaults(), True)
    hyp["epochs"] = 2
    hyp["patience"] = 2
    hyp["n_samples"] = 8
    hyp["ddim_steps"] = 10
    hyp["batch"] = 16
    hyp["pilot"] = True
    out = configure_out(pilot=True, dummy=True)
    if out.exists():
        shutil.rmtree(out)
    out = configure_out(pilot=True, dummy=True)
    slurm_utils.set_device(device, probe=ec.device_probe(hyp["encoder"]))
    mv.set_seed(0)
    trials = fake_trials()
    ec.annotate_trials(trials)
    ec.bind_objective(trials, "trace")
    configs, specs = job_grid(
        trials, ("LTO",), INPUTS, hyp["encoder"], single_fold=True, pilot=True, holdout_frac=0.25
    )
    log(f"dummy  n_trials={len(trials)}  jobs={len(configs)}  out={out}  device={slurm_utils.device_of()}")
    # local encoder cache under dummy ExperimentsClean out
    prev_dummy = ec.DUMMY
    prev_cap = ec.MAX_EPOCHS_CAP
    ec.DUMMY = True
    ec.MAX_EPOCHS_CAP = 2
    ec.configure_out()
    rows = []
    try:
        for i, cfg in enumerate(configs):
            slurm_utils.begin_job(out, i, slurm_utils.tag_of(cfg), **cfg)
            log(f"==== dummy {i}/{len(configs)}  {cfg} ====")
            got = run_config(cfg, trials, specs, hyp, out)
            if got:
                rows.extend(got)
    finally:
        ec.DUMMY = prev_dummy
        ec.MAX_EPOCHS_CAP = prev_cap
        ec.configure_out()
    if not rows:
        raise SystemExit("dummy produced no scores")
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    log(f"dummy ok  {len(rows)} score rows  {out / 'scores.csv'}")


def _wanted_evals(out_root):
    cfg_path = Path(out_root) / "experiment_config.json"
    if not cfg_path.exists():
        return None
    blob = json.loads(cfg_path.read_text())
    ev = blob.get("evals")
    if not ev:
        return None
    return {str(x) for x in ev}


def _filter_eval(df, wanted):
    if df is None or df.empty or not wanted or "eval" not in df.columns:
        return df
    keep = df["eval"].astype(str).isin(wanted)
    dropped = int((~keep).sum())
    if dropped:
        log(f"  aggregate dropped {dropped} rows from other evals {sorted(set(df.loc[~keep, 'eval'].astype(str)))}")
    return df.loc[keep].reset_index(drop=True)


def aggregate_all(out_root):
    out_root = Path(out_root)
    wanted = _wanted_evals(out_root)
    scores = slurm_utils.aggregate_scores(out_root, dest_name="scores.csv")
    scores = _filter_eval(scores, wanted)
    scores.to_csv(out_root / "scores.csv", index=False)
    windows = []
    for p in sorted((out_root / "jobs").glob("*/windows.csv")):
        df = pd.read_csv(p)
        windows.append(df)
    if windows:
        w = _filter_eval(pd.concat(windows, ignore_index=True), wanted)
        w.to_csv(out_root / "windows.csv", index=False)
        log(f"wrote {out_root / 'windows.csv'}  ({len(w)} windows)")
    strata = []
    for p in sorted((out_root / "jobs").glob("*/strata.csv")):
        strata.append(pd.read_csv(p))
    if strata:
        s = _filter_eval(pd.concat(strata, ignore_index=True), wanted)
        s.to_csv(out_root / "strata.csv", index=False)
    figdir = out_root / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    _setup_mpl()
    fig_compare_onset(out_root / "jobs", figdir, wanted=wanted)
    fig_compare_mae(scores, figdir)
    # Brier comparison if multiple inputs
    if "input" in scores.columns:
        diff = scores[scores["method"] == "diffusion"] if "method" in scores.columns else scores
        bcols = [c for c in ("brier_100ms", "brier_250ms", "brier_500ms") if c in diff.columns]
        if bcols and len(diff["input"].unique()) > 1:
            fig, ax = plt.subplots(figsize=(5.6, 3.4), constrained_layout=True)
            x = np.arange(len(bcols))
            width = 0.25
            for j, inp in enumerate([i for i in INPUTS if i in set(diff["input"])]):
                vals = [float(diff.loc[diff["input"] == inp, c].mean()) for c in bcols]
                ax.bar(x + j * width, vals, width, color=C_INPUT[inp], label=INPUT_LABEL[inp])
            ax.set_xticks(x + width)
            ax.set_xticklabels([c.replace("brier_", "").replace("ms", " ms") for c in bcols])
            ax.set_ylabel("Brier")
            ax.set_title("Brier by input", loc="left")
            ax.legend(frameon=False)
            save_fig(fig, figdir / "fig_brier_by_input")
    log(f"aggregate wrote {out_root / 'scores.csv'}")
    return scores


def load_corpus_ready(pilot, n_sessions):
    trials, _ = mv.load_corpus()
    ec.annotate_trials(trials)
    ec.attach_lfp(trials)
    ec.bind_objective(trials, "trace")
    eids = None
    if pilot:
        trials, eids = restrict_pilot_sessions(trials, n_sessions)
        ec.bind_objective(trials, "trace")
    return trials, eids


def process(args, hyp):
    out = configure_out(pilot=bool(hyp.get("pilot")), dummy=False)
    (out / "experiment_config.json").write_text(json.dumps(json_ready(hyp), indent=2))
    slurm_utils.set_device(args.device, probe=ec.device_probe(hyp["encoder"]))
    ec.DUMMY = False
    ec.configure_out()
    trials, eids = load_corpus_ready(bool(hyp.get("pilot")), int(hyp.get("pilot_n_sessions", 3)))
    if eids:
        (out / "pilot_sessions.json").write_text(json.dumps({"eids": eids}, indent=2))
    configs, specs = job_grid(
        trials,
        tuple(args.eval),
        tuple(args.inputs),
        hyp["encoder"],
        fold=args.fold,
        single_fold=args.single_fold or bool(hyp.get("pilot")),
        pilot=bool(hyp.get("pilot")),
        holdout_frac=float(hyp.get("pilot_holdout_frac", 0.25)),
    )
    job = slurm_utils.resolve_job_index(args.job)
    if job is not None:
        configs = [slurm_utils.pick_config(configs, job)]
        job_indices = [job]
    else:
        job_indices = list(range(len(configs)))
    all_rows = []
    for job_i, cfg in zip(job_indices, configs):
        slurm_utils.set_device(args.device, probe=ec.device_probe(cfg["encoder"]))
        slurm_utils.begin_job(out, job_i, slurm_utils.tag_of(cfg), **cfg)
        log(f"==== job {job_i}  {cfg}  device={slurm_utils.device_of()} ====")
        try:
            rows = run_config(cfg, trials, specs, hyp, out)
            if rows:
                all_rows.extend(rows)
        except Exception:
            slurm_utils.write_status(state="failed", error=traceback.format_exc()[-2000:])
            raise
    if all_rows and job is None:
        pd.DataFrame(all_rows).to_csv(out / "scores.csv", index=False)
        aggregate_all(out)
    elif job is not None:
        log("single job finished; run --aggregate after the array")
    return all_rows


def parse_args():
    defaults = load_defaults()
    p = argparse.ArgumentParser(description="Conditional DDPM paw-speed forecasting")
    slurm_utils.add_common_args(p)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dummy", action="store_true", help="Tiny synthetic corpus, 2 epochs, PawDiff/dummy/")
    p.add_argument(
        "--pilot",
        action="store_true",
        help="8 LFP sessions, last 25% of each session held out, residual DDPM. Verify the pipeline first.",
    )
    p.add_argument(
        "--single-fold",
        action="store_true",
        help="One representative fold per eval (LTO 25–30% block).",
    )
    p.add_argument("--fold", type=int, default=None)
    p.add_argument("--eval", nargs="*", default=None, choices=list(ec.EVALS) + ["PILOT"])
    p.add_argument("--inputs", nargs="*", default=None, choices=list(INPUTS))
    p.add_argument("--encoder", default=None, choices=list(SET_ENCODERS))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--config", type=Path, default=CONFIG_PATH)
    return p.parse_args()


def main():
    args = parse_args()
    hyp = load_defaults()
    if args.config and Path(args.config).exists() and Path(args.config) != CONFIG_PATH:
        extra = json.loads(Path(args.config).read_text())
        extra.pop("notes", None)
        hyp.update(extra)
    if args.encoder:
        hyp["encoder"] = args.encoder
    if args.epochs is not None:
        hyp["epochs"] = int(args.epochs)
    if args.eval:
        hyp["evals"] = list(args.eval)
    if args.inputs:
        hyp["inputs"] = list(args.inputs)
    if args.pilot:
        hyp = apply_pilot(hyp, True)
        args.single_fold = True
        args.eval = ["PILOT"]
        hyp["evals"] = ["PILOT"]
    if not args.eval:
        args.eval = list(hyp.get("evals") or ["LTO"])
    if not args.inputs:
        args.inputs = list(hyp.get("inputs") or list(INPUTS))

    if args.self_test:
        run_self_test()
        return
    if args.dummy:
        run_dummy(device=args.device)
        return
    if args.list_jobs:
        fast = list_jobs_fast(
            tuple(args.eval),
            tuple(args.inputs),
            hyp["encoder"],
            args.single_fold or args.pilot,
            args.pilot,
            holdout_frac=float(hyp.get("pilot_holdout_frac", 0.25)),
        )
        if fast is not None:
            slurm_utils.print_jobs(fast)
            return
        trials, _ = load_corpus_ready(args.pilot, int(hyp.get("pilot_n_sessions", 3)))
        configs, _ = job_grid(
            trials,
            tuple(args.eval),
            tuple(args.inputs),
            hyp["encoder"],
            fold=args.fold,
            single_fold=args.single_fold or args.pilot,
            pilot=args.pilot,
            holdout_frac=float(hyp.get("pilot_holdout_frac", 0.25)),
        )
        slurm_utils.print_jobs(configs)
        return
    if args.aggregate:
        out = configure_out(pilot=args.pilot, dummy=False)
        aggregate_all(out)
        return
    process(args, hyp)


if __name__ == "__main__":
    main()
