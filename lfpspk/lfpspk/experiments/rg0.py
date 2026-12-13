"""RG-0: mouse-level re-reporting, power and audits from saved outputs.

No model is retrained. Numbers in `rg0_report.md` are read from files in
the run directory.
"""

from __future__ import annotations

import csv
import json
import math
import pickle
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lfpspk.config import AppConfig, load_data_settings, repo_root
from lfpspk.io.legacy import (
    BASELINE_TRAIN_MEAN,
    SOURCE_DEFAULT_SPIKES,
    legacy_root,
    load_behaviour,
    load_holdout_onsets,
    load_holdout_pack,
    load_registry,
    saved_output_tree,
)
from lfpspk.provenance import write_run_file
from lfpspk.stats.mouse_level import (
    N_BOOT_DEFAULT,
    cluster_mass_sign_flip,
    delayed_agreement_2x2,
    fit_session_skill_mixedlm,
    fit_tail_random_slopes,
    fit_variance_components,
    fit_vc_factors,
    headline_interval_columns,
    mixedlm_log_ratio,
    mouse_mean_interval,
    pool_mouse_skill,
    probe_lme4,
    reml_random_effects_mean,
    se_mouse_from_vc,
    sign_flip_pvalue,
    spearman_z,
    t_interval,
)
from lfpspk.stats.power import mde, mice_needed, sd_mouse, tost_power

PAIR_COLUMNS = (
    "protocol",
    "fold_identity",
    "model",
    "objective",
    "pair_config",
)
_INPUT_SUFFIXES = (
    "_spike_lfp_nogamma",
    "_lfp_nogamma",
    "_spike_lfp",
    "_electrode",
    "_spikes",
    "_lfp",
)
_FUSED_VARIANT = "spike_lfp"
_NEURAL_MODELS = (
    "attn_a1_gru",
    "attn_a1_transformer",
    "attn_anat_transformer",
)
_INDEX_PREFIX = re.compile(r"^\d+_")
DUPLICATE_R2_TOL = 5e-7
TARGET_EFFECT_TOL = DUPLICATE_R2_TOL
SCORED_OBJECTIVES = frozenset({"trace", "mixed"})
UNSCORED_Y_TRUE_REASON = {
    "onset": (
        "neural y_true is an event indicator (0 before the sticky onset, 1 after); "
        "model=mean y_true is paw speed per bin"
    ),
    "direction": (
        "neural y_true is the 0/1 wheel-direction label per bin; "
        "model=mean y_true is the 0/1 wheel-direction label per bin"
    ),
}
DEDUPE_RULE = "highest_numeric_prefix"
REVIEW_UNIT_COUNTS_PHRASE = "taken over from the review"
ARMS = ("spikes", "lfp", "spike_lfp", "mean")


class DuplicateJobsError(RuntimeError):
    """Raised when duplicate jobs of one key cannot be kept under B1a."""


BINSIZE = 0.02
ONSET_THR = 150.0
STICKY = 2
MIN_BINS = 13
DELAYED_S = 0.40
N_CURVE = 41
MSE_TRACE_OBJECTIVES = frozenset({"trace", "mse"})
LFPFUSE_ASSOCIATIONS = ("hard", "soft", "graph")
LFPFUSE_FUSIONS = ("concat", "gate", "residual", "xattn", "private")
LFPFUSE_CONFIGS = tuple(
    f"{assoc}_{fuse}" for assoc in LFPFUSE_ASSOCIATIONS for fuse in LFPFUSE_FUSIONS
)
DECODER_LABELS = {
    "gru": "attn_a1_gru",
    "transformer": "attn_a1_transformer",
    "anatomy": "attn_anat_transformer",
}


def _cfg_float(config: AppConfig, key: str, default: float) -> float:
    extras = getattr(config, "extras", {}) or {}
    val = extras.get(key, default)
    try:
        return float(val)
    except (TypeError, ValueError):
        return float(default)


def _cfg_int(config: AppConfig, key: str, default: int) -> int:
    extras = getattr(config, "extras", {}) or {}
    val = extras.get(key, default)
    try:
        return int(val)
    except (TypeError, ValueError):
        return int(default)


def pair_config_of(config_id: str) -> str:
    name = Path(str(config_id)).name
    name = _INDEX_PREFIX.sub("", name)
    lower = name.lower()
    for suf in _INPUT_SUFFIXES:
        if lower.endswith(suf):
            return name[: -len(suf)]
    return name


def _cell_str(val: object) -> str:
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(val).strip()
    if text.lower() in {"nan", "<na>", "none", "nat"}:
        return ""
    return text


def fold_identity_of(row: pd.Series, fold_id: str = "") -> str:
    proto = _cell_str(row.get("protocol")).upper()
    mouse = _cell_str(row.get("mouse"))
    session = _cell_str(row.get("session"))
    if proto == "LMO":
        return mouse or fold_id
    if proto == "LSO":
        return session or fold_id
    if fold_id:
        return fold_id
    fold = row.get("fold")
    if pd.isna(fold):
        return ""
    try:
        return str(int(fold))
    except (TypeError, ValueError):
        return str(fold)


def _csv_first_row(path: Path) -> dict[str, str]:
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            row = next(reader, None)
            return {k: ("" if v is None else str(v)) for k, v in (row or {}).items()}
    except (OSError, csv.Error, UnicodeDecodeError):
        return {}


def objective_of(path: Path) -> str:
    row = _csv_first_row(Path(path))
    val = str(row.get("objective") or "").strip().lower()
    if val and val not in {"nan", "none"}:
        return val
    scores = Path(path).with_name("scores.csv")
    if scores.is_file():
        srow = _csv_first_row(scores)
        val = str(srow.get("objective") or "").strip().lower()
        if val and val not in {"nan", "none"}:
            return val
    return ""


def enrich_registry(reg: pd.DataFrame) -> pd.DataFrame:
    table = reg.copy()
    objectives: list[str] = []
    identities: list[str] = []
    configs: list[str] = []
    trees: list[str] = []
    for _, row in table.iterrows():
        path = Path(str(row["path"]))
        header = _csv_first_row(path)
        obj = str(header.get("objective") or "").strip().lower()
        if not obj or obj in {"nan", "none"}:
            obj = objective_of(path)
        fold_id = str(header.get("fold_id") or "").strip()
        objectives.append(obj)
        identities.append(fold_identity_of(row, fold_id=fold_id))
        configs.append(pair_config_of(str(row["config_id"])))
        trees.append(saved_output_tree(path))
    table["objective"] = objectives
    table["fold_identity"] = identities
    table["pair_config"] = configs
    table["source_tree"] = trees
    table["loss_variant"] = [loss_variant_of(str(c)) for c in table["config_id"]]
    return table


def numeric_prefix(config_id: str) -> int:
    name = Path(str(config_id)).name
    match = _INDEX_PREFIX.match(name)
    if not match:
        return -1
    return int(match.group(0).rstrip("_"))


def loss_variant_of(config_id: str) -> str:
    name = Path(str(config_id)).name.lower()
    if "huber_move" in name:
        return "huber_move"
    return "mse"


def arm_of_row(row: pd.Series) -> str:
    if str(row.get("model") or "") == "mean" or str(row.get("baseline_kind") or "") == BASELINE_TRAIN_MEAN:
        return "mean"
    return str(row.get("input_variant") or "")


def pair_key_of(row: pd.Series) -> tuple[str, ...]:
    return tuple(str(row[c]) for c in PAIR_COLUMNS) + (str(row.get("source_tree") or ""),)


def consistency_audit_unit_counts_block(n_all: int, n_motor: int) -> str:
    """B9: review unit counts are not results; package counts sit beside them."""
    return (
        "31,344, 62,857 and 67,160 are taken over from the review; "
        "no file here holds them (A7). "
        "Package unit counts with the stated filters of prompt 4 items 1 and 7: "
        f"units.parquet rows (allen_x < 0 warehouse) = {int(n_all)}; "
        f"motor MOp/MOs (brain_area startswith MOp or MOs) = {int(n_motor)}."
    )


def _concat_bins(
    y_list: list[np.ndarray], p_list: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    ys: list[np.ndarray] = []
    ps: list[np.ndarray] = []
    for y, p in zip(y_list, p_list, strict=True):
        yy = np.asarray(y, dtype=np.float64).reshape(-1)
        pp = np.asarray(p, dtype=np.float64).reshape(-1)
        n = min(yy.size, pp.size)
        if n == 0:
            continue
        ys.append(yy[:n])
        ps.append(pp[:n])
    if not ys:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    return np.concatenate(ys), np.concatenate(ps)


def sse_sst(
    y: np.ndarray, p: np.ndarray, ybar: float | None = None
) -> tuple[float, float, float, int]:
    mask = np.isfinite(y) & np.isfinite(p)
    yy, pp = y[mask], p[mask]
    n = int(yy.size)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    mean = float(yy.mean()) if ybar is None else float(ybar)
    sse = float(np.sum((yy - pp) ** 2))
    sst = float(np.sum((yy - mean) ** 2))
    return sse, sst, mean, n


def sticky_onset_s(
    y: np.ndarray,
    thr: float = ONSET_THR,
    sticky: int = STICKY,
    binsize: float = BINSIZE,
) -> float:
    """First time |y| stays >= thr for `sticky` bins. Same rule as Modelv1.sticky_onset_s."""
    if thr is None or not np.isfinite(thr):
        return float("nan")
    arr = np.asarray(y, dtype=np.float64).reshape(-1)
    above = np.isfinite(arr) & (np.abs(arr) >= float(thr))
    run = 0
    for i, hit in enumerate(above):
        run = run + 1 if hit else 0
        if run >= int(sticky):
            return float(i - int(sticky) + 1) * float(binsize)
    return float("nan")


def _trace(rec: dict[str, Any], lp_key: str, dlc_key: str) -> np.ndarray:
    y = np.asarray(rec.get(lp_key, []), dtype=np.float32)
    if y.size == 0 or not np.isfinite(y).any():
        y = np.asarray(rec.get(dlc_key, []), dtype=np.float32)
    return y


def trial_paw_speed(rec: dict[str, Any]) -> np.ndarray:
    speed = _trace(rec, "lp_speed", "dlc_speed")
    if speed.size == 0 or not np.isfinite(speed).any():
        vx = _trace(rec, "lp_vx", "dlc_vx")
        vy = _trace(rec, "lp_vy", "dlc_vy")
        n = min(vx.size, vy.size)
        speed = np.hypot(vx[:n], vy[:n]).astype(np.float32) if n else speed
    return np.asarray(speed, dtype=np.float64).reshape(-1)


def compute_pickle_onsets(
    eligible: pd.DataFrame,
    *,
    sessions_dir: Path,
    thr: float = ONSET_THR,
    sticky: int = STICKY,
    binsize: float = BINSIZE,
) -> pd.DataFrame:
    """Sticky paw onset for every eligible trial, from session pickles."""
    wanted: dict[str, set[int]] = defaultdict(set)
    for _, row in eligible.iterrows():
        wanted[str(row["eid"])].add(int(row["trial_index"]))
    rows: list[dict[str, Any]] = []
    if not sessions_dir.is_dir():
        return pd.DataFrame(columns=["trial_id", "mouse", "session", "onset_s"])
    for eid, indices in wanted.items():
        path = sessions_dir / f"{eid}.pkl"
        if not path.is_file():
            continue
        with path.open("rb") as fh:
            payload = pickle.load(fh)
        mouse = str(payload.get("mouse_id") or "")
        for rec in payload.get("trials") or []:
            try:
                tix = int(rec.get("trial_index"))
            except (TypeError, ValueError):
                continue
            if tix not in indices:
                continue
            onset = sticky_onset_s(trial_paw_speed(rec), thr=thr, sticky=sticky, binsize=binsize)
            rows.append(
                {
                    "trial_id": f"{eid}:{tix}",
                    "mouse": mouse or str(rec.get("mouse_id") or ""),
                    "session": eid,
                    "onset_s": onset,
                }
            )
    return pd.DataFrame(rows)


def _eligible(beh: pd.DataFrame, min_bins: int = MIN_BINS) -> pd.DataFrame:
    n = pd.to_numeric(beh["n_bins"], errors="coerce")
    return beh.loc[n >= min_bins].copy()


def build_per_mouse_table(
    beh: pd.DataFrame,
    units: pd.DataFrame,
    delayed_paw: pd.Series,
    delayed_fm: pd.Series,
    min_bins: int = MIN_BINS,
    revision: str | None = None,
) -> pd.DataFrame:
    rev = revision or load_data_settings().spike_sorting_revision
    elig = _eligible(beh, min_bins=min_bins)
    elig = elig.copy()
    elig["trial_id"] = elig["eid"].astype(str) + ":" + elig["trial_index"].astype(str)
    paw_true = (
        set(delayed_paw.index[delayed_paw.fillna(False).astype(bool)])
        if len(delayed_paw)
        else set()
    )
    fm_true = (
        set(delayed_fm.index[delayed_fm.fillna(False).astype(bool)]) if len(delayed_fm) else set()
    )
    elig["delayed_paw"] = elig["trial_id"].astype(str).isin(paw_true)
    elig["delayed_fm"] = elig["trial_id"].astype(str).isin(fm_true)
    unit_all = units.groupby(units["eid"].astype(str)).size().rename("n_units_all")
    motor = units["brain_area"].astype(str).str.startswith(("MOp", "MOs"))
    unit_motor = (
        units.loc[motor].groupby(units.loc[motor, "eid"].astype(str)).size().rename("n_units_motor")
    )
    regions = (
        units.loc[motor]
        .groupby(units.loc[motor, "eid"].astype(str))["brain_area"]
        .agg(lambda s: ",".join(sorted(set(s.astype(str)))))
        .rename("regions_session")
    )
    sess = (
        elig.drop_duplicates("eid")
        .loc[:, ["eid", "mouse_id", "lab"]]
        .assign(eid=lambda d: d["eid"].astype(str))
        .merge(unit_all, left_on="eid", right_index=True, how="left")
        .merge(unit_motor, left_on="eid", right_index=True, how="left")
        .merge(regions, left_on="eid", right_index=True, how="left")
    )
    rows = []
    for mouse, part in elig.groupby(elig["mouse_id"].astype(str)):
        sess_m = sess[sess["mouse_id"].astype(str) == mouse]
        labs = sorted(set(part["lab"].astype(str)))
        n_el = int(len(part))
        rows.append(
            {
                "mouse": mouse,
                "n_sessions": int(part["eid"].nunique()),
                "eligible_trials": n_el,
                "lab": ",".join(labs),
                "delayed_paw_onset_n": int(part["delayed_paw"].sum()),
                "delayed_paw_onset_share": float(part["delayed_paw"].mean())
                if n_el
                else float("nan"),
                "delayed_first_movement_n": int(part["delayed_fm"].sum()),
                "delayed_first_movement_share": (
                    float(part["delayed_fm"].mean()) if n_el else float("nan")
                ),
                "n_units_all": int(sess_m["n_units_all"].fillna(0).sum()),
                "n_units_motor": int(sess_m["n_units_motor"].fillna(0).sum()),
                "unit_filter": (
                    "units.parquet rows with allen_x < 0 (warehouse already "
                    f"label>=1, revision {rev}); motor = brain_area "
                    "startswith MOp or MOs"
                ),
                "regions": ",".join(
                    sorted(
                        {
                            r
                            for blob in sess_m["regions_session"].dropna().astype(str)
                            for r in blob.split(",")
                            if r
                        }
                    )
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("mouse").reset_index(drop=True)


def _trial_yp(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(row["y_true"], dtype=np.float64).reshape(-1)
    p = np.asarray(row["y_pred"], dtype=np.float64).reshape(-1)
    n = min(y.size, p.size)
    return y[:n], p[:n]


def fold_concat_r2(pack: pd.DataFrame) -> float:
    y, pred = _concat_bins(list(pack["y_true"]), list(pack["y_pred"]))
    if y.size == 0:
        return float("nan")
    sse, sst, _, _ = sse_sst(y, pred)
    if not sst or sst <= 0 or not math.isfinite(sse) or not math.isfinite(sst):
        return float("nan")
    return 1.0 - sse / sst


def prediction_storage_dtype(path: str) -> str:
    csv = Path(path)
    npz = csv.with_name("holdout_curves.npz")
    if not npz.is_file():
        return ""
    try:
        with np.load(npz, allow_pickle=False) as z:
            pred = z["pred"] if "pred" in z.files else None
            y = z["y"] if "y" in z.files else None
            bits = []
            if pred is not None:
                bits.append(f"pred:{pred.dtype}")
            if y is not None:
                bits.append(f"y:{y.dtype}")
            return ",".join(bits)
    except (OSError, ValueError):
        return ""


def compare_job_predictions(
    path_a: str,
    path_b: str,
    cache: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    pa = load_pack_cached(path_a, cache)
    pb = load_pack_cached(path_b, cache)
    ids_a = set(pa["trial_id"].astype(str))
    ids_b = set(pb["trial_id"].astype(str))
    common = sorted(ids_a & ids_b)
    aa = pa.set_index("trial_id")
    bb = pb.set_index("trial_id")
    n_bins = 0
    n_diff = 0
    max_abs = 0.0
    for tid in common:
        _ya, pred_a = _trial_yp(aa.loc[tid])
        _yb, pred_b = _trial_yp(bb.loc[tid])
        n = min(pred_a.size, pred_b.size)
        if n == 0:
            continue
        diff = np.abs(pred_a[:n] - pred_b[:n])
        n_bins += n
        n_diff += int(np.sum(diff > 0))
        if diff.size:
            max_abs = max(max_abs, float(diff.max()))
    r2_a = fold_concat_r2(pa)
    r2_b = fold_concat_r2(pb)
    if math.isfinite(r2_a) and math.isfinite(r2_b):
        delta_r2 = float(r2_a - r2_b)
    elif not math.isfinite(r2_a) and not math.isfinite(r2_b):
        delta_r2 = 0.0
    else:
        delta_r2 = float("nan")
    return {
        "n_common_trials": int(len(common)),
        "trial_ids_equal": ids_a == ids_b,
        "n_bins": int(n_bins),
        "n_bins_differing": int(n_diff),
        "max_abs_prediction_difference": float(max_abs),
        "r2_a": float(r2_a),
        "r2_b": float(r2_b),
        "delta_fold_r2": delta_r2,
        "prediction_dtype": prediction_storage_dtype(path_a) or prediction_storage_dtype(path_b),
    }


def _pack_bin_counts(pack: pd.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    for _, rec in pack.iterrows():
        y, p = _trial_yp(rec)
        counts[str(rec["trial_id"])] = int(min(y.size, p.size))
    return counts


def pair_bin_columns(
    spike: pd.DataFrame,
    fused: pd.DataFrame,
    template: pd.DataFrame | None = None,
) -> dict[str, int]:
    """Bin totals for pairs.csv. A bin is the 0-based index in a trial's saved slice."""
    ns = _pack_bin_counts(spike)
    nf = _pack_bin_counts(fused)
    nt = _pack_bin_counts(template) if template is not None else {}
    ids = set(ns) & set(nf)
    if template is not None:
        ids &= set(nt)
    n_common = 0
    n_differ = 0
    for tid in ids:
        cs, cf = ns[tid], nf[tid]
        ct = nt[tid] if template is not None else cs
        n_common += min(cs, cf, ct)
        if cs != cf or (template is not None and (cs != ct or cf != ct)):
            n_differ += 1
    dropped = finite_dropped_columns(spike, fused, template)
    return {
        "n_bins_spike": int(sum(ns.values())),
        "n_bins_fused": int(sum(nf.values())),
        "n_bins_template": int(sum(nt.values())) if template is not None else 0,
        "n_bins_common": int(n_common),
        "n_trials_bins_differ": int(n_differ),
        **dropped,
    }


def _pack_key_sets(
    pack: pd.DataFrame,
) -> tuple[set[tuple[str, int]], set[tuple[str, int]]]:
    held: set[tuple[str, int]] = set()
    finite: set[tuple[str, int]] = set()
    for _, rec in pack.iterrows():
        tid = str(rec["trial_id"])
        y, p = _trial_yp(rec)
        n = min(int(y.size), int(p.size))
        for i in range(n):
            key = (tid, i)
            held.add(key)
            if np.isfinite(y[i]) and np.isfinite(p[i]):
                finite.add(key)
    return held, finite


def finite_dropped_columns(
    spike: pd.DataFrame,
    fused: pd.DataFrame,
    template: pd.DataFrame | None = None,
) -> dict[str, int]:
    """Finite (y, pred) keys each job holds outside the pair's common keys.

    A dropped finite key is reported and is never an error.
    """
    hs, fs = _pack_key_sets(spike)
    hf, ff = _pack_key_sets(fused)
    common = hs & hf
    ft: set[tuple[str, int]] = set()
    if template is not None:
        ht, ft = _pack_key_sets(template)
        common &= ht
    return {
        "n_finite_dropped_spike": int(len(fs - common)),
        "n_finite_dropped_fused": int(len(ff - common)),
        "n_finite_dropped_template": int(len(ft - common)) if template is not None else 0,
    }


def _aligned_yp(
    a: pd.DataFrame, b: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ids = sorted(set(a["trial_id"].astype(str)) & set(b["trial_id"].astype(str)))
    ya_p: list[np.ndarray] = []
    pa_p: list[np.ndarray] = []
    yb_p: list[np.ndarray] = []
    pb_p: list[np.ndarray] = []
    if not ids:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty, empty
    aa = a.set_index("trial_id")
    bb = b.set_index("trial_id")
    for tid in ids:
        ya, pa = _trial_yp(aa.loc[tid])
        yb, pb = _trial_yp(bb.loc[tid])
        n = min(int(ya.size), int(pa.size), int(yb.size), int(pb.size))
        if n <= 0:
            continue
        ya_p.append(ya[:n])
        pa_p.append(pa[:n])
        yb_p.append(yb[:n])
        pb_p.append(pb[:n])
    if not ya_p:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty, empty
    return (
        np.concatenate(ya_p),
        np.concatenate(pa_p),
        np.concatenate(yb_p),
        np.concatenate(pb_p),
    )


def _fold_r2(y: np.ndarray, p: np.ndarray) -> float:
    sse, sst, _, n = sse_sst(y, p)
    if n == 0 or not math.isfinite(sse) or not math.isfinite(sst) or sst <= 0:
        return float("nan")
    return 1.0 - sse / sst


def _skill_ratio(sse_a: float, sse_b: float, sst: float) -> float:
    if not math.isfinite(sse_a) or not math.isfinite(sse_b) or not math.isfinite(sst) or sst <= 0:
        return float("nan")
    return (sse_a - sse_b) / sst


def _abs_delta(left: float, right: float) -> float:
    if not math.isfinite(left) and not math.isfinite(right):
        return 0.0
    if not math.isfinite(left) or not math.isfinite(right):
        return float("inf")
    return abs(left - right)


def job_split_meta(path: str) -> dict[str, Any]:
    """n_train, n_val, n_test, updated_at from the job directory (provenance)."""
    parent = Path(path).parent
    out: dict[str, Any] = {
        "n_train": "",
        "n_val": "",
        "n_test": "",
        "updated_at": "",
    }
    metrics = parent / "metrics.json"
    if metrics.is_file():
        try:
            blob = json.loads(metrics.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            blob = {}
        cfg = blob.get("cfg") if isinstance(blob.get("cfg"), dict) else blob
        if isinstance(cfg, dict):
            for key in ("n_train", "n_val", "n_test"):
                if key in cfg and cfg[key] is not None:
                    out[key] = cfg[key]
            if cfg.get("updated_at"):
                out["updated_at"] = cfg.get("updated_at")
    status = parent / "status.json"
    if status.is_file():
        try:
            st = json.loads(status.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            st = {}
        if st.get("updated_at"):
            out["updated_at"] = st["updated_at"]
    return out


def score_target_pair(
    spike: pd.DataFrame,
    other: pd.DataFrame,
    *,
    limit: float = TARGET_EFFECT_TOL,
) -> dict[str, Any]:
    """B16 numbers on (trial id, bin) keys that both jobs hold."""
    ya, pa, yb, pb = _aligned_yp(spike, other)
    n_keys = int(ya.size)
    fin_a = np.isfinite(ya)
    fin_b = np.isfinite(yb)
    fin_pa = np.isfinite(pa)
    fin_pb = np.isfinite(pb)
    n_y_finite_mismatch = int(np.sum(fin_a != fin_b))
    n_finite_y_nonfinite_pred = int(
        np.sum((fin_a & ~fin_pa) | (fin_b & ~fin_pb))
    )
    both_nan = np.isnan(ya) & np.isnan(yb)
    y_differ = (~both_nan) & (ya != yb)
    n_y_true_differ = int(np.sum(y_differ))
    both_fin = fin_a & fin_b
    if both_fin.any():
        max_abs_y_true = float(np.max(np.abs(ya[both_fin] - yb[both_fin])))
    else:
        max_abs_y_true = 0.0
    r2_a_own = _fold_r2(ya, pa)
    r2_a_other = _fold_r2(yb, pa)
    r2_b_own = _fold_r2(yb, pb)
    r2_b_other = _fold_r2(ya, pb)
    abs_change_r2_a = _abs_delta(r2_a_own, r2_a_other)
    abs_change_r2_b = _abs_delta(r2_b_own, r2_b_other)
    sse_a_own, sst_a, _, _ = sse_sst(ya, pa)
    sse_b_own, _, _, _ = sse_sst(yb, pb)
    sse_a_on_a, _, _, _ = sse_sst(ya, pa)
    sse_b_on_a, _, _, _ = sse_sst(ya, pb)
    sse_a_on_b, sst_b, _, _ = sse_sst(yb, pa)
    sse_b_on_b, _, _, _ = sse_sst(yb, pb)
    skill_convention = _skill_ratio(sse_a_own, sse_b_own, sst_a)
    skill_y_spike = _skill_ratio(sse_a_on_a, sse_b_on_a, sst_a)
    skill_y_other = _skill_ratio(sse_a_on_b, sse_b_on_b, sst_b)
    max_abs_skill_change = max(
        _abs_delta(skill_convention, skill_y_spike),
        _abs_delta(skill_convention, skill_y_other),
        _abs_delta(skill_y_spike, skill_y_other),
    )
    changes = (abs_change_r2_a, abs_change_r2_b, max_abs_skill_change)
    max_abs_change = max(changes)
    passed = (
        n_y_finite_mismatch == 0
        and n_finite_y_nonfinite_pred == 0
        and all(c <= limit for c in changes)
    )
    return {
        "n_keys": n_keys,
        "n_y_finite_mismatch": n_y_finite_mismatch,
        "n_finite_y_nonfinite_pred": n_finite_y_nonfinite_pred,
        "n_y_true_differ": n_y_true_differ,
        "max_abs_y_true": max_abs_y_true,
        "r2_a_own": r2_a_own,
        "r2_a_other": r2_a_other,
        "abs_change_r2_a": abs_change_r2_a,
        "r2_b_own": r2_b_own,
        "r2_b_other": r2_b_other,
        "abs_change_r2_b": abs_change_r2_b,
        "skill_convention": skill_convention,
        "skill_y_spike": skill_y_spike,
        "skill_y_other": skill_y_other,
        "max_abs_skill_change": max_abs_skill_change,
        "max_abs_change": max_abs_change,
        "limit": float(limit),
        "passed": bool(passed),
    }


def objective_is_scored(objective: str) -> bool:
    """True when B16 blocks for pairs of this objective (B18)."""
    return str(objective).strip().lower() in SCORED_OBJECTIVES


def target_check_reason(objective: str) -> str:
    """Empty when scored; else the table sentence of what the two arrays hold."""
    obj = str(objective).strip().lower()
    if obj in SCORED_OBJECTIVES:
        return ""
    if obj in UNSCORED_Y_TRUE_REASON:
        return UNSCORED_Y_TRUE_REASON[obj]
    return (
        f"neural y_true and model=mean y_true of objective {obj} "
        "are not a scored pair"
    )


def _is_holdout_csv(path: str) -> bool:
    return Path(path).name == "holdout_trials.csv"


def iter_target_check_specs(
    table: pd.DataFrame,
) -> list[tuple[pd.Series, pd.Series, str, bool]]:
    """Spike vs spike_lfp/lfp/electrode/mean (blocking); LFPFuse vs own spike (not)."""
    specs: list[tuple[pd.Series, pd.Series, str, bool]] = []
    if table is None or not len(table):
        return specs
    work = table.copy()
    mean_map = _mean_partner_map(work)
    ec = work[work["source_tree"].astype(str) == "ExperimentsClean"]
    spikes = ec[
        (ec["input_variant"].astype(str) == "spikes")
        & (ec["model"].astype(str).isin(_NEURAL_MODELS))
    ]
    for variant, arm_pair in (
        (_FUSED_VARIANT, "spike_vs_spike_lfp"),
        ("lfp", "spike_vs_lfp"),
        ("electrode", "spike_vs_electrode"),
    ):
        for ra, rb in iter_variant_pairs(ec, "spikes", variant):
            if str(ra["model"]) not in _NEURAL_MODELS:
                continue
            specs.append((ra, rb, arm_pair, True))
    for _, ra in spikes.iterrows():
        tmpl = mean_map.get(
            (
                str(ra["protocol"]),
                str(ra["fold_identity"]),
                str(ra["objective"]),
                str(ra.get("source_tree") or ""),
            )
        )
        if tmpl is None:
            continue
        specs.append((ra, tmpl, "spike_vs_mean", True))
    lf = work[work["source_tree"].astype(str) == "LFPFuse"]
    fused_pairs = iter_variant_pairs(lf, "spikes", _FUSED_VARIANT)
    if not fused_pairs:
        fused_pairs = iter_variant_pairs(lf, "spikes", "fused")
    for ra, rb in fused_pairs:
        specs.append((ra, rb, "lfpfuse_spike_vs_fused", False))
    return specs


def check_target_pairs(
    table: pd.DataFrame,
    cache: dict[str, pd.DataFrame],
    *,
    limit: float = TARGET_EFFECT_TOL,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Score every B16 pair. Returns (pair_checks rows, blocking failures)."""
    rows: list[dict[str, Any]] = []
    blocking_failed: list[dict[str, Any]] = []
    for ra, rb, arm_pair, blocking in iter_target_check_specs(table):
        path_a, path_b = str(ra["path"]), str(rb["path"])
        if not _is_holdout_csv(path_a) or not _is_holdout_csv(path_b):
            continue
        sa = load_pack_cached(path_a, cache)
        sb = load_pack_cached(path_b, cache)
        numbers = score_target_pair(sa, sb, limit=limit)
        meta_a = job_split_meta(path_a)
        meta_b = job_split_meta(path_b)
        pair_key = "|".join(str(x) for x in pair_key_of(ra)) + f"|{arm_pair}"
        obj = str(ra["objective"])
        is_scored = objective_is_scored(obj)
        pair_blocking = bool(blocking) and is_scored
        rec = {
            "protocol": str(ra["protocol"]),
            "fold_identity": str(ra["fold_identity"]),
            "model": str(ra["model"]),
            "objective": obj,
            "pair_config": str(ra.get("pair_config") or ""),
            "source_tree": str(ra.get("source_tree") or ""),
            "pair_key": pair_key,
            "arm_pair": arm_pair,
            "job_a": str(ra["config_id"]),
            "job_b": str(rb["config_id"]),
            "scored": bool(is_scored),
            "reason": target_check_reason(obj),
            "blocking": pair_blocking,
            "n_train_a": meta_a["n_train"],
            "n_val_a": meta_a["n_val"],
            "n_test_a": meta_a["n_test"],
            "updated_at_a": meta_a["updated_at"],
            "n_train_b": meta_b["n_train"],
            "n_val_b": meta_b["n_val"],
            "n_test_b": meta_b["n_test"],
            "updated_at_b": meta_b["updated_at"],
            **numbers,
        }
        rec["passed"] = bool(numbers["passed"])
        rec["flagged"] = (not pair_blocking) and (not rec["passed"])
        rows.append(rec)
        if pair_blocking and not rec["passed"]:
            blocking_failed.append(rec)
    return pd.DataFrame(rows), blocking_failed


def target_check_failed_lfpfuse(pair_checks: pd.DataFrame) -> set[str]:
    """Configuration names of non-blocking LFPFuse rows that failed B16."""
    if pair_checks is None or not len(pair_checks):
        return set()
    work = pair_checks[
        (~pair_checks["blocking"].astype(bool))
        & (~pair_checks["passed"].astype(bool))
        & (pair_checks["source_tree"].astype(str) == "LFPFuse")
    ]
    names: set[str] = set()
    for _, rec in work.iterrows():
        blob = " ".join(
            str(rec.get(k) or "") for k in ("pair_config", "model", "job_a", "job_b")
        ).lower()
        hit = ""
        for cfg in LFPFUSE_CONFIGS:
            if cfg in blob:
                hit = cfg
        if hit:
            names.add(hit)
        else:
            names.add(str(rec.get("pair_config") or rec.get("job_a") or ""))
    return names


def print_failed_target_checks(failed: list[dict[str, Any]]) -> None:
    print("RG-0 target check failed. No run directory was created.", flush=True)
    for rec in failed:
        print(
            "TARGET_CHECK_FAILED"
            f" pair={rec.get('pair_key')}"
            f" job_a={rec.get('job_a')}"
            f" job_b={rec.get('job_b')}"
            f" arm_pair={rec.get('arm_pair')}"
            f" n_y_finite_mismatch={rec.get('n_y_finite_mismatch')}"
            f" n_finite_y_nonfinite_pred={rec.get('n_finite_y_nonfinite_pred')}"
            f" n_y_true_differ={rec.get('n_y_true_differ')}"
            f" max_abs_y_true={rec.get('max_abs_y_true')}"
            f" abs_change_r2_a={rec.get('abs_change_r2_a')}"
            f" abs_change_r2_b={rec.get('abs_change_r2_b')}"
            f" max_abs_skill_change={rec.get('max_abs_skill_change')}"
            f" max_abs_change={rec.get('max_abs_change')}"
            f" limit={rec.get('limit')}",
            flush=True,
        )


def _intersect_score(
    a: pd.DataFrame,
    b: pd.DataFrame,
    template: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """SSE and SST on (trial id, bin) keys that all supplied jobs hold.

    A bin is the 0-based position in the trial's `n_bins` slice of concatenated
    y/pred. Common keys of a trial are 0 .. min(n_a, n_b[, n_template]) - 1.
    """
    ids = sorted(set(a["trial_id"].astype(str)) & set(b["trial_id"].astype(str)))
    if template is not None:
        ids = sorted(set(ids) & set(template["trial_id"].astype(str)))
    dropped = int(len(a) + len(b) - 2 * len(ids))
    empty = {
        "mice": {},
        "trials": [],
        "ybar": float("nan"),
        "n_trials": 0,
        "dropped": dropped,
        "ids": [],
        "n_bins_spike": 0,
        "n_bins_fused": 0,
        "n_bins_template": 0,
        "n_bins_common": 0,
        "n_trials_bins_differ": 0,
    }
    if not ids:
        return empty
    aa = a.set_index("trial_id").loc[ids]
    bb = b.set_index("trial_id").loc[ids]
    tt = template.set_index("trial_id").loc[ids] if template is not None else None
    per_n: dict[str, tuple[int, int, int, int]] = {}
    common_y: list[np.ndarray] = []
    n_bins_spike = n_bins_fused = n_bins_template = n_bins_common = 0
    n_trials_bins_differ = 0
    for tid in ids:
        ya, pa = _trial_yp(aa.loc[tid])
        yb, pb = _trial_yp(bb.loc[tid])
        ns, nf = int(ya.size), int(yb.size)
        if tt is not None:
            yt, pt = _trial_yp(tt.loc[tid])
            ntmpl = int(yt.size)
            n = min(ns, nf, ntmpl)
        else:
            yt = pt = None
            ntmpl = 0
            n = min(ns, nf)
        if ns != nf or (tt is not None and (ns != ntmpl or nf != ntmpl)):
            n_trials_bins_differ += 1
        n_bins_spike += ns
        n_bins_fused += nf
        n_bins_template += ntmpl
        n_bins_common += n
        per_n[tid] = (n, ns, nf, ntmpl)
        if n:
            common_y.append(ya[:n])
    y_all = np.concatenate(common_y) if common_y else np.array([], dtype=np.float64)
    ybar = float(y_all[np.isfinite(y_all)].mean()) if y_all.size else float("nan")
    trials: list[dict[str, Any]] = []
    for tid in ids:
        n, _ns, _nf, ntmpl = per_n[tid]
        ya, pa = _trial_yp(aa.loc[tid])
        yb, pb = _trial_yp(bb.loc[tid])
        sse_a, sst, _, nb = sse_sst(ya[:n], pa[:n], ybar=ybar)
        sse_b, _, _, _ = sse_sst(yb[:n], pb[:n], ybar=ybar)
        sse_tmpl = float("nan")
        if tt is not None:
            yt, pt = _trial_yp(tt.loc[tid])
            sse_tmpl, _, _, _ = sse_sst(yt[:n], pt[:n], ybar=ybar)
        rec_row = aa.loc[tid]
        trials.append(
            {
                "trial_id": str(tid),
                "mouse": str(rec_row["mouse"]),
                "session": str(rec_row["session"]),
                "sse_a": sse_a,
                "sse_b": sse_b,
                "sst": sst,
                "sse_tmpl": sse_tmpl,
                "n_bins": float(nb),
            }
        )
    mice: dict[str, dict[str, float]] = {}
    for mouse, part in pd.DataFrame(trials).groupby("mouse"):
        sse_a = float(part["sse_a"].sum())
        sse_b = float(part["sse_b"].sum())
        sst = float(part["sst"].sum())
        sse_tmpl = float(part["sse_tmpl"].sum()) if part["sse_tmpl"].notna().any() else float("nan")
        mice[str(mouse)] = {
            "sse_a": sse_a,
            "sse_b": sse_b,
            "sst": sst,
            "sse_tmpl": sse_tmpl,
            "n_bins": float(part["n_bins"].sum()),
            "n_trials": float(len(part)),
            "session": str(part["session"].iloc[0]) if len(part) else "",
            "num": sse_a - sse_b,
            "den": sst,
        }
    return {
        "mice": mice,
        "trials": trials,
        "ybar": ybar,
        "n_trials": len(ids),
        "dropped": dropped,
        "ids": ids,
        "n_bins_spike": int(n_bins_spike),
        "n_bins_fused": int(n_bins_fused),
        "n_bins_template": int(n_bins_template),
        "n_bins_common": int(n_bins_common),
        "n_trials_bins_differ": int(n_trials_bins_differ),
    }


def load_pack_cached(path: str, cache: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if path not in cache:
        cache[path] = load_holdout_pack(Path(path))
    return cache[path]


def mse_trace_mask(table: pd.DataFrame) -> pd.Series:
    obj = table["objective"].astype(str).str.lower()
    loss = table["loss_variant"].astype(str) if "loss_variant" in table.columns else "mse"
    return obj.isin(MSE_TRACE_OBJECTIVES) & (loss != "huber_move")


def collect_pack_trial_ids(jobs: pd.DataFrame, cache: dict[str, pd.DataFrame]) -> set[str]:
    ids: set[str] = set()
    for _, row in jobs.iterrows():
        pack = load_pack_cached(str(row["path"]), cache)
        ids.update(pack["trial_id"].astype(str).tolist())
    return ids


def gru_lto_holdout_union_ids(table: pd.DataFrame, cache: dict[str, pd.DataFrame]) -> set[str]:
    jobs = table[
        (table["protocol"].astype(str).str.upper() == "LTO")
        & (table["model"].astype(str) == "attn_a1_gru")
        & (table["source_tree"].astype(str) == "ExperimentsClean")
        & (table["input_variant"].astype(str).isin({"spikes", _FUSED_VARIANT}))
    ]
    return collect_pack_trial_ids(jobs, cache)


def lfpfuse_config_name(row: pd.Series) -> str:
    blob = " ".join(
        str(row.get(k) or "") for k in ("config_id", "pair_config", "model")
    ).lower()
    hit = ""
    for cfg in LFPFUSE_CONFIGS:
        if cfg in blob:
            hit = cfg
    return hit


def prepare_kept_table(
    registry: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Enrich and dedupe the saved registry. Does not call begin_run."""
    raw = load_registry(registry)
    table_raw = enrich_registry(raw)
    cache: dict[str, pd.DataFrame] = {}
    kept, _log = dedupe_jobs(table_raw, cache)
    table = kept[kept["loss_variant"].astype(str) != "huber_move"].copy()
    return kept, table, cache


def dedupe_jobs(
    table: pd.DataFrame,
    cache: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the highest numeric prefix per (pair key, arm). Log the rest."""
    if table is None or not len(table):
        return pd.DataFrame() if table is None else table.copy(), pd.DataFrame()
    work = table.copy()
    work["_arm"] = [arm_of_row(row) for _, row in work.iterrows()]
    work["_prefix"] = [numeric_prefix(str(row["config_id"])) for _, row in work.iterrows()]
    log_rows: list[dict[str, Any]] = []
    keep_idx: list[Any] = []
    group_cols = list(PAIR_COLUMNS) + ["source_tree", "_arm"]
    for _key, grp in work.groupby(group_cols, dropna=False, sort=False):
        if len(grp) == 1:
            keep_idx.append(grp.index[0])
            continue
        if len(grp) >= 3:
            names = [str(x) for x in grp["config_id"].tolist()]
            raise DuplicateJobsError(
                f"three or more jobs under one key {_key}: {names}"
            )
        a = grp.iloc[0]
        b = grp.iloc[1]
        pa, pb = int(a["_prefix"]), int(b["_prefix"])
        if pa == pb:
            raise DuplicateJobsError(
                f"two jobs with equal prefix under key {_key}: "
                f"{a['config_id']} and {b['config_id']}"
            )
        kept, dropped = (a, b) if pa > pb else (b, a)
        cmp = compare_job_predictions(str(kept["path"]), str(dropped["path"]), cache)
        if not cmp["trial_ids_equal"]:
            raise DuplicateJobsError(
                f"trial ids differ: {kept['config_id']} vs {dropped['config_id']}"
            )
        delta = float(cmp["delta_fold_r2"])
        if not math.isfinite(delta):
            raise DuplicateJobsError(
                f"fold R-squared not finite: {kept['config_id']} vs {dropped['config_id']}"
            )
        if abs(delta) > DUPLICATE_R2_TOL:
            raise DuplicateJobsError(
                f"fold R-squared differ by more than {DUPLICATE_R2_TOL}: "
                f"{kept['config_id']} vs {dropped['config_id']} delta={delta}"
            )
        keep_idx.append(kept.name)
        log_rows.append(
            {
                "protocol": str(kept["protocol"]),
                "fold_identity": str(kept["fold_identity"]),
                "model": str(kept["model"]),
                "objective": str(kept["objective"]),
                "arm": str(kept["_arm"]),
                "kept_job": str(kept["config_id"]),
                "kept_prefix": int(kept["_prefix"]),
                "dropped_job": str(dropped["config_id"]),
                "dropped_prefix": int(dropped["_prefix"]),
                "rule": DEDUPE_RULE,
                "n_common_trials": cmp["n_common_trials"],
                "n_bins": cmp["n_bins"],
                "n_bins_differing": cmp["n_bins_differing"],
                "max_abs_prediction_difference": cmp["max_abs_prediction_difference"],
                "delta_fold_r2": delta,
                "prediction_dtype": cmp["prediction_dtype"],
            }
        )
    kept_table = work.loc[keep_idx].drop(columns=["_arm", "_prefix"], errors="ignore")
    return kept_table, pd.DataFrame(log_rows)


def iter_variant_pairs(
    table: pd.DataFrame, variant_a: str, variant_b: str
) -> list[tuple[pd.Series, pd.Series]]:
    """One pair per pair key. Duplicates remaining in `table` raise."""
    left = table[
        (table["input_variant"].astype(str) == variant_a)
        & (table["model"].astype(str) != "mean")
    ]
    right = table[
        (table["input_variant"].astype(str) == variant_b)
        & (table["model"].astype(str) != "mean")
    ]
    pairs: list[tuple[pd.Series, pd.Series]] = []
    if left.empty or right.empty:
        return pairs
    lookup: dict[tuple[str, ...], pd.Series] = {}
    for _, row in right.iterrows():
        key = pair_key_of(row)
        if key in lookup:
            raise DuplicateJobsError(
                f"duplicate {variant_b} jobs under key {key}: "
                f"{lookup[key]['config_id']} and {row['config_id']}"
            )
        lookup[key] = row
    seen_left: dict[tuple[str, ...], pd.Series] = {}
    for _, row in left.iterrows():
        key = pair_key_of(row)
        if key in seen_left:
            raise DuplicateJobsError(
                f"duplicate {variant_a} jobs under key {key}: "
                f"{seen_left[key]['config_id']} and {row['config_id']}"
            )
        seen_left[key] = row
        hit = lookup.get(key)
        if hit is not None:
            pairs.append((row, hit))
    return pairs


def _default_spike_counts(table: pd.DataFrame) -> pd.DataFrame:
    spikes = table[table["input"].astype(str) == "spikes"]
    rows = []
    for (proto, tree, src), part in spikes.groupby(
        [spikes["protocol"].astype(str), spikes["source_tree"], spikes["input_source"].astype(str)]
    ):
        rows.append(
            {
                "protocol": proto,
                "source_tree": tree,
                "input_source": src,
                "n": int(len(part)),
            }
        )
    return pd.DataFrame(rows)


def peri_onset_curve_diff(
    a: pd.DataFrame,
    b: pd.DataFrame,
    *,
    n_bins: int = N_CURVE,
    binsize: float = BINSIZE,
) -> tuple[np.ndarray, list[str]]:
    """Per-mouse mean paired squared-error difference on a peri-onset window."""
    ids = sorted(set(a["trial_id"].astype(str)) & set(b["trial_id"].astype(str)))
    half = n_bins // 2
    by_mouse: dict[str, list[np.ndarray]] = defaultdict(list)
    aa = a.set_index("trial_id")
    bb = b.set_index("trial_id")
    for tid in ids:
        ra, rb = aa.loc[tid], bb.loc[tid]
        onset = ra["onset_true"]
        if not np.isfinite(onset):
            continue
        center = int(round(float(onset) / binsize))
        ya = np.asarray(ra["y_true"], dtype=np.float64).reshape(-1)
        pa = np.asarray(ra["y_pred"], dtype=np.float64).reshape(-1)
        yb = np.asarray(rb["y_true"], dtype=np.float64).reshape(-1)
        pb = np.asarray(rb["y_pred"], dtype=np.float64).reshape(-1)
        diff = np.full(n_bins, np.nan, dtype=np.float64)
        for k, rel in enumerate(range(-half, -half + n_bins)):
            i = center + rel
            if 0 <= i < min(ya.size, pa.size, yb.size, pb.size):
                if np.isfinite([ya[i], pa[i], yb[i], pb[i]]).all():
                    diff[k] = (ya[i] - pa[i]) ** 2 - (yb[i] - pb[i]) ** 2
        by_mouse[str(ra["mouse"])].append(diff)
    mice = sorted(by_mouse)
    curves = []
    kept = []
    for mouse in mice:
        stack = np.vstack(by_mouse[mouse])
        n_per_bin = np.sum(np.isfinite(stack), axis=0)
        mean = np.nanmean(stack, axis=0)
        mean[n_per_bin < 3] = np.nan
        curves.append(mean)
        kept.append(mouse)
    if not curves:
        return np.zeros((0, n_bins)), []
    return np.vstack(curves), kept


def _headline_from_pairs(
    pairs: list[tuple[pd.Series, pd.Series]],
    cache: dict[str, pd.DataFrame],
    eligible_n: dict[str, int],
    rng: np.random.Generator,
    n_boot: int,
    default_counts: pd.DataFrame,
    label_a: str,
    label_b: str,
    comparison: str,
    mean_map: dict[tuple[str, str, str, str], pd.Series] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Score pairs grouped by protocol × model × objective × source_tree."""
    groups: dict[tuple[str, str, str, str], list[tuple[pd.Series, pd.Series]]] = defaultdict(list)
    for a, b in pairs:
        key = (
            str(a["protocol"]),
            str(a["model"]),
            str(a["objective"]),
            str(a["source_tree"]),
        )
        groups[key].append((a, b))
    headlines: list[dict[str, Any]] = []
    per_mouse_rows: list[dict[str, Any]] = []
    for (proto, model, objective, tree), group in sorted(groups.items()):
        dropped = 0
        n_pairs = 0
        n_trials = 0
        sse_a_tot = sse_b_tot = sst_tot = tmpl_tot = 0.0
        fold_records_sst: list[dict[str, Any]] = []
        fold_records_tmpl: list[dict[str, Any]] = []
        mouse_n: dict[str, int] = defaultdict(int)
        d_sst: list[float] = []
        s_sst: list[float] = []
        d_tmpl: list[float] = []
        s_tmpl: list[float] = []
        g_sst: list[str] = []
        g_tmpl: list[str] = []
        for ra, rb in group:
            n_pairs += 1
            pack_a = load_pack_cached(str(ra["path"]), cache)
            pack_b = load_pack_cached(str(rb["path"]), cache)
            tmpl_pack = None
            if mean_map is not None:
                tmpl_row = mean_map.get(
                    (
                        str(ra["protocol"]),
                        str(ra["fold_identity"]),
                        str(ra["objective"]),
                        str(ra.get("source_tree") or ""),
                    )
                )
                if tmpl_row is not None:
                    tmpl_pack = load_pack_cached(str(tmpl_row["path"]), cache)
            scored = _intersect_score(pack_a, pack_b, template=tmpl_pack)
            dropped += int(scored["dropped"])
            n_trials += int(scored["n_trials"])
            for mouse, rec in scored["mice"].items():
                fold_records_sst.append(
                    {
                        "mouse": mouse,
                        "session": rec.get("session") or "",
                        "num": rec["sse_a"] - rec["sse_b"],
                        "den": rec["sst"],
                    }
                )
                mouse_n[mouse] += int(rec["n_trials"])
                sse_a_tot += rec["sse_a"]
                sse_b_tot += rec["sse_b"]
                sst_tot += rec["sst"]
            for tr in scored["trials"]:
                d_sst.append(tr["sse_a"] - tr["sse_b"])
                s_sst.append(tr["sst"])
                g_sst.append(str(tr["mouse"]))
                if math.isfinite(tr.get("sse_tmpl", float("nan"))) and tr.get("sse_tmpl"):
                    d_tmpl.append(tr["sse_a"] - tr["sse_b"])
                    s_tmpl.append(tr["sse_tmpl"])
                    g_tmpl.append(str(tr["mouse"]))
                    fold_records_tmpl.append(
                        {
                            "mouse": str(tr["mouse"]),
                            "session": str(tr["session"]),
                            "num": tr["sse_a"] - tr["sse_b"],
                            "den": tr["sse_tmpl"],
                        }
                    )
                    tmpl_tot += tr["sse_tmpl"]
        skills_map = pool_mouse_skill(fold_records_sst)
        for mouse, skill in skills_map.items():
            elig = eligible_n.get(mouse, 0)
            per_mouse_rows.append(
                {
                    "protocol": proto,
                    "model": model,
                    "objective": objective,
                    "source_tree": tree,
                    "mouse": mouse,
                    "comparison": comparison,
                    "input_variant_a": label_a,
                    "input_variant_b": label_b,
                    "delta_r2_fold_sst": skill,
                    "n_trials_scored": mouse_n[mouse],
                    "n_eligible": elig,
                    "coverage": (mouse_n[mouse] / elig) if elig else float("nan"),
                    "denominator": "fold_heldout_bin_mean_sst",
                }
            )
        skills_arr = np.array(list(skills_map.values()), dtype=np.float64)
        interval = mouse_mean_interval(skills_arr, rng, n_boot=n_boot)
        pooled = (sse_a_tot - sse_b_tot) / sst_tot if sst_tot > 0 else float("nan")
        b4 = headline_interval_columns(
            skills_arr,
            np.asarray(d_sst, dtype=np.float64),
            np.asarray(s_sst, dtype=np.float64),
            np.asarray(g_sst),
            rng,
            n_boot=n_boot,
        )
        def_n = (
            int(
                default_counts.loc[
                    (default_counts["protocol"] == proto)
                    & (default_counts["source_tree"] == tree)
                    & (default_counts["input_source"] == SOURCE_DEFAULT_SPIKES),
                    "n",
                ].sum()
            )
            if len(default_counts)
            else 0
        )
        expl_n = (
            int(
                default_counts.loc[
                    (default_counts["protocol"] == proto)
                    & (default_counts["source_tree"] == tree)
                    & (default_counts["input_source"] != SOURCE_DEFAULT_SPIKES),
                    "n",
                ].sum()
            )
            if len(default_counts)
            else 0
        )
        headlines.append(
            {
                "protocol": proto,
                "model": model,
                "objective": objective,
                "source_tree": tree,
                "input_variant_a": label_a,
                "input_variant_b": label_b,
                "comparison": comparison,
                "denominator": "fold_heldout_bin_mean_sst",
                "n_mice": b4["n_mice"],
                "n_pairs": n_pairs,
                "n_trials_scored": n_trials,
                "n_dropped_trials": dropped,
                "coverage_note": "n_trials_scored over eligible trials is in the per-mouse rows",
                "equal_mouse_mean": interval["estimate"],
                "pooled_ratio": pooled,
                "mouse_ci_low": interval["ci_low"],
                "mouse_ci_high": interval["ci_high"],
                "t_ci_low": interval.get("t_ci_low"),
                "t_ci_high": interval.get("t_ci_high"),
                "trial_ci_low": b4["trial_low"],
                "trial_ci_high": b4["trial_high"],
                "width_ratio_mouse_over_trial": b4["width_ratio_mouse_to_trial"],
                "interval_method": interval.get("interval_method"),
                "n_boot": n_boot,
                "n_default_spikes_protocol_tree": def_n,
                "n_explicit_protocol_tree": expl_n,
                "spike_rows_not_called_explicitly_spike_only": def_n > 0,
                **b4,
            }
        )
        if fold_records_tmpl:
            tmpl_skills = pool_mouse_skill(fold_records_tmpl)
            tmpl_arr = np.array(list(tmpl_skills.values()), dtype=np.float64)
            tmpl_int = mouse_mean_interval(tmpl_arr, rng, n_boot=n_boot)
            tmpl_pooled = (sse_a_tot - sse_b_tot) / tmpl_tot if tmpl_tot > 0 else float("nan")
            tmpl_b4 = headline_interval_columns(
                tmpl_arr,
                np.asarray(d_tmpl, dtype=np.float64),
                np.asarray(s_tmpl, dtype=np.float64),
                np.asarray(g_tmpl),
                rng,
                n_boot=n_boot,
            )
            for mouse, skill in tmpl_skills.items():
                elig = eligible_n.get(mouse, 0)
                per_mouse_rows.append(
                    {
                        "protocol": proto,
                        "model": model,
                        "objective": objective,
                        "source_tree": tree,
                        "mouse": mouse,
                        "comparison": comparison,
                        "input_variant_a": label_a,
                        "input_variant_b": label_b,
                        "delta_r2_fold_sst": skill,
                        "n_trials_scored": mouse_n[mouse],
                        "n_eligible": elig,
                        "coverage": (mouse_n[mouse] / elig) if elig else float("nan"),
                        "denominator": "train_mean_template_sse",
                    }
                )
            headlines.append(
                {
                    "protocol": proto,
                    "model": model,
                    "objective": objective,
                    "source_tree": tree,
                    "input_variant_a": label_a,
                    "input_variant_b": label_b,
                    "comparison": comparison,
                    "denominator": "train_mean_template_sse",
                    "n_mice": tmpl_b4["n_mice"],
                    "n_pairs": n_pairs,
                    "n_trials_scored": n_trials,
                    "n_dropped_trials": dropped,
                    "coverage_note": "n_trials_scored over eligible trials is in the per-mouse rows",
                    "equal_mouse_mean": tmpl_int["estimate"],
                    "pooled_ratio": tmpl_pooled,
                    "mouse_ci_low": tmpl_int["ci_low"],
                    "mouse_ci_high": tmpl_int["ci_high"],
                    "t_ci_low": tmpl_int.get("t_ci_low"),
                    "t_ci_high": tmpl_int.get("t_ci_high"),
                    "trial_ci_low": tmpl_b4["trial_low"],
                    "trial_ci_high": tmpl_b4["trial_high"],
                    "width_ratio_mouse_over_trial": tmpl_b4["width_ratio_mouse_to_trial"],
                    "interval_method": tmpl_int.get("interval_method"),
                    "n_boot": n_boot,
                    "n_default_spikes_protocol_tree": def_n,
                    "n_explicit_protocol_tree": expl_n,
                    "spike_rows_not_called_explicitly_spike_only": def_n > 0,
                    **tmpl_b4,
                }
            )
    return headlines, per_mouse_rows


def _mean_partner_map(table: pd.DataFrame) -> dict[tuple[str, str, str, str], pd.Series]:
    means = table[
        (table["baseline_kind"].astype(str) == BASELINE_TRAIN_MEAN)
        | (table["model"].astype(str) == "mean")
    ]
    out: dict[tuple[str, str, str, str], pd.Series] = {}
    for _, row in means.iterrows():
        key = (
            str(row["protocol"]),
            str(row["fold_identity"]),
            str(row["objective"]),
            str(row.get("source_tree") or ""),
        )
        if key in out:
            raise DuplicateJobsError(
                f"duplicate model=mean jobs under key {key}: "
                f"{out[key]['config_id']} and {row['config_id']}"
            )
        out[key] = row
    return out


def _lookup_by_key(table: pd.DataFrame, variant: str) -> dict[tuple[str, ...], pd.Series]:
    sub = table[table["input_variant"].astype(str) == variant]
    out: dict[tuple[str, ...], pd.Series] = {}
    for _, row in sub.iterrows():
        key = pair_key_of(row)
        if key in out:
            raise DuplicateJobsError(
                f"duplicate {variant} jobs under key {key}: "
                f"{out[key]['config_id']} and {row['config_id']}"
            )
        out[key] = row
    return out


def _count_pairs_including_duplicates(
    table: pd.DataFrame, variant_a: str, variant_b: str
) -> tuple[dict[str, int], dict[str, int]]:
    """Pair instances (left jobs with a right-key match) and distinct fold identities."""
    left = table[
        (table["input_variant"].astype(str) == variant_a)
        & (table["model"].astype(str) != "mean")
    ]
    right_keys = {
        pair_key_of(row)
        for _, row in table[
            (table["input_variant"].astype(str) == variant_b)
            & (table["model"].astype(str) != "mean")
        ].iterrows()
    }
    n_pairs: dict[str, int] = defaultdict(int)
    n_ids: dict[str, set[str]] = defaultdict(set)
    for _, row in left.iterrows():
        if pair_key_of(row) in right_keys:
            proto = str(row["protocol"]).upper()
            n_pairs[proto] += 1
            n_ids[proto].add(str(row["fold_identity"]))
    return dict(n_pairs), {k: len(v) for k, v in n_ids.items()}


def _trial_map(
    jobs: pd.DataFrame,
    cache: dict[str, pd.DataFrame],
    *,
    arm: str = "job",
) -> dict[str, tuple[pd.Series, pd.Series]]:
    mapping: dict[str, tuple[pd.Series, pd.Series]] = {}
    for _, row in jobs.iterrows():
        pack = load_pack_cached(str(row["path"]), cache)
        for _, rec in pack.iterrows():
            tid = str(rec["trial_id"])
            if tid in mapping:
                other = mapping[tid][0]
                raise DuplicateJobsError(
                    f"two kept {arm} jobs hold trial {tid}: "
                    f"{other['config_id']} and {row['config_id']}"
                )
            mapping[tid] = (row, rec)
    return mapping


def cross_fold_matched_score(
    spike_jobs: pd.DataFrame,
    fused_jobs: pd.DataFrame,
    cache: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Score trials held out under both arms in any fold (not necessarily the same)."""
    smap = _trial_map(spike_jobs, cache, arm="spike")
    fmap = _trial_map(fused_jobs, cache, arm="fused")
    common = sorted(set(smap) & set(fmap))
    if not common:
        return {
            "n_trials": 0,
            "n_spike_union": len(smap),
            "n_fused_union": len(fmap),
            "pooled_ratio": float("nan"),
            "equal_mouse_mean": float("nan"),
            "note": "no common trial ids",
        }
    y_parts: list[np.ndarray] = []
    p_s_parts: list[np.ndarray] = []
    p_f_parts: list[np.ndarray] = []
    mouse_of: list[str] = []
    for tid in common:
        _srow, srec = smap[tid]
        _frow, frec = fmap[tid]
        ys, ps = _trial_yp(srec)
        yf, pf = _trial_yp(frec)
        n = min(ys.size, ps.size, yf.size, pf.size)
        if n == 0:
            continue
        y_parts.append(ys[:n])
        p_s_parts.append(ps[:n])
        p_f_parts.append(pf[:n])
        mouse_of.append(str(srec["mouse"]))
    if not y_parts:
        return {
            "n_trials": 0,
            "n_spike_union": len(smap),
            "n_fused_union": len(fmap),
            "pooled_ratio": float("nan"),
            "equal_mouse_mean": float("nan"),
            "note": "common trials had no bins",
        }
    y_all = np.concatenate(y_parts)
    ybar = float(y_all[np.isfinite(y_all)].mean()) if y_all.size else float("nan")
    recs: list[dict[str, Any]] = []
    sse_s = sse_f = sst = 0.0
    for y, ps, pf, mouse in zip(y_parts, p_s_parts, p_f_parts, mouse_of, strict=True):
        sa, st, _, _ = sse_sst(y, ps, ybar=ybar)
        sb, _, _, _ = sse_sst(y, pf, ybar=ybar)
        sse_s += sa
        sse_f += sb
        sst += st
        recs.append({"mouse": mouse, "num": sa - sb, "den": st, "session": ""})
    skills = pool_mouse_skill(recs)
    arr = np.array(list(skills.values()), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return {
        "n_trials": int(len(y_parts)),
        "n_spike_union": int(len(smap)),
        "n_fused_union": int(len(fmap)),
        "pooled_ratio": (sse_s - sse_f) / sst if sst > 0 else float("nan"),
        "equal_mouse_mean": float(arr.mean()) if arr.size else float("nan"),
        "n_mice": int(arr.size),
        "note": (
            "not a paired comparison: spike and fused predictions may come from "
            "different training sets; SST about the mean of the whole matched set; "
            "no p-value and no mouse-level inference"
        ),
    }


def cross_fold_matched_from_table(
    table: pd.DataFrame,
    cache: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """One block per decoder from kept mse-trace LTO jobs only."""
    work = table[
        (table["protocol"].astype(str).str.upper() == "LTO")
        & (table["source_tree"].astype(str) == "ExperimentsClean")
        & mse_trace_mask(table)
    ]
    blocks: list[dict[str, Any]] = []
    for label, model in DECODER_LABELS.items():
        spikes = work[
            (work["model"].astype(str) == model)
            & (work["input_variant"].astype(str) == "spikes")
        ]
        fused = work[
            (work["model"].astype(str) == model)
            & (work["input_variant"].astype(str) == _FUSED_VARIANT)
        ]
        xf = cross_fold_matched_score(spikes, fused, cache)
        xf["decoder"] = label
        xf["model"] = model
        if int(xf.get("n_trials") or 0) != 5239:
            xf["why_not_5239"] = (
                f"cross_fold_matched n_trials={xf['n_trials']} "
                f"(spike union {xf['n_spike_union']}, fused union {xf['n_fused_union']}) "
                "from kept mse-trace jobs after B1"
            )
        blocks.append(xf)
    return {"blocks": blocks}


def fig5_fold_level_table(
    table: pd.DataFrame,
    cache: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """One kept mse-trace job per fold identity, decoder and input; own bins."""
    work = table[
        (table["source_tree"].astype(str) == "ExperimentsClean")
        & table["protocol"].astype(str).str.upper().isin({"LTO", "LSO", "LMO"})
        & mse_trace_mask(table)
    ]
    neural = work[work["model"].astype(str).isin(_NEURAL_MODELS)]
    mean_map = _mean_partner_map(work)
    selected: dict[tuple[str, str, str, str], float] = {}
    pairs = iter_variant_pairs(neural, "spikes", _FUSED_VARIANT)
    for ra, _rb in pairs:
        proto = str(ra["protocol"]).upper()
        model = str(ra["model"])
        fid = str(ra["fold_identity"])
        key_s = (proto, model, "spikes", fid)
        if key_s not in selected:
            selected[key_s] = fold_concat_r2(load_pack_cached(str(ra["path"]), cache))
        tmpl = mean_map.get(
            (
                str(ra["protocol"]),
                fid,
                str(ra["objective"]),
                str(ra.get("source_tree") or ""),
            )
        )
        if tmpl is not None:
            key_t = (proto, "mean", "mean", fid)
            if key_t not in selected:
                selected[key_t] = fold_concat_r2(
                    load_pack_cached(str(tmpl["path"]), cache)
                )
    for variant in ("lfp", "spike_lfp", "electrode"):
        sub = neural[neural["input_variant"].astype(str) == variant]
        for _, row in sub.iterrows():
            key = (
                str(row["protocol"]).upper(),
                str(row["model"]),
                variant,
                str(row["fold_identity"]),
            )
            if key in selected:
                continue
            selected[key] = fold_concat_r2(load_pack_cached(str(row["path"]), cache))
    if not selected:
        return pd.DataFrame(
            columns=["protocol", "decoder", "input", "mean", "se", "n_folds"]
        )
    fr = pd.DataFrame(
        [
            {
                "protocol": proto,
                "decoder": decoder,
                "input": inp,
                "fold_identity": fid,
                "r2": r2,
            }
            for (proto, decoder, inp, fid), r2 in selected.items()
        ]
    )
    summ = []
    for keys, part in fr.groupby(["protocol", "decoder", "input"], sort=True):
        vals = pd.to_numeric(part["r2"], errors="coerce").to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        n = int(part["fold_identity"].nunique())
        mean = float(vals.mean()) if vals.size else float("nan")
        se = (
            float(vals.std(ddof=1) / math.sqrt(n))
            if n > 1 and vals.size > 1
            else float("nan")
        )
        summ.append(
            {
                "protocol": keys[0],
                "decoder": keys[1],
                "input": keys[2],
                "mean": mean,
                "se": se,
                "n_folds": n,
            }
        )
    return pd.DataFrame(summ)


def fig5_fold_spike_jobs_for_identity(
    table: pd.DataFrame,
    cache: dict[str, pd.DataFrame],
    *,
    protocol: str = "LMO",
    fold_identity: str = "PL033",
    model: str = "attn_a1_gru",
) -> pd.DataFrame:
    """Old fig5_fold_level averaged these spike jobs; B10 uses the mse-trace row."""
    spikes = table[
        (table["protocol"].astype(str).str.upper() == protocol.upper())
        & (table["fold_identity"].astype(str) == fold_identity)
        & (table["model"].astype(str) == model)
        & (table["input_variant"].astype(str) == "spikes")
        & (table["source_tree"].astype(str) == "ExperimentsClean")
    ]
    rows = []
    kept_cfg = ""
    neural = table[
        (table["source_tree"].astype(str) == "ExperimentsClean")
        & mse_trace_mask(table)
        & (table["model"].astype(str) == model)
    ]
    for ra, _rb in iter_variant_pairs(neural, "spikes", _FUSED_VARIANT):
        if (
            str(ra["protocol"]).upper() == protocol.upper()
            and str(ra["fold_identity"]) == fold_identity
        ):
            kept_cfg = str(ra["config_id"])
            break
    for _, row in spikes.iterrows():
        pack = load_pack_cached(str(row["path"]), cache)
        rows.append(
            {
                "config_id": str(row["config_id"]),
                "objective": str(row.get("objective") or ""),
                "loss_variant": str(row.get("loss_variant") or ""),
                "fold_concat_r2": fold_concat_r2(pack),
                "used_by_b10": str(row["config_id"]) == kept_cfg,
            }
        )
    return pd.DataFrame(rows)


def _window_slice(
    y: np.ndarray,
    p: np.ndarray,
    onset_s: float,
    binsize: float,
    t_lo: float = -0.1,
    t_hi: float = 0.4,
) -> tuple[np.ndarray, np.ndarray] | None:
    n = min(y.size, p.size)
    if n == 0 or not np.isfinite(onset_s):
        return None
    if onset_s + t_lo < 0 or onset_s + t_hi > n * binsize:
        return None
    t_right = (np.arange(n) + 1) * binsize
    mask = (t_right > onset_s + t_lo + 1e-12) & (t_right <= onset_s + t_hi + 1e-12)
    if not mask.any():
        return None
    return y[mask], p[mask]


def power_endpoint_row(
    endpoint: str,
    unit: str,
    values: np.ndarray,
    *,
    tau: float | None = None,
    se_mouse: float | None = None,
) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    sd = float(np.std(arr, ddof=1)) if n > 1 else float("nan")
    tau_use = float(tau) if tau is not None and math.isfinite(tau) else sd
    se_use = float(se_mouse) if se_mouse is not None and math.isfinite(se_mouse) else 0.0
    sd_use = sd_mouse(tau_use, se_use) if math.isfinite(tau_use) else sd
    row: dict[str, Any] = {
        "endpoint": endpoint,
        "unit": unit,
        "n_mice": n,
        "sd": sd_use,
        "tau": tau_use,
        "se_mouse": se_use,
    }
    for m in (12, 20, 32):
        row[f"mde_{m}"] = mde(sd_use, m) if math.isfinite(sd_use) and sd_use > 0 else float("nan")
    for delta in (0.02, 0.05, 0.10):
        row[f"mice_needed_{delta}"] = (
            mice_needed(delta, tau_use, se_use) if math.isfinite(tau_use) else float("nan")
        )
    for margin in (0.02, 0.05, 0.10):
        for m in (12, 20, 32):
            row[f"tost_power_{margin}_{m}"] = (
                tost_power(margin, sd_use, m) if math.isfinite(sd_use) and sd_use > 0 else float("nan")
            )
    return row


def _block5_rank(gains: dict[str, float]) -> tuple[int | None, float]:
    ordered = sorted(
        gains.items(),
        key=lambda kv: -kv[1] if np.isfinite(kv[1]) else -np.inf,
    )
    rank5 = None
    gain5 = float("nan")
    for i, (fold, g) in enumerate(ordered, start=1):
        fl = str(fold).lower()
        if fl in {"5", "lto05", "lto5"} or fl.endswith("05") or str(fold) == "5":
            rank5 = i
            gain5 = g
            break
    if rank5 is None:
        for i, (fold, g) in enumerate(ordered, start=1):
            if "5" in str(fold):
                rank5 = i
                gain5 = g
                break
    return rank5, gain5


def _fold_gain(ra: pd.Series, rb: pd.Series, cache: dict[str, pd.DataFrame]) -> float:
    scored = _intersect_score(
        load_pack_cached(str(ra["path"]), cache),
        load_pack_cached(str(rb["path"]), cache),
    )
    sse_a = sse_b = sst = 0.0
    for rec in scored["mice"].values():
        sse_a += rec["sse_a"]
        sse_b += rec["sse_b"]
        sst += rec["sst"]
    return (sse_a - sse_b) / sst if sst > 0 else float("nan")


def _scored_gain(scored: dict[str, Any]) -> tuple[float, int]:
    sse_a = sse_b = sst = 0.0
    for rec in scored["mice"].values():
        sse_a += rec["sse_a"]
        sse_b += rec["sse_b"]
        sst += rec["sst"]
    n = int(scored.get("n_trials") or 0)
    gain = (sse_a - sse_b) / sst if sst > 0 else float("nan")
    return gain, n


def _lto_fold_gain_columns(by_fold: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for i in range(20):
        fid = f"lto{i:02d}"
        if fid in by_fold:
            out[f"gain_{fid}"] = by_fold[fid]
        elif str(i) in by_fold:
            out[f"gain_{fid}"] = by_fold[str(i)]
        else:
            out[f"gain_{fid}"] = float("nan")
    return out


def selection_audit_lto(
    table: pd.DataFrame,
    cache: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    models = {
        "gru": "attn_a1_gru",
        "transformer": "attn_a1_transformer",
        "anatomy": "attn_anat_transformer",
    }
    rows: list[dict[str, Any]] = []
    ec = table[
        (table["protocol"].astype(str).str.upper() == "LTO")
        & (table["source_tree"].astype(str) == "ExperimentsClean")
    ]
    for label, model in models.items():
        sub = ec[ec["model"].astype(str) == model]
        pairs = iter_variant_pairs(sub, "spikes", _FUSED_VARIANT)
        by_fold: dict[str, float] = {}
        for ra, rb in pairs:
            if str(ra.get("loss_variant") or "mse") == "huber_move":
                continue
            if str(ra["objective"]) not in {"trace", "mixed", "mse"}:
                continue
            fold = str(ra["fold_identity"] or ra["fold"])
            by_fold[fold] = _fold_gain(ra, rb, cache)
        rank5, gain5 = _block5_rank(by_fold)
        vals = np.array(list(by_fold.values()), dtype=np.float64)
        n_pos = int(np.sum(vals > 0)) if vals.size else 0
        fold_cols = _lto_fold_gain_columns(by_fold)
        sd = float(np.nanstd(vals, ddof=1)) if vals.size > 1 else float("nan")
        minimum = float(np.nanmin(vals)) if vals.size else float("nan")
        maximum = float(np.nanmax(vals)) if vals.size else float("nan")
        summary = _selection_summary(label, model, by_fold, rank5, gain5, vals)
        summary["source_tree"] = "ExperimentsClean"
        summary["fusion_type"] = "naive_fusion"
        summary["n_positive_blocks"] = n_pos
        summary["review_selected"] = False
        summary["sd"] = sd
        summary["minimum"] = minimum
        summary["maximum"] = maximum
        summary.update(fold_cols)
        rows.append(summary)
        for fold, gain in by_fold.items():
            block = _selection_block(label, model, fold, gain, len(by_fold), rank5)
            block["source_tree"] = "ExperimentsClean"
            block["fusion_type"] = "naive_fusion"
            block["n_positive_blocks"] = n_pos
            block["review_selected"] = False
            block["sd"] = sd
            block["minimum"] = minimum
            block["maximum"] = maximum
            block.update(fold_cols)
            rows.append(block)
    ec_lto05_spike = ec[
        (ec["input_variant"].astype(str) == "spikes")
        & (ec["fold_identity"].astype(str).str.lower().isin({"lto05", "5", "lto5"}))
        & (ec["model"].astype(str) == "attn_a1_gru")
        & mse_trace_mask(ec)
    ]
    lto05_spike_pack = None
    if len(ec_lto05_spike):
        lto05_spike_pack = load_pack_cached(str(ec_lto05_spike.iloc[0]["path"]), cache)
        ec_lto05_ids = set(lto05_spike_pack["trial_id"].astype(str))
    else:
        ec_lto05_ids = set()
    lf = table[
        (table["source_tree"].astype(str) == "LFPFuse")
        & (table["protocol"].astype(str).str.upper() == "LTO")
        & (
            table["fold_identity"].astype(str).str.lower().isin({"lto05", "5", "lto5"})
            | (table["fold"].astype(str) == "5")
        )
    ]
    own_gains: list[float] = []
    shared_gains: list[float] = []
    for cfg in LFPFUSE_CONFIGS:
        sub = lf.copy()
        if not len(sub):
            continue
        sub["_cfg"] = [lfpfuse_config_name(row) for _, row in sub.iterrows()]
        part = sub[sub["_cfg"] == cfg]
        spikes = part[part["input_variant"].astype(str) == "spikes"]
        fused = part[part["input_variant"].astype(str) == _FUSED_VARIANT]
        if not len(spikes) or not len(fused):
            fused = part[part["input_variant"].astype(str) == "fused"]
        if not len(spikes) or not len(fused):
            continue
        ra = spikes.iloc[0]
        rb = fused.iloc[0]
        sa = load_pack_cached(str(ra["path"]), cache)
        sb = load_pack_cached(str(rb["path"]), cache)
        own_scored = _intersect_score(sa, sb)
        own_gain, n_own = _scored_gain(own_scored)
        shared_gain = float("nan")
        n_shared = 0
        if ec_lto05_ids:
            shared_ids = set(sa["trial_id"].astype(str)) & set(sb["trial_id"].astype(str)) & ec_lto05_ids
            if shared_ids:
                sa_s = sa[sa["trial_id"].astype(str).isin(shared_ids)]
                sb_s = sb[sb["trial_id"].astype(str).isin(shared_ids)]
                shared_gain, n_shared = _scored_gain(_intersect_score(sa_s, sb_s))
        selected = cfg == "hard_private"
        rows.append(
            {
                "variant": cfg,
                "configuration": cfg,
                "model": str(ra.get("model") or ""),
                "source_tree": "LFPFuse",
                "fusion_type": "encoded_fusion",
                "review_selected": bool(selected),
                "trial_set": "own",
                "gain_own": own_gain,
                "n_own": n_own,
                "gain_shared": shared_gain,
                "n_shared": n_shared,
                "block5_gain": own_gain,
            }
        )
        own_gains.append(own_gain)
        shared_gains.append(shared_gain)

    def _summary_over(vals: list[float], trial_set: str) -> dict[str, Any]:
        arr = np.asarray(vals, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        return {
            "variant": f"encoded_fusion_summary_{trial_set}",
            "configuration": f"summary_{trial_set}",
            "source_tree": "LFPFuse",
            "fusion_type": "encoded_fusion",
            "review_selected": False,
            "trial_set": trial_set,
            "gain_mean": float(np.nanmean(finite)) if finite.size else float("nan"),
            "sd": float(np.nanstd(finite, ddof=1)) if finite.size > 1 else float("nan"),
            "n_positive": int(np.sum(finite > 0)) if finite.size else 0,
            "minimum": float(np.nanmin(finite)) if finite.size else float("nan"),
            "maximum": float(np.nanmax(finite)) if finite.size else float("nan"),
            "n_configs": int(len(vals)),
        }

    if own_gains:
        rows.append(_summary_over(own_gains, "own"))
    if shared_gains:
        rows.append(_summary_over(shared_gains, "shared"))
    return pd.DataFrame(rows)


def _selection_summary(
    variant: str,
    model: str,
    gains: dict[str, float],
    rank5: int | None,
    gain5: float,
    vals: np.ndarray,
) -> dict[str, Any]:
    return {
        "variant": variant,
        "model": model,
        "n_blocks": int(len(gains)),
        "gain_mean": float(np.nanmean(vals)) if vals.size else float("nan"),
        "gain_sd": float(np.nanstd(vals, ddof=1)) if vals.size > 1 else float("nan"),
        "gain_min": float(np.nanmin(vals)) if vals.size else float("nan"),
        "gain_max": float(np.nanmax(vals)) if vals.size else float("nan"),
        "block5_rank": rank5,
        "block5_gain": gain5,
        "spread_max_minus_min": (
            float(np.nanmax(vals) - np.nanmin(vals)) if vals.size else float("nan")
        ),
    }


def _selection_block(
    variant: str,
    model: str,
    fold: str,
    gain: float,
    n_blocks: int,
    rank5: int | None,
) -> dict[str, Any]:
    return {
        "variant": variant,
        "model": model,
        "fold_identity": fold,
        "gain": gain,
        "n_blocks": n_blocks,
        "gain_mean": float("nan"),
        "gain_sd": float("nan"),
        "gain_min": float("nan"),
        "gain_max": float("nan"),
        "block5_rank": rank5,
        "block5_gain": float("nan"),
        "spread_max_minus_min": float("nan"),
    }


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "NA"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def _fmt_ok(val: Any) -> bool:
    return isinstance(val, (int, float, str, bool, np.floating, np.integer)) or val is None


def coverage_by_protocol(table: pd.DataFrame, elig: pd.DataFrame) -> pd.DataFrame:
    if elig is None or not len(elig) or not len(table) or "n_trials" not in table.columns:
        return pd.DataFrame()
    mouse_n = elig.groupby(elig["mouse_id"].astype(str)).size()
    sess_n = elig.groupby(elig["eid"].astype(str)).size()
    rows = []
    for proto in ("LMO", "LSO"):
        sub = table[table["protocol"].astype(str).str.upper() == proto]
        n_mis = 0
        n_ok = 0
        for _, row in sub.iterrows():
            try:
                n = int(row["n_trials"])
            except (TypeError, ValueError):
                continue
            if proto == "LMO":
                exp = int(mouse_n.get(_cell_str(row.get("mouse")), -1))
            else:
                exp = int(sess_n.get(_cell_str(row.get("session")), -1))
            if exp < 0:
                continue
            if n == exp:
                n_ok += 1
            else:
                n_mis += 1
        rows.append(
            {
                "protocol": proto,
                "n_files": int(len(sub)),
                "n_match_eligible": n_ok,
                "n_mismatch": n_mis,
                "n_scored": n_ok + n_mis,
            }
        )
    return pd.DataFrame(rows)


def _read_csv(out_dir: Path, name: str) -> pd.DataFrame:
    path = Path(out_dir) / name
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _read_json(out_dir: Path, name: str) -> dict[str, Any]:
    path = Path(out_dir) / name
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def write_rg0_report(out_dir: Path) -> Path:
    """Build `rg0_report.md` by reading artefacts already written in `out_dir`."""
    lines = [
        "# RG-0 mouse-level re-reporting",
        "",
        "## Decision rules (written before looking at review estimates as targets)",
        "",
        "- Positive rule: a mouse-level interval that excludes zero is a "
        "positive claim at that protocol.",
        "- Equivalence rule: TOST at the data-driven margin in `margins.json`; "
        "review 0.10 / 0.02 are placeholders.",
        "- Unit of replication: the mouse. Trial-level intervals are shown only "
        "as a width comparison.",
        "- `ar` is not a baseline. Denominators are named on every row of `headline_table.csv`.",
        "- Default-labelled spike rows are not called explicitly spike-only.",
        "",
        "Every number below is read from a file in this run directory "
        "(or from the cited `results/legacy_map/30d065d6d0e9` / census run named in those files).",
        "",
        "## Input checks",
        "",
    ]
    checks = _read_json(out_dir, "input_checks.json")
    lines.append(f"- Status file: `input_checks.json` all_ok={checks.get('all_ok')}.")
    for name, rec in (checks.get("checks") or {}).items():
        lines.append(f"- `{name}`: ok={rec.get('ok')} exit={rec.get('exit')}.")
        for path in rec.get("problems") or []:
            lines.append(f"  - {path}")
    per = _read_csv(out_dir, "per_mouse_table.csv")
    if len(per):
        n_mice = int(len(per))
        n_sess = int(per["n_sessions"].sum())
        n_tr = int(per["eligible_trials"].sum())
        top = per.sort_values("eligible_trials", ascending=False).head(3)
        share = float(top["eligible_trials"].sum() / n_tr) if n_tr else float("nan")
        lines += [
            "",
            "## Mice, sessions, trials",
            "",
            f"- Mice {n_mice}, sessions (sum of per-mouse session counts) {n_sess}, "
            f"eligible trials {n_tr} (`per_mouse_table.csv`).",
            f"- Top three mice share of eligible trials: {_fmt(share)}.",
            f"- Delayed paw-onset (>= {DELAYED_S} s sticky) trials: "
            f"{int(per['delayed_paw_onset_n'].sum())}.",
            f"- Delayed first-movement (>= {DELAYED_S} s) trials: "
            f"{int(per['delayed_first_movement_n'].sum())}.",
            "- Delayed-trial numbers use the definition named on each row; "
            "k-means 449+147 cannot be rebuilt from this repository.",
        ]
    agree = _read_csv(out_dir, "delayed_agreement.csv")
    if len(agree):
        lines += ["", "## Delayed-trial agreement (`delayed_agreement.csv`)", ""]
        if "cell" in agree.columns:
            for _, row in agree.iterrows():
                lines.append(
                    f"- `{row.get('population')}` `{row.get('cell')}`: "
                    f"n={_fmt(row.get('n'), 0)} of {_fmt(row.get('n_pop'), 0)} "
                    f"(share {_fmt(row.get('share'))})."
                )
        else:
            for _, row in agree.iterrows():
                lines.append(
                    f"- `{row.get('definition')}`: n_delayed={_fmt(row.get('n_delayed'), 0)} "
                    f"of {_fmt(row.get('n_eligible'), 0)}; both={_fmt(row.get('n_both'), 0)}."
                )
    cov = _read_csv(out_dir, "coverage_by_protocol.csv")
    if len(cov):
        lines += ["", "## File coverage vs eligible (`coverage_by_protocol.csv`)", ""]
        for _, row in cov.iterrows():
            lines.append(
                f"- {row.get('protocol')}: {_fmt(row.get('n_mismatch'), 0)} of "
                f"{_fmt(row.get('n_files'), 0)} files hold a different n_trials than "
                f"the mouse or session eligible count."
            )
    head = _read_csv(out_dir, "headline_table.csv")
    if len(head):
        lines += ["", "## Headlines (`headline_table.csv`)", ""]
        if "denominator" in head.columns:
            show = head
        else:
            show = head
        for _, row in show.head(60).iterrows():
            lines.append(
                f"- {row.get('protocol')} {row.get('model')} {row.get('objective')} "
                f"{row.get('comparison', '')}: "
                f"equal-mouse mean {_fmt(row.get('equal_mouse_mean'))} "
                f"[{_fmt(row.get('mouse_ci_low'))}, {_fmt(row.get('mouse_ci_high'))}] "
                f"pooled {_fmt(row.get('pooled_ratio'))} "
                f"width ratio {_fmt(row.get('width_ratio_mouse_over_trial'))} "
                f"n_mice={_fmt(row.get('n_mice'), 0)} "
                f"default_spikes={_fmt(row.get('n_default_spikes_protocol_tree'), 0)} "
                f"denominator=`{row.get('denominator')}`."
            )
    vc = _read_csv(out_dir, "variance_components.csv")
    if len(vc):
        row = vc.iloc[0]
        lines += [
            "",
            "## Variance components (`variance_components.csv`)",
            "",
            f"- Engine: `{row.get('engine')}`.",
            f"- var_mouse={_fmt(row.get('var_mouse'))} var_session={_fmt(row.get('var_session'))} "
            f"var_resid={_fmt(row.get('var_resid'))}.",
            f"- ICC mouse={_fmt(row.get('icc_mouse'))} ICC session={_fmt(row.get('icc_session'))}.",
            "- Tau^2 does not shrink with more trials or sessions; mice limit power.",
        ]
    margins = _read_json(out_dir, "margins.json")
    if margins:
        lines += ["", "## Margins (`margins.json`)", ""]
        lines.append(json.dumps(margins, indent=2, sort_keys=True))
    curve = _read_json(out_dir, "curve_test.json")
    if curve:
        lines += [
            "",
            "## 41-bin cluster-mass (`curve_test.json`)",
            "",
            f"- n_sig_clusters={curve.get('n_sig_clusters')} "
            f"p_max_cluster={_fmt(curve.get('p_max_cluster'))} "
            f"n_mice={_fmt(curve.get('n_mice'), 0)}.",
        ]
    sel = _read_csv(out_dir, "selection_audit.csv")
    if len(sel) and "gain_mean" in sel.columns:
        summary = sel[sel["gain_mean"].notna()] if "gain_mean" in sel.columns else sel
        lines += ["", "## Selection audit (`selection_audit.csv`)", ""]
        for _, row in summary.iterrows():
            lines.append(
                f"- {row.get('variant')} n_blocks={_fmt(row.get('n_blocks'), 0)} "
                f"gain_mean={_fmt(row.get('gain_mean'))} "
                f"block5_rank={row.get('block5_rank')} "
                f"spread={_fmt(row.get('spread_max_minus_min'))}."
            )
    wins = _read_csv(out_dir, "win_rates.csv")
    if len(wins):
        lines += ["", "## Win rates (`win_rates.csv`)", ""]
        for _, row in wins.iterrows():
            lines.append(
                f"- {row.get('protocol')} {row.get('model')} {row.get('objective')}: "
                f"{_fmt(row.get('n_win_fused'), 0)} of {_fmt(row.get('n_mice'), 0)} "
                f"(rate {_fmt(row.get('win_rate'))})."
            )
    lines += [
        "",
        "## Consistency audit",
        "",
        "See `consistency_audit.md`. Default-labelled spike rows are listed as not checkable.",
        "",
        "## Power",
        "",
        "See `power_tables.csv`. Mice limit power because tau^2 does not shrink with more "
        "trials or sessions.",
    ]
    write_run_file(out_dir, "rg0_report.md", "\n".join(lines) + "\n", reason="rg0 report")
    return Path(out_dir) / "rg0_report.md"


def run_rg0(
    *,
    config: AppConfig,
    out_dir: Path,
    rng: np.random.Generator,
    input_checks: dict[str, Any] | None = None,
    registry: Path | None = None,
    pair_checks: pd.DataFrame | None = None,
) -> dict[str, Path]:
    n_boot = _cfg_int(config, "n_boot", N_BOOT_DEFAULT)
    delayed_s = _cfg_float(config, "delayed_s", DELAYED_S)
    min_bins = _cfg_int(config, "min_bins", MIN_BINS)
    min_spear = _cfg_int(config, "min_spearman_trials", 25)
    min_bin_mice = _cfg_int(config, "min_bin_mice", 15)
    n_curve = _cfg_int(config, "n_curve_bins", N_CURVE)
    thr = _cfg_float(config, "onset_thr", ONSET_THR)
    sticky = _cfg_int(config, "sticky", STICKY)
    binsize = _cfg_float(config, "binsize_s", BINSIZE)

    empty = pd.DataFrame()
    tables: dict[str, pd.DataFrame] = {
        "per_mouse_table": empty,
        "headline_table": empty,
        "variance_components": empty,
        "power_tables": empty,
        "selection_audit": empty,
    }
    blobs: dict[str, Any] = {"input_checks": input_checks or {}, "margins": {}, "curve_test": {}}

    try:
        beh = load_behaviour()
        contra = legacy_root() / "ModelDataRightContra"
        units_path = contra / "units.parquet"
        units = pd.read_parquet(units_path) if units_path.exists() else pd.DataFrame()
        elig = _eligible(beh, min_bins=min_bins)
        elig["trial_id"] = elig["eid"].astype(str) + ":" + elig["trial_index"].astype(str)
        if "actionTime" in elig.columns:
            fm = pd.to_numeric(elig["actionTime"], errors="coerce")
        elif "firstMovement_times" in elig.columns and "stimOn_times" in elig.columns:
            fm = pd.to_numeric(elig["firstMovement_times"], errors="coerce") - pd.to_numeric(
                elig["stimOn_times"], errors="coerce"
            )
        else:
            fm = pd.Series(np.nan, index=elig.index)
        fm_vals = np.asarray(fm, dtype=np.float64)
        delayed_fm = pd.Series(
            np.isfinite(fm_vals) & (fm_vals >= delayed_s),
            index=elig["trial_id"].astype(str).to_numpy(),
        )
        sessions_dir = contra / "sessions"
        pickle_onsets = compute_pickle_onsets(
            elig, sessions_dir=sessions_dir, thr=thr, sticky=sticky, binsize=binsize
        )
        delayed_paw = pd.Series(dtype=bool)
        if len(pickle_onsets):
            onset_vals = pd.to_numeric(pickle_onsets["onset_s"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            delayed_paw = pd.Series(
                np.isfinite(onset_vals) & (onset_vals >= delayed_s),
                index=pickle_onsets["trial_id"].astype(str).to_numpy(),
            )
        tables["per_mouse_table"] = build_per_mouse_table(
            beh,
            units,
            delayed_paw,
            delayed_fm,
            min_bins=min_bins,
            revision=config.data.spike_sorting_revision,
        )
        elig_n = {
            str(r["mouse"]): int(r["eligible_trials"])
            for _, r in tables["per_mouse_table"].iterrows()
        }
        agree_ids = sorted(set(elig["trial_id"].astype(str)))
    except FileNotFoundError:
        elig_n = {}
        pickle_onsets = pd.DataFrame()
        elig = pd.DataFrame()
        units = pd.DataFrame()
        delayed_paw = pd.Series(dtype=bool)
        delayed_fm = pd.Series(dtype=bool)
        agree_ids = []

    try:
        raw = load_registry(registry)
    except FileNotFoundError:
        raw = pd.DataFrame()

    cache: dict[str, pd.DataFrame] = {}
    headlines: list[dict[str, Any]] = []
    per_rows: list[dict[str, Any]] = []
    unpaired: list[str] = []
    d_onset: list[float] = []
    d_mouse: list[str] = []
    d_sess: list[str] = []
    d_delayed: list[float] = []
    fig5_rows: list[dict[str, Any]] = []
    fold_gain_rows: list[dict[str, Any]] = []
    window_recs: list[dict[str, Any]] = []

    needed = {"protocol", "input_variant", "model", "config_id", "path"}
    if len(raw) and not needed.issubset(set(raw.columns)):
        raw = pd.DataFrame()
    if pair_checks is not None:
        write_run_file(
            out_dir,
            "pair_checks.csv",
            pair_checks.to_csv(index=False),
            reason="B16 target-effect check of every pair",
        )
    if len(raw):
        table_raw = enrich_registry(raw)
        pairs_before, ids_before = _count_pairs_including_duplicates(
            table_raw, "spikes", _FUSED_VARIANT
        )
        kept, dedupe_log = dedupe_jobs(table_raw, cache)
        if len(dedupe_log):
            write_run_file(
                out_dir,
                "dedupe_log.csv",
                dedupe_log.to_csv(index=False),
                reason="duplicate jobs dropped by highest numeric prefix",
            )
        else:
            write_run_file(
                out_dir,
                "dedupe_log.csv",
                pd.DataFrame(
                    columns=[
                        "protocol",
                        "fold_identity",
                        "model",
                        "objective",
                        "arm",
                        "kept_job",
                        "kept_prefix",
                        "dropped_job",
                        "dropped_prefix",
                        "rule",
                        "n_common_trials",
                        "n_bins",
                        "n_bins_differing",
                        "max_abs_prediction_difference",
                        "delta_fold_r2",
                        "prediction_dtype",
                    ]
                ).to_csv(index=False),
                reason="duplicate jobs dropped by highest numeric prefix",
            )
        huber_mask = kept["loss_variant"].astype(str) == "huber_move"
        huber_jobs = kept[huber_mask]
        table = kept[~huber_mask].copy()
        pairs_after, ids_after = _count_pairs_including_duplicates(
            table, "spikes", _FUSED_VARIANT
        )
        count_rows = []
        for proto in sorted(set(list(pairs_before) + list(pairs_after) + ["LTO", "LSO", "LMO"])):
            count_rows.append(
                {
                    "protocol": proto,
                    "n_pairs_before": int(pairs_before.get(proto, 0)),
                    "n_distinct_identities_before": int(ids_before.get(proto, 0)),
                    "n_pairs_after": int(pairs_after.get(proto, 0)),
                    "n_distinct_identities_after": int(ids_after.get(proto, 0)),
                }
            )
        write_run_file(
            out_dir,
            "pairs_before_after.csv",
            pd.DataFrame(count_rows).to_csv(index=False),
            reason="pair counts before and after highest-prefix dedupe",
        )
        default_counts = _default_spike_counts(kept)
        write_run_file(
            out_dir,
            "default_spikes_counts.csv",
            default_counts.to_csv(index=False),
            reason="default-labelled spike rows by protocol and tree",
        )
        cov = coverage_by_protocol(kept, elig)
        if len(cov):
            write_run_file(
                out_dir,
                "coverage_by_protocol.csv",
                cov.to_csv(index=False),
                reason="registry n_trials vs mouse/session eligible counts",
            )
        lfp_lookup = _lookup_by_key(table, "lfp")
        mean_map = _mean_partner_map(table)
        fused_pairs = iter_variant_pairs(table, "spikes", _FUSED_VARIANT)
        pair_rows = []
        kept_spike_ids: set[str] = set()
        kept_fused_ids: set[str] = set()
        for ra, rb in fused_pairs:
            key = pair_key_of(ra)
            tmpl = mean_map.get(
                (
                    str(ra["protocol"]),
                    str(ra["fold_identity"]),
                    str(ra["objective"]),
                    str(ra.get("source_tree") or ""),
                )
            )
            lfp_row = lfp_lookup.get(key)
            sa = load_pack_cached(str(ra["path"]), cache)
            sb = load_pack_cached(str(rb["path"]), cache)
            sm = load_pack_cached(str(tmpl["path"]), cache) if tmpl is not None else None
            ids_s = set(sa["trial_id"].astype(str))
            ids_f = set(sb["trial_id"].astype(str))
            both = ids_s & ids_f
            bins = pair_bin_columns(sa, sb, sm)
            pair_rows.append(
                {
                    "protocol": str(ra["protocol"]),
                    "fold_identity": str(ra["fold_identity"]),
                    "model": str(ra["model"]),
                    "objective": str(ra["objective"]),
                    "pair_config": str(ra["pair_config"]),
                    "spike_job": str(ra["config_id"]),
                    "fused_job": str(rb["config_id"]),
                    "template_job": str(tmpl["config_id"]) if tmpl is not None else "",
                    "lfp_job": str(lfp_row["config_id"]) if lfp_row is not None else "",
                    "n_spike": int(len(ids_s)),
                    "n_fused": int(len(ids_f)),
                    "n_both": int(len(both)),
                    "dropped_spike": int(len(ids_s - both)),
                    "dropped_fused": int(len(ids_f - both)),
                    "kept_spike_prefix": numeric_prefix(str(ra["config_id"])),
                    "kept_fused_prefix": numeric_prefix(str(rb["config_id"])),
                    **bins,
                }
            )
            kept_spike_ids.add(str(ra["config_id"]))
            kept_fused_ids.add(str(rb["config_id"]))
        write_run_file(
            out_dir,
            "pairs.csv",
            pd.DataFrame(pair_rows).to_csv(index=False),
            reason="kept spike-fused pairs after highest-prefix dedupe",
        )
        dropped_ids = (
            set(dedupe_log["dropped_job"].astype(str)) if len(dedupe_log) else set()
        )
        unpaired_rows = []
        neural = kept[
            kept["model"].astype(str).isin(_NEURAL_MODELS)
            & kept["protocol"].astype(str).str.upper().isin({"LTO", "LSO", "LMO"})
            & kept["input_variant"].astype(str).isin({"spikes", "spike_lfp"})
        ]
        spike_keys_kept = {pair_key_of(r) for _, r in table[table["input_variant"] == "spikes"].iterrows()}
        fused_keys_kept = {pair_key_of(r) for _, r in table[table["input_variant"] == _FUSED_VARIANT].iterrows()}
        for _, row in neural.iterrows():
            cid = str(row["config_id"])
            if cid in kept_spike_ids or cid in kept_fused_ids:
                continue
            key = pair_key_of(row)
            variant = str(row["input_variant"])
            if cid in dropped_ids:
                reason = "duplicate_dropped"
            elif str(row["loss_variant"]) == "huber_move":
                reason = "loss_variant_huber_move"
            elif variant == "spikes" and key not in fused_keys_kept:
                reason = (
                    "other_objective"
                    if str(row["objective"]) not in {"trace", "mixed", "mse"}
                    else "no_fused_partner"
                )
            elif variant == _FUSED_VARIANT and key not in spike_keys_kept:
                reason = "no_spike_partner"
            else:
                reason = "other"
            unpaired_rows.append(
                {
                    "protocol": str(row["protocol"]),
                    "fold_identity": str(row["fold_identity"]),
                    "model": str(row["model"]),
                    "objective": str(row["objective"]),
                    "config_id": cid,
                    "input_variant": variant,
                    "loss_variant": str(row["loss_variant"]),
                    "reason": reason,
                }
            )
        for _, row in huber_jobs.iterrows():
            if str(row["model"]) not in _NEURAL_MODELS:
                continue
            if str(row["input_variant"]) not in {"spikes", "spike_lfp"}:
                continue
            unpaired_rows.append(
                {
                    "protocol": str(row["protocol"]),
                    "fold_identity": str(row["fold_identity"]),
                    "model": str(row["model"]),
                    "objective": str(row["objective"]),
                    "config_id": str(row["config_id"]),
                    "input_variant": str(row["input_variant"]),
                    "loss_variant": str(row["loss_variant"]),
                    "reason": "loss_variant_huber_move",
                }
            )
        write_run_file(
            out_dir,
            "unpaired_jobs.csv",
            pd.DataFrame(unpaired_rows).to_csv(index=False),
            reason="saved jobs of neural models in no kept pair",
        )
        paw_set = (
            set(delayed_paw.index[delayed_paw.fillna(False).astype(bool)].astype(str))
            if len(delayed_paw)
            else set()
        )
        fm_set = (
            set(delayed_fm.index[delayed_fm.fillna(False).astype(bool)].astype(str))
            if len(delayed_fm)
            else set()
        )
        lto_ids = gru_lto_holdout_union_ids(kept, cache)
        agree_frames = []
        if agree_ids:
            agree_frames.append(
                delayed_agreement_2x2(
                    agree_ids, paw_set, fm_set, population="eligible_n_bins_ge_13"
                )
            )
        agree_frames.append(
            delayed_agreement_2x2(
                sorted(lto_ids), paw_set, fm_set, population="lto_holdout_union"
            )
        )
        write_run_file(
            out_dir,
            "delayed_agreement.csv",
            pd.concat(agree_frames, ignore_index=True).to_csv(index=False),
            reason="delayed-trial 2x2 of two definitions on two populations",
        )
        xf = cross_fold_matched_from_table(table, cache)
        write_run_file(
            out_dir,
            "cross_fold_matched.json",
            json.dumps(xf, indent=2, sort_keys=True) + "\n",
            reason="LTO trials held out under both arms in any fold",
        )
        for variant in (
            "lfp",
            "spike_lfp",
            "lfp_nogamma",
            "spike_lfp_nogamma",
            "electrode",
        ):
            partner = "spikes"
            pairs = iter_variant_pairs(table, partner, variant)
            h, p = _headline_from_pairs(
                pairs,
                cache,
                elig_n,
                rng,
                n_boot,
                default_counts,
                partner,
                variant,
                f"{partner}_vs_{variant}",
                mean_map=mean_map,
            )
            headlines.extend(h)
            per_rows.extend(p)
        paw_delayed_ids = paw_set
        for ra, rb in fused_pairs:
            fold_gain_rows.append(
                {
                    "protocol": str(ra["protocol"]),
                    "model": str(ra["model"]),
                    "objective": str(ra["objective"]),
                    "source_tree": str(ra["source_tree"]),
                    "mouse": _cell_str(ra.get("mouse")),
                    "session": _cell_str(ra.get("session")),
                    "pair_config": str(ra["pair_config"]),
                    "seed": int(ra["repeat"]) if pd.notna(ra.get("repeat")) else 0,
                    "fold_identity": str(ra["fold_identity"]),
                }
            )
            key = (
                str(ra["protocol"]),
                str(ra["fold_identity"]),
                str(ra["objective"]),
                str(ra.get("source_tree") or ""),
            )
            mrow = mean_map.get(key)
            collect_onset = (
                str(ra["source_tree"]) == "ExperimentsClean"
                and str(ra["model"]) == "attn_a1_transformer"
                and str(ra["objective"]) in {"onset", "trace"}
                and str(ra["protocol"]).upper() == "LMO"
            )
            sa = load_pack_cached(str(ra["path"]), cache)
            sb = load_pack_cached(str(rb["path"]), cache)
            if mrow is not None:
                sm = load_pack_cached(str(mrow["path"]), cache)
                scored = _intersect_score(sa, sb, template=sm)
                for mouse, rec in scored["mice"].items():
                    sse_m = float(rec.get("sse_tmpl", float("nan")))
                    sst = rec["sst"]
                    n_tr = rec["n_trials"]
                    elig_m = elig_n.get(mouse, 0)
                    cov = (n_tr / elig_m) if elig_m else float("nan")
                    delta_tmp = (
                        (rec["sse_a"] - rec["sse_b"]) / sse_m
                        if sse_m and sse_m > 0
                        else float("nan")
                    )
                    skill_s = (sse_m - rec["sse_a"]) / sst if sst and sst > 0 else float("nan")
                    skill_f = (sse_m - rec["sse_b"]) / sst if sst and sst > 0 else float("nan")
                    per_rows.append(
                        {
                            "protocol": str(ra["protocol"]),
                            "model": str(ra["model"]),
                            "objective": str(ra["objective"]),
                            "source_tree": str(ra["source_tree"]),
                            "mouse": mouse,
                            "session": rec.get("session") or "",
                            "comparison": "spikes_vs_spike_lfp",
                            "input_variant_a": "spikes",
                            "input_variant_b": _FUSED_VARIANT,
                            "delta_r2_fold_sst": delta_tmp,
                            "n_trials_scored": n_tr,
                            "n_eligible": elig_m,
                            "coverage": cov,
                            "denominator": "train_mean_template_sse",
                            "num": rec["sse_a"] - rec["sse_b"],
                            "den": sse_m,
                        }
                    )
                    if str(ra["model"]) in _NEURAL_MODELS:
                        fig5_rows.append(
                            {
                                "protocol": str(ra["protocol"]).upper(),
                                "model": str(ra["model"]),
                                "objective": str(ra["objective"]),
                                "mouse": mouse,
                                "session": rec.get("session") or "",
                                "fold_identity": str(ra["fold_identity"]),
                                "source_tree": str(ra["source_tree"]),
                                "skill_spikes_minus_template": skill_s,
                                "skill_fused_minus_template": skill_f,
                                "skill_fused_minus_spikes": (
                                    skill_f - skill_s
                                    if math.isfinite(skill_f) and math.isfinite(skill_s)
                                    else float("nan")
                                ),
                                "n_trials_scored": n_tr,
                                "coverage": cov,
                                "denominator": "fold_heldout_bin_mean_sst",
                                "num_dec_tmpl_spikes": sse_m - rec["sse_a"],
                                "num_dec_tmpl_fused": sse_m - rec["sse_b"],
                                "num_fused_minus_spikes": rec["sse_a"] - rec["sse_b"],
                                "den_sst": sst,
                                "sse_lfp": float("nan"),
                            }
                        )
                lfp_row = lfp_lookup.get(pair_key_of(ra))
                if lfp_row is not None and str(ra["model"]) in _NEURAL_MODELS:
                    sl = load_pack_cached(str(lfp_row["path"]), cache)
                    scored_lfp = _intersect_score(sl, sm)
                    for mouse, rec in scored_lfp["mice"].items():
                        sst = rec["sst"]
                        sse_lfp = rec["sse_a"]
                        sse_m = rec["sse_b"]
                        skill_l = (
                            (sse_m - sse_lfp) / sst if sst and sst > 0 else float("nan")
                        )
                        fig5_rows.append(
                            {
                                "protocol": str(ra["protocol"]).upper(),
                                "model": str(ra["model"]),
                                "objective": str(ra["objective"]),
                                "mouse": mouse,
                                "session": rec.get("session") or "",
                                "fold_identity": str(ra["fold_identity"]),
                                "source_tree": str(ra["source_tree"]),
                                "skill_lfp_minus_template": skill_l,
                                "n_trials_scored": rec["n_trials"],
                                "denominator": "fold_heldout_bin_mean_sst",
                                "input": "lfp",
                                "num_dec_tmpl_lfp": sse_m - sse_lfp,
                                "den_sst": sst,
                            }
                        )
            if collect_onset:
                sa_on = sa.dropna(subset=["onset_true", "onset_pred"])
                sb_on = sb.dropna(subset=["onset_true", "onset_pred"])
                ids = set(sa_on["trial_id"].astype(str)) & set(sb_on["trial_id"].astype(str))
                if ids:
                    aa = sa_on.set_index("trial_id").loc[list(ids)]
                    bb = sb_on.set_index("trial_id").loc[list(ids)]
                    err_a = np.abs(aa["onset_pred"] - aa["onset_true"])
                    err_b = np.abs(bb["onset_pred"] - bb["onset_true"])
                    d = np.log(err_a.to_numpy(dtype=np.float64) + 0.02) - np.log(
                        err_b.to_numpy(dtype=np.float64) + 0.02
                    )
                    d_onset.extend(d.tolist())
                    d_mouse.extend(aa["mouse"].astype(str).tolist())
                    d_sess.extend(aa["session"].astype(str).tolist())
                    d_delayed.extend(
                        [1.0 if tid in paw_delayed_ids else 0.0 for tid in aa.index.astype(str)]
                    )
            if (
                str(ra["source_tree"]) == "ExperimentsClean"
                and str(ra["model"]) in _NEURAL_MODELS
            ):
                ids_w = set(sa["trial_id"].astype(str)) & set(sb["trial_id"].astype(str))
                sm_w = None
                if mrow is not None:
                    sm_w = load_pack_cached(str(mrow["path"]), cache)
                    ids_w &= set(sm_w["trial_id"].astype(str))
                if ids_w:
                    aa_w = sa.set_index("trial_id")
                    bb_w = sb.set_index("trial_id")
                    tt_w = sm_w.set_index("trial_id") if sm_w is not None else None
                    pickle_map = (
                        pickle_onsets.set_index("trial_id")["onset_s"]
                        if len(pickle_onsets)
                        else pd.Series(dtype=float)
                    )
                    for tid in ids_w:
                        rec_s = aa_w.loc[tid]
                        rec_f = bb_w.loc[tid]
                        onset = float(rec_s["onset_true"]) if pd.notna(rec_s.get("onset_true")) else float("nan")
                        if not math.isfinite(onset) and tid in pickle_map.index:
                            onset = float(pickle_map.loc[tid])
                        ys, ps = _trial_yp(rec_s)
                        yf, pf = _trial_yp(rec_f)
                        n_common = min(ys.size, yf.size)
                        if tt_w is not None:
                            yt, pt = _trial_yp(tt_w.loc[tid])
                            n_common = min(n_common, yt.size, pt.size)
                        ys, ps = ys[:n_common], ps[:n_common]
                        yf, pf = yf[:n_common], pf[:n_common]
                        sl = _window_slice(ys, ps, onset, binsize)
                        fl = _window_slice(yf, pf, onset, binsize)
                        if sl is None or fl is None:
                            continue
                        n = min(sl[0].size, sl[1].size, fl[0].size, fl[1].size)
                        sse_a, sst_w, _, _ = sse_sst(sl[0][:n], sl[1][:n])
                        sse_b, _, _, _ = sse_sst(fl[0][:n], fl[1][:n])
                        window_recs.append(
                            {
                                "protocol": str(ra["protocol"]).upper(),
                                "model": str(ra["model"]),
                                "mouse": str(rec_s["mouse"]),
                                "num": sse_a - sse_b,
                                "den": sst_w,
                                "n_trials": 1,
                            }
                        )
        if fold_gain_rows:
            # fill fold-level fused-minus-spike gain from already-scored per_mouse rows
            skill_lookup = defaultdict(list)
            for r in per_rows:
                if r.get("denominator") != "fold_heldout_bin_mean_sst":
                    continue
                if r.get("input_variant_b") != _FUSED_VARIANT:
                    continue
                skill_lookup[
                    (r["protocol"], r["model"], r["objective"], r["source_tree"], r["mouse"])
                ].append(r["delta_r2_fold_sst"])
            for rec in fold_gain_rows:
                vals = skill_lookup.get(
                    (
                        rec["protocol"],
                        rec["model"],
                        rec["objective"],
                        rec["source_tree"],
                        rec["mouse"],
                    ),
                    [],
                )
                rec["gain"] = float(np.nanmean(vals)) if vals else float("nan")
        audit = selection_audit_lto(table, cache)
        failed_cfg = target_check_failed_lfpfuse(
            pair_checks if pair_checks is not None else pd.DataFrame()
        )
        if len(audit):
            labels: list[str] = []
            for _, row in audit.iterrows():
                cfg = str(row.get("configuration") or row.get("variant") or "")
                if (
                    str(row.get("source_tree") or "") == "LFPFuse"
                    and (
                        cfg in failed_cfg
                        or any(c in cfg for c in failed_cfg)
                    )
                ):
                    labels.append("target_check_failed")
                else:
                    labels.append("ok")
            audit = audit.copy()
            audit["target_check"] = labels
        tables["selection_audit"] = audit
        main_pairs = iter_variant_pairs(
            table[
                table["model"].astype(str).isin(_NEURAL_MODELS)
                & (table["source_tree"].astype(str) == "ExperimentsClean")
            ],
            "spikes",
            _FUSED_VARIANT,
        )
        curve_blocks = []
        for ra, rb in main_pairs:
            if str(ra["protocol"]).upper() != "LMO":
                continue
            if str(ra["objective"]) not in {"trace", "mixed"}:
                continue
            if str(ra["model"]) != "attn_a1_transformer":
                continue
            curves, _mice = peri_onset_curve_diff(
                load_pack_cached(str(ra["path"]), cache),
                load_pack_cached(str(rb["path"]), cache),
                n_bins=n_curve,
                binsize=binsize,
            )
            if curves.size:
                curve_blocks.append(curves)
        if curve_blocks:
            stacked = np.vstack(curve_blocks)
            n_ok = np.sum(np.isfinite(stacked), axis=0)
            keep = n_ok >= int(min_bin_mice)
            if keep.any():
                sub = stacked[:, keep]
                complete = np.isfinite(sub).all(axis=1)
                if int(complete.sum()) >= 2:
                    blobs["curve_test"] = cluster_mass_sign_flip(sub[complete], rng, n_flip=n_boot)
                    blobs["curve_test"]["n_bins_kept"] = int(keep.sum())
                    blobs["curve_test"]["min_bin_mice"] = int(min_bin_mice)
                    blobs["curve_test"]["min_bin_trials"] = 3
        if len(pickle_onsets) and len(elig):
            lto = table[
                (table["protocol"].astype(str).str.upper() == "LTO")
                & (table["input_variant"].astype(str) == "spikes")
                & (table["source_tree"].astype(str) == "ExperimentsClean")
                & (table["model"].astype(str) == "attn_a1_gru")
            ]
            saved_onsets = []
            for _, row in lto.iterrows():
                saved_onsets.append(load_holdout_onsets(Path(str(row["path"]))))
            if saved_onsets:
                saved = pd.concat(saved_onsets, ignore_index=True).drop_duplicates("trial_id")
                merged = saved.merge(pickle_onsets, on="trial_id", how="inner")
                finite = merged[np.isfinite(merged["onset_true"]) & np.isfinite(merged["onset_s"])]
                if len(finite):
                    err = np.abs(
                        finite["onset_true"].to_numpy(dtype=np.float64)
                        - finite["onset_s"].to_numpy(dtype=np.float64)
                    )
                    blobs["onset_repro"] = {
                        "n_lto_union_trials": int(saved["trial_id"].nunique()),
                        "n_finite_saved_onset": int(np.isfinite(saved["onset_true"]).sum()),
                        "n_compared": int(len(finite)),
                        "n_match_1e-6": int(np.sum(err < 1e-6)),
                        "n_match_one_bin": int(np.sum(err <= binsize + 1e-12)),
                        "max_abs_err": float(np.nanmax(err)) if len(err) else float("nan"),
                    }

        vc_rows: list[dict[str, Any]] = []
        if d_onset:
            vc = fit_variance_components(np.array(d_onset), np.array(d_mouse), np.array(d_sess))
            mix = mixedlm_log_ratio(
                np.array(d_onset), np.array(d_mouse), np.array(d_sess), rng, n_boot=min(n_boot, 400)
            )
            tail = fit_tail_random_slopes(np.array(d_onset), np.array(d_delayed), np.array(d_mouse))
            n_per = float(pd.Series(d_mouse).value_counts().mean()) if d_mouse else 1.0
            n_sess_per = (
                float(pd.DataFrame({"m": d_mouse, "s": d_sess}).groupby("m")["s"].nunique().mean())
                if d_mouse
                else 1.0
            )
            tau = (
                math.sqrt(max(float(vc.get("var_mouse") or 0.0), 0.0))
                if math.isfinite(float(vc.get("var_mouse") or math.nan))
                else float("nan")
            )
            se_m = se_mouse_from_vc(vc, n_per, n_sess_per)
            vc_row = {
                **{
                    k: v
                    for k, v in vc.items()
                    if isinstance(v, (int, float, str, bool)) or v is None
                },
                **{f"mix_{k}": v for k, v in mix.items() if k not in vc and _fmt_ok(v)},
                **{f"tail_{k}": v for k, v in tail.items() if _fmt_ok(v)},
                "n_per_mouse": n_per,
                "n_sess_per_mouse": n_sess_per,
                "se_mouse_sampling": se_m,
            }
            vc_rows.append(vc_row)
            if fold_gain_rows:
                gdf = pd.DataFrame(fold_gain_rows)
                fac = fit_vc_factors(
                    gdf,
                    "gain",
                    ["protocol", "mouse", "session", "pair_config", "seed"],
                )
                vc_rows.append(
                    {
                        **{k: v for k, v in fac.items() if _fmt_ok(v)},
                        "comparison": "fold_level_fused_minus_spikes",
                    }
                )
            tables["variance_components"] = pd.DataFrame(vc_rows)
            power_rows = []
            if math.isfinite(tau) and math.isfinite(se_m) and se_m >= 0:
                sd = sd_mouse(tau, se_m)
                for m in (12, 20, 32):
                    power_rows.append(
                        {
                            "M": m,
                            "tau": tau,
                            "se_mouse": se_m,
                            "sd_mouse": sd,
                            "mde_skill": mde(sd, m),
                            "tost_power_margin_0.10": tost_power(0.10, sd, m),
                            "tost_power_margin_0.02": tost_power(0.02, sd, m),
                            "mice_needed_delta_0.05": mice_needed(0.05, tau, se_m),
                            "mice_needed_delta_0.10": mice_needed(0.10, tau, se_m),
                            "note": (
                                "tau and se_mouse from REML of log-ratio onset error; "
                                "tau^2 does not shrink with more trials or sessions; "
                                "mice limit power"
                            ),
                        }
                    )
            tables["power_tables"] = pd.DataFrame(power_rows)
            blobs["margins"] = {
                "review_placeholder_skill": 0.02,
                "review_placeholder_spearman": 0.10,
                "data_driven_mde": {str(r["M"]): r["mde_skill"] for r in power_rows},
                "data_driven_tost_power_at_placeholder_skill": {
                    str(r["M"]): r["tost_power_margin_0.02"] for r in power_rows
                },
                "data_driven_tost_power_at_placeholder_spearman": {
                    str(r["M"]): r["tost_power_margin_0.10"] for r in power_rows
                },
                "tau": tau,
                "se_mouse": se_m,
                "engine": vc.get("engine"),
                "data_driven_equivalence_margin_skill": (
                    power_rows[-1]["mde_skill"] if power_rows else float("nan")
                ),
            }
            headlines.append(
                {
                    "protocol": "LMO+LSO+LTO",
                    "model": "attn_a1_transformer",
                    "objective": "onset_error",
                    "comparison": "log_ratio_onset_mae_fused_minus_spikes",
                    "n_mice": mix.get("n_mice"),
                    "equal_mouse_mean": mix.get("mouse_mean"),
                    "mouse_ci_low": mix.get("ci_low"),
                    "mouse_ci_high": mix.get("ci_high"),
                    "t_ci_low": mix.get("t_ci_low"),
                    "t_ci_high": mix.get("t_ci_high"),
                    "satterthwaite_ci_low": mix.get("satterthwaite_ci_low"),
                    "satterthwaite_ci_high": mix.get("satterthwaite_ci_high"),
                    "denominator": "log(|err|+0.02s)",
                    "engine": vc.get("engine"),
                }
            )

        session_acc: dict[tuple[str, str, str, str], list[float]] = defaultdict(
            lambda: [0.0, 0.0]
        )
        for rec in fig5_rows:
            if rec.get("num_fused_minus_spikes") is None:
                continue
            den = float(rec.get("den_sst") or 0.0)
            if den <= 0:
                continue
            key = (
                str(rec.get("protocol") or ""),
                str(rec.get("model") or ""),
                str(rec.get("mouse") or ""),
                str(rec.get("session") or ""),
            )
            session_acc[key][0] += float(rec.get("num_fused_minus_spikes") or 0.0)
            session_acc[key][1] += den
        sess_skill_rows = []
        for (proto, model, mouse, session), (num, den) in session_acc.items():
            sess_skill_rows.append(
                {
                    "protocol": proto,
                    "model": model,
                    "mouse": mouse,
                    "session": session,
                    "skill": num / den if den > 0 else float("nan"),
                }
            )
        if sess_skill_rows:
            sdf = pd.DataFrame(sess_skill_rows)
            for proto, part in sdf.groupby("protocol"):
                fit = fit_session_skill_mixedlm(part)
                vc_rows.append(
                    {
                        "protocol": proto,
                        "comparison": "per_session_fused_minus_spikes",
                        "factor": "mouse,session_within_mouse,model_fixed",
                        **{k: v for k, v in fit.items() if _fmt_ok(v)},
                    }
                )
                vc_rows.append(
                    {
                        "protocol": proto,
                        "comparison": "per_session_fused_minus_spikes",
                        "factor": "seed",
                        "note": "seed not estimable",
                        "var_mouse": float("nan"),
                        "var_session": float("nan"),
                        "var_resid": float("nan"),
                    }
                )
            tables["variance_components"] = pd.DataFrame(vc_rows)
        lme4 = probe_lme4()
        write_run_file(
            out_dir,
            "lme4_probe.txt",
            (
                f"command: {lme4['command']}\n"
                f"returncode: {lme4['returncode']}\n"
                f"stdout:\n{lme4['stdout']}\n"
                f"stderr:\n{lme4['stderr']}\n"
            ),
            reason="proof that lme4 is or is not installed",
        )

        if fig5_rows:
            f5 = pd.DataFrame(fig5_rows)
            write_run_file(
                out_dir,
                "fig5_cells.csv",
                f5.to_csv(index=False),
                reason="fold-level decoder minus template skill records",
            )
            summ = fig5_fold_level_table(table, cache)
            if len(summ):
                write_run_file(
                    out_dir,
                    "fig5_fold_level.csv",
                    summ.to_csv(index=False),
                    reason="fold-level concatenated-bin R-squared by protocol decoder input",
                )
            main = f5[f5["skill_spikes_minus_template"].notna()].copy() if "skill_spikes_minus_template" in f5.columns else pd.DataFrame()
            lfp_part = (
                f5[f5["skill_lfp_minus_template"].notna()].copy()
                if "skill_lfp_minus_template" in f5.columns
                else pd.DataFrame()
            )
            for proto in ("LMO", "LSO", "LTO"):
                for model in _NEURAL_MODELS:
                    sub = main[
                        (main["protocol"].astype(str) == proto) & (main["model"].astype(str) == model)
                    ]
                    lf = lfp_part[
                        (lfp_part["protocol"].astype(str) == proto)
                        & (lfp_part["model"].astype(str) == model)
                    ] if len(lfp_part) else pd.DataFrame()
                    if not len(sub):
                        continue
                    mice_main = set(sub["mouse"].astype(str))
                    mice_lfp = set(lf["mouse"].astype(str)) if len(lf) else set()
                    common = mice_main & mice_lfp if mice_lfp else mice_main
                    if not common:
                        continue
                    eq_sess = proto == "LSO"
                    recs = {
                        "spikes": [],
                        "lfp": [],
                        "spike_lfp": [],
                        "fused_minus_spikes": [],
                    }
                    for _, rec in sub.iterrows():
                        if str(rec["mouse"]) not in common:
                            continue
                        recs["spikes"].append(
                            {
                                "mouse": str(rec["mouse"]),
                                "session": str(rec.get("session") or ""),
                                "num": float(rec.get("num_dec_tmpl_spikes") or 0.0),
                                "den": float(rec.get("den_sst") or 0.0),
                            }
                        )
                        recs["spike_lfp"].append(
                            {
                                "mouse": str(rec["mouse"]),
                                "session": str(rec.get("session") or ""),
                                "num": float(rec.get("num_dec_tmpl_fused") or 0.0),
                                "den": float(rec.get("den_sst") or 0.0),
                            }
                        )
                        recs["fused_minus_spikes"].append(
                            {
                                "mouse": str(rec["mouse"]),
                                "session": str(rec.get("session") or ""),
                                "num": float(rec.get("num_fused_minus_spikes") or 0.0),
                                "den": float(rec.get("den_sst") or 0.0),
                            }
                        )
                    for _, rec in lf.iterrows():
                        if str(rec["mouse"]) not in common:
                            continue
                        recs["lfp"].append(
                            {
                                "mouse": str(rec["mouse"]),
                                "session": str(rec.get("session") or ""),
                                "num": float(rec.get("num_dec_tmpl_lfp") or 0.0),
                                "den": float(rec.get("den_sst") or 0.0),
                            }
                        )
                    for inp, cmp_name in (
                        ("spikes", "fig5_decoder_minus_template_spikes"),
                        ("lfp", "fig5_decoder_minus_template_lfp"),
                        ("spike_lfp", "fig5_decoder_minus_template_fused"),
                        ("fused_minus_spikes", "fig5_fused_minus_spikes"),
                    ):
                        skills = pool_mouse_skill(
                            recs[inp], session_equal_weight=eq_sess
                        )
                        arr = np.array(list(skills.values()), dtype=np.float64)
                        arr = arr[np.isfinite(arr)]
                        if arr.size < 1:
                            continue
                        interval = mouse_mean_interval(arr, rng, n_boot=n_boot)
                        headlines.append(
                            {
                                "protocol": proto,
                                "model": model,
                                "objective": "fig5",
                                "comparison": cmp_name,
                                "input": inp,
                                "n_mice": interval["n_mice"],
                                "equal_mouse_mean": interval["estimate"],
                                "mouse_ci_low": interval["ci_low"],
                                "mouse_ci_high": interval["ci_high"],
                                "t_ci_low": interval.get("t_ci_low"),
                                "t_ci_high": interval.get("t_ci_high"),
                                "interval_method": interval.get("interval_method"),
                                "denominator": "fold_heldout_bin_mean_sst",
                                "session_equal_weight": eq_sess,
                            }
                        )

        onset_rows = []
        for proto in ("LMO", "LSO"):
            for model in _NEURAL_MODELS:
                sub = table[
                    (table["protocol"].astype(str).str.upper() == proto)
                    & (table["model"].astype(str) == model)
                    & (table["objective"].astype(str).isin(["onset", "trace"]))
                ]
                pairs = iter_variant_pairs(sub, "spikes", _FUSED_VARIANT)
                z_diff = []
                z_se = []
                for ra, rb in pairs:
                    sa = load_pack_cached(str(ra["path"]), cache)
                    sb = load_pack_cached(str(rb["path"]), cache)
                    ids = set(sa["trial_id"]) & set(sb["trial_id"])
                    if not ids:
                        continue
                    aa = sa.set_index("trial_id").loc[list(ids)]
                    bb = sb.set_index("trial_id").loc[list(ids)]
                    for mouse, idx in aa.groupby(aa["mouse"].astype(str)).groups.items():
                        za = spearman_z(
                            aa.loc[idx, "onset_true"], aa.loc[idx, "onset_pred"], min_n=min_spear
                        )
                        zb = spearman_z(
                            bb.loc[idx, "onset_true"], bb.loc[idx, "onset_pred"], min_n=min_spear
                        )
                        if math.isfinite(za["z"]) and math.isfinite(zb["z"]):
                            z_diff.append(zb["z"] - za["z"])
                            n = min(za["n"], zb["n"])
                            z_se.append(1.0 / math.sqrt(max(n - 3.0, 1.0)))
                if z_diff:
                    arr = np.asarray(z_diff, dtype=np.float64)
                    interval = mouse_mean_interval(arr, rng, n_boot=n_boot)
                    reml = reml_random_effects_mean(arr, se=np.asarray(z_se, dtype=np.float64))
                    pflip = sign_flip_pvalue(arr, rng=rng, n_flip=n_boot)
                    onset_rows.append(
                        {
                            "protocol": proto,
                            "model": model,
                            "objective": "onset",
                            "comparison": "fisher_z_fused_minus_spikes",
                            "n_mice": interval["n_mice"],
                            "equal_mouse_mean": interval["estimate"],
                            "mouse_ci_low": interval["ci_low"],
                            "mouse_ci_high": interval["ci_high"],
                            "reml_mean": reml["mean"],
                            "i2": reml["i2"],
                            "sign_flip_p": pflip["p"],
                            "denominator": "fisher_z_spearman",
                        }
                    )
        headlines.extend(onset_rows)

        win_rows = []
        for proto, model, objective, tree in {
            (r["protocol"], r["model"], r["objective"], r["source_tree"])
            for r in per_rows
            if r.get("denominator") == "fold_heldout_bin_mean_sst"
            and r.get("input_variant_b") == _FUSED_VARIANT
        }:
            skills = [
                r["delta_r2_fold_sst"]
                for r in per_rows
                if r["protocol"] == proto
                and r["model"] == model
                and r["objective"] == objective
                and r["source_tree"] == tree
                and r.get("denominator") == "fold_heldout_bin_mean_sst"
                and r.get("input_variant_b") == _FUSED_VARIANT
            ]
            arr = np.asarray(skills, dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            if arr.size:
                win_rows.append(
                    {
                        "protocol": proto,
                        "model": model,
                        "objective": objective,
                        "n_mice": int(arr.size),
                        "n_win_fused": int(np.sum(arr > 0)),
                        "win_rate": float(np.mean(arr > 0)),
                    }
                )
        if win_rows:
            write_run_file(
                out_dir,
                "win_rates.csv",
                pd.DataFrame(win_rows).to_csv(index=False),
                reason="mouse-level fused-minus-spike win rates",
            )

        b7_power: list[dict[str, Any]] = []
        if headlines:
            hdf = pd.DataFrame(headlines)
            skill_h = hdf[
                hdf["comparison"].astype(str).str.contains("spikes_vs_spike_lfp", na=False)
                & hdf["model"].astype(str).isin(_NEURAL_MODELS)
            ]
            for _, row in skill_h.iterrows():
                proto = str(row.get("protocol") or "")
                model = str(row.get("model") or "")
                den = str(row.get("denominator") or "")
                mice_vals = [
                    r["delta_r2_fold_sst"]
                    for r in per_rows
                    if r.get("protocol") == row.get("protocol")
                    and r.get("model") == row.get("model")
                    and r.get("objective") == row.get("objective")
                    and r.get("denominator") == den
                    and r.get("comparison") == row.get("comparison")
                ]
                b7_power.append(
                    power_endpoint_row(
                        f"{proto}_{model}_{den}",
                        "skill",
                        np.asarray(mice_vals, dtype=np.float64),
                    )
                )
        if window_recs:
            wdf = pd.DataFrame(window_recs)
            listed_below = []
            for min_n, tag in ((1, "min1"), (5, "min5"), (10, "min10")):
                recs_ok = []
                for mouse, part in wdf.groupby("mouse"):
                    n_tr = int(part["n_trials"].sum())
                    if n_tr < min_n:
                        if min_n == 5:
                            listed_below.append({"mouse": mouse, "n_window_trials": n_tr})
                        continue
                    recs_ok.extend(part.to_dict(orient="records"))
                skills = pool_mouse_skill(recs_ok)
                arr = np.array(list(skills.values()), dtype=np.float64)
                b7_power.append(power_endpoint_row(f"onset_window_{tag}", "skill", arr))
            if listed_below:
                write_run_file(
                    out_dir,
                    "onset_window_mice_below_min5.csv",
                    pd.DataFrame(listed_below).to_csv(index=False),
                    reason="mice with fewer than 5 onset-window trials",
                )
        if d_onset:
            by_mouse_d = defaultdict(list)
            by_mouse_del = defaultdict(list)
            by_mouse_oth = defaultdict(list)
            for val, mouse, delayed in zip(d_onset, d_mouse, d_delayed, strict=False):
                by_mouse_d[mouse].append(val)
                if delayed:
                    by_mouse_del[mouse].append(val)
                else:
                    by_mouse_oth[mouse].append(val)
            d_means = np.array(
                [float(np.mean(v)) for v in by_mouse_d.values()], dtype=np.float64
            )
            b7_power.append(power_endpoint_row("onset_log_ratio_d", "log_ratio", d_means))
            tail_vals = []
            for mouse, delayed_vals in by_mouse_del.items():
                if len(delayed_vals) < 5:
                    continue
                other = by_mouse_oth.get(mouse) or []
                if not other:
                    continue
                tail_vals.append(float(np.mean(delayed_vals) - np.mean(other)))
            b7_power.append(
                power_endpoint_row("tail_delayed_minus_other", "log_ratio", np.asarray(tail_vals))
            )
        if onset_rows:
            for row in onset_rows:
                b7_power.append(
                    {
                        **power_endpoint_row(
                            f"spearman_{row.get('protocol')}_{row.get('model')}",
                            "fisher_z",
                            np.array(
                                [row.get("equal_mouse_mean", float("nan"))],
                                dtype=np.float64,
                            ),
                        ),
                        "n_mice": row.get("n_mice"),
                    }
                )
        if b7_power:
            tables["power_tables"] = pd.DataFrame(b7_power)
            margins: dict[str, Any] = dict(blobs.get("margins") or {})
            for i, row in enumerate(b7_power):
                name = str(row.get("endpoint") or f"row{i}")
                block = {k: v for k, v in row.items() if k != "endpoint"}
                block["source_row"] = name
                for margin in (0.02, 0.05, 0.10):
                    key = f"tost_power_{margin}_32"
                    val = row.get(key)
                    block[f"tost_power_32_ge_0.80_margin_{margin}"] = (
                        bool(val >= 0.80) if isinstance(val, (int, float)) and math.isfinite(val) else False
                    )
                margins[name] = block
            margins["review_placeholder_skill"] = 0.02
            margins["review_placeholder_spearman"] = 0.10
            blobs["margins"] = margins

        n_delay = (
            int(tables["per_mouse_table"]["delayed_paw_onset_n"].median())
            if len(tables["per_mouse_table"])
            else 0
        )
        if n_delay >= 4:
            se_corr = 1.0 / math.sqrt(max(n_delay - 3, 1))
            blobs.setdefault("margins", {})
            blobs["margins"]["se_per_mouse_correlation_at_delayed_count"] = se_corr
            blobs["margins"]["delayed_count_used_for_se"] = n_delay
            blobs["margins"]["delayed_definition"] = "paw sticky onset >= 0.4 s"
            blobs["margins"]["data_driven_mde_spearman_se_only"] = {
                "12": mde(se_corr, 12),
                "20": mde(se_corr, 20),
                "32": mde(se_corr, 32),
            }

        if unpaired:
            write_run_file(
                out_dir,
                "fused_without_spike_partner.txt",
                "\n".join(unpaired) + "\n",
                reason="fused rows with no spike-only partner",
            )

        revision = config.data.spike_sorting_revision
        audit_lines = [
            "# Consistency audit",
            "",
            "## Unit-quality filter (from pinned BehaviorRes code, not a digest)",
            "",
            f'Warehouse `fullData.py`: `SPIKE_REVISION = "{revision}"`, `MIN_QC = 1.0`, ',
            "keep `label >= MIN_QC` after `merge_clusters`, intersect BWM aggregate uuids ",
            "with `label >= 1.0`. There is no `noise_cutoff` assignment in BehaviorRes. ",
            "IBL `label` is produced with `nc_threshold = 5` inside ",
            "`brainbox.metrics.single_units` (fail if cutoff > nc_threshold). ",
            "The 20 microvolts figure in a digest of the IBL paper is a wording difference, ",
            "not a manuscript error relative to this code.",
            "",
            "## Session total",
            "",
        ]
        census = repo_root() / "results" / "census" / "161cec156872" / "insertions.parquet"
        if census.exists():
            ins = pd.read_parquet(census)
            n_sess = (
                int(ins["eid"].astype(str).nunique()) if "eid" in ins.columns else int(len(ins))
            )
            audit_lines.append(f"- Census insertions table sessions (unique eid): {n_sess}.")
        else:
            audit_lines.append("- Census insertions table not found in this repository checkout.")
        n_all = int(len(units)) if len(units) else 0
        n_motor = (
            int(units["brain_area"].astype(str).str.startswith(("MOp", "MOs")).sum())
            if len(units) and "brain_area" in units.columns
            else 0
        )
        audit_lines += [
            "",
            "## Unit counts (this decoder warehouse, filter stated)",
            "",
            f"- `units.parquet` rows (allen_x < 0 warehouse): {n_all}.",
            f"- Motor MOp/MOs: {n_motor}.",
            f"- {consistency_audit_unit_counts_block(n_all, n_motor)}",
        ]
        audit_lines += [
            "",
            "## Spike-only vs fused unit set / anatomy",
            "",
            "From `docs/EXISTING_PIPELINE.md` (hashes in `registry/legacy_pins.json`): ",
            "`spikes` and `spike_lfp` share `unit_spikes` / `unit_xyz` / `unit_areas`. ",
            "Anatomy is a model flag (`attn_anat_transformer` true; GRU/Transformer false).",
            "",
        ]
        defaults = table[table["input_source"].astype(str) == SOURCE_DEFAULT_SPIKES]
        not_checkable = int(len(defaults))
        if not_checkable:
            cols = [
                c
                for c in ("config_id", "protocol", "model", "path", "source_tree")
                if c in defaults.columns
            ]
            listed = defaults.loc[:, cols].assign(status="not_checkable_no_feature_set")
            write_run_file(
                out_dir,
                "default_spikes_not_checkable.csv",
                listed.to_csv(index=False),
                reason="default-labelled spike rows are not checkable",
            )
        audit_lines.append(
            "- Default-labelled spike rows (not checkable; job stores no "
            f"feature set): {not_checkable}."
        )
        audit_lines.append(
            "- Those rows are listed as not checkable in "
            "`default_spikes_not_checkable.csv`, not as matching."
        )
        audit_lines.append("- Prompt 12 reruns the affected arms.")
        mismatches: list[str] = []
        explicit = table[table["input_source"].astype(str) != SOURCE_DEFAULT_SPIKES]
        for _, row in explicit.iterrows():
            metrics = Path(str(row["path"])).with_name("metrics.json")
            if not metrics.is_file():
                mismatches.append(f"MISSING_METRICS {row['config_id']}")
                continue
            try:
                cfg = json.loads(metrics.read_text(encoding="utf-8")).get("cfg") or {}
            except (OSError, json.JSONDecodeError):
                mismatches.append(f"BAD_METRICS {row['config_id']}")
                continue
            inp = str(cfg.get("input") or "").strip().lower()
            if inp and inp != str(row["input_variant"]).strip().lower():
                mismatches.append(
                    f"INPUT_MISMATCH {row['config_id']} cfg={inp} variant={row['input_variant']}"
                )
        if mismatches:
            audit_lines += ["", "## Mismatches", ""]
            audit_lines.extend(f"- {m}" for m in mismatches[:200])
        else:
            audit_lines += [
                "",
                "## Mismatches",
                "",
                "- None found among explicit jobs with readable metrics.json.",
            ]
        write_run_file(
            out_dir,
            "consistency_audit.md",
            "\n".join(audit_lines) + "\n",
            reason="consistency audit",
        )

    tables["headline_table"] = pd.DataFrame(headlines) if headlines else pd.DataFrame()
    if per_rows:
        write_run_file(
            out_dir,
            "per_mouse_skill.csv",
            pd.DataFrame(per_rows).to_csv(index=False),
            reason="per-mouse paired skill rows",
        )

    written: dict[str, Path] = {}
    for name, df in tables.items():
        dest = f"{name}.csv"
        write_run_file(out_dir, dest, df.to_csv(index=False), reason=f"rg0 {name}")
        written[name] = Path(out_dir) / dest
    write_run_file(
        out_dir,
        "margins.json",
        json.dumps(blobs.get("margins") or {}, indent=2, sort_keys=True) + "\n",
        reason="rg0 margins",
    )
    if blobs.get("curve_test"):
        write_run_file(
            out_dir,
            "curve_test.json",
            json.dumps(blobs["curve_test"], indent=2, default=str) + "\n",
            reason="41-bin cluster-mass test",
        )
    if blobs.get("onset_repro"):
        write_run_file(
            out_dir,
            "onset_repro.json",
            json.dumps(blobs["onset_repro"], indent=2, sort_keys=True) + "\n",
            reason="sticky onset reproduction vs saved onset_true_s",
        )
    if not (Path(out_dir) / "consistency_audit.md").exists():
        n_all = int(len(units)) if len(units) else 0
        n_motor = (
            int(units["brain_area"].astype(str).str.startswith(("MOp", "MOs")).sum())
            if len(units) and "brain_area" in units.columns
            else 0
        )
        write_run_file(
            out_dir,
            "consistency_audit.md",
            (
                "# Consistency audit\n\n"
                "Registry was empty or lacked pair columns; no jobs to audit.\n\n"
                f"{consistency_audit_unit_counts_block(n_all, n_motor)}\n"
            ),
            reason="consistency audit stub",
        )
    if not (Path(out_dir) / "delayed_agreement.csv").exists() and agree_ids:
        paw_set = (
            set(delayed_paw.index[delayed_paw.fillna(False).astype(bool)].astype(str))
            if len(delayed_paw)
            else set()
        )
        fm_set = (
            set(delayed_fm.index[delayed_fm.fillna(False).astype(bool)].astype(str))
            if len(delayed_fm)
            else set()
        )
        write_run_file(
            out_dir,
            "delayed_agreement.csv",
            delayed_agreement_2x2(
                agree_ids, paw_set, fm_set, population="eligible_n_bins_ge_13"
            ).to_csv(index=False),
            reason="delayed-trial 2x2 fallback",
        )
    write_rg0_report(out_dir)
    written["rg0_report"] = Path(out_dir) / "rg0_report.md"
    written["margins"] = Path(out_dir) / "margins.json"
    return written
