#!/usr/bin/env python3
"""Publication figures for RightContra paw-speed decoding (IBL BWM).

Never opens model.pt. Never walks LFPFuse/jobs. Reads named holdout packs,
LFPFuse/paw_speed/scores.csv, and lfp_vs_spikes_analysis.json only.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path("/Users/Stefan/Desktop/BrainMap/BehaviorRes")
JOBS = ROOT / "LFPFuse" / "paw_speed" / "jobs"
SCORES = ROOT / "LFPFuse" / "paw_speed" / "scores.csv"
ANALYSIS = ROOT / "lfp_vs_spikes_analysis.json"
OUT = Path("/Users/Stefan/Desktop/paper_figures_rightcontra")
ZIP_PATH = Path("/Users/Stefan/Desktop/paper_figures_rightcontra.zip")

JOBS_BY_INPUT = {
    "spikes": "020_LTO_5_hard_private_atlas_instant_transformer_spikes",
    "lfp": "021_LTO_5_hard_private_atlas_instant_transformer_lfp",
    "lfp_nogamma": "022_LTO_5_hard_private_atlas_instant_transformer_lfp_nogamma",
    "spike_lfp": "023_LTO_5_hard_private_atlas_instant_transformer_spike_lfp",
    "spike_lfp_nogamma": "024_LTO_5_hard_private_atlas_instant_transformer_spike_lfp_nogamma",
}

DT = 0.02
NB = 60
TMAX = 1.2
VMAX = 1600.0
RNG = np.random.default_rng(20241201)
N_BOOT = 8000
N_PERM = 8000

C = {
    "true": "#111111",
    "spikes": "#0072B2",
    "lfp": "#E69F00",
    "spike_lfp": "#009E73",
    "lfp_nogamma": "#D55E00",
    "spike_lfp_nogamma": "#CC79A7",
    "grid": "#E6E6E6",
    "muted": "#6B6B6B",
}
LABEL = {
    "spikes": "Spikes",
    "lfp": "LFP",
    "spike_lfp": "Spikes+LFP",
    "lfp_nogamma": "LFP no high-γ",
    "spike_lfp_nogamma": "Spikes+LFP no high-γ",
}
BANDS = ["delta", "theta", "alpha", "beta", "low_gamma", "high_gamma"]
BAND_LBL = ["δ", "θ", "α", "β", "low-γ", "high-γ"]
FUSE_ORDER = ["concat", "gate", "residual", "xattn", "private"]
ASSOC_ORDER = ["hard", "soft", "graph"]
INPUT_ORDER = ["spikes", "lfp", "lfp_nogamma", "spike_lfp", "spike_lfp_nogamma"]
EVAL_ORDER = ["LTO", "LSO", "LMO"]
MODEL_LBL = {"gru": "GRU", "a1tf": "A1 transformer", "anat": "Anat transformer"}

SPEED_CMAP = LinearSegmentedColormap.from_list(
    "paw",
    ["#0d0c1d", "#3b0f70", "#8c2981", "#de4968", "#fe9f6d", "#fde2a3"],
    N=256,
)
DELTA_CMAP = LinearSegmentedColormap.from_list(
    "delta",
    ["#3b4cc0", "#7b9ff9", "#f7f7f7", "#f4a582", "#b2182b"],
    N=256,
)


def configure_mpl():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.5,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "axes.unicode_minus": False,
        }
    )


def r4(x):
    if x is None or (isinstance(x, (float, np.floating)) and not math.isfinite(float(x))):
        return None
    return round(float(x), 4)


def p_fmt(p):
    if p is None or not math.isfinite(p):
        return "n.a."
    if p < 1e-4:
        return "p < 0.0001"
    if p < 0.001:
        return f"p = {p:.1e}"
    return f"p = {p:.3f}"


def ci_fmt(lo, hi, digits=3):
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def savefig(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    fig.savefig(OUT / f"{stem}@2x.png", dpi=600)
    plt.close(fig)


def load_pack(name):
    jdir = JOBS / name
    csv_path = jdir / "holdout_trials.csv"
    npz_path = jdir / "holdout_curves.npz"
    if not csv_path.is_file() or not npz_path.is_file():
        raise SystemExit(f"missing named pack {jdir}")
    df = pd.read_csv(csv_path)
    with np.load(npz_path, allow_pickle=False) as z:
        ids = np.asarray(z["trial_i"], dtype=int).reshape(-1)
        n_bins = np.asarray(z["n_bins"], dtype=int).reshape(-1)
        y = np.asarray(z["y"], dtype=np.float64).reshape(-1)
        pred = np.asarray(z["pred"], dtype=np.float64).reshape(-1)
    curves = {}
    off = 0
    for tid, n in zip(ids, n_bins):
        n = int(n)
        curves[int(tid)] = (y[off : off + n].copy(), pred[off : off + n].copy())
        off += n
    rows = {}
    for rec in df.itertuples(index=False):
        k = (str(rec.eid), int(float(rec.trial_index)))
        tid = int(rec.trial_i)
        cy, cp = curves.get(tid, (None, None))
        rows[k] = {
            "trial_i": tid,
            "eid": str(rec.eid),
            "mouse": str(rec.mouse_id),
            "trial_index": int(float(rec.trial_index)),
            "n_bins": int(rec.n_bins),
            "r2": float(rec.r2) if math.isfinite(float(rec.r2)) else np.nan,
            "onset_abs": float(rec.onset_abs_s) if pd.notna(rec.onset_abs_s) else np.nan,
            "onset_err": float(rec.onset_err_s) if pd.notna(rec.onset_err_s) else np.nan,
            "onset_true": float(rec.onset_true_s) if pd.notna(rec.onset_true_s) else np.nan,
            "onset_pred": float(rec.onset_pred_s) if pd.notna(rec.onset_pred_s) else np.nan,
            "y": cy,
            "pred": cp,
        }
    return rows


def align_trials(packs):
    keys = None
    for rows in packs.values():
        ks = set(rows)
        keys = ks if keys is None else keys & ks
    keys = sorted(keys, key=lambda k: (k[0], k[1]))
    trials = []
    y_ref = packs["spikes"]
    for k in keys:
        y, _ = y_ref[k]["y"], y_ref[k]["pred"]
        if y is None:
            continue
        item = {
            "key": k,
            "eid": y_ref[k]["eid"],
            "mouse": y_ref[k]["mouse"],
            "n_bins": int(y_ref[k]["n_bins"]),
            "onset_true": y_ref[k]["onset_true"],
            "y": np.asarray(y, dtype=np.float64),
        }
        for inp, rows in packs.items():
            rec = rows[k]
            item[f"pred_{inp}"] = np.asarray(rec["pred"], dtype=np.float64)
            item[f"r2_{inp}"] = rec["r2"]
            item[f"onset_pred_{inp}"] = rec["onset_pred"]
            item[f"onset_abs_{inp}"] = rec["onset_abs"]
        n = min(item["n_bins"], item["y"].size, item["pred_spikes"].size)
        item["n_bins"] = n
        item["y"] = item["y"][:n]
        for inp in packs:
            item[f"pred_{inp}"] = item[f"pred_{inp}"][:n]
        trials.append(item)
    trials.sort(
        key=lambda t: (
            0 if math.isfinite(t["onset_true"]) else 1,
            t["onset_true"] if math.isfinite(t["onset_true"]) else 9e9,
            t["n_bins"],
            t["eid"],
        )
    )
    return trials


def pad_row(arr, n=NB):
    out = np.full(n, np.nan, dtype=np.float64)
    m = min(int(arr.size), n)
    out[:m] = arr[:m]
    return out


def fill_wait_still(row, onset, n_bins=None, dt=DT):
    """Draw pre-onset tracker holes as still (0 px/s). Trial-ended bins after onset stay NaN."""
    out = np.asarray(row, dtype=np.float64).copy()
    onset_ok = onset is not None and np.isfinite(onset)
    if onset_ok:
        end = min(out.size, max(0, int(np.floor(float(onset) / dt + 1e-12))))
    elif n_bins is not None:
        end = min(out.size, int(n_bins))
    else:
        return out
    sl = out[:end]
    sl[~np.isfinite(sl)] = 0.0
    return out


def raw_row(t, kind):
    arr = t["y"] if kind == "y" else t[f"pred_{kind}"]
    return fill_wait_still(pad_row(arr), t["onset_true"], t["n_bins"])


def heat_matrix(trials, kind):
    mat = np.vstack([raw_row(t, kind) for t in trials])
    mat = np.clip(mat, 0.0, VMAX)
    return mat


def abserr_matrix(trials, inp):
    rows = []
    for t in trials:
        y = raw_row(t, "y")
        p = raw_row(t, inp)
        e = np.abs(p - y)
        e[~np.isfinite(y) | ~np.isfinite(p)] = np.nan
        rows.append(e)
    return np.vstack(rows)


def concat_r2(trials, inp):
    ys, ps = [], []
    for t in trials:
        y = t["y"]
        p = t[f"pred_{inp}"]
        m = np.isfinite(y) & np.isfinite(p)
        if m.any():
            ys.append(y[m])
            ps.append(p[m])
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    return float(r2_score(y, p))


def bootstrap_ci(vals, stat=np.median, n=N_BOOT):
    vals = np.asarray(vals, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return (np.nan, np.nan, np.nan)
    boots = np.empty(n)
    for i in range(n):
        boots[i] = stat(RNG.choice(vals, size=vals.size, replace=True))
    lo, med, hi = np.percentile(boots, [2.5, 50, 97.5])
    return float(lo), float(med), float(hi)


def bootstrap_concat_delta(trials, a, b, n=N_BOOT):
    idx = np.arange(len(trials))
    deltas = np.empty(n)
    for i in range(n):
        take = RNG.choice(idx, size=idx.size, replace=True)
        sub = [trials[j] for j in take]
        deltas[i] = concat_r2(sub, b) - concat_r2(sub, a)
    lo, med, hi = np.percentile(deltas, [2.5, 50, 97.5])
    return float(lo), float(med), float(hi)


def perm_median(delta, n=N_PERM):
    delta = np.asarray(delta, dtype=np.float64)
    delta = delta[np.isfinite(delta)]
    obs = float(np.median(delta))
    count = 0
    for _ in range(n):
        signs = RNG.choice(np.array([-1.0, 1.0]), size=delta.size)
        if abs(float(np.median(delta * signs))) >= abs(obs):
            count += 1
    return obs, (count + 1) / (n + 1)


def wilcoxon_safe(x, y=None):
    if y is None:
        d = np.asarray(x, dtype=np.float64)
    else:
        d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    d = d[np.isfinite(d)]
    d = d[d != 0]
    if d.size < 8:
        return {"n": int(d.size), "stat": np.nan, "p": np.nan, "rb": np.nan}
    res = stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox", method="auto")
    n = d.size
    w = float(res.statistic)
    # rank-biserial: (2W / (n(n+1)/2)) - 1, with W = sum of positive ranks
    ranks = stats.rankdata(np.abs(d))
    wpos = float(ranks[d > 0].sum())
    r_max = n * (n + 1) / 2.0
    rb = (2.0 * wpos / r_max) - 1.0
    return {"n": int(n), "stat": w, "p": float(res.pvalue), "rb": float(rb), "wpos": wpos}


def cliffs_paired(delta):
    d = np.asarray(delta, dtype=np.float64)
    d = d[np.isfinite(d)]
    n_pos = int((d > 0).sum())
    n_neg = int((d < 0).sum())
    n_tie = int((d == 0).sum())
    n = n_pos + n_neg + n_tie
    return (n_pos - n_neg) / n if n else np.nan, n_pos, n_neg, n_tie


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    mask = np.isfinite(p)
    m = int(mask.sum())
    if m == 0:
        return out
    order = np.argsort(p[mask])
    ranked = p[mask][order]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    tmp = np.empty(m)
    tmp[order] = adj
    out[mask] = tmp
    return out


def pitman_morgan(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 8:
        return np.nan, np.nan
    d = x - y
    s = x + y
    r, p = stats.pearsonr(d, s)
    return float(r), float(p)


def _mean_with_min(mat, min_n=8):
    n = np.sum(np.isfinite(mat), axis=0)
    with np.errstate(all="ignore"):
        mu = np.nanmean(mat, axis=0)
    mu[n < min_n] = np.nan
    return mu


def quintile_traces(trials, kind, align="stim", n_q=5, half=10, min_n=8):
    ons = np.array([t["onset_true"] for t in trials], dtype=float)
    ok = np.isfinite(ons)
    valid = [t for t, k in zip(trials, ok) if k]
    ons = ons[ok]
    edges = np.quantile(ons, np.linspace(0, 1, n_q + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    series = []
    meta = []
    t_stim = np.arange(NB) * DT
    t_oa = np.arange(-half, 25) * DT
    for i in range(n_q):
        grp = [t for t in valid if edges[i] < t["onset_true"] <= edges[i + 1]]
        if not grp:
            continue
        on_med = float(np.median([t["onset_true"] for t in grp]))
        if align == "stim":
            mat = np.vstack(
                [pad_row(t["y"] if kind == "y" else t[f"pred_{kind}"]) for t in grp]
            )
            mu = _mean_with_min(mat, min_n=min_n)
            series.append((t_stim, mu))
        else:
            rows = []
            for t in grp:
                arr = t["y"] if kind == "y" else t[f"pred_{kind}"]
                on_bin = int(round(t["onset_true"] / DT))
                row = np.full(half + 25, np.nan)
                for j, rel in enumerate(range(-half, 25)):
                    b = on_bin + rel
                    if 0 <= b < arr.size:
                        row[j] = arr[b]
                rows.append(row)
            mu = _mean_with_min(np.vstack(rows), min_n=min_n)
            series.append((t_oa, mu))
        meta.append({"n": len(grp), "on_med": on_med, "on_lo": float(edges[i]), "on_hi": float(edges[i + 1])})
    return series, meta


def winner_of(t, inputs=("spikes", "lfp", "spike_lfp")):
    vals = [(inp, t[f"r2_{inp}"]) for inp in inputs]
    vals = [(i, v) for i, v in vals if math.isfinite(v)]
    if not vals:
        return "none"
    best = max(v for _, v in vals)
    winners = [i for i, v in vals if abs(v - best) < 1e-12]
    return winners[0] if len(winners) == 1 else "tie"


def compute_stats(trials):
    r_s = np.array([t["r2_spikes"] for t in trials], float)
    r_l = np.array([t["r2_lfp"] for t in trials], float)
    r_f = np.array([t["r2_spike_lfp"] for t in trials], float)
    r_lg = np.array([t["r2_lfp_nogamma"] for t in trials], float)
    r_fg = np.array([t["r2_spike_lfp_nogamma"] for t in trials], float)

    pairs = {
        "fuse_minus_spikes": r_f - r_s,
        "lfp_minus_spikes": r_l - r_s,
        "fuse_minus_lfp": r_f - r_l,
        "lfp_minus_lfp_nogamma": r_l - r_lg,
        "fuse_minus_fuse_nogamma": r_f - r_fg,
    }
    out = {
        "n_trials": len(trials),
        "fold": "LTO lto05 hard-private atlas instant transformer",
        "caveat": (
            "n=265 is one LTO block (25–30% of each session), not full CV. "
            "Paired tests ask whether these two decoders differ on this fold."
        ),
        "concat_r2": {k: concat_r2(trials, k) for k in JOBS_BY_INPUT},
        "median_trial_r2": {
            "spikes": float(np.nanmedian(r_s)),
            "lfp": float(np.nanmedian(r_l)),
            "spike_lfp": float(np.nanmedian(r_f)),
            "lfp_nogamma": float(np.nanmedian(r_lg)),
            "spike_lfp_nogamma": float(np.nanmedian(r_fg)),
        },
        "mean_trial_r2": {
            "spikes": float(np.nanmean(r_s)),
            "lfp": float(np.nanmean(r_l)),
            "spike_lfp": float(np.nanmean(r_f)),
        },
        "n_fuse_gt_spikes": int(np.nansum(r_f > r_s)),
        "n_spikes_gt_fuse": int(np.nansum(r_s > r_f)),
        "n_lfp_gt_spikes": int(np.nansum(r_l > r_s)),
        "n_spikes_gt_lfp": int(np.nansum(r_s > r_l)),
        "n_both_ge_0.3": int(np.nansum((r_s >= 0.3) & (r_l >= 0.3))),
        "pairs": {},
    }
    for name, d in pairs.items():
        w = wilcoxon_safe(d)
        cliff, n_pos, n_neg, n_tie = cliffs_paired(d)
        med_lo, med, med_hi = bootstrap_ci(d, np.median)
        mean_lo, mean, mean_hi = bootstrap_ci(d, np.mean)
        obs, p_perm = perm_median(d)
        out["pairs"][name] = {
            "median_delta": r4(np.nanmedian(d)),
            "mean_delta": r4(np.nanmean(d)),
            "median_ci": [r4(med_lo), r4(med_hi)],
            "mean_ci": [r4(mean_lo), r4(mean_hi)],
            "wilcoxon": {
                k: (None if isinstance(v, float) and not math.isfinite(v) else (float(v) if k == "p" else r4(v) if isinstance(v, float) else v))
                for k, v in w.items()
            },
            "cliffs_delta": r4(cliff),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_tie": n_tie,
            "perm_median": r4(obs),
            "perm_p": r4(p_perm),
        }

    for a, b in [("spikes", "spike_lfp"), ("spikes", "lfp"), ("lfp", "spike_lfp")]:
        lo, med, hi = bootstrap_concat_delta(trials, a, b)
        key = f"concat_{b}_minus_{a}"
        out[key] = {
            "point": r4(concat_r2(trials, b) - concat_r2(trials, a)),
            "boot_ci": [r4(lo), r4(hi)],
            "boot_median": r4(med),
        }

    on_t = np.array([t["onset_true"] for t in trials], float)
    onset = {}
    for inp in ("spikes", "lfp", "spike_lfp"):
        on_p = np.array([t[f"onset_pred_{inp}"] for t in trials], float)
        on_a = np.array([t[f"onset_abs_{inp}"] for t in trials], float)
        m = np.isfinite(on_t) & np.isfinite(on_p)
        r_pm, p_pm = pitman_morgan(on_t[m], on_p[m])
        lev = stats.levene(on_t[m], on_p[m]) if m.sum() > 8 else None
        onset[inp] = {
            "true_sd": r4(np.nanstd(on_t, ddof=1)),
            "pred_sd": r4(np.nanstd(on_p, ddof=1)),
            "true_median": r4(np.nanmedian(on_t)),
            "pred_median": r4(np.nanmedian(on_p)),
            "mae_median": r4(np.nanmedian(on_a)),
            "mae_mean": r4(np.nanmean(on_a)),
            "pearson_true_pred": r4(float(stats.pearsonr(on_t[m], on_p[m]).statistic)) if m.sum() > 8 else None,
            "pitman_morgan_r": r4(r_pm),
            "pitman_morgan_p": None if not math.isfinite(p_pm) else float(p_pm),
            "levene_p": None if lev is None else float(lev.pvalue),
        }
    w_on = wilcoxon_safe(
        np.array([t["onset_abs_spike_lfp"] for t in trials], float),
        np.array([t["onset_abs_spikes"] for t in trials], float),
    )
    onset["fuse_vs_spikes_abs_wilcoxon"] = w_on
    out["onset"] = onset

    # time-resolved MSE
    t_mse = {}
    p_by_t = []
    for inp in ("spikes", "lfp", "spike_lfp"):
        mse = np.full(NB, np.nan)
        n_t = np.zeros(NB, dtype=int)
        for tbin in range(NB):
            se = []
            for t in trials:
                if t["n_bins"] > tbin:
                    yv = t["y"][tbin]
                    pv = t[f"pred_{inp}"][tbin]
                    if np.isfinite(yv) and np.isfinite(pv):
                        se.append((pv - yv) ** 2)
            if se:
                mse[tbin] = float(np.mean(se))
                n_t[tbin] = len(se)
        t_mse[inp] = mse
        t_mse[f"n_{inp}"] = n_t
    p_time = np.full(NB, np.nan)
    for tbin in range(NB):
        d = []
        for t in trials:
            if t["n_bins"] > tbin:
                yv = t["y"][tbin]
                a = t["pred_spikes"][tbin]
                b = t["pred_spike_lfp"][tbin]
                if np.isfinite(yv) and np.isfinite(a) and np.isfinite(b):
                    d.append((b - yv) ** 2 - (a - yv) ** 2)
        if len(d) >= 20:
            w = wilcoxon_safe(np.array(d))
            p_time[tbin] = w["p"]
    t_mse["p_fuse_vs_spikes"] = p_time
    t_mse["q_fuse_vs_spikes"] = bh_fdr(p_time)
    t_mse["time_s"] = np.arange(NB) * DT
    out["time_resolved"] = {
        "mse_spikes": [r4(v) for v in t_mse["spikes"]],
        "mse_lfp": [r4(v) for v in t_mse["lfp"]],
        "mse_spike_lfp": [r4(v) for v in t_mse["spike_lfp"]],
        "p": [r4(v) for v in p_time],
        "q": [r4(v) for v in t_mse["q_fuse_vs_spikes"]],
        "n_sig_q05": int(np.nansum(t_mse["q_fuse_vs_spikes"] < 0.05)),
    }
    out["_arrays"] = {
        "r_s": r_s,
        "r_l": r_l,
        "r_f": r_f,
        "r_lg": r_lg,
        "r_fg": r_fg,
        "t_mse": t_mse,
        "on_t": on_t,
    }
    return out


def add_banner(fig, txt):
    fig.text(0.01, 0.004, txt, fontsize=6.2, color=C["muted"], ha="left", va="bottom")


def add_fold_banner(fig, extra=""):
    txt = (
        "Single LTO block lto05 · hard-private · n=265 trials · 20 ms bins · "
        "not full CV. " + extra
    )
    add_banner(fig, txt)


def fig01_heatmaps(trials, st):
    mats = [
        ("True paw speed", heat_matrix(trials, "y")),
        ("Predicted · spikes", heat_matrix(trials, "spikes")),
        ("Predicted · LFP", heat_matrix(trials, "lfp")),
        ("Predicted · spikes+LFP", heat_matrix(trials, "spike_lfp")),
    ]
    e_s = abserr_matrix(trials, "spikes")
    e_f = abserr_matrix(trials, "spike_lfp")
    delta = e_f - e_s
    vmax_e = np.nanpercentile(np.concatenate([e_s.ravel(), e_f.ravel()]), 95)
    vmax_e = max(400.0, float(vmax_e))
    dlim = vmax_e * 0.6
    win_rgb = {
        "spikes": mpl.colors.to_rgb(C["spikes"]),
        "lfp": mpl.colors.to_rgb(C["lfp"]),
        "spike_lfp": mpl.colors.to_rgb(C["spike_lfp"]),
        "tie": (0.69, 0.69, 0.69),
        "none": (0.88, 0.88, 0.88),
    }
    win_img = np.array([win_rgb[winner_of(t)] for t in trials], dtype=float)[:, None, :]
    n = len(trials)
    ons = np.array([t["onset_true"] for t in trials], float)
    fig = plt.figure(figsize=(15.2, 7.2))
    outer = GridSpec(
        1, 2, figure=fig, width_ratios=[4.45, 1.28],
        wspace=0.18, left=0.05, right=0.97, top=0.86, bottom=0.16,
    )
    gs_sp = outer[0].subgridspec(
        1, 6, width_ratios=[0.045, 1, 1, 1, 1, 0.06], wspace=0.08,
    )
    gs_er = outer[1].subgridspec(1, 2, width_ratios=[1, 0.09], wspace=0.08)
    cmap = SPEED_CMAP.copy()
    cmap.set_bad("#f2f2f2")
    axw = fig.add_subplot(gs_sp[0, 0])
    axw.imshow(
        win_img, aspect="auto", interpolation="nearest", extent=[0, 1, n, 0],
    )
    axw.set_xticks([])
    axw.set_yticks([1, 50, 100, 150, 200, n])
    axw.set_ylabel("Holdout trials, sorted by true onset")
    axw.set_title("Win", fontsize=8, pad=4)
    axw.spines["top"].set_visible(True)
    axw.spines["right"].set_visible(True)
    im = None
    for i, (title, mat) in enumerate(mats):
        ax = fig.add_subplot(gs_sp[0, i + 1])
        im = ax.imshow(
            mat, aspect="auto", cmap=cmap, vmin=0, vmax=VMAX,
            interpolation="nearest", extent=[0, TMAX, n, 0],
        )
        ax.plot(np.clip(ons, 0, TMAX), np.arange(n) + 0.5, color="white", lw=1.4, alpha=0.9)
        ax.plot(np.clip(ons, 0, TMAX), np.arange(n) + 0.5, color="#111", lw=0.45, alpha=0.9)
        ax.set_xlim(0, TMAX)
        ax.set_ylim(n, 0)
        ax.set_title(title, pad=4)
        ax.set_xlabel("Time from stimOn (s)")
        ax.set_yticks([1, 50, 100, 150, 200, n])
        ax.set_yticklabels([])
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
    cax = fig.add_subplot(gs_sp[0, 5])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Paw speed (px/s)")
    cb.outline.set_linewidth(0.4)

    dmap = DELTA_CMAP.copy()
    dmap.set_bad("#f2f2f2")
    axd = fig.add_subplot(gs_er[0, 0])
    imd = axd.imshow(
        delta, aspect="auto", cmap=dmap,
        norm=TwoSlopeNorm(vmin=-dlim, vcenter=0.0, vmax=dlim),
        interpolation="nearest", extent=[0, TMAX, n, 0],
    )
    axd.plot(np.clip(ons, 0, TMAX), np.arange(n) + 0.5, color="white", lw=0.7, alpha=0.85)
    axd.plot(np.clip(ons, 0, TMAX), np.arange(n) + 0.5, color="#111", lw=0.3, alpha=0.85)
    axd.set_xlim(0, TMAX)
    axd.set_ylim(n, 0)
    axd.set_title("Δ |error|  (fused − spikes)", pad=4)
    axd.set_xlabel("Time from stimOn (s)")
    axd.set_yticks([1, 50, 100, 150, 200, n])
    axd.set_yticklabels([])
    axd.spines["top"].set_visible(True)
    axd.spines["right"].set_visible(True)
    caxd = fig.add_subplot(gs_er[0, 1])
    cbd = fig.colorbar(imd, cax=caxd)
    cbd.set_label("Fused better  ←  →  spikes better")
    cbd.outline.set_linewidth(0.4)

    handles = [
        Patch(facecolor=C["spikes"], label="Spikes highest trial R²"),
        Patch(facecolor=C["lfp"], label="LFP highest"),
        Patch(facecolor=C["spike_lfp"], label="Spikes+LFP highest"),
        Line2D([0], [0], color="#111", lw=1.1, label="True sticky onset"),
    ]
    fig.legend(handles=handles, loc="lower left", ncol=4, bbox_to_anchor=(0.05, 0.015), frameon=False)
    d = st["pairs"]["fuse_minus_spikes"]
    fig.suptitle(
        "Figure 1. True movement walks with wait time. Predicted movement is a ~150 ms stimOn-aligned reach.\n"
        f"Spikes+LFP vs spikes, this fold: median Δ trial R² = {d['median_delta']:+.3f}, {p_fmt(d['wilcoxon']['p'])} "
        f"({st['n_fuse_gt_spikes']}/{n} trials fused better). Right: Δ|error| (fused − spikes); blue = fused closer.",
        fontsize=10, y=0.98,
    )
    add_fold_banner(
        fig,
        "Left strip: which input won that trial. Speed clipped at 1600 px/s. "
        "Grey = trial ended. Pre-onset tracker holes drawn as still (0 px/s).",
    )
    savefig(fig, "fig01_rt_sorted_heatmaps")


def fig01b_error(trials, st):
    e_s = abserr_matrix(trials, "spikes")
    e_l = abserr_matrix(trials, "lfp")
    e_f = abserr_matrix(trials, "spike_lfp")
    delta = e_f - e_s
    fig = plt.figure(figsize=(11.2, 6.6))
    gs = GridSpec(1, 4, figure=fig, wspace=0.08, left=0.06, right=0.92, top=0.88, bottom=0.10)
    vmax_e = np.nanpercentile(np.concatenate([e_s.ravel(), e_l.ravel(), e_f.ravel()]), 95)
    vmax_e = max(400.0, float(vmax_e))
    err_cmap = plt.cm.mako if hasattr(plt.cm, "mako") else plt.cm.viridis
    panels = [
        ("|error| spikes", e_s, err_cmap, 0, vmax_e, "Absolute error (px/s)"),
        ("|error| LFP", e_l, err_cmap, 0, vmax_e, "Absolute error (px/s)"),
        ("|error| spikes+LFP", e_f, err_cmap, 0, vmax_e, "Absolute error (px/s)"),
        ("Δ |error|  (fused − spikes)", delta, DELTA_CMAP, -vmax_e * 0.6, vmax_e * 0.6, "Fused better ←  → spikes better"),
    ]
    for i, (title, mat, cmap, vmin, vmax, clab) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        cmap = cmap.copy()
        cmap.set_bad("#f4f4f4")
        if i == 3:
            norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
            im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest",
                           extent=[0, TMAX, len(trials), 0])
        else:
            im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest",
                           extent=[0, TMAX, len(trials), 0])
        ons = np.array([t["onset_true"] for t in trials], float)
        ax.plot(np.clip(ons, 0, TMAX), np.arange(len(trials)) + 0.5, color="white", lw=0.6, alpha=0.8)
        ax.set_title(title)
        ax.set_xlabel("Time from stimOn (s)")
        if i == 0:
            ax.set_ylabel("Trials sorted by true onset")
        else:
            ax.set_yticklabels([])
        cax = ax.inset_axes([0.0, -0.12, 1.0, 0.03])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_label(clab, fontsize=7)
        cb.ax.tick_params(labelsize=6)
    fig.suptitle(
        "Figure 1b. Where fusion helps. Blue = fused closer to truth than spikes; red = spikes closer.",
        fontsize=10,
        y=0.98,
    )
    add_fold_banner(fig, "Same trial order as Figure 1. White/black line = true onset.")
    savefig(fig, "fig01b_absolute_error")


def fig02_quintiles(trials):
    kinds = [("y", "True"), ("spikes", "Spikes"), ("lfp", "LFP"), ("spike_lfp", "Spikes+LFP")]
    colors_q = ["#4c78a8", "#54a24b", "#eeca3b", "#f58518", "#e45756"]
    fig, axes = plt.subplots(2, 4, figsize=(11.4, 6.4), sharey="row")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.12, wspace=0.12, hspace=0.38)
    stim0, meta = quintile_traces(trials, "y", align="stim")
    for col, (kind, title) in enumerate(kinds):
        stim, _ = quintile_traces(trials, kind, align="stim")
        oa, _ = quintile_traces(trials, kind, align="onset")
        ax = axes[0, col]
        for i, ((t, mu), m) in enumerate(zip(stim, meta)):
            ax.plot(t, mu, color=colors_q[i], lw=1.6,
                    label=f"Q{i+1}  {int(round(m['on_med']*1000))} ms  n={m['n']}")
        ax.set_xlim(0, 0.7)
        ax.set_ylim(-40, 1400)
        ax.set_title(title)
        ax.set_xlabel("Time from stimOn (s)")
        if col == 0:
            ax.set_ylabel("Paw speed (px/s)")
        ax.axhline(0, color="#ddd", lw=0.4)
        ax = axes[1, col]
        for i, (t, mu) in enumerate(oa):
            ax.plot(t, mu, color=colors_q[i], lw=1.6)
        ax.axvline(0, color="#333", lw=0.7, ls="--")
        ax.set_xlim(-0.18, 0.40)
        ax.set_ylim(-40, 1400)
        ax.set_xlabel("Time from true onset (s)")
        if col == 0:
            ax.set_ylabel("Paw speed (px/s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.52, 0.015), frameon=False)
    axes[0, 0].text(0.03, 0.96, "StimOn-aligned", transform=axes[0, 0].transAxes, va="top", fontweight="bold", fontsize=8)
    axes[1, 0].text(0.03, 0.96, "Onset-aligned", transform=axes[1, 0].transAxes, va="top", fontweight="bold", fontsize=8)
    fig.suptitle(
        "Figure 2. True peaks walk with RT. Spike, LFP, and fused peaks stay near the canonical 150 ms clock.\n"
        "Onset-aligned (bottom): late-RT quintiles have already fired before the animal moves.",
        fontsize=10, y=0.99,
    )
    add_fold_banner(fig, "Quintiles of true sticky onset. Lines stop when fewer than 8 trials contribute. Same trials in every column.")
    savefig(fig, "fig02_quintile_traces")


def fig03_onset(trials, st):
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.78, bottom=0.16, wspace=0.12)
    xmax = 0.9
    subtitles = {
        "spikes": "Spikes: a 140 ms clock",
        "lfp": "LFP: more spread, still early",
        "spike_lfp": "Spikes+LFP: tracks RT better",
    }
    for ax, inp in zip(axes, ("spikes", "lfp", "spike_lfp")):
        xt, yp = [], []
        for t in trials:
            if math.isfinite(t["onset_true"]) and math.isfinite(t[f"onset_pred_{inp}"]):
                xt.append(min(t["onset_true"], xmax))
                yp.append(min(t[f"onset_pred_{inp}"], xmax))
        ax.scatter(xt, yp, s=13, c=C[inp], alpha=0.55, linewidths=0, zorder=3)
        ax.plot([0, xmax], [0, xmax], ls="--", color="#444", lw=0.8, zorder=2)
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, xmax)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("True onset (s)")
        if ax is axes[0]:
            ax.set_ylabel("Predicted onset (s)")
        o = st["onset"][inp]
        ax.set_title(subtitles[inp])
        ax.text(
            0.05, 0.95,
            f"pred SD {1000*o['pred_sd']:.0f} ms\ntrue SD {1000*o['true_sd']:.0f} ms\n"
            f"median |err| {1000*o['mae_median']:.0f} ms\nr = {o['pearson_true_pred']:.2f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.6, color="#222",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#ddd", alpha=0.92),
        )
    fig.suptitle(
        "Figure 3. Spikes fire a clock (SD 35 ms vs true 256 ms). LFP and fusion recover some wait-time diversity,\n"
        "but all three remain under-dispersed. Fusion vs spikes |onset error|: "
        f"{p_fmt(st['onset']['fuse_vs_spikes_abs_wilcoxon']['p'])}.",
        fontsize=10, y=0.98,
    )
    add_fold_banner(fig, "Dashed = identity. Points clipped at 0.9 s for display; stats use unclipped values. Pitman-Morgan p < 0.0001 for all three (unequal paired variance).")
    savefig(fig, "fig03_onset_identity")


def rain(ax, data, color, x, width=0.18):
    data = np.asarray(data, float)
    data = data[np.isfinite(data)]
    jitter = RNG.normal(0, width * 0.28, size=data.size)
    ax.scatter(x + jitter, data, s=6, c=color, alpha=0.28, linewidths=0, zorder=2)
    q1, med, q3 = np.percentile(data, [25, 50, 75])
    ax.plot([x - width, x + width], [med, med], color=color, lw=2.0, zorder=4)
    ax.add_patch(
        plt.Rectangle((x - width, q1), 2 * width, q3 - q1, fill=False, ec=color, lw=1.1, zorder=3)
    )


def fig04_stats(trials, st):
    r_s, r_l, r_f = st["_arrays"]["r_s"], st["_arrays"]["r_l"], st["_arrays"]["r_f"]
    fig = plt.figure(figsize=(11.2, 7.6))
    gs = GridSpec(2, 3, figure=fig, wspace=0.32, hspace=0.38, left=0.07, right=0.98, top=0.90, bottom=0.08)

    ax = fig.add_subplot(gs[0, 0])
    lo, hi = -0.5, 1.02
    ax.axhline(0, color="#ddd", lw=0.6)
    ax.axvline(0, color="#ddd", lw=0.6)
    ax.plot([lo, hi], [lo, hi], ls="--", color="#444", lw=0.8)
    ax.scatter(r_s, r_f, s=14, c=C["spike_lfp"], alpha=0.55, linewidths=0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Spikes trial R²")
    ax.set_ylabel("Spikes+LFP trial R²")
    ax.set_title("A  Fused vs spikes, trial R²")
    d = st["pairs"]["fuse_minus_spikes"]
    ax.text(
        0.04, 0.04,
        f"fused > spikes: {st['n_fuse_gt_spikes']}/{st['n_trials']}\n"
        f"median Δ = {d['median_delta']:+.3f}\n"
        f"Wilcoxon {p_fmt(d['wilcoxon']['p'])}\n"
        f"rank-biserial = {d['wilcoxon']['rb']:+.2f}",
        transform=ax.transAxes, va="bottom", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#ddd"),
    )

    ax = fig.add_subplot(gs[0, 1])
    ax.axhline(0, color="#ddd", lw=0.6)
    ax.axvline(0, color="#ddd", lw=0.6)
    ax.plot([lo, hi], [lo, hi], ls="--", color="#444", lw=0.8)
    ax.scatter(r_s, r_l, s=14, c=C["lfp"], alpha=0.55, linewidths=0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Spikes trial R²")
    ax.set_ylabel("LFP trial R²")
    ax.set_title("B  LFP vs spikes, trial R²")
    d2 = st["pairs"]["lfp_minus_spikes"]
    ax.text(
        0.04, 0.04,
        f"LFP > spikes: {st['n_lfp_gt_spikes']}/{st['n_trials']}\n"
        f"median Δ = {d2['median_delta']:+.3f}\n"
        f"Wilcoxon {p_fmt(d2['wilcoxon']['p'])}\n"
        f"both R²≥0.3: {st['n_both_ge_0.3']}",
        transform=ax.transAxes, va="bottom", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#ddd"),
    )

    ax = fig.add_subplot(gs[0, 2])
    delta = r_f - r_s
    delta = delta[np.isfinite(delta)]
    bins = np.linspace(-0.8, 0.8, 33)
    ax.hist(delta, bins=bins, color=C["spike_lfp"], alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="#111", lw=0.8)
    ax.axvline(np.median(delta), color=C["spike_lfp"], lw=1.4)
    lo_ci, _, hi_ci = bootstrap_ci(delta, np.median)
    ax.axvspan(lo_ci, hi_ci, color=C["spike_lfp"], alpha=0.15)
    ax.set_xlabel("Δ trial R²  (spikes+LFP − spikes)")
    ax.set_ylabel("Trials")
    ax.set_title("C  Paired gain from fusion")
    ax.text(
        0.97, 0.96,
        f"bootstrap 95% CI of median\n{ci_fmt(lo_ci, hi_ci)}\n"
        f"perm. {p_fmt(d['perm_p'])}",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.8,
    )

    ax = fig.add_subplot(gs[1, 0])
    clip = np.clip
    rain(ax, clip(r_s, -1.5, 1.0), C["spikes"], 0)
    rain(ax, clip(r_l, -1.5, 1.0), C["lfp"], 1)
    rain(ax, clip(r_f, -1.5, 1.0), C["spike_lfp"], 2)
    ax.set_xticks([0, 1, 2], ["Spikes", "LFP", "Spikes+LFP"])
    ax.set_ylabel("Trial R² (clipped at −1.5)")
    ax.set_title("D  Trial R² by input")
    ax.axhline(0, color="#ddd", lw=0.6)
    for i, lab in enumerate(["spikes", "lfp", "spike_lfp"]):
        ax.text(i, 1.05, f"med {st['median_trial_r2'][lab]:.2f}", ha="center", fontsize=6.5, color=C[lab])

    ax = fig.add_subplot(gs[1, 1])
    names = ["concat R²", "median trial R²"]
    xs = np.arange(len(names))
    w = 0.25
    concat = st["concat_r2"]
    med = st["median_trial_r2"]
    for j, inp in enumerate(("spikes", "lfp", "spike_lfp")):
        vals = [concat[inp], med[inp]]
        ax.bar(xs + (j - 1) * w, vals, w, color=C[inp], label=LABEL[inp], zorder=3)
    ax.set_xticks(xs, names)
    ax.set_ylabel("R²")
    ax.set_title("E  Concat vs median trial R²")
    ax.legend(loc="upper right")
    ax.axhline(0, color="#ddd", lw=0.5)
    ax.set_ylim(-0.05, 0.45)
    cf = st["concat_spike_lfp_minus_spikes"]
    ax.text(
        0.03, 0.97,
        f"concat Δ fused−spikes = {cf['point']:+.3f}\nboot 95% CI {ci_fmt(*cf['boot_ci'])}\n"
        + ("CI includes 0" if cf["boot_ci"][0] <= 0 <= cf["boot_ci"][1] else "CI excludes 0"),
        transform=ax.transAxes, va="top", fontsize=6.6,
    )

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    rows = [
        ("Paired tests on this fold (n=265)", ""),
        ("Spikes+LFP vs spikes, trial R²", f"{p_fmt(d['wilcoxon']['p'])}  Δmed={d['median_delta']:+.3f}"),
        ("LFP vs spikes, trial R²", f"{p_fmt(d2['wilcoxon']['p'])}  Δmed={d2['median_delta']:+.3f}"),
        ("Spikes+LFP vs LFP, trial R²",
         f"{p_fmt(st['pairs']['fuse_minus_lfp']['wilcoxon']['p'])}  Δmed={st['pairs']['fuse_minus_lfp']['median_delta']:+.3f}"),
        ("Concat R² fused − spikes", f"{cf['point']:+.3f}  CI {ci_fmt(*cf['boot_ci'])}"),
        ("Concat R² LFP − spikes",
         f"{st['concat_lfp_minus_spikes']['point']:+.3f}  CI {ci_fmt(*st['concat_lfp_minus_spikes']['boot_ci'])}"),
        ("Onset |err| fused vs spikes", p_fmt(st["onset"]["fuse_vs_spikes_abs_wilcoxon"]["p"])),
        ("True onset SD / spikes pred SD",
         f"{1000*st['onset']['spikes']['true_sd']:.0f} / {1000*st['onset']['spikes']['pred_sd']:.0f} ms"),
        ("", ""),
        ("Concat Δ CI includes 0; trial-level test does not.", ""),
        ("This is one LTO block, not mouse-level CV.", ""),
        ("Clean full-CV (Fig. 7) is the transfer result.", ""),
    ]
    y = 0.98
    for a, b in rows:
        weight = "bold" if b == "" and a else "normal"
        ax.text(0.0, y, a, fontsize=7.0, fontweight=weight, va="top", transform=ax.transAxes)
        ax.text(1.0, y, b, fontsize=7.0, va="top", ha="right", transform=ax.transAxes, family="monospace")
        y -= 0.078
    ax.set_title("F  What you can claim", loc="left")
    fig.suptitle(
        "Figure 4. On this fold, spikes+LFP is a small but detectable trial-level gain over spikes. LFP-only is not worse — it is a different decoder.",
        fontsize=10,
        y=0.98,
    )
    add_fold_banner(fig, "Wilcoxon signed-rank on paired trial R²; bootstrap 8,000; permutation of difference signs 8,000.")
    savefig(fig, "fig04_paired_statistics")


def fig05_time(st):
    t = st["_arrays"]["t_mse"]
    time = t["time_s"]
    rmse = {k: np.sqrt(np.clip(t[k], 0, None)) for k in ("spikes", "lfp", "spike_lfp")}
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.0), sharex=True, gridspec_kw={"height_ratios": [1.2, 0.9]})
    fig.subplots_adjust(left=0.12, right=0.97, top=0.88, bottom=0.10, hspace=0.28)
    ax = axes[0]
    ax.plot(time, rmse["spikes"], color=C["spikes"], lw=1.8, label="Spikes")
    ax.plot(time, rmse["lfp"], color=C["lfp"], lw=1.8, label="LFP")
    ax.plot(time, rmse["spike_lfp"], color=C["spike_lfp"], lw=1.8, label="Spikes+LFP")
    ax.set_ylabel("RMSE (px/s)")
    ax.set_title("A  Time-resolved RMSE")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 1.0)

    ax = axes[1]
    dlt = rmse["spike_lfp"] - rmse["spikes"]
    ax.plot(time, dlt, color="#333", lw=1.6)
    ax.axhline(0, color="#888", lw=0.7)
    q = t["q_fuse_vs_spikes"]
    # only mark FDR hits after movement typically starts, and where |dRMSE| > 20 px/s
    sig = np.isfinite(q) & (q < 0.05) & (time >= 0.08) & (np.abs(dlt) >= 20)
    ax.scatter(time[sig], dlt[sig], c=C["spike_lfp"], s=22, zorder=3, label="BH q < 0.05 and |dRMSE| >= 20")
    ax.set_xlabel("Time from stimOn (s)")
    ax.set_ylabel("RMSE fused − RMSE spikes")
    ax.set_title("B  Fusion gain over time (negative = fused closer)")
    ax.legend(loc="upper right", fontsize=6.5)
    fig.suptitle(
        "Figure 5. Fusion does not rewrite the 150 ms template. RMSE drops a little around and after the canonical reach.",
        fontsize=10, y=0.98,
    )
    add_fold_banner(fig, "Paired Wilcoxon on squared error at each 20 ms bin; Benjamini-Hochberg FDR across bins. Early still-period hits omitted from markers.")
    savefig(fig, "fig05_time_resolved_error")


def _core_scores(scores):
    core = scores[
        (scores["pos"] == "atlas")
        & (scores["encoder"] == "instant")
        & (scores["temporal"] == "transformer")
        & (scores["objective"] == "trace")
        & (scores["loss"] == "mse")
    ].copy()
    core["fuse"] = pd.Categorical(core["fuse"], FUSE_ORDER, ordered=True)
    core["assoc"] = pd.Categorical(core["assoc"], ASSOC_ORDER, ordered=True)
    return core


def _mean_r2(sub, assoc, fuse, inp):
    hit = sub[(sub["assoc"] == assoc) & (sub["fuse"] == fuse) & (sub["input"] == inp)]["fold_concat_r2"]
    return float(hit.mean()) if len(hit) else np.nan


def fig06_architectures(scores):
    core = _core_scores(scores)
    row_labs = [f"{a}/{f}" for a in ASSOC_ORDER for f in FUSE_ORDER]
    inputs_show = ["spikes", "lfp", "spike_lfp"]
    fig = plt.figure(figsize=(11.6, 8.6))
    gs = GridSpec(2, 3, figure=fig, hspace=0.32, wspace=0.38, left=0.12, right=0.92, top=0.90, bottom=0.08)
    for i, ev in enumerate(EVAL_ORDER):
        sub = core[core["eval"] == ev]
        mat = np.full((len(row_labs), 3), np.nan)
        for r, lab in enumerate(row_labs):
            a, f = lab.split("/")
            for c, inp in enumerate(inputs_show):
                mat[r, c] = _mean_r2(sub, a, f, inp)
        ax = fig.add_subplot(gs[0, i])
        norm = TwoSlopeNorm(vmin=-0.42, vcenter=0.0, vmax=0.32)
        im = ax.imshow(mat, cmap=DELTA_CMAP, norm=norm, aspect="auto")
        ax.set_xticks(range(3), [LABEL[c] for c in inputs_show], rotation=20, ha="right")
        ax.set_yticks(range(len(row_labs)), row_labs, fontsize=6)
        ax.set_title(f"{ev}  concat R²")
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                v = mat[r, c]
                if np.isfinite(v):
                    ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=5.6,
                            color="white" if (ev == "LTO" and v > 0.22) or (ev != "LTO" and abs(v) > 0.18) else "#111")
        if i == 0:
            ax.set_ylabel("Association / fuse head")
        if i == 2:
            cax = ax.inset_axes([1.04, 0.0, 0.05, 1.0])
            fig.colorbar(im, cax=cax, label="concat R²")

        dlt = np.full((len(ASSOC_ORDER), len(FUSE_ORDER)), np.nan)
        for ra, a in enumerate(ASSOC_ORDER):
            for cf, f in enumerate(FUSE_ORDER):
                spk = _mean_r2(sub, a, f, "spikes")
                fus = _mean_r2(sub, a, f, "spike_lfp")
                dlt[ra, cf] = fus - spk
        ax = fig.add_subplot(gs[1, i])
        im = ax.imshow(dlt, cmap=DELTA_CMAP, vmin=-0.20, vmax=0.20, aspect="auto")
        ax.set_xticks(range(len(FUSE_ORDER)), FUSE_ORDER, rotation=20, ha="right")
        ax.set_yticks(range(len(ASSOC_ORDER)), ASSOC_ORDER)
        ax.set_title(f"{ev}  fused − spikes")
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        for r in range(dlt.shape[0]):
            for c in range(dlt.shape[1]):
                v = dlt[r, c]
                if np.isfinite(v):
                    ax.text(c, r, f"{v:+.3f}", ha="center", va="center", fontsize=7)
        if i == 0:
            ax.set_ylabel("Association")
        if i == 2:
            cax = ax.inset_axes([1.04, 0.0, 0.05, 1.0])
            fig.colorbar(im, cax=cax, label="Δ concat R²")
    fig.suptitle(
        "Figure 6. Architecture × formulation. Hard/private fused is the LTO peak (+0.29). "
        "No association scheme or fuse head makes LFP or fusion beat spikes once the split leaves the session.",
        fontsize=10, y=0.98,
    )
    add_banner(
        fig,
        "LFPFuse scores.csv, atlas/instant/transformer/trace/mse. Rows = association (hard, soft, graph) / fuse head. "
        "LTO = one block (lto05). LSO/LMO = mean of available folds. Bottom: fused concat R² minus matched spikes run.",
    )
    savefig(fig, "fig06_fuse_architectures")


def fig07_clean(analysis):
    concat = analysis["perf"]["concat"]
    wins = analysis["perf"]["win_rates"]
    fig = plt.figure(figsize=(11.2, 6.8))
    gs = GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.28, left=0.07, right=0.98, top=0.88, bottom=0.10)
    models = ["gru", "a1tf", "anat"]
    inputs = ["spikes", "lfp", "spike_lfp"]
    for i, ev in enumerate(EVAL_ORDER):
        ax = fig.add_subplot(gs[0, i])
        xs = np.arange(len(models))
        w = 0.24
        rows = {r["model"]: r for r in concat if r["ev"] == ev}
        for j, inp in enumerate(inputs):
            means = [rows[m][f"{inp}_mean"] for m in models]
            sems = [rows[m][f"{inp}_sem"] for m in models]
            ax.bar(xs + (j - 1) * w, means, w, yerr=sems, color=C[inp], label=LABEL[inp] if i == 2 else None,
                   capsize=2, error_kw={"elinewidth": 0.8})
        ax.set_xticks(xs, [MODEL_LBL[m] for m in models], rotation=15, ha="right")
        ax.set_ylim(-0.05, 0.28)
        ax.axhline(0, color="#ddd", lw=0.5)
        ax.set_title(ev)
        if i == 0:
            ax.set_ylabel("Mean concat R² ± SEM")
        if i == 2:
            ax.legend(loc="upper right")

    for i, ev in enumerate(EVAL_ORDER):
        ax = fig.add_subplot(gs[1, i])
        rows = {r["model"]: r for r in wins if r["ev"] == ev}
        bottom = np.zeros(len(models))
        for inp, key, col in (
            ("spikes", "win_spikes", C["spikes"]),
            ("lfp", "win_lfp", C["lfp"]),
            ("spike_lfp", "win_slfp", C["spike_lfp"]),
        ):
            vals = np.array([rows[m][key] for m in models], float)
            ax.bar(np.arange(len(models)), vals, bottom=bottom, color=col, label=LABEL[inp] if i == 2 else None)
            bottom += vals
        ax.set_xticks(np.arange(len(models)), [MODEL_LBL[m] for m in models], rotation=15, ha="right")
        ax.set_ylim(0, 100)
        ax.set_title(f"{ev}  trial win %")
        if i == 0:
            ax.set_ylabel("Percent of matched trials")
        if i == 2:
            ax.legend(loc="upper right")
    fig.suptitle(
        "Figure 7. Clean full-CV: spikes transfer; LFP and fusion do not. LTO within-session ≠ LSO/LMO across mice.",
        fontsize=10,
        y=0.98,
    )
    add_banner(
        fig,
        "ExperimentsClean TRACE paw_speed — this is full CV, not the LFPFuse lto05 fold. "
        "LTO n=20 blocks; LSO n=35 sessions; LMO n=30 mice (spikes) / 32 (LFP). Error bars = SEM across folds.",
    )
    savefig(fig, "fig07_clean_cv_transfer")


def fig08_bands(analysis, scores):
    wsum = analysis["weights"]["summary"]
    attn = analysis["attn"]["inputs"]
    fig = plt.figure(figsize=(11.4, 7.8))
    gs = GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.30, left=0.07, right=0.98, top=0.88, bottom=0.10)

    ax = fig.add_subplot(gs[0, 0])
    xs = np.arange(len(BANDS))
    w = 0.22
    series = [
        ("gru_lfp", "GRU LFP", C["lfp"], 0),
        ("a1tf_lfp", "A1 LFP", "#56B4E9", 1),
        ("gru_spike_lfp", "GRU fused", C["spike_lfp"], 2),
        ("a1tf_spike_lfp", "A1 fused", "#009E73", 3),
    ]
    # only plot first two LFP and two fused as grouped pairs
    for name, lab, col, j in [
        ("gru_lfp", "GRU LFP", C["lfp"], 0),
        ("a1tf_lfp", "A1 LFP", "#56B4E9", 1),
        ("anat_lfp", "Anat LFP", "#0072B2", 2),
    ]:
        if name not in wsum:
            continue
        means = [wsum[name]["bands"][b]["mean"] for b in BANDS]
        sems = [wsum[name]["bands"][b]["sem"] for b in BANDS]
        ax.bar(xs + (j - 1) * w, means, w, yerr=sems, color=col, label=lab, capsize=1.5, error_kw={"elinewidth": 0.7})
    ax.set_xticks(xs, BAND_LBL)
    ax.set_ylabel("|W| share")
    ax.set_title("A  Encoder |W|  ·  LFP-only")
    ax.legend(fontsize=6)
    ax.set_ylim(0, 0.28)
    ax.axhline(1 / 6, color="#888", ls=":", lw=0.7)

    ax = fig.add_subplot(gs[0, 1])
    for name, lab, col, j in [
        ("gru_spike_lfp", "GRU", C["spike_lfp"], 0),
        ("a1tf_spike_lfp", "A1", "#54a24b", 1),
        ("anat_spike_lfp", "Anat", "#2ca02c", 2),
    ]:
        if name not in wsum:
            continue
        means = [wsum[name]["bands"][b]["mean"] for b in BANDS]
        sems = [wsum[name]["bands"][b]["sem"] for b in BANDS]
        ax.bar(xs + (j - 1) * w, means, w, yerr=sems, color=col, label=lab, capsize=1.5, error_kw={"elinewidth": 0.7})
    ax.set_xticks(xs, BAND_LBL)
    ax.set_ylabel("|W| share of LFP bands")
    ax.set_title("B  Encoder |W|  ·  fused (LFP part)")
    ax.legend(fontsize=6)
    ax.set_ylim(0, 0.22)
    ax.axhline(1 / 6, color="#888", ls=":", lw=0.7)

    ax = fig.add_subplot(gs[0, 2])
    lifts = []
    labels = []
    colors = []
    for inp, lab, col in (("lfp", "LFP tokens", C["lfp"]), ("spike_lfp", "Fused tokens", C["spike_lfp"])):
        if inp not in attn or "token" not in attn[inp] or "band_lift" not in attn[inp]["token"]:
            continue
        lift = attn[inp]["token"]["band_lift"]
        lifts.append([lift[b] for b in BANDS])
        labels.append(lab)
        colors.append(col)
    lifts = np.array(lifts, float)
    for i, (lab, col) in enumerate(zip(labels, colors)):
        ax.bar(xs + (i - 0.5) * 0.36, lifts[i], 0.34, color=col, label=lab)
    ax.axhline(0, color="#444", lw=0.7)
    ax.set_xticks(xs, BAND_LBL)
    ax.set_ylabel("Attended − uniform band excess")
    ax.set_title("C  Attention band lift")
    ax.legend(fontsize=6)

    ax = fig.add_subplot(gs[1, 0:2])
    for inp, lab, col in (("spikes", "Spikes", C["spikes"]), ("lfp", "LFP", C["lfp"]), ("spike_lfp", "Spikes+LFP", C["spike_lfp"])):
        if inp not in attn or "temporal" not in attn[inp]:
            continue
        lag = np.array(attn[inp]["temporal"]["lag"], float)
        t = np.arange(lag.size) * DT
        ax.plot(t, lag, color=col, lw=1.8, label=f"{lab}  t½={attn[inp]['temporal'].get('half_life_s', float('nan')):.2f}s")
    ax.set_xlabel("Lag (s)  ·  causal self-attention")
    ax.set_ylabel("Attention mass")
    ax.set_title("D  Temporal attention is recency, not a wait-for-go kernel")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 0.5)

    ax = fig.add_subplot(gs[1, 2])
    names, spike_s, lfp_s = [], [], []
    yerr_s, yerr_l = [], []
    for name, lab in (("gru_spike_lfp", "GRU"), ("a1tf_spike_lfp", "A1"), ("anat_spike_lfp", "Anat")):
        if name not in wsum or "spike_share" not in wsum[name]:
            continue
        names.append(lab)
        spike_s.append(wsum[name]["spike_share"]["mean"])
        lfp_s.append(wsum[name]["lfp_share"]["mean"])
        yerr_s.append(wsum[name]["spike_share"]["sem"])
        yerr_l.append(wsum[name]["lfp_share"]["sem"])
    xs = np.arange(len(names))
    ax.bar(xs, spike_s, 0.55, yerr=yerr_s, color=C["spikes"], label="Spike rate share")
    ax.bar(xs, lfp_s, 0.55, bottom=spike_s, yerr=yerr_l, color=C["lfp"], label="LFP band share")
    ax.set_xticks(xs, names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("First-layer |W| share")
    ax.set_title("E  Fused encoder still mostly LFP")
    ax.legend(fontsize=6, loc="upper right")
    fig.suptitle(
        "Figure 8. First-layer |W| is nearly uniform across bands. Attention lift prefers δ/θ/α/β and avoids high-γ.\n"
        "Temporal attention is recency (half-life 80–120 ms), not a wait-for-go kernel. Fused encoders still put ~80% of |W| on LFP.",
        fontsize=10,
        y=0.98,
    )
    add_banner(
        fig,
        "Weights: mean ± SEM over 3 probed folds in lfp_vs_spikes_analysis.json. Attention: LSO a1tf probe, 96 trials. "
        "Band lift = attended-token band excess vs uniform. Dotted line in A/B = 1/6.",
    )
    savefig(fig, "fig08_bands_attention_timing")


def fig09_gamma(scores, st):
    core = scores[
        (scores["pos"] == "atlas")
        & (scores["encoder"] == "instant")
        & (scores["temporal"] == "transformer")
        & (scores["objective"] == "trace")
        & (scores["loss"] == "mse")
    ].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    ax = axes[0]
    rows = []
    for ev in EVAL_ORDER:
        sub = core[core["eval"] == ev]
        for fuse in FUSE_ORDER:
            a = sub[(sub["fuse"] == fuse) & (sub["input"] == "lfp")]["fold_concat_r2"]
            b = sub[(sub["fuse"] == fuse) & (sub["input"] == "lfp_nogamma")]["fold_concat_r2"]
            c = sub[(sub["fuse"] == fuse) & (sub["input"] == "spike_lfp")]["fold_concat_r2"]
            d = sub[(sub["fuse"] == fuse) & (sub["input"] == "spike_lfp_nogamma")]["fold_concat_r2"]
            if len(a) and len(b):
                rows.append((ev, fuse, "LFP", float(a.mean()) - float(b.mean()), C["lfp"]))
            if len(c) and len(d):
                rows.append((ev, fuse, "Fused", float(c.mean()) - float(d.mean()), C["spike_lfp"]))
    # grouped by eval
    ev_pos = {e: i for i, e in enumerate(EVAL_ORDER)}
    jitter = {"LFP": -0.12, "Fused": 0.12}
    for ev, fuse, kind, dlt, col in rows:
        x = ev_pos[ev] + jitter[kind] + 0.04 * (FUSE_ORDER.index(fuse) - 2)
        ax.scatter(x, dlt, c=col, s=28, zorder=3)
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xticks(range(3), EVAL_ORDER)
    ax.set_ylabel("concat R²  (with high-γ − without)")
    ax.set_title("A  High-γ ablation across fuse heads")
    ax.legend(handles=[Patch(color=C["lfp"], label="LFP"), Patch(color=C["spike_lfp"], label="Spikes+LFP")], loc="upper right")

    ax = axes[1]
    r_l = st["_arrays"]["r_l"]
    r_lg = st["_arrays"]["r_lg"]
    r_f = st["_arrays"]["r_f"]
    r_fg = st["_arrays"]["r_fg"]
    ax.scatter(r_lg, r_l, s=12, c=C["lfp"], alpha=0.5, linewidths=0, label="LFP")
    ax.scatter(r_fg, r_f, s=12, c=C["spike_lfp"], alpha=0.5, linewidths=0, label="Spikes+LFP")
    ax.plot([-0.5, 1], [-0.5, 1], ls="--", color="#444", lw=0.7)
    ax.set_xlim(-0.5, 1)
    ax.set_ylim(-0.5, 1)
    ax.set_xlabel("Trial R² without high-γ")
    ax.set_ylabel("Trial R² with high-γ")
    d = st["pairs"]["lfp_minus_lfp_nogamma"]
    d2 = st["pairs"]["fuse_minus_fuse_nogamma"]
    ax.set_title("B  Same 265 trials, high-γ on vs off")
    ax.legend(loc="lower right")
    ax.text(
        0.04, 0.96,
        f"LFP Δmed = {d['median_delta']:+.3f}  {p_fmt(d['wilcoxon']['p'])}\n"
        f"Fused Δmed = {d2['median_delta']:+.3f}  {p_fmt(d2['wilcoxon']['p'])}",
        transform=ax.transAxes, va="top", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#ddd"),
    )
    fig.suptitle(
        "Figure 9. High-γ is not the template. On this fold, dropping it does not change LFP trial R² "
        f"({p_fmt(d['wilcoxon']['p'])}) and only marginally changes fused trial R² ({p_fmt(d2['wilcoxon']['p'])}).",
        fontsize=10,
        y=1.02,
    )
    add_banner(
        fig,
        "Panel A: LFPFuse scores.csv, atlas/instant/transformer, each fuse head. LSO often gets worse when high-γ is kept. "
        "Panel B: named packs 021-024, paired Wilcoxon on n=265.",
    )
    savefig(fig, "fig09_highgamma_ablation")


def fig10_traces(trials):
    ons = np.array([t["onset_true"] for t in trials], float)
    ok = np.isfinite(ons)
    valid = [t for t, k in zip(trials, ok) if k]
    ons = np.array([t["onset_true"] for t in valid])
    qs = np.quantile(ons, [0.1, 0.3, 0.5, 0.7, 0.9])
    picks = []
    used = set()
    for q in qs:
        order = np.argsort(np.abs(ons - q))
        for j in order:
            t = valid[int(j)]
            k = t["key"]
            if k in used:
                continue
            if np.nanmax(t["y"]) < 200 or np.nanmax(t["y"]) > 2500:
                continue
            used.add(k)
            picks.append(t)
            break
    fig, axes = plt.subplots(1, len(picks), figsize=(11.4, 2.8), sharey=True)
    if len(picks) == 1:
        axes = [axes]
    for ax, t in zip(axes, picks):
        time = np.arange(t["n_bins"]) * DT
        ax.plot(time, t["y"], color=C["true"], lw=1.6, label="True")
        ax.plot(time, t["pred_spikes"], color=C["spikes"], lw=1.2, label="Spikes")
        ax.plot(time, t["pred_lfp"], color=C["lfp"], lw=1.2, label="LFP")
        ax.plot(time, t["pred_spike_lfp"], color=C["spike_lfp"], lw=1.2, label="Spikes+LFP")
        ax.axvline(t["onset_true"], color="#888", ls=":", lw=0.8)
        ax.set_xlabel("s")
        ax.set_title(f"RT {t['onset_true']*1000:.0f} ms", fontsize=8)
        ax.set_xlim(0, min(1.2, time[-1] + DT))
    axes[0].set_ylabel("px/s")
    axes[-1].legend(loc="upper right", fontsize=6)
    fig.suptitle("Figure 10. Example holdout traces across the RT distribution.", fontsize=10, y=1.05)
    add_fold_banner(fig, "Same hard-private LTO fold. Dotted line = true sticky onset.")
    savefig(fig, "fig10_example_traces")


def write_captions(st):
    d = st["pairs"]["fuse_minus_spikes"]
    d_l = st["pairs"]["lfp_minus_spikes"]
    cf = st["concat_spike_lfp_minus_spikes"]
    cl = st["concat_lfp_minus_spikes"]
    text = f"""Paper figure captions
RightContra paw-speed decoding · IBL Brain Wide Map · 20 ms bins
All Figure 1–5, 9B, 10 panels are ONE LTO block: lto05, hard-private atlas instant transformer, n=265 holdout trials (n_train=4857, n_val=662). They are not full CV.

Figure 1. RT-sorted paw-speed heatmaps plus fused−spikes error.
Each row is one holdout trial, sorted by true sticky movement onset (150 px/s for 40 ms). The first four panels are contralateral paw speed, clipped at 1600 px/s, with the paw-speed colorbar grouped to those panels. The fifth panel is Δ|error| (fused − spikes) from the former Figure 1b, with its own diverging colorbar: blue = fused closer to truth, red = spikes closer. White overlay is true onset. Left strip: which input had the highest trial R². True movement walks down and right as waits get longer. Spike, LFP, and fused predictions stay in a vertical stripe near 150 ms. Pre-onset tracker NaNs are drawn as still (0 px/s); grey after onset is trial ended.

Figure 2. Mean traces by true-onset quintile.
Top: aligned to stimulus onset. Bottom: aligned to true movement onset. True peaks walk with RT (top) and sit at 0 (bottom). Predicted peaks stay put after stimOn and therefore sit before onset for late-RT quintiles.

Figure 3. Predicted vs true movement onset.
Identity dashed. True onset SD = {1000*st['onset']['spikes']['true_sd']:.0f} ms. Predicted SD: spikes {1000*st['onset']['spikes']['pred_sd']:.0f} ms, LFP {1000*st['onset']['lfp']['pred_sd']:.0f} ms, fused {1000*st['onset']['spike_lfp']['pred_sd']:.0f} ms. Pearson r (true vs pred onset): spikes {st['onset']['spikes']['pearson_true_pred']:.2f}, LFP {st['onset']['lfp']['pearson_true_pred']:.2f}, fused {st['onset']['spike_lfp']['pearson_true_pred']:.2f}. Fusion vs spikes |onset error| Wilcoxon {p_fmt(st['onset']['fuse_vs_spikes_abs_wilcoxon']['p'])}. All three remain under-dispersed vs true RT. Pitman-Morgan p < 0.0001.

Figure 4. Paired statistics on this fold.
A,B: trial R² clouds. C: paired Δ (fused − spikes) with bootstrap 95% CI of the median. Wilcoxon signed-rank on n={st['n_trials']} trials: fused vs spikes {p_fmt(d['wilcoxon']['p'])}, median Δ = {d['median_delta']:+.3f} (95% CI {ci_fmt(*d['median_ci'])}); LFP vs spikes {p_fmt(d_l['wilcoxon']['p'])}, median Δ = {d_l['median_delta']:+.3f} (CI includes 0). Concat-bin R² fused − spikes = {cf['point']:+.3f} (bootstrap 95% CI {ci_fmt(*cf['boot_ci'])}; this CI includes 0). LFP − spikes = {cl['point']:+.3f} ({ci_fmt(*cl['boot_ci'])}). Rank-biserial for fused vs spikes = {d['wilcoxon']['rb']:+.2f}. Trial-level gain is detectable; concat-bin Δ is not stable under trial resampling. These p-values do not license a claim that LFP generalizes across mice.

Figure 5. Time-resolved MSE.
Paired Wilcoxon on squared error at each 20 ms bin, Benjamini–Hochberg FDR. Fusion does not move the 150 ms template.

Figure 6. LFPFuse architecture screen.
Rows: fuse heads (concat, gate, residual, cross-attention, private). Columns: input. LTO is one block; LSO/LMO average available folds in scores.csv. Private mix is the LTO peak. No head makes LFP beat spikes once the split leaves the session.

Figure 7. ExperimentsClean full-CV (the transfer result).
Mean concat R² ± SEM and trial win rates for GRU, A1 transformer, and anatomy transformer. LTO n=20 sequential 5% blocks; LSO n=35 sessions; LMO n=30/32 mice. Spikes remain best under session- and mouse-held-out splits. Do not compare Clean LTO 0.20 to Modelv1 LOSO 0.15 as if they were the same protocol.

Figure 8. Bands and attention.
A,B: first-layer |W| share across δ θ α β low-γ high-γ. C: attended-token band excess vs uniform. D: causal temporal attention mass vs lag (half-life ~80–120 ms). E: in fused encoders, LFP bands still dominate |W|. The network is looking at recent motor-channel power, not waiting for go.

Figure 9. High-γ ablation.
A: concat R² with minus without high-γ, LFPFuse screen. B: paired trial R² on the 265-trial fold (packs 021–024). High-γ is not the template.

Figure 10. Example traces across the RT distribution.

Stats methods.
Trial R² is scikit-learn r2_score on that trial’s finite bins. Concat R² concatenates all finite holdout bins. Paired Wilcoxon signed-rank, two-sided, Pratt zeros dropped. Bootstrap: 8,000 trial resamples. Permutation: 8,000 random sign flips of paired Δ. Time-resolved tests FDR-controlled across 60 bins. Onset: sticky 150 px/s for two 20 ms bins. Pitman–Morgan: correlation of (x−y) with (x+y) for paired variance.

What not to write.
Do not lead the paper with “R² went up.” Do not treat lto05 0.29 as a CV score. Do not say LFP encodes reaction time. Figure 1 is the result.
"""
    (OUT / "CAPTIONS.md").write_text(text)
    readme = """RightContra paper figures
================================

Upload the PDF files into the manuscript (vector, editable text, fonttype 42).
Use the 300 dpi PNGs in slides. @2x PNGs are 600 dpi.

Main story
----------
fig01_rt_sorted_heatmaps   the punch figure (true / spikes / LFP / fused + fused−spikes Δ|error|)
fig04_paired_statistics    Wilcoxon / bootstrap: is fused different from spikes?
fig07_clean_cv_transfer    the honest generalization result
fig06_fuse_architectures   concat vs gate vs residual vs xattn vs private
fig08_bands_attention_timing  |W|, attention lift, temporal lag

Also
----
fig01b_absolute_error      optional 4-panel |error| companion (not the punch figure)
fig02_quintile_traces
fig03_onset_identity
fig05_time_resolved_error
fig09_highgamma_ablation
fig10_example_traces
STATS.json
CAPTIONS.md

Not in this zip
---------------
model.pt checkpoints, raw job directories, LOSO A1 of all 6,225 trials.
Figure 1 here is the lto05 hard-private fold (n=265). Remake on full LOSO for the final paper if you want every trial as a row.
"""
    (OUT / "README.txt").write_text(readme)


def jsonable(obj):
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return None if not math.isfinite(x) else round(x, 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    return obj


def main(only=None):
    configure_mpl()
    only = set(only or [])
    full = not only
    if full:
        if OUT.exists():
            shutil.rmtree(OUT)
        OUT.mkdir(parents=True)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
    packs = {k: load_pack(v) for k, v in JOBS_BY_INPUT.items()}
    trials = align_trials(packs)
    if len(trials) != 265:
        print(f"warning: aligned n={len(trials)} (expected 265)")
    st = compute_stats(trials)
    scores = pd.read_csv(SCORES) if full else None
    analysis = json.loads(ANALYSIS.read_text()) if full else None

    if full or "fig01" in only:
        fig01_heatmaps(trials, st)
    if full:
        fig01b_error(trials, st)
        fig02_quintiles(trials)
        fig03_onset(trials, st)
        fig04_stats(trials, st)
        fig05_time(st)
        fig06_architectures(scores)
        fig07_clean(analysis)
        fig08_bands(analysis, scores)
        fig09_gamma(scores, st)
        fig10_traces(trials)
        write_captions(st)
        (OUT / "STATS.json").write_text(json.dumps(jsonable(st), indent=2))
        if ZIP_PATH.exists():
            ZIP_PATH.unlink()
        shutil.make_archive(str(ZIP_PATH.with_suffix("")), "zip", OUT)
    print(f"n_trials={len(trials)}")
    print("concat R²", st["concat_r2"])
    d = st["pairs"]["fuse_minus_spikes"]
    print("fused vs spikes", d)
    print("wrote", OUT)
    if full:
        print("zip", ZIP_PATH)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    main(only=args.only)
