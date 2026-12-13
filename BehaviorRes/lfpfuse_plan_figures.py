#!/usr/bin/env python3
"""LFP experimental-plan figures from existing exports (no new training).

Reads named LFPFuse holdout_trials.csv packs, LFPFuse/paw_speed/scores.csv,
lfp_vs_spikes_analysis.json, traces JS, LFP manifests, and diffusion summaries.
Never opens model.pt. Never walks job directories for checkpoints.

Maps onto RightContra_Experimental_plan.pdf / Additional_figure_mockups.pdf:
  Fig 1  task + cohort          Exp 0
  Fig 2  timing gain vs RT      Exp 1  (primary)
  Fig 3  risk-set counts + retrospective alarms from existing speed models
  Fig 4  band weights / high-γ  (not raw spectrograms)
  Fig 5  Clean CV transfer      (not unit-count or residualization controls)
  Fig 7  LFPFuse architecture screen on the three existing private/concat holdouts
  Fig 8  QA / paw-identity / leakage notes
  Ext    heatmaps, detector sensitivity, LSO/LMO private, diffusion forecast

Experiment 2 causal hazard, Exp 3 spectrograms/bursts, Exp 4 sampling/behavior
controls, Exp 5 latent state, and Exp 6 two-stage decoder are not produced.
See LFPFusePlan/coverage.json after a run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib as mpl

mpl.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from scipy import stats

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path("/Users/Stefan/Desktop/BrainMap/BehaviorRes")
JOBS = ROOT / "LFPFuse" / "paw_speed" / "jobs"
SCORES = ROOT / "LFPFuse" / "paw_speed" / "scores.csv"
ANALYSIS = ROOT / "lfp_vs_spikes_analysis.json"
TRACES_JS = ROOT / "lfpfuse_lto_hard_private_traces_data.js"
LFP_MANIFEST = ROOT / "ModelDataRightContraLFP" / "manifest.json"
RC_MANIFEST = ROOT / "ModelDataRightContra" / "manifest.json"
DIFF_METRICS = ROOT / "LFPFuseDiffusion" / "paw_speed" / "lto" / "lto05" / "seed_0"
OUT = ROOT / "LFPFusePlan"
FIG = OUT / "figures"
TAB = OUT / "tables"

DT = 0.02
ONSET_THR = 150.0
ONSET_STICKY = 2
ONTINE_S = 0.04
LATE_S = 0.40
N_BOOT = 2000
RNG = np.random.default_rng(20241204)
TMAX = 1.2
VMAX = 1600.0
HORIZONS_MS = (20, 40, 80, 100, 150, 200, 250)

C = {
    "true": "#111111",
    "spikes": "#0072B2",
    "lfp": "#E69F00",
    "spike_lfp": "#009E73",
    "lfp_nogamma": "#D55E00",
    "spike_lfp_nogamma": "#CC79A7",
    "muted": "#6B6B6B",
    "grid": "#E6E6E6",
}
LABEL = {
    "spikes": "Spikes",
    "lfp": "LFP",
    "spike_lfp": "Spikes+LFP",
    "lfp_nogamma": "LFP no high-γ",
    "spike_lfp_nogamma": "Spikes+LFP no high-γ",
}
INPUTS = ("spikes", "lfp", "spike_lfp")
BANDS = ["delta", "theta", "alpha", "beta", "low_gamma", "high_gamma"]
BAND_LBL = ["δ", "θ", "α", "β", "low-γ", "high-γ"]
STRATA = (
    ("≤150 ms", 0.0, 0.150),
    ("150–400 ms", 0.150, 0.400),
    ("400–800 ms", 0.400, 0.800),
    (">800 ms", 0.800, 10.0),
)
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

# Named packs only. Do not discover jobs by walking the directory.
PRIVATE_JOBS = {
    ("LTO", 5, "spikes"): "020_LTO_5_hard_private_atlas_instant_transformer_spikes",
    ("LTO", 5, "lfp"): "021_LTO_5_hard_private_atlas_instant_transformer_lfp",
    ("LTO", 5, "lfp_nogamma"): "022_LTO_5_hard_private_atlas_instant_transformer_lfp_nogamma",
    ("LTO", 5, "spike_lfp"): "023_LTO_5_hard_private_atlas_instant_transformer_spike_lfp",
    ("LTO", 5, "spike_lfp_nogamma"): "024_LTO_5_hard_private_atlas_instant_transformer_spike_lfp_nogamma",
    ("LSO", 24, "spikes"): "150_LSO_24_hard_private_atlas_instant_transformer_spikes",
    ("LSO", 24, "lfp"): "151_LSO_24_hard_private_atlas_instant_transformer_lfp",
    ("LSO", 24, "lfp_nogamma"): "152_LSO_24_hard_private_atlas_instant_transformer_lfp_nogamma",
    ("LSO", 24, "spike_lfp"): "153_LSO_24_hard_private_atlas_instant_transformer_spike_lfp",
    ("LSO", 24, "spike_lfp_nogamma"): "154_LSO_24_hard_private_atlas_instant_transformer_spike_lfp_nogamma",
    ("LMO", 17, "spikes"): "280_LMO_17_hard_private_atlas_instant_transformer_spikes",
    ("LMO", 17, "lfp"): "281_LMO_17_hard_private_atlas_instant_transformer_lfp",
    ("LMO", 17, "lfp_nogamma"): "282_LMO_17_hard_private_atlas_instant_transformer_lfp_nogamma",
    ("LMO", 17, "spike_lfp"): "283_LMO_17_hard_private_atlas_instant_transformer_spike_lfp",
    ("LMO", 17, "spike_lfp_nogamma"): "284_LMO_17_hard_private_atlas_instant_transformer_spike_lfp_nogamma",
}

COHORT = [
    ("Motor warehouse", 30264, "39 mice · 67 sessions"),
    ("Parent modeling", 19277, "32 mice · 53 sessions"),
    ("Right effector", 7225, "wheel_paws = right"),
    ("RightContra folder", 7191, "drop <5 motor units"),
    ("Decoder-eligible", 6225, "MIN_BINS = 13"),
    ("Clean LTO matched", 5239, "GRU/A1/Anat trial wins"),
    ("This private block", 265, "LTO lto05 hard-private"),
]
PAW_XTAB = np.array([[6015, 1158], [2454, 4771]], dtype=float)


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
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, 4)


def p_fmt(p):
    if p is None or not math.isfinite(p):
        return "n.a."
    if p < 1e-4:
        return "p < 0.0001"
    if p < 0.001:
        return f"p = {p:.1e}"
    return f"p = {p:.3f}"


def savefig(fig, stem):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{stem}.pdf")
    fig.savefig(FIG / f"{stem}.png", dpi=300)
    plt.close(fig)


def banner(fig, text):
    fig.text(0.5, 0.003, text, ha="center", va="bottom", fontsize=6.5, color=C["muted"])


def sticky_onset_s(y, thr=ONSET_THR, sticky=ONSET_STICKY, binsize=DT):
    arr = np.asarray(y, dtype=np.float64).reshape(-1)
    above = np.isfinite(arr) & (np.abs(arr) >= float(thr))
    run = 0
    for i, hit in enumerate(above):
        run = run + 1 if hit else 0
        if run >= int(sticky):
            return float(i - int(sticky) + 1) * float(binsize)
    return float("nan")


def wilcoxon_paired(d):
    d = np.asarray(d, dtype=np.float64)
    d = d[np.isfinite(d)]
    d = d[d != 0]
    if d.size < 8:
        return {"n": int(d.size), "stat": np.nan, "p": np.nan, "rb": np.nan}
    res = stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox", method="auto")
    ranks = stats.rankdata(np.abs(d))
    wpos = float(ranks[d > 0].sum())
    r_max = d.size * (d.size + 1) / 2.0
    rb = (2.0 * wpos / r_max) - 1.0
    return {"n": int(d.size), "stat": float(res.statistic), "p": float(res.pvalue), "rb": float(rb)}


def mouse_boot(df, fn, n=None):
    n = int(N_BOOT if n is None else n)
    mice = df["mouse_id"].astype(str).unique()
    if mice.size == 0:
        return (np.nan, np.nan, np.nan)
    groups = {m: df[df["mouse_id"].astype(str) == m] for m in mice}
    out = np.empty(n)
    for i in range(n):
        draw = RNG.choice(mice, size=mice.size, replace=True)
        parts = [groups[m] for m in draw]
        out[i] = fn(pd.concat(parts, ignore_index=True))
    lo, med, hi = np.percentile(out[np.isfinite(out)], [2.5, 50, 97.5]) if np.isfinite(out).any() else (np.nan, np.nan, np.nan)
    return float(lo), float(med), float(hi)


def mean_delta(d):
    v = d["delta"].to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    return float(np.mean(v)) if v.size else np.nan


def load_holdout(eval_name, fold, inp):
    name = PRIVATE_JOBS[(eval_name, fold, inp)]
    path = JOBS / name / "holdout_trials.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    df["eid"] = df["eid"].astype(str)
    df["mouse_id"] = df["mouse_id"].astype(str)
    df["trial_index"] = pd.to_numeric(df["trial_index"], errors="coerce")
    df["input"] = inp
    df["eval"] = eval_name
    df["fold"] = fold
    return df


def pair_holdout(eval_name, fold, inputs=INPUTS):
    packs = {inp: load_holdout(eval_name, fold, inp) for inp in inputs}
    keys = None
    for df in packs.values():
        k = set(zip(df["eid"], df["trial_index"]))
        keys = k if keys is None else keys & k
    rows = []
    by = {inp: {(r.eid, r.trial_index): r for r in df.itertuples(index=False)} for inp, df in packs.items()}
    for key in sorted(keys, key=lambda x: (x[0], float(x[1]) if pd.notna(x[1]) else -1)):
        sp = by["spikes"][key]
        item = {
            "eid": sp.eid,
            "mouse_id": sp.mouse_id,
            "trial_index": sp.trial_index,
            "n_bins": sp.n_bins,
            "rt_bin": getattr(sp, "rt_bin", ""),
            "onset_true": float(sp.onset_true_s) if pd.notna(sp.onset_true_s) else np.nan,
            "eval": eval_name,
            "fold": fold,
        }
        for inp in inputs:
            rec = by[inp][key]
            item[f"r2_{inp}"] = float(rec.r2) if pd.notna(rec.r2) else np.nan
            item[f"rmse_{inp}"] = float(rec.rmse) if pd.notna(rec.rmse) else np.nan
            item[f"onset_pred_{inp}"] = float(rec.onset_pred_s) if pd.notna(rec.onset_pred_s) else np.nan
            item[f"onset_abs_{inp}"] = float(rec.onset_abs_s) if pd.notna(rec.onset_abs_s) else np.nan
            item[f"onset_err_{inp}"] = float(rec.onset_err_s) if pd.notna(rec.onset_err_s) else np.nan
        rows.append(item)
    out = pd.DataFrame(rows)
    out["delta_fuse"] = out["onset_abs_spikes"] - out["onset_abs_spike_lfp"]
    out["delta_lfp"] = out["onset_abs_spikes"] - out["onset_abs_lfp"]
    out["late"] = out["onset_true"] > LATE_S
    out["stratum"] = "no onset"
    for name, lo, hi in STRATA:
        m = np.isfinite(out["onset_true"]) & (out["onset_true"] > lo) & (out["onset_true"] <= hi)
        out.loc[m, "stratum"] = name
    return out


def load_traces():
    if not TRACES_JS.is_file():
        return None
    raw = TRACES_JS.read_text()
    payload = raw.split("=", 1)[1].rstrip().rstrip(";")
    blob = json.loads(payload)
    return blob.get("trials")


def load_scores():
    return pd.read_csv(SCORES)


def load_analysis():
    if not ANALYSIS.is_file():
        return {}
    return json.loads(ANALYSIS.read_text())


def write_table(df, name):
    TAB.mkdir(parents=True, exist_ok=True)
    path = TAB / name
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Figure 1 — task / cohort
# ---------------------------------------------------------------------------
def fig01_cohort(lto, traces):
    fig = plt.figure(figsize=(11.2, 6.8))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.05, 1.15, 1.15], height_ratios=[1.05, 1],
                  wspace=0.38, hspace=0.42, left=0.07, right=0.98, top=0.88, bottom=0.10)

    ax = fig.add_subplot(gs[0, 0])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("a  Head-fixed visual decision (schematic)", loc="left")
    boxes = [
        (0.06, 0.62, "visual cue"),
        (0.38, 0.62, "MOp/MOs\nNeuropixels"),
        (0.70, 0.62, "tracked paw"),
        (0.22, 0.18, "wheel"),
        (0.54, 0.18, "go / wait / move"),
    ]
    for x, y, lab in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 0.26, 0.28, boxstyle="round,pad=0.02",
                                    facecolor="#f4f4f4", edgecolor="#444", linewidth=0.6))
        ax.text(x + 0.13, y + 0.14, lab, ha="center", va="center", fontsize=7)
    ax.text(0.5, 0.02, "IBL BWM · contralateral paw speed · 20 ms bins", ha="center", fontsize=6.5, color=C["muted"])

    ax = fig.add_subplot(gs[0, 1])
    if traces:
        rows = []
        for t in traces:
            y = np.asarray(t.get("y") or [], dtype=float)
            on = t.get("on_t")
            if y.size < 2 or on is None or not np.isfinite(on):
                continue
            row = np.full(60, np.nan)
            n = min(y.size, 60)
            row[:n] = np.clip(np.abs(y[:n]), 0, VMAX)
            row = fill_wait_still(row, float(on), n)
            rows.append((float(on), row))
        rows.sort(key=lambda r: r[0])
        mat = np.vstack([r[1] for r in rows])
        ons = np.array([r[0] for r in rows])
        cmap = SPEED_CMAP.copy()
        cmap.set_bad("#f2f2f2")
        ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=VMAX, interpolation="nearest",
                  extent=[0, TMAX, len(rows), 0])
        ax.plot(np.clip(ons, 0, TMAX), np.arange(len(rows)) + 0.5, color="white", lw=0.9)
        ax.plot(np.clip(ons, 0, TMAX), np.arange(len(rows)) + 0.5, color="#111", lw=0.35)
        ax.set_xlabel("Time from stimulus (s)")
        ax.set_ylabel("Trials sorted by true onset")
        ax.set_title("b  Stimulus-aligned paw speed (lto05)", loc="left")
    else:
        ax.text(0.5, 0.5, "traces JS missing", ha="center")
        ax.set_axis_off()

    ax = fig.add_subplot(gs[0, 2])
    ax.set_xlim(0, 1.05)
    ax.set_ylim(-0.6, len(COHORT) - 0.4)
    ax.invert_yaxis()
    xmax = COHORT[0][1]
    for i, (lab, n, note) in enumerate(COHORT):
        ax.barh(i, n / xmax, color="#4C78A8" if i < 6 else C["spike_lfp"], height=0.62)
        ax.text(n / xmax + 0.02, i, f"{n:,}   {lab}\n{note}", va="center", fontsize=6.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("c  Recorded cohort and matching", loc="left")
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax = fig.add_subplot(gs[1, 0:2])
    on = lto["onset_true"].to_numpy(dtype=float)
    on = on[np.isfinite(on)]
    bins = np.arange(0, 2.02, 0.04)
    ax.hist(on, bins=bins, color="#4C78A8", density=True, alpha=0.85, label=f"lto05 n={on.size}")
    ax.axvline(LATE_S, color="#B2182B", ls="--", lw=0.9, label="pre-specified late >400 ms")
    ax.set_xlabel("Observed paw onset (s)")
    ax.set_ylabel("Density")
    ax.set_title("d  Reaction-time distribution, this holdout", loc="left")
    ax.legend(loc="upper right")
    n_late = int((on > LATE_S).sum())
    ax.text(0.98, 0.72, f"{n_late}/{on.size} trials >400 ms\n"
            f"no contrast labels in holdout packs", transform=ax.transAxes,
            ha="right", va="top", fontsize=7, color=C["muted"])

    ax = fig.add_subplot(gs[1, 2])
    counts = np.array([
        [int((np.isfinite(on) & (on <= 0.15)).sum()), int((np.isfinite(lto.onset_true) & ~np.isfinite(on)).sum())],
        [int((on > 0.15).sum() - n_late), n_late],
    ])
    # simple numeric summary instead of fake contrast curves
    ax.set_axis_off()
    ax.set_title("Eligibility on this fold", loc="left")
    lines = [
        f"Holdout trials: {len(lto)}",
        f"Mice: {lto.mouse_id.nunique()}   sessions: {lto.eid.nunique()}",
        f"True onset present: {int(np.isfinite(lto.onset_true).sum())}",
        f"True onset missing: {int((~np.isfinite(lto.onset_true)).sum())}",
        f"≤150 ms: {int(((lto.onset_true > 0) & (lto.onset_true <= 0.15)).sum())}",
        f"150–400 ms: {int(((lto.onset_true > 0.15) & (lto.onset_true <= 0.40)).sum())}",
        f"400–800 ms: {int(((lto.onset_true > 0.40) & (lto.onset_true <= 0.80)).sum())}",
        f">800 ms: {int((lto.onset_true > 0.80).sum())}",
        "Contrast is not in holdout_trials.csv.",
        "Full-corpus RT×contrast needs trials.parquet.",
    ]
    ax.text(0.0, 0.98, "\n".join(lines), va="top", fontsize=7.5, family="sans-serif")

    fig.suptitle("Figure 1. A task that preserves uncertainty in movement timing.", fontsize=11, y=0.98)
    banner(fig, "Measured lto05 holdout + documented cohort counts. Contrast-split RT is not available from holdout CSVs. Grey in b = trial ended. Pre-onset tracker holes in b drawn as still.")
    savefig(fig, "fig01_task_cohort")


# ---------------------------------------------------------------------------
# Figure 2 — preferential recovery of atypical onset
# ---------------------------------------------------------------------------
def rolling_median(x, y, win=40):
    order = np.argsort(x)
    x, y = x[order], y[order]
    half = max(win // 2, 8)
    xm, ym, lo, hi = [], [], [], []
    for i in range(len(x)):
        sl = slice(max(0, i - half), min(len(x), i + half + 1))
        yy = y[sl]
        yy = yy[np.isfinite(yy)]
        if yy.size < 8:
            continue
        xm.append(x[i])
        ym.append(float(np.median(yy)))
        lo.append(float(np.percentile(yy, 25)))
        hi.append(float(np.percentile(yy, 75)))
    return np.array(xm), np.array(ym), np.array(lo), np.array(hi)


def fig02_timing(lto):
    fig = plt.figure(figsize=(11.2, 7.0))
    gs = GridSpec(2, 2, figure=fig, wspace=0.28, hspace=0.38, left=0.08, right=0.98, top=0.88, bottom=0.10)

    ax = fig.add_subplot(gs[0, 0])
    for inp in INPUTS:
        m = np.isfinite(lto["onset_true"]) & np.isfinite(lto[f"onset_err_{inp}"])
        ax.scatter(lto.loc[m, "onset_true"], 1000 * lto.loc[m, f"onset_err_{inp}"],
                   s=12, alpha=0.55, color=C[inp], label=LABEL[inp], linewidths=0)
        x, y, lo, hi = rolling_median(lto.loc[m, "onset_true"].to_numpy(),
                                      1000 * lto.loc[m, f"onset_err_{inp}"].to_numpy())
        ax.plot(x, y, color=C[inp], lw=1.6)
    ax.axhline(0, color="#111", lw=0.5)
    ax.axvline(LATE_S, color="#B2182B", ls="--", lw=0.8)
    ax.set_xlabel("Observed RT (s)")
    ax.set_ylabel("Predicted − observed (ms)")
    ax.set_title("a  Signed timing bias vs observed RT", loc="left")
    ax.legend(loc="lower left", ncol=3)
    ax.set_xlim(0, 1.2)

    ax = fig.add_subplot(gs[0, 1])
    m = np.isfinite(lto["onset_true"]) & np.isfinite(lto["delta_fuse"])
    ax.scatter(lto.loc[m, "onset_true"], 1000 * lto.loc[m, "delta_fuse"],
               s=12, alpha=0.5, color=C["spike_lfp"], linewidths=0)
    x, y, lo, hi = rolling_median(lto.loc[m, "onset_true"].to_numpy(),
                                  1000 * lto.loc[m, "delta_fuse"].to_numpy())
    ax.fill_between(x, lo, hi, color=C["spike_lfp"], alpha=0.18, linewidth=0)
    ax.plot(x, y, color=C["spike_lfp"], lw=1.7, label="fusion vs spikes (trial IQR band)")
    m2 = np.isfinite(lto["onset_true"]) & np.isfinite(lto["delta_lfp"])
    x2, y2, _, _ = rolling_median(lto.loc[m2, "onset_true"].to_numpy(),
                                  1000 * lto.loc[m2, "delta_lfp"].to_numpy())
    ax.plot(x2, y2, color=C["lfp"], lw=1.4, label="LFP vs spikes")
    ax.axhline(0, color="#111", lw=0.5)
    ax.axvline(LATE_S, color="#B2182B", ls="--", lw=0.8)
    ax.set_xlabel("Observed RT (s)")
    ax.set_ylabel("Paired reduction in |onset error| (ms)")
    ax.set_title("b  Δ = |err|_spikes − |err|_fused  (positive favors fusion)", loc="left")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 1.2)

    ax = fig.add_subplot(gs[1, 0])
    late = lto[lto["late"] & np.isfinite(lto["delta_fuse"])].copy()
    mice = late.groupby("mouse_id").agg(delta=("delta_fuse", "mean"), n=("delta_fuse", "size")).reset_index()
    mice = mice.sort_values("delta")
    y = np.arange(len(mice))
    ax.axvline(0, color="#111", lw=0.5)
    ax.scatter(1000 * mice["delta"], y, s=18, color=C["spike_lfp"], zorder=3)
    for i, r in enumerate(mice.itertuples(index=False)):
        ax.text(1000 * r.delta + (2 if r.delta >= 0 else -2), i, f"n={int(r.n)}",
                va="center", ha="left" if r.delta >= 0 else "right", fontsize=6, color=C["muted"])
    ax.set_yticks(y)
    ax.set_yticklabels(mice["mouse_id"], fontsize=6.5)
    ax.set_xlabel("Late-onset MAE gain (ms), mouse mean")
    ax.set_title("c  Animal-level late-onset gain  (lto05, RT>400 ms)", loc="left")

    ax = fig.add_subplot(gs[1, 1])
    cats = ["pred SD / true SD", "missed onset fraction", "on-time ±40 ms"]
    x = np.arange(len(cats))
    w = 0.24
    true_sd = float(np.nanstd(lto["onset_true"], ddof=1))
    for i, inp in enumerate(INPUTS):
        pred = lto[f"onset_pred_{inp}"]
        has_true = np.isfinite(lto["onset_true"])
        has_pred = np.isfinite(pred)
        disp = float(np.nanstd(pred, ddof=1)) / true_sd if true_sd else np.nan
        missed = 1.0 - float(has_pred[has_true].mean()) if has_true.any() else np.nan
        ontime = float((np.abs(lto.loc[has_true & has_pred, f"onset_err_{inp}"]) <= ONTINE_S).mean())
        vals = [disp, missed, ontime]
        ax.bar(x + (i - 1) * w, vals, w, color=C[inp], label=LABEL[inp])
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Ratio or fraction")
    ax.set_title("d  Onset dispersion and missed predictions", loc="left")
    ax.legend(loc="upper right")

    # stats for title
    both = lto[np.isfinite(lto["onset_abs_spikes"]) & np.isfinite(lto["onset_abs_spike_lfp"])]
    w_all = wilcoxon_paired(both["delta_fuse"])
    late_b = both[both["late"]]
    typ_b = both[~both["late"] & np.isfinite(both["onset_true"])]
    w_late = wilcoxon_paired(late_b["delta_fuse"])
    mu_late = mouse_boot(late_b.rename(columns={"delta_fuse": "delta"}), mean_delta) if len(late_b) else (np.nan,) * 3
    mu_typ = mouse_boot(typ_b.rename(columns={"delta_fuse": "delta"}), mean_delta) if len(typ_b) else (np.nan,) * 3
    fig.suptitle(
        "Figure 2. Does the field advantage increase with reaction time?\n"
        f"Paired |onset error| fusion vs spikes, all valid pairs n={w_all['n']} {p_fmt(w_all['p'])}; "
        f"late n={w_late['n']} {p_fmt(w_late['p'])}. "
        f"Mouse-boot mean Δ late {1000*mu_late[1]:.1f} ms [{1000*mu_late[0]:.1f}, {1000*mu_late[2]:.1f}]; "
        f"typical {1000*mu_typ[1]:.1f} ms [{1000*mu_typ[0]:.1f}, {1000*mu_typ[2]:.1f}].",
        fontsize=10, y=0.99,
    )
    banner(fig, "lto05 hard-private · one LTO block, not full CV. LSO/LMO private packs are one mouse (PL033), not a second animal cohort. Median |err| is 40 ms for all three inputs because of the 20 ms clock.")
    savefig(fig, "fig02_timing_gain")
    return {
        "n_pairs_all": w_all["n"], "p_all": w_all["p"], "rb_all": w_all["rb"],
        "n_pairs_late": w_late["n"], "p_late": w_late["p"],
        "mouse_boot_late_ms": [1000 * x for x in mu_late],
        "mouse_boot_typical_ms": [1000 * x for x in mu_typ],
        "n_mice_late": int(late["mouse_id"].nunique()) if len(late) else 0,
        "n_true_onset": int(np.isfinite(lto["onset_true"]).sum()),
        "n_holdout": int(len(lto)),
    }


def fig02e_identity(lto):
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6), sharex=True, sharey=True)
    for ax, inp in zip(axes, INPUTS):
        m = np.isfinite(lto["onset_true"]) & np.isfinite(lto[f"onset_pred_{inp}"])
        ax.scatter(lto.loc[m, "onset_true"], lto.loc[m, f"onset_pred_{inp}"],
                   s=14, alpha=0.6, color=C[inp], linewidths=0)
        ax.plot([0, 1.2], [0, 1.2], ls="--", color="#111", lw=0.7)
        r = float(np.corrcoef(lto.loc[m, "onset_true"], lto.loc[m, f"onset_pred_{inp}"])[0, 1]) if m.sum() > 3 else np.nan
        sd_t = float(np.nanstd(lto.loc[m, "onset_true"], ddof=1))
        sd_p = float(np.nanstd(lto.loc[m, f"onset_pred_{inp}"], ddof=1))
        ax.set_title(f"{LABEL[inp]}  r={r:.2f}  SDp/SDt={sd_p/sd_t:.2f}")
        ax.set_xlabel("True onset (s)")
        ax.set_xlim(0, 1.2)
        ax.set_ylim(0, 1.2)
    axes[0].set_ylabel("Predicted onset (s)")
    fig.suptitle("Extended. Predicted vs true onset, identical sticky detector on each speed trace.", fontsize=10)
    banner(fig, "lto05 hard-private. Points with a missing predicted crossing are omitted here and counted in Fig 2d.")
    fig.tight_layout(rect=[0, 0.06, 1, 0.92])
    savefig(fig, "fig02e_onset_identity")


# ---------------------------------------------------------------------------
# Figure 3 — risk set (real counts) + retrospective alarms
# ---------------------------------------------------------------------------
def risk_counts(onsets, h, tmax=TMAX, dt=DT):
    onsets = np.asarray(onsets, dtype=float)
    onsets = onsets[np.isfinite(onsets)]
    t = np.arange(0.0, tmax, dt)
    n_risk = np.zeros(t.size, dtype=int)
    n_evt = np.zeros(t.size, dtype=int)
    for i, ti in enumerate(t):
        risk = onsets > ti
        n_risk[i] = int(risk.sum())
        n_evt[i] = int(((onsets > ti) & (onsets <= ti + h)).sum())
    return t, n_risk, n_evt


def alarm_metrics(lto, inp, h=0.10):
    """Retrospective: treat predicted sticky onset as a single alarm time."""
    rows = []
    for r in lto.itertuples(index=False):
        true = r.onset_true
        pred = getattr(r, f"onset_pred_{inp}")
        if not np.isfinite(true):
            continue
        false_early = bool(np.isfinite(pred) and pred < true - ONTINE_S)
        missed = (not np.isfinite(pred)) or (pred > true + h)
        lead = (true - pred) if np.isfinite(pred) else np.nan
        rows.append({"false_early": false_early, "missed": missed, "lead": lead, "late": true > LATE_S})
    d = pd.DataFrame(rows)
    return {
        "false_early": float(d["false_early"].mean()) if len(d) else np.nan,
        "missed": float(d["missed"].mean()) if len(d) else np.nan,
        "n": int(len(d)),
        "false_early_late": float(d.loc[d["late"], "false_early"].mean()) if d["late"].any() else np.nan,
        "missed_late": float(d.loc[d["late"], "missed"].mean()) if d["late"].any() else np.nan,
    }


def fig03_risk(lto):
    fig = plt.figure(figsize=(11.2, 6.8))
    gs = GridSpec(2, 2, figure=fig, wspace=0.3, hspace=0.38, left=0.08, right=0.98, top=0.86, bottom=0.10)

    ax = fig.add_subplot(gs[0, 0])
    t, n_risk, n_evt = risk_counts(lto["onset_true"], 0.10)
    ax.plot(t, n_risk, color="#111", lw=1.6, label="at risk (no onset yet)")
    ax.plot(t, n_evt, color=C["spike_lfp"], lw=1.6, label="onset in next 100 ms")
    ax.set_xlabel("Landmark t (s)")
    ax.set_ylabel("Trial count")
    ax.set_title("a  Risk set from observed onsets (h = 100 ms)", loc="left")
    ax.legend(loc="upper right")

    ax = fig.add_subplot(gs[0, 1])
    mat = []
    for h in HORIZONS_MS:
        _, nr, ne = risk_counts(lto["onset_true"], h / 1000.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(nr > 0, ne / nr, np.nan)
        mat.append(rate)
    im = ax.imshow(np.vstack(mat), aspect="auto", origin="lower", cmap="mako" if hasattr(plt.cm, "mako") else "viridis",
                   extent=[0, TMAX, 0, len(HORIZONS_MS)], vmin=0, vmax=0.5)
    ax.set_yticks(np.arange(len(HORIZONS_MS)) + 0.5)
    ax.set_yticklabels([str(h) for h in HORIZONS_MS])
    ax.set_xlabel("Landmark t (s)")
    ax.set_ylabel("Horizon (ms)")
    ax.set_title("b  Empirical P(onset in horizon | still waiting)", loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Event rate")

    ax = fig.add_subplot(gs[1, 0])
    # example delayed trial: nearest to 0.6 s
    late = lto[np.isfinite(lto["onset_true"])].copy()
    if len(late):
        idx = (late["onset_true"] - 0.55).abs().idxmin()
        row = lto.loc[idx]
        tgrid = np.arange(0, min(TMAX, float(row.onset_true) + 0.02), DT)
        ax.axvline(row.onset_true, color="#111", lw=1.1, label="observed onset")
        for inp in INPUTS:
            pred = row[f"onset_pred_{inp}"]
            if np.isfinite(pred):
                ax.axvline(pred, color=C[inp], ls="--", lw=1.1, label=f"{LABEL[inp]} alarm {pred:.2f}s")
        # stepwise empirical hazard along this trial's clock is 0 then 1 at onset; show at-risk interval
        ax.plot(tgrid, np.where(tgrid < row.onset_true, 0.0, 1.0), color="#bbbbbb", lw=1.0, label="step at true onset")
        ax.set_xlim(0, TMAX)
        ax.set_ylim(-0.05, 1.15)
        ax.set_xlabel("Time from stimulus (s)")
        ax.set_ylabel("Alarm / event")
        ax.set_title(f"c  One delayed trial  (true onset {row.onset_true:.2f} s, {row.mouse_id})", loc="left")
        ax.legend(loc="upper left", fontsize=6)
    else:
        ax.set_axis_off()

    ax = fig.add_subplot(gs[1, 1])
    xs, ys, labs = [], [], []
    for inp in INPUTS:
        am = alarm_metrics(lto, inp, h=0.10)
        xs.append(am["false_early"])
        ys.append(am["missed"])
        labs.append(LABEL[inp])
        ax.scatter(am["false_early"], am["missed"], s=70, color=C[inp], zorder=3, label=LABEL[inp])
        ax.scatter(am["false_early_late"], am["missed_late"], s=40, facecolors="none",
                   edgecolors=C[inp], linewidths=1.1)
    ax.set_xlabel("False-early fraction (pred < true − 40 ms)")
    ax.set_ylabel("Missed or >100 ms late")
    ax.set_title("d  Retrospective sticky-onset alarms", loc="left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right")
    ax.text(0.02, 0.05, "Open circles: RT>400 ms only", transform=ax.transAxes, fontsize=6.5, color=C["muted"])

    fig.suptitle(
        "Figure 3. Risk-set geometry is measurable now. Hazard models are not.\n"
        "Panels a–b use observed onsets only. Panels c–d score existing full-trial speed decoders as "
        "one-shot alarms — retrospective reconstruction, not causal prospective prediction.",
        fontsize=10, y=0.98,
    )
    banner(fig, "LFP features in these decoders are filtfilt band-power. Prefix-invariance / causal IIR has not been run. Do not read panel d as Experiment 2.")
    savefig(fig, "fig03_riskset_retrospective")


# ---------------------------------------------------------------------------
# Figure 4 — spectral / band evidence that exists
# ---------------------------------------------------------------------------
def fig04_bands(analysis):
    fig = plt.figure(figsize=(11.2, 6.6))
    gs = GridSpec(2, 2, figure=fig, wspace=0.28, hspace=0.38, left=0.08, right=0.98, top=0.86, bottom=0.10)
    wsum = (analysis.get("weights") or {}).get("summary") or {}

    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(BANDS))
    plotted = False
    for key, col, lab in (
        ("gru_lfp", C["lfp"], "GRU LFP"),
        ("a1tf_lfp", "#56B4E9", "A1 LFP"),
        ("anat_lfp", "#CC79A7", "Anat LFP"),
    ):
        rec = wsum.get(key, {}).get("bands")
        if not rec:
            continue
        mu = [rec[b]["mean"] for b in BANDS]
        se = [rec[b]["sem"] for b in BANDS]
        ax.errorbar(x, mu, yerr=se, marker="o", color=col, lw=1.3, label=lab)
        plotted = True
    ax.axhline(1 / 6, color="#111", ls=":", lw=0.7, label="uniform")
    ax.set_xticks(x)
    ax.set_xticklabels(BAND_LBL)
    ax.set_ylabel("First-layer |W| share")
    ax.set_title("a  LFP-only encoder band share", loc="left")
    if plotted:
        ax.legend(loc="upper right")

    ax = fig.add_subplot(gs[0, 1])
    rec = wsum.get("gru_spike_lfp", {})
    if rec.get("bands"):
        mu = [rec["bands"][b]["mean"] for b in BANDS]
        se = [rec["bands"][b]["sem"] for b in BANDS]
        ax.bar(x - 0.15, mu, 0.3, yerr=se, color=C["lfp"], label="LFP bands in fused")
    spike_share = rec.get("spike_share", {})
    if isinstance(spike_share, dict) and "mean" in spike_share:
        ax.axhline(spike_share["mean"], color=C["spikes"], lw=1.4, label=f"spike dim {spike_share['mean']:.2f}")
    elif rec.get("spike_share") is not None and not isinstance(rec.get("spike_share"), dict):
        ax.axhline(float(rec["spike_share"]), color=C["spikes"], lw=1.4)
    ax.set_xticks(x)
    ax.set_xticklabels(BAND_LBL)
    ax.set_ylabel("Share of |W|")
    ax.set_title("b  Fused encoder: spike dim vs LFP bands", loc="left")
    ax.legend(loc="upper right")

    ax = fig.add_subplot(gs[1, 0])
    attn = analysis.get("attn") or {}
    inputs = attn.get("inputs") or {}
    for inp, col in (("spikes", C["spikes"]), ("lfp", C["lfp"]), ("spike_lfp", C["spike_lfp"])):
        lag = ((inputs.get(inp) or {}).get("temporal") or {}).get("lag")
        if not lag:
            continue
        t = np.arange(len(lag)) * DT
        ax.plot(t, lag, color=col, lw=1.6, label=f"{LABEL.get(inp, inp)}  t½={inputs[inp]['temporal'].get('half_life_s', float('nan')):.2f}s")
    ax.set_xlabel("Lag (s)")
    ax.set_ylabel("Causal attention mass")
    ax.set_title("c  Temporal attention vs lag (one LSO probe session)", loc="left")
    ax.legend(loc="upper right")

    ax = fig.add_subplot(gs[1, 1])
    # high-gamma ablation from the paired lto05 holdouts if present
    ax.set_axis_off()
    ax.set_title("d  What this is not", loc="left")
    ax.text(
        0, 0.95,
        "No multitaper spectrogram, no beta-burst table, no at-risk burst recency,\n"
        "no encoding kernels, no spike raster.\n\n"
        "Band shares are first-layer |W| on ExperimentsClean probes (n=3 models),\n"
        "not unique physiological contribution. Occlusion/attention lift lives in\n"
        "lfp_vs_spikes_analysis.json and is not a causal band lesion.\n\n"
        "High-γ ablation that exists: lto05 private holdout with vs without\n"
        "high-γ (jobs 021–024). Retraining each band / leave-one-band-out\n"
        "on locked timing models has not been run.",
        va="top", fontsize=8,
    )
    fig.suptitle("Figure 4. Available spectral evidence is encoder weights, not measured field dynamics.", fontsize=11, y=0.97)
    banner(fig, "Do not write a beta narrative from panel a. Attention lag is one session (81a78eac), not CV.")
    savefig(fig, "fig04_band_weights")


def fig04b_gamma_ablation(lto_g):
    if lto_g is None or "onset_abs_lfp_nogamma" not in lto_g.columns:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    ax = axes[0]
    d = (lto_g["onset_abs_lfp"] - lto_g["onset_abs_lfp_nogamma"]).to_numpy()
    d = d[np.isfinite(d)]
    ax.hist(1000 * d, bins=30, color=C["lfp"], alpha=0.85)
    ax.axvline(0, color="#111", lw=0.6)
    ax.set_xlabel("MAE_LFP − MAE_no high-γ (ms)")
    ax.set_title("LFP ± high-γ, onset MAE")
    ax = axes[1]
    d2 = (lto_g["onset_abs_spike_lfp"] - lto_g["onset_abs_spike_lfp_nogamma"]).to_numpy()
    d2 = d2[np.isfinite(d2)]
    ax.hist(1000 * d2, bins=30, color=C["spike_lfp"], alpha=0.85)
    ax.axvline(0, color="#111", lw=0.6)
    ax.set_xlabel("MAE_fused − MAE_fused no high-γ (ms)")
    ax.set_title("Fused ± high-γ, onset MAE")
    w1 = wilcoxon_paired(d)
    w2 = wilcoxon_paired(d2)
    fig.suptitle(
        f"High-γ ablation on lto05 onset MAE. LFP {p_fmt(w1['p'])}  fused {p_fmt(w2['p'])}. Not a spectrogram.",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.90])
    banner(fig, "Paired trials with both onsets defined. Positive = high-γ inclusion helped.")
    savefig(fig, "fig04b_highgamma_onset")


# ---------------------------------------------------------------------------
# Figure 5 / 7 — transfer and architecture from existing scores
# ---------------------------------------------------------------------------
def fig05_clean_cv(analysis):
    perf = analysis.get("perf") or {}
    concat = pd.DataFrame(perf.get("concat") or [])
    wins = pd.DataFrame(perf.get("win_rates") or [])
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    evs = ["LTO", "LSO", "LMO"]
    models = ["gru", "a1tf", "anat"]
    mlabs = {"gru": "GRU", "a1tf": "A1 transformer", "anat": "Anat transformer"}
    ax = axes[0]
    x = np.arange(len(evs))
    w = 0.08
    k = 0
    for model in models:
        sub = concat[concat["model"] == model]
        for inp, col, off in (("spikes", C["spikes"], -0.25), ("lfp", C["lfp"], 0.0), ("spike_lfp", C["spike_lfp"], 0.25)):
            mu, se = [], []
            for ev in evs:
                row = sub[sub["ev"] == ev]
                mu.append(float(row[f"{inp}_mean"].iloc[0]) if len(row) else np.nan)
                se.append(float(row[f"{inp}_sem"].iloc[0]) if len(row) else np.nan)
            xx = x + off + (models.index(model) - 1) * 0.08
            ax.errorbar(xx, mu, yerr=se, fmt="o", color=col, ms=4, lw=1.0)
        k += 1
    ax.set_xticks(x)
    ax.set_xticklabels(evs)
    ax.set_ylabel("Mean concat R² ± SEM")
    ax.set_title("a  ExperimentsClean full CV (trace MSE)", loc="left")
    ax.legend(handles=[
        Line2D([0], [0], color=C["spikes"], marker="o", label="Spikes"),
        Line2D([0], [0], color=C["lfp"], marker="o", label="LFP"),
        Line2D([0], [0], color=C["spike_lfp"], marker="o", label="Spikes+LFP"),
    ], loc="upper right")
    ax.axhline(0, color="#111", lw=0.4)

    ax = axes[1]
    if len(wins):
        w = 0.22
        for i, model in enumerate(models):
            sub = wins[wins["model"] == model]
            for j, ev in enumerate(evs):
                row = sub[sub["ev"] == ev]
                if not len(row):
                    continue
                r = row.iloc[0]
                left = j + (i - 1) * w
                ax.bar(left - 0.06, r["win_spikes"], 0.06, color=C["spikes"])
                ax.bar(left, r["win_lfp"], 0.06, color=C["lfp"])
                ax.bar(left + 0.06, r["win_slfp"], 0.06, color=C["spike_lfp"])
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(evs)
        ax.set_ylabel("Trial win rate (%)")
        ax.set_title("b  Which input wins the trial (Clean CV)", loc="left")
        ax.set_ylim(0, 60)
        ax.text(0.02, 0.95, "LTO n=5,239 matched trials · GRU/A1/Anat", transform=ax.transAxes, fontsize=6.5, color=C["muted"])
    fig.suptitle("Figure 5 (available slice). Naive fusion does not transfer. Not a sampling or residualization control.", fontsize=10)
    banner(fig, "From lfp_vs_spikes_analysis.json perf. Unit-subset, history-matched, shuffle, and behavior-covariate models do not exist.")
    fig.tight_layout(rect=[0, 0.06, 1, 0.90])
    savefig(fig, "fig05_clean_cv_transfer")


def fig07_lfpfuse_screen(scores):
    d = scores.copy()
    keep = d["encoder"].eq("instant") & d["temporal"].eq("transformer") & d["assoc"].eq("hard")
    d = d[keep]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8), sharey=True)
    fuses = ["concat", "gate", "residual", "xattn", "private"]
    for ax, ev in zip(axes, ["LTO", "LSO", "LMO"]):
        sub = d[d["eval"] == ev]
        x = np.arange(len(fuses))
        for inp, col, off in (("spikes", C["spikes"], -0.2), ("lfp", C["lfp"], 0.0), ("spike_lfp", C["spike_lfp"], 0.2)):
            ys = []
            for f in fuses:
                sl = sub[(sub["fuse"] == f) & (sub["input"] == inp)]["fold_concat_r2"]
                ys.append(float(sl.mean()) if len(sl) else np.nan)
            ax.plot(x + off, ys, marker="o", color=col, lw=1.3, label=LABEL[inp] if ev == "LTO" else None)
        ax.set_xticks(x)
        ax.set_xticklabels(fuses, rotation=35, ha="right")
        ax.axhline(0, color="#111", lw=0.4)
        ax.set_title(ev)
        ax.set_xlabel("Fuse head")
    axes[0].set_ylabel("Concat R² (existing folds)")
    axes[0].legend(loc="lower left")
    fig.suptitle(
        "Figure 7 (available slice). Hard atlas-instant transformer fuse-head screen.\n"
        "LTO is block 5; LSO session cef05f87; LMO mouse PL033. Not 20-fold CV and not a two-stage hazard+speed model.",
        fontsize=10,
    )
    banner(fig, "scores.csv only. Do not crown an architecture from three holdouts.")
    fig.tight_layout(rect=[0, 0.08, 1, 0.86])
    savefig(fig, "fig07_fuse_head_screen")


def fig07b_onset_vs_exec(lto):
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for inp in INPUTS:
        ax.scatter(lto[f"onset_abs_{inp}"] * 1000, lto[f"rmse_{inp}"], s=12, alpha=0.45, color=C[inp], label=LABEL[inp], linewidths=0)
    ax.set_xlabel("Onset MAE (ms)")
    ax.set_ylabel("Trace RMSE (px/s)")
    ax.set_title("Onset vs execution, same trials")
    ax.legend()
    fig.suptitle("Extended. Existing decoder is a speed trace, not a two-stage model.", fontsize=10)
    banner(fig, "lto05 private. RMSE includes the wait; it is not post-onset-only execution skill.")
    fig.tight_layout(rect=[0, 0.08, 1, 0.90])
    savefig(fig, "fig07b_onset_vs_execution")


# ---------------------------------------------------------------------------
# Figure 8 — QA / identity / leakage notes
# ---------------------------------------------------------------------------
def fig08_qa(lto, lfp_man, rc_man):
    fig = plt.figure(figsize=(11.2, 6.6))
    gs = GridSpec(2, 2, figure=fig, wspace=0.3, hspace=0.36, left=0.08, right=0.98, top=0.86, bottom=0.10)

    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(PAW_XTAB, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Stored left", "Stored right"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Left effector", "Right effector"])
    for (i, j), v in np.ndenumerate(PAW_XTAB):
        ax.text(j, i, f"{int(v):,}", ha="center", va="center", color="#111" if v < 4000 else "white", fontsize=9)
    ax.set_title("b  Parent cohort effector vs stored paw", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046)

    ax = fig.add_subplot(gs[0, 1])
    ax.set_axis_off()
    ax.set_title("a  Coverage (what is on disk)", loc="left")
    n_sess = (rc_man or {}).get("n_sessions")
    n_unit = (rc_man or {}).get("n_units")
    n_lfp = (lfp_man or {}).get("n_sessions")
    ax.text(0, 0.95, "\n".join([
        f"RightContra sessions: {n_sess}   units: {n_unit}",
        f"LFP attach sessions: {n_lfp}   trials in LFP manifest: {(lfp_man or {}).get('n_trials')}",
        f"LFP fs { (lfp_man or {}).get('fs_lfp')} Hz · power { (lfp_man or {}).get('fs_power')} Hz",
        "CCF probe-track render: not in this export (need channels table).",
        "LFP QC inspect: 4 sessions only, not 52.",
        f"This fold mice={lto.mouse_id.nunique()} sessions={lto.eid.nunique()} trials={len(lto)}",
        "trials.parquet / units.parquet are not in the workspace.",
        "Session ok.json files exist (n=52) but carry only n_trials/n_units.",
    ]), va="top", fontsize=8)

    ax = fig.add_subplot(gs[1, 0])
    labs = lfp_man.get("line_hz") if lfp_man else None
    if labs:
        names = list(labs)
        hz = [labs[k] for k in names]
        colors = ["#4C78A8" if h == 50 else "#E45756" for h in hz]
        ax.barh(np.arange(len(names)), hz, color=colors)
        ax.set_yticks(np.arange(len(names)))
        ax.set_yticklabels(names, fontsize=7)
        ax.set_xlabel("Mains frequency (Hz)")
        ax.set_title("c  Lab line frequency (LFP manifest)", loc="left")
    else:
        ax.set_axis_off()

    ax = fig.add_subplot(gs[1, 1])
    ax.set_axis_off()
    ax.set_title("d  Leakage / causality audit (status)", loc="left")
    ax.text(0, 0.95, "\n".join([
        "LFP band-power used by existing decoders: zero-phase filtfilt + Hilbert.",
        "That is offline. Exp 1 LFP/fused timing is retrospective reconstruction.",
        "Impulse-response / prefix-invariance test: NOT RUN.",
        "Causal IIR / one-sided power features: NOT BUILT.",
        "Pose smoothing: Gaussian σ=20 ms on contiguous camera segments;",
        "onset labels are sticky 150 px/s × 40 ms on the stored speed.",
        "Online announcement of that detector is one extra 20 ms bin.",
        "Diffusion Exp 1 used the same offline LFP features.",
        "Do not claim prospective timing from any panel in this folder.",
    ]), va="top", fontsize=8)
    fig.suptitle("Figure 8. Recording coverage and what still delimits inference.", fontsize=11, y=0.97)
    banner(fig, "Paw identity table is the parent-cohort audit from the plan (7,173 left + 7,225 right), not a re-extraction of anatomical right-paw tracks.")
    savefig(fig, "fig08_qa_leakage")


# ---------------------------------------------------------------------------
# Extended: heatmaps, detector sensitivity, LSO/LMO, diffusion
# ---------------------------------------------------------------------------
def figE_heatmaps(traces):
    if not traces:
        return
    trials = []
    for t in traces:
        y = np.asarray(t.get("y") or [], dtype=float)
        on = t.get("on_t")
        if y.size < 2 or on is None or not np.isfinite(on):
            continue
        rec = {"on": float(on), "y": y, "n": int(t.get("n") or y.size)}
        p = t.get("p") or {}
        for inp in INPUTS:
            rec[inp] = np.asarray(p.get(inp) or [], dtype=float)
        trials.append(rec)
    trials.sort(key=lambda r: r["on"])
    n = len(trials)
    ons = np.array([t["on"] for t in trials])

    def pack(key, clip_speed=False):
        mat = np.full((n, 60), np.nan)
        for i, t in enumerate(trials):
            a = t[key]
            if a.size == 0:
                continue
            m = min(a.size, 60)
            mat[i, :m] = np.abs(a[:m]) if clip_speed else a[:m]
            mat[i] = fill_wait_still(mat[i], t["on"], t["n"])
            if clip_speed:
                sl = mat[i]
                finite = np.isfinite(sl)
                sl[finite] = np.clip(sl[finite], 0, VMAX)
        return mat

    y_raw = pack("y", clip_speed=False)
    s_raw = pack("spikes", clip_speed=False)
    f_raw = pack("spike_lfp", clip_speed=False)
    delta = np.abs(f_raw - y_raw) - np.abs(s_raw - y_raw)
    e_s = np.abs(s_raw - y_raw)
    e_f = np.abs(f_raw - y_raw)
    vmax_e = np.nanpercentile(np.concatenate([e_s.ravel(), e_f.ravel()]), 95)
    vmax_e = max(400.0, float(vmax_e) if np.isfinite(vmax_e) else 400.0)
    dlim = vmax_e * 0.6

    fig = plt.figure(figsize=(14.6, 5.9))
    outer = GridSpec(
        1, 2, figure=fig, width_ratios=[4.2, 1.22],
        wspace=0.16, left=0.06, right=0.97, top=0.86, bottom=0.14,
    )
    gs_sp = outer[0].subgridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.055], wspace=0.08)
    gs_er = outer[1].subgridspec(1, 2, width_ratios=[1, 0.09], wspace=0.08)
    cmap = SPEED_CMAP.copy()
    cmap.set_bad("#f2f2f2")
    titles = ["True paw speed", "Predicted · spikes", "Predicted · LFP", "Predicted · spikes+LFP"]
    keys = ["y", "spikes", "lfp", "spike_lfp"]
    im = None
    for i, (title, key) in enumerate(zip(titles, keys)):
        ax = fig.add_subplot(gs_sp[0, i])
        mat = pack(key, clip_speed=True)
        im = ax.imshow(
            mat, aspect="auto", cmap=cmap, vmin=0, vmax=VMAX, interpolation="nearest",
            extent=[0, TMAX, n, 0],
        )
        ax.plot(np.clip(ons, 0, TMAX), np.arange(n) + 0.5, color="white", lw=0.8)
        ax.plot(np.clip(ons, 0, TMAX), np.arange(n) + 0.5, color="#111", lw=0.3)
        ax.set_title(title)
        ax.set_xlabel("Time from stimOn (s)")
        if i == 0:
            ax.set_ylabel("Holdout trials, sorted by true onset")
        else:
            ax.set_yticklabels([])
    cax = fig.add_subplot(gs_sp[0, 4])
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
    axd.plot(np.clip(ons, 0, TMAX), np.arange(n) + 0.5, color="white", lw=0.6)
    axd.plot(np.clip(ons, 0, TMAX), np.arange(n) + 0.5, color="#111", lw=0.25)
    axd.set_title("Δ |error|  (fused − spikes)")
    axd.set_xlabel("Time from stimOn (s)")
    axd.set_yticklabels([])
    caxd = fig.add_subplot(gs_er[0, 1])
    cbd = fig.colorbar(imd, cax=caxd)
    cbd.set_label("Fused better  ←  →  spikes better")
    cbd.outline.set_linewidth(0.4)

    fig.suptitle("Figure 1. RT-sorted speed heatmaps with fused−spikes error, lto05 hard-private.", fontsize=10)
    banner(fig, "White overlay = true sticky onset. Grey = trial ended. Pre-onset tracker holes drawn as still (0 px/s).")
    savefig(fig, "figE_rt_sorted_heatmaps")


def figE_sensitivity(traces):
    if not traces:
        return
    recs = []
    for t in traces:
        y = np.asarray(t.get("y") or [], dtype=float)
        if y.size < 4:
            continue
        pmap = t.get("p") or {}
        true = sticky_onset_s(y, 150, 2)
        if not np.isfinite(true):
            continue
        for thr in (100, 150, 200):
            for st in (1, 2, 3):
                for inp in INPUTS:
                    pred = sticky_onset_s(pmap.get(inp) or [], thr, st)
                    recs.append({
                        "thr": thr, "sticky": st, "input": inp,
                        "abs": abs(pred - true) if np.isfinite(pred) else np.nan,
                        "miss": 0 if np.isfinite(pred) else 1,
                    })
    d = pd.DataFrame(recs)
    write_table(d, "detector_sensitivity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    ax = axes[0]
    for inp in INPUTS:
        sl = d[(d["sticky"] == 2) & (d["input"] == inp)].groupby("thr")["abs"].median()
        ax.plot(sl.index, 1000 * sl.values, marker="o", color=C[inp], label=LABEL[inp])
    ax.set_xlabel("Speed threshold (px/s), sticky=40 ms")
    ax.set_ylabel("Median |onset error| (ms)")
    ax.set_title("a  Threshold sensitivity")
    ax.legend()
    ax = axes[1]
    for inp in INPUTS:
        sl = d[(d["thr"] == 150) & (d["input"] == inp)].groupby("sticky")["miss"].mean()
        ax.plot(sl.index * 20, sl.values, marker="o", color=C[inp], label=LABEL[inp])
    ax.set_xlabel("Persistence (ms) at 150 px/s")
    ax.set_ylabel("Missed-crossing fraction")
    ax.set_title("b  Persistence vs misses")
    fig.suptitle("Extended. Same traces, locked detector variants. Main detector remains 150 px/s × 40 ms.", fontsize=10)
    banner(fig, "Computed on lto05 traces JS. Online announcement adds one bin of persistence.")
    fig.tight_layout(rect=[0, 0.08, 1, 0.88])
    savefig(fig, "figE_detector_sensitivity")


def figE_transfer_private(lso, lmo):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    for ax, df, title in ((axes[0], lso, "LSO cef05f87 (one session of PL033)"),
                          (axes[1], lmo, "LMO PL033 (three sessions)")):
        rows = []
        for name, lo, hi in STRATA:
            sl = df[(df["onset_true"] > lo) & (df["onset_true"] <= hi)]
            rows.append((name, sl["delta_fuse"].mean() * 1000 if len(sl) else np.nan, len(sl)))
        ax.axhline(0, color="#111", lw=0.5)
        ax.bar([r[0] for r in rows], [r[1] for r in rows], color=C["spike_lfp"])
        for i, r in enumerate(rows):
            ax.text(i, 0, f"n={r[2]}", ha="center", va="bottom", fontsize=7, color=C["muted"])
        ax.set_title(title, fontsize=8)
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylabel("Mean Δ onset MAE (ms)" if ax is axes[0] else "")
    fig.suptitle("Extended. Private transformer on the only other existing holdouts — not a new mouse cohort.", fontsize=10)
    banner(fig, "Positive favors fusion. These two panels are the same animal. They do not replicate Fig 2c.")
    fig.tight_layout(rect=[0, 0.08, 1, 0.88])
    savefig(fig, "figE_lso_lmo_private")


def figE_diffusion():
    path = DIFF_METRICS / "experiment_1" / "metrics.csv"
    if not path.is_file():
        return
    d = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    # keep diffusion rows only
    sub = d[d["model"].astype(str).str.startswith("diffusion")].copy()
    if not len(sub):
        sub = d
    labels, rmse, onset = [], [], []
    for _, r in sub.iterrows():
        labels.append(str(r.get("model", r.get("conditioning", ""))))
        rmse.append(float(r["rmse"]) if "rmse" in r and pd.notna(r["rmse"]) else np.nan)
        onset.append(float(r["onset_mae"]) if "onset_mae" in r and pd.notna(r["onset_mae"]) else np.nan)
    x = np.arange(len(labels))
    ax.bar(x - 0.18, rmse, 0.36, color="#4C78A8", label="RMSE (px/s)")
    ax2 = ax.twinx()
    ax2.bar(x + 0.18, onset, 0.36, color=C["spike_lfp"], label="onset MAE (s)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("RMSE (px/s)")
    ax2.set_ylabel("Onset MAE (s)")
    ax.set_title("Existing residual-diffusion forecast (lto05, offline LFP)")
    fig.suptitle("Extended. PawDiff/LFPFuseDiffusion Exp 1 is still not a causal hazard model.", fontsize=10)
    banner(fig, "False-onset rate was identical across inputs on this run. Do not treat as Experiment 2.")
    fig.tight_layout(rect=[0, 0.10, 1, 0.88])
    savefig(fig, "figE_diffusion_forecast")


def figE_strata_table(lto):
    rows = []
    for name, lo, hi in STRATA:
        sl = lto[(lto["onset_true"] > lo) & (lto["onset_true"] <= hi)]
        rec = {"stratum": name, "n_trials": int(len(sl)), "n_mice": int(sl.mouse_id.nunique())}
        for inp in INPUTS:
            rec[f"mae_{inp}"] = r4(sl[f"onset_abs_{inp}"].mean())
            rec[f"miss_{inp}"] = r4(1 - sl[f"onset_pred_{inp}"].notna().mean()) if len(sl) else None
        rec["delta_fuse_ms"] = r4(1000 * sl["delta_fuse"].mean())
        rec["delta_lfp_ms"] = r4(1000 * sl["delta_lfp"].mean())
        rec["p_fuse"] = r4(wilcoxon_paired(sl["delta_fuse"])["p"])
        rec["p_lfp"] = r4(wilcoxon_paired(sl["delta_lfp"])["p"])
        rows.append(rec)
    df = pd.DataFrame(rows)
    write_table(df, "onset_by_rt_stratum.csv")
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.axis("off")
    col_lab = ["stratum", "n", "mice", "Δ fuse ms", "p fuse", "Δ LFP ms", "p LFP"]
    cell = [[r["stratum"], r["n_trials"], r["n_mice"], r["delta_fuse_ms"], r["p_fuse"], r["delta_lfp_ms"], r["p_lfp"]] for r in rows]
    tbl = ax.table(cellText=cell, colLabels=col_lab, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1.15, 1.45)
    ax.set_title("RT-stratum paired onset Δ (lto05). Do not read one significant cell as an interaction.")
    banner(fig, "p-values are within-stratum Wilcoxon on trials, not mouse-clustered, not an interaction test.")
    fig.tight_layout(rect=[0, 0.08, 1, 0.92])
    savefig(fig, "figE_rt_strata_table")
    return df


def build_coverage(stats_lto):
    coverage = {
        "produced_now": {
            "fig01": "Cohort flow from documented counts; RT histogram and RT-sorted heatmap from lto05. No contrast split (holdout CSV has no contrast).",
            "fig02": "Signed error, paired Δ vs RT, mouse forest on late trials, dispersion/misses. Primary block is lto05 n=265.",
            "fig03": "Risk-set counts and empirical hazard from observed onsets; retrospective sticky-onset alarms from existing speed models.",
            "fig04": "Encoder |W| band shares and one-session attention lag. High-γ ablation on onset MAE if both packs pair.",
            "fig05": "ExperimentsClean full CV concat R² and trial win rates from lfp_vs_spikes_analysis.json.",
            "fig07": "LFPFuse hard instant-transformer fuse-head concat R² on the three existing holdouts.",
            "fig08": "Parent paw-identity table, lab mains, leakage status. No CCF render.",
            "extended": "Heatmaps, detector sensitivity, LSO/LMO private (same mouse), diffusion Exp 1 summary.",
        },
        "not_produced_needs_data_not_models": {
            "trials.parquet": "Full-corpus RT × contrast × mouse, pose validity, stored vs anatomical paw re-extraction.",
            "units/channels table": "CCF coverage, layer yield, unit-to-channel distance, per-session SNR for 52 sessions.",
            "raw LFP": "Multitaper spectrograms, beta bursts, impulse-response of current filtfilt pipeline.",
            "LFP QC": "inspect.json covers 4 sessions; plan asks for all eligible sessions.",
        },
        "not_produced_needs_new_models": {
            "exp1_full_cv": {
                "why": "hard-private atlas-instant transformer exists only for LTO block 5, LSO cef05f87, LMO PL033.",
                "need": "Same locked architecture on all 20 LTO blocks and remaining LSO/LMO folds, spikes / LFP / fused, inner-val only.",
            },
            "exp2_causal_hazard": {
                "why": "No discrete-time hazard predictions exist. Speed-decoder onset is retrospective and uses offline LFP.",
                "need": "Causal LFP features (one-sided anti-alias, IIR or trailing power, prefix-invariance test) + prior-only, prior+spikes, prior+LFP, prior+both logistic/GAM then GRU/Transformer landmark heads. Horizons 20–250 ms, primary 100 ms. Matched risk rows.",
            },
            "exp3_spectra_bands": {
                "why": "Weights ≠ physiology. No burst table, no band-lesion timing models.",
                "need": "Raw-field multitaper/wavelet on matched trials; burst detectors from training baselines; retrain all-band / leave-one-band-out / low vs gamma / broadband controls on the locked timing model.",
            },
            "exp4_controls": {
                "why": "No unit-subset, history-matched, residual-LFP, shuffle, or behavior-covariate models.",
                "need": "Spike-count subsampling (repeated), MOp/MOs-only LFP vs all motor channels, causal rate kernels matched to LFP history, cross-fitted LFP residual readout, within-session LFP shuffle, elapsed-time/contrast/side/block + wheel/other-paw/face if video exists.",
            },
            "exp5_state": {
                "why": "No saved latents or train-only PCA/dPCA/PSID.",
                "need": "Train-only factor models per recording, equal latent dim by inner CV, still-vs-impending axis, held-out distance-to-onset-state, CCA/shared-private factors.",
            },
            "exp6_two_stage": {
                "why": "Existing private fusion is a speed decoder, not hazard+speed.",
                "need": "Causal two-stage (shared/private state, onset hazard head, speed head) vs direct fusion vs private fusion on the same intersection; no true onset at inference.",
            },
        },
        "lto05_timing_stats": stats_lto,
        "caveats": [
            "lto05 is one 5% session block, not confirmatory CV.",
            "LSO/LMO private holdouts are mouse PL033, not a new population.",
            "Median onset |error| of 40 ms is the 20 ms bin clock, not a wait model.",
            "Clean CV already shows fusion failing to transfer; Fig 2 cannot override that without locked full CV.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coverage.json").write_text(json.dumps(coverage, indent=2))
    lines = ["# LFP plan figures — what this run is\n",
             "Generated from existing exports. No new training.\n"]
    for k, v in coverage["produced_now"].items():
        lines.append(f"- **{k}**: {v}")
    lines.append("\n## Still needs data (not models)\n")
    for k, v in coverage["not_produced_needs_data_not_models"].items():
        lines.append(f"- **{k}**: {v}")
    lines.append("\n## Still needs new models\n")
    for k, rec in coverage["not_produced_needs_new_models"].items():
        lines.append(f"- **{k}**: {rec['need']}")
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    return coverage


def main():
    global N_BOOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    N_BOOT = int(args.boot)
    only = set(args.only or [])
    full = not only
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    print("start", flush=True)
    configure_mpl()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    print("loading holdouts", flush=True)
    lto = pair_holdout("LTO", 5, INPUTS)
    lto_g = pair_holdout("LTO", 5, ("spikes", "lfp", "spike_lfp", "lfp_nogamma", "spike_lfp_nogamma"))
    lso = pair_holdout("LSO", 24, INPUTS)
    lmo = pair_holdout("LMO", 17, INPUTS)
    write_table(lto, "onset_scores_lto05.csv")
    write_table(lso, "onset_scores_lso24.csv")
    write_table(lmo, "onset_scores_lmo17.csv")
    recs = []
    for m, g in lto.groupby("mouse_id"):
        recs.append({
            "mouse_id": m,
            "n": int(len(g)),
            "n_late": int(g["late"].sum()),
            "delta_all_ms": r4(1000 * g["delta_fuse"].mean()),
            "delta_late_ms": r4(1000 * g.loc[g["late"], "delta_fuse"].mean()),
            "delta_typical_ms": r4(1000 * g.loc[~g["late"] & np.isfinite(g["onset_true"]), "delta_fuse"].mean()),
            "onset_mae_spikes": r4(g["onset_abs_spikes"].mean()),
            "onset_mae_lfp": r4(g["onset_abs_lfp"].mean()),
            "onset_mae_fused": r4(g["onset_abs_spike_lfp"].mean()),
        })
    write_table(pd.DataFrame(recs), "effect_by_mouse_lto05.csv")

    print("loading traces / scores / analysis", flush=True)
    traces = load_traces()
    scores = load_scores()
    analysis = load_analysis()
    lfp_man = json.loads(LFP_MANIFEST.read_text()) if LFP_MANIFEST.is_file() else {}
    rc_man = json.loads(RC_MANIFEST.read_text()) if RC_MANIFEST.is_file() else {}

    def run(name, fn, *a, **k):
        print(name, flush=True)
        try:
            return fn(*a, **k)
        except Exception as exc:
            print(f"FAILED {name}: {exc}", flush=True)
            traceback.print_exc()
            return None

    stats_lto = {}
    if full or "fig01" in only:
        run("fig01", fig01_cohort, lto, traces)
    if full or "fig02" in only:
        stats_lto = run("fig02", fig02_timing, lto) or {}
    if full or "fig02e" in only:
        run("fig02e", fig02e_identity, lto)
    if full or "figE_strata" in only:
        run("figE_strata", figE_strata_table, lto)
    if full or "fig03" in only:
        run("fig03", fig03_risk, lto)
    if full or "fig04" in only:
        run("fig04", fig04_bands, analysis)
    if full or "fig04b" in only:
        run("fig04b", fig04b_gamma_ablation, lto_g)
    if full or "fig05" in only:
        run("fig05", fig05_clean_cv, analysis)
    if full or "fig07" in only:
        run("fig07", fig07_lfpfuse_screen, scores)
    if full or "fig07b" in only:
        run("fig07b", fig07b_onset_vs_exec, lto)
    if full or "fig08" in only:
        run("fig08", fig08_qa, lto, lfp_man, rc_man)
    if full or "figE_heat" in only:
        run("figE_heat", figE_heatmaps, traces)
    if full or "figE_sens" in only:
        run("figE_sens", figE_sensitivity, traces)
    if full or "figE_lso_lmo" in only:
        run("figE_lso_lmo", figE_transfer_private, lso, lmo)
    if full or "figE_diff" in only:
        run("figE_diff", figE_diffusion)

    missing = {
        "n_true": int(np.isfinite(lto["onset_true"]).sum()),
        "n_pred_spikes": int(np.isfinite(lto["onset_pred_spikes"]).sum()),
        "n_pred_lfp": int(np.isfinite(lto["onset_pred_lfp"]).sum()),
        "n_pred_fused": int(np.isfinite(lto["onset_pred_spike_lfp"]).sum()),
        "n_pairs_onset_spikes_fused": int(
            (np.isfinite(lto["onset_abs_spikes"]) & np.isfinite(lto["onset_abs_spike_lfp"])).sum()
        ),
    }
    stats_lto.update(missing)
    if full:
        build_coverage(stats_lto)
    print("wrote", OUT, flush=True)
    print("missing-onset policy", missing, flush=True)


if __name__ == "__main__":
    main()
