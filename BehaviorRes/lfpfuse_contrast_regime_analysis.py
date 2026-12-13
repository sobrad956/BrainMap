#!/usr/bin/env python3
"""Contrast and still/coupled/decoupled regime analysis for lto05 hard-private.

Joins named LFPFuse holdout packs to ModelDataRightContra brightness and
20 ms paw-state labels. Never opens model.pt. Never walks job directories.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from make_paper_figures import (
    JOBS_BY_INPUT,
    align_trials,
    bootstrap_ci,
    concat_r2,
    load_pack,
    r4,
    wilcoxon_safe,
)

ROOT = Path("/Users/Stefan/Desktop/BrainMap/BehaviorRes")
META = ROOT / "ModelDataRightContra" / "trials.parquet"
SESS = ROOT / "ModelDataRightContra" / "sessions"
OUT = ROOT / "LFPFusePlan" / "tables"
JSON_PATH = OUT / "contrast_regime_stats.json"

INPUTS = ("spikes", "lfp", "spike_lfp")
INP_LBL = {"spikes": "Spikes", "lfp": "LFP", "spike_lfp": "Spikes+LFP"}
CONTRASTS = ("0%", "6.25%", "12.5%", "25%", "100%")
LEVELS = ((0.0, "0%"), (0.0625, "6.25%"), (0.125, "12.5%"), (0.25, "25%"), (1.0, "100%"))
REGIMES = ("still", "coupled", "decoupled")
RT_EDGES = np.array([0.0, 0.15, 0.40, 0.80, 10.0])
RT_LABS = ("≤150 ms", "150–400 ms", "400–800 ms", ">800 ms")
HIST_EDGES = np.arange(0.0, 1.05, 0.05)
MIN_REGIME_BINS = 5
LATE_S = 0.40
DT = 0.02


def contrast_of(b):
    try:
        x = float(b)
    except (TypeError, ValueError):
        return "unknown"
    if not math.isfinite(x):
        return "unknown"
    j = int(np.argmin([abs(x - c) for c, _ in LEVELS]))
    if abs(x - LEVELS[j][0]) > 0.02:
        return "unknown"
    return LEVELS[j][1]


def r2_safe(y, p):
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m], p[m]
    if y.size < 2:
        return np.nan
    if float(np.var(y)) < 1e-8:
        return 1.0 if np.allclose(p, y, atol=1e-6) else np.nan
    return float(r2_score(y, p))


def rmse_safe(y, p):
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() < 1:
        return np.nan
    return float(np.sqrt(np.mean((p[m] - y[m]) ** 2)))


def mae_safe(y, p):
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() < 1:
        return np.nan
    return float(np.mean(np.abs(p[m] - y[m])))


def gather(trials, inp, mask=None):
    ys, ps = [], []
    for t in trials:
        y = t["y"]
        p = t[f"pred_{inp}"]
        n = min(y.size, p.size)
        y, p = y[:n], p[:n]
        ok = np.isfinite(y) & np.isfinite(p)
        if mask is not None:
            m = np.asarray(t[mask], dtype=bool)[:n]
            if m.size < n:
                m = np.pad(m, (0, n - m.size), constant_values=False)
            ok = ok & m
        if ok.any():
            ys.append(y[ok])
            ps.append(p[ok])
    if not ys:
        return np.array([]), np.array([])
    return np.concatenate(ys), np.concatenate(ps)


def pack_metrics(y, p, extra=None):
    out = {
        "n_bins": int(y.size),
        "r2": r4(r2_safe(y, p)),
        "rmse": r4(rmse_safe(y, p)),
        "mae": r4(mae_safe(y, p)),
        "y_mean": r4(float(np.mean(y))) if y.size else None,
        "p_mean": r4(float(np.mean(p))) if p.size else None,
        "y_std": r4(float(np.std(y))) if y.size else None,
        "p_std": r4(float(np.std(p))) if p.size else None,
    }
    if extra:
        out.update(extra)
    return out


def trial_r2_on_mask(t, inp, mask_key, min_bins=MIN_REGIME_BINS):
    y = t["y"]
    p = t[f"pred_{inp}"]
    n = min(y.size, p.size)
    m = np.asarray(t[mask_key], dtype=bool)[:n]
    if m.size < n:
        m = np.pad(m, (0, n - m.size), constant_values=False)
    ok = m & np.isfinite(y[:n]) & np.isfinite(p[:n])
    if int(ok.sum()) < min_bins:
        return np.nan
    return r2_safe(y[:n][ok], p[:n][ok])


def load_brightness():
    df = pd.read_parquet(META, columns=["eid", "trial_index", "brightness"])
    df["eid"] = df["eid"].astype(str)
    df["trial_index"] = pd.to_numeric(df["trial_index"], errors="coerce")
    by = {}
    for r in df.itertuples(index=False):
        if pd.isna(r.trial_index):
            continue
        by[(str(r.eid), int(r.trial_index))] = r.brightness
    return by


def load_states(eids):
    out = {}
    src = {}
    for eid in sorted(set(eids)):
        path = SESS / f"{eid}.pkl"
        if not path.is_file():
            continue
        with path.open("rb") as fh:
            payload = pickle.load(fh)
        for rec in payload["trials"]:
            ti = rec.get("trial_index")
            if ti is None or (isinstance(ti, float) and not math.isfinite(ti)):
                continue
            key = (str(eid), int(ti))
            lp = np.asarray(rec.get("lp_paw_state", []), dtype=object).reshape(-1)
            dlc = np.asarray(rec.get("dlc_paw_state", []), dtype=object).reshape(-1)
            lp_s = np.array([str(x) for x in lp], dtype=object) if lp.size else lp
            dlc_s = np.array([str(x) for x in dlc], dtype=object) if dlc.size else dlc
            lp_n = int(np.isin(lp_s, REGIMES).sum()) if lp_s.size else 0
            dlc_n = int(np.isin(dlc_s, REGIMES).sum()) if dlc_s.size else 0
            if lp_n >= dlc_n and lp_n > 0:
                out[key] = lp_s
                src[key] = "lp"
            elif dlc_n > 0:
                out[key] = dlc_s
                src[key] = "dlc"
            else:
                out[key] = np.array([], dtype=object)
                src[key] = "none"
    return out, src


def rt_stratum(on):
    if on is None or not math.isfinite(on):
        return None
    i = int(np.searchsorted(RT_EDGES, float(on), side="right") - 1)
    i = min(max(i, 0), len(RT_LABS) - 1)
    return RT_LABS[i]


def hist_counts(vals):
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    c, _ = np.histogram(np.clip(vals, 0, HIST_EDGES[-1] - 1e-9), bins=HIST_EDGES)
    return [int(x) for x in c]


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    print("loading holdouts", flush=True)
    packs = {k: load_pack(JOBS_BY_INPUT[k]) for k in INPUTS}
    trials = align_trials(packs)
    print(f"aligned n={len(trials)}", flush=True)

    print("loading brightness / paw states", flush=True)
    br = load_brightness()
    states, state_src = load_states(t["eid"] for t in trials)

    n_contrast = 0
    n_state = 0
    for t in trials:
        eid, trial_index = t["key"]
        t["trial_index"] = int(trial_index)
        t["brightness"] = br.get((str(eid), int(trial_index)), np.nan)
        t["contrast"] = contrast_of(t["brightness"])
        if t["contrast"] != "unknown":
            n_contrast += 1
        st = states.get((str(eid), int(trial_index)), np.array([], dtype=object))
        n = int(t["n_bins"])
        labels = np.array(["none"] * n, dtype=object)
        if st.size:
            m = min(st.size, n)
            labels[:m] = st[:m]
        t["state"] = labels
        t["state_src"] = state_src.get((str(eid), int(trial_index)), "none")
        for reg in REGIMES:
            t[f"mask_{reg}"] = labels == reg
        if int(np.isin(labels, REGIMES).sum()) > 0:
            n_state += 1
        t["rt_stratum"] = rt_stratum(t["onset_true"])

    print(f"contrast matched {n_contrast}/{len(trials)}; state matched {n_state}/{len(trials)}", flush=True)

    overall = {
        "n_trials": len(trials),
        "n_contrast": n_contrast,
        "n_state": n_state,
        "n_unknown_contrast": int(sum(t["contrast"] == "unknown" for t in trials)),
        "concat_r2": {inp: r4(concat_r2(trials, inp)) for inp in INPUTS},
        "state_source": {
            "lp": int(sum(t["state_src"] == "lp" for t in trials)),
            "dlc": int(sum(t["state_src"] == "dlc" for t in trials)),
            "none": int(sum(t["state_src"] == "none" for t in trials)),
        },
        "bin_share": {},
    }
    tot_bins = 0
    share = {r: 0 for r in REGIMES}
    share["none"] = 0
    for t in trials:
        for reg in REGIMES:
            k = int(t[f"mask_{reg}"].sum())
            share[reg] += k
            tot_bins += k
        none = int((t["state"] == "none").sum())
        share["none"] += none
        tot_bins += none
    overall["bin_share"] = {
        k: {"n": v, "pct": r4(100.0 * v / tot_bins) if tot_bins else None} for k, v in share.items()
    }
    overall["n_bins_total"] = tot_bins

    # --- contrast ---
    contrast_block = []
    rt_hist = {"edges": [r4(x) for x in HIST_EDGES[:-1]], "series": {}}
    for lab in CONTRASTS:
        sub = [t for t in trials if t["contrast"] == lab]
        ons = np.array([t["onset_true"] for t in sub], float)
        finite = ons[np.isfinite(ons)]
        rec = {
            "contrast": lab,
            "n": len(sub),
            "n_mice": len({t["mouse"] for t in sub}),
            "n_onset": int(finite.size),
            "rt_median_s": r4(float(np.median(finite))) if finite.size else None,
            "rt_mean_s": r4(float(np.mean(finite))) if finite.size else None,
            "rt_p90_s": r4(float(np.percentile(finite, 90))) if finite.size else None,
            "n_late": int((finite > LATE_S).sum()),
            "pct_late": r4(100.0 * (finite > LATE_S).mean()) if finite.size else None,
            "rt_strata": {},
            "concat_r2": {},
            "trial_r2_median": {},
            "trial_r2_mean": {},
            "onset_mae_median_s": {},
            "win": {},
        }
        for s_lab, lo, hi in zip(RT_LABS, RT_EDGES[:-1], RT_EDGES[1:]):
            rec["rt_strata"][s_lab] = int(((finite > lo) & (finite <= hi)).sum()) if s_lab != "≤150 ms" else int(((finite >= lo) & (finite <= hi)).sum())
        # fix ≤150 to include 0
        rec["rt_strata"]["≤150 ms"] = int((finite <= 0.15).sum())
        rec["rt_strata"]["150–400 ms"] = int(((finite > 0.15) & (finite <= 0.40)).sum())
        rec["rt_strata"]["400–800 ms"] = int(((finite > 0.40) & (finite <= 0.80)).sum())
        rec["rt_strata"][">800 ms"] = int((finite > 0.80).sum())

        r2s = {inp: np.array([t[f"r2_{inp}"] for t in sub], float) for inp in INPUTS}
        for inp in INPUTS:
            rec["concat_r2"][inp] = r4(concat_r2(sub, inp)) if sub else None
            rec["trial_r2_median"][inp] = r4(float(np.nanmedian(r2s[inp]))) if sub else None
            rec["trial_r2_mean"][inp] = r4(float(np.nanmean(r2s[inp]))) if sub else None
            ons_a = np.array([t[f"onset_abs_{inp}"] for t in sub], float)
            rec["onset_mae_median_s"][inp] = r4(float(np.nanmedian(ons_a))) if sub else None
        if sub:
            rec["win"]["spikes"] = int(np.nansum((r2s["spikes"] > r2s["lfp"]) & (r2s["spikes"] > r2s["spike_lfp"])))
            rec["win"]["lfp"] = int(np.nansum((r2s["lfp"] > r2s["spikes"]) & (r2s["lfp"] > r2s["spike_lfp"])))
            rec["win"]["spike_lfp"] = int(np.nansum((r2s["spike_lfp"] > r2s["spikes"]) & (r2s["spike_lfp"] > r2s["lfp"])))
            rec["n_fuse_gt_spikes"] = int(np.nansum(r2s["spike_lfp"] > r2s["spikes"]))
            rec["n_spikes_gt_fuse"] = int(np.nansum(r2s["spikes"] > r2s["spike_lfp"]))
            d_f = r2s["spike_lfp"] - r2s["spikes"]
            d_l = r2s["lfp"] - r2s["spikes"]
            rec["delta_fuse_minus_spikes"] = {
                "median": r4(float(np.nanmedian(d_f))),
                "mean": r4(float(np.nanmean(d_f))),
                "median_ci": [r4(x) for x in bootstrap_ci(d_f)[:3]] if np.isfinite(d_f).sum() else None,
                "wilcoxon": wilcoxon_safe(r2s["spike_lfp"], r2s["spikes"]),
            }
            rec["delta_lfp_minus_spikes"] = {
                "median": r4(float(np.nanmedian(d_l))),
                "mean": r4(float(np.nanmean(d_l))),
                "median_ci": [r4(x) for x in bootstrap_ci(d_l)[:3]] if np.isfinite(d_l).sum() else None,
                "wilcoxon": wilcoxon_safe(r2s["lfp"], r2s["spikes"]),
            }
            d_on = np.array([t["onset_abs_spikes"] for t in sub], float) - np.array(
                [t["onset_abs_spike_lfp"] for t in sub], float
            )
            rec["onset_mae_reduction_fuse_ms"] = {
                "median": r4(1000 * float(np.nanmedian(d_on))) if np.isfinite(d_on).any() else None,
                "wilcoxon": wilcoxon_safe(
                    np.array([t["onset_abs_spike_lfp"] for t in sub], float),
                    np.array([t["onset_abs_spikes"] for t in sub], float),
                ),
            }
        rt_hist["series"][lab] = hist_counts(finite)
        if finite.size:
            dens = (np.array(rt_hist["series"][lab], float) / (finite.size * 0.05)).tolist()
            rec["rt_density_per_s"] = [r4(x) for x in dens]
        else:
            rec["rt_density_per_s"] = [0.0] * (len(HIST_EDGES) - 1)
        contrast_block.append(rec)

    # contrast × RT stratum trial R²
    cross_rt = []
    for lab in CONTRASTS:
        for s_lab in RT_LABS:
            sub = [t for t in trials if t["contrast"] == lab and t["rt_stratum"] == s_lab]
            if not sub:
                continue
            r2s = {inp: np.array([t[f"r2_{inp}"] for t in sub], float) for inp in INPUTS}
            d = r2s["spike_lfp"] - r2s["spikes"]
            cross_rt.append(
                {
                    "contrast": lab,
                    "rt_stratum": s_lab,
                    "n": len(sub),
                    "trial_r2_median": {inp: r4(float(np.nanmedian(r2s[inp]))) for inp in INPUTS},
                    "delta_fuse_median": r4(float(np.nanmedian(d))),
                    "n_fuse_better": int(np.nansum(d > 0)),
                }
            )

    # --- regimes ---
    regime_block = []
    for reg in REGIMES:
        mask = f"mask_{reg}"
        n_trials_reg = int(sum(int(t[mask].sum()) >= MIN_REGIME_BINS for t in trials))
        n_bins_reg = int(sum(int(t[mask].sum()) for t in trials))
        rec = {
            "regime": reg,
            "n_bins": n_bins_reg,
            "n_trials_ge5": n_trials_reg,
            "concat": {},
            "trial_r2_median": {},
            "false_move_150": {},
        }
        for inp in INPUTS:
            y, p = gather(trials, inp, mask)
            extra = {}
            if y.size:
                extra["frac_pred_gt_150"] = r4(float(np.mean(np.abs(p) >= 150.0)))
                extra["frac_true_gt_150"] = r4(float(np.mean(np.abs(y) >= 150.0)))
            rec["concat"][inp] = pack_metrics(y, p, extra)
            tr = np.array([trial_r2_on_mask(t, inp, mask) for t in trials], float)
            rec["trial_r2_median"][inp] = r4(float(np.nanmedian(tr))) if np.isfinite(tr).any() else None
            rec["n_trial_r2"] = int(np.isfinite(tr).sum())
        tr_s = np.array([trial_r2_on_mask(t, "spikes", mask) for t in trials], float)
        tr_f = np.array([trial_r2_on_mask(t, "spike_lfp", mask) for t in trials], float)
        tr_l = np.array([trial_r2_on_mask(t, "lfp", mask) for t in trials], float)
        rec["delta_fuse_minus_spikes"] = {
            "median": r4(float(np.nanmedian(tr_f - tr_s))) if np.isfinite(tr_f - tr_s).any() else None,
            "wilcoxon": wilcoxon_safe(tr_f, tr_s),
            "n_paired": int((np.isfinite(tr_f) & np.isfinite(tr_s)).sum()),
        }
        rec["delta_lfp_minus_spikes"] = {
            "median": r4(float(np.nanmedian(tr_l - tr_s))) if np.isfinite(tr_l - tr_s).any() else None,
            "wilcoxon": wilcoxon_safe(tr_l, tr_s),
            "n_paired": int((np.isfinite(tr_l) & np.isfinite(tr_s)).sum()),
        }
        regime_block.append(rec)

    # contrast × regime concat
    cross_reg = []
    for lab in CONTRASTS:
        sub = [t for t in trials if t["contrast"] == lab]
        for reg in REGIMES:
            mask = f"mask_{reg}"
            row = {"contrast": lab, "regime": reg, "concat": {}, "n_bins": 0, "n_trials_ge5": 0}
            row["n_trials_ge5"] = int(sum(int(t[mask].sum()) >= MIN_REGIME_BINS for t in sub))
            for inp in INPUTS:
                y, p = gather(sub, inp, mask)
                row["n_bins"] = int(y.size)
                row["concat"][inp] = pack_metrics(y, p)
            if row["n_bins"] >= 30:
                cross_reg.append(row)

    # overall paired
    r_s = np.array([t["r2_spikes"] for t in trials], float)
    r_l = np.array([t["r2_lfp"] for t in trials], float)
    r_f = np.array([t["r2_spike_lfp"] for t in trials], float)
    overall["trial_r2_median"] = {inp: r4(float(np.nanmedian(np.array([t[f"r2_{inp}"] for t in trials], float)))) for inp in INPUTS}
    overall["fuse_vs_spikes"] = {
        "median_delta": r4(float(np.nanmedian(r_f - r_s))),
        "wilcoxon": wilcoxon_safe(r_f, r_s),
        "n_fuse_better": int(np.nansum(r_f > r_s)),
    }
    overall["lfp_vs_spikes"] = {
        "median_delta": r4(float(np.nanmedian(r_l - r_s))),
        "wilcoxon": wilcoxon_safe(r_l, r_s),
        "n_lfp_better": int(np.nansum(r_l > r_s)),
    }

    payload = {
        "fold": "LTO lto05 hard-private atlas instant transformer",
        "n": len(trials),
        "overall": overall,
        "contrast": contrast_block,
        "rt_hist": rt_hist,
        "contrast_x_rt": cross_rt,
        "regime": regime_block,
        "contrast_x_regime": cross_reg,
        "notes": {
            "contrast": "IBL Gabor contrast of the presented side (brightness), snapped to 0 / 6.25 / 12.5 / 25 / 100%.",
            "states": "20 ms majority labels from enrich_and_discretize: Lightning Pose if that tracker has more labeled bins, else DLC.",
            "still_r2": "Still-period R² is unstable because true speed variance is near zero; RMSE and P(|pred|≥150) are the readable still metrics.",
            "split": "Single LTO block, not full CV.",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(payload, indent=2, default=float))
    print("wrote", JSON_PATH, flush=True)

    print("\n=== CONTRAST ===", flush=True)
    for rec in contrast_block:
        d = rec.get("delta_fuse_minus_spikes") or {}
        w = d.get("wilcoxon") or {}
        print(
            f"{rec['contrast']:>6} n={rec['n']:3d} mice={rec['n_mice']:2d}  "
            f"RT med={rec['rt_median_s']}  late={rec['n_late']}/{rec['n']} ({rec['pct_late']}%)  "
            f"R² med s/l/f={rec['trial_r2_median']['spikes']}/{rec['trial_r2_median']['lfp']}/{rec['trial_r2_median']['spike_lfp']}  "
            f"Δfuse {d.get('median')} p={w.get('p')}  "
            f"concat s/l/f={rec['concat_r2']['spikes']}/{rec['concat_r2']['lfp']}/{rec['concat_r2']['spike_lfp']}",
            flush=True,
        )
    print("\n=== REGIME concat R² / RMSE ===", flush=True)
    for rec in regime_block:
        print(rec["regime"], "n_bins", rec["n_bins"], "n_trials_ge5", rec["n_trials_ge5"], flush=True)
        for inp in INPUTS:
            c = rec["concat"][inp]
            print(
                f"  {inp:10} r2={c['r2']} rmse={c['rmse']} mae={c['mae']} "
                f"yμ={c['y_mean']} pμ={c['p_mean']} pred>150={c.get('frac_pred_gt_150')} "
                f"trialR2med={rec['trial_r2_median'][inp]}",
                flush=True,
            )
        print("  Δfuse", rec["delta_fuse_minus_spikes"], flush=True)


if __name__ == "__main__":
    main()
