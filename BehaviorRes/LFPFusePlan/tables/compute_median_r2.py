#!/usr/bin/env python3
"""Median fold-concat R² and median-of-fold-median-trial R² for Clean LFP CV.

Sources (in order):
  A) ExperimentsClean/paw_speed/scores.csv — missing on this machine
  B) experiments_clean_metrics_lfp.html #metrics-json  (fold_concat_r2 stats)
  C) experiments_clean_traces_lfp_data.js byte-scan of "r":{...} only

Does not walk jobs/, glob model.pt, or write LFPFuse results/models/scores.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/Users/Stefan/Desktop/BrainMap/BehaviorRes")
SCORES_CSV = ROOT / "ExperimentsClean" / "paw_speed" / "scores.csv"
METRICS_HTML = ROOT / "experiments_clean_metrics_lfp.html"
TRACES_JS = ROOT / "experiments_clean_traces_lfp_data.js"
OUT = ROOT / "LFPFusePlan" / "tables" / "median_r2.json"

EVALS = ("LTO", "LSO", "LMO")
MODELS = (
    ("gru", "a1_gru", "GRU"),
    ("a1tf", "a1_transformer", "Transformer"),
    ("anat", "anat_transformer", "Anatomical TF"),
)
INPUTS = ("spikes", "lfp", "spike_lfp")
SHORT = {
    ("gru", "spikes"): "gru",
    ("gru", "lfp"): "gru_lfp",
    ("gru", "spike_lfp"): "gru_slfp",
    ("a1tf", "spikes"): "a1tf",
    ("a1tf", "lfp"): "a1tf_lfp",
    ("a1tf", "spike_lfp"): "a1tf_slfp",
    ("anat", "spikes"): "anat",
    ("anat", "lfp"): "anat_lfp",
    ("anat", "spike_lfp"): "anat_slfp",
}
SHORT_TO_PAIR = {v: k for k, v in SHORT.items()}
KEYS = list(SHORT.values())

R_MARK = b'"r":{'
FID_MARK = b'"fid":"'
EVAL_MARKS = {ev: f'"{ev}":{{"packs"'.encode() for ev in EVALS}


def r4(x):
    if x is None:
        return None
    return round(float(x), 4)


def summarize(arr: np.ndarray) -> dict:
    if arr.size == 0:
        return {"n": 0, "mean": None, "median": None, "p25": None, "p75": None, "iqr": None}
    p25 = float(np.percentile(arr, 25))
    p75 = float(np.percentile(arr, 75))
    return {
        "n": int(arr.size),
        "mean": r4(arr.mean()),
        "median": r4(np.median(arr)),
        "p25": r4(p25),
        "p75": r4(p75),
        "iqr": r4(p75 - p25),
    }


def matching_brace(data: bytes, open_pos: int) -> int:
    """Return index of closing brace matching data[open_pos] == b'{'."""
    depth = 0
    n = len(data)
    i = open_pos
    while i < n:
        c = data[i]
        if c == 123:  # {
            depth += 1
        elif c == 125:  # }
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"unbalanced brace at {open_pos}")


def load_metrics_concat() -> tuple[dict, dict]:
    html = METRICS_HTML.read_text(encoding="utf-8")
    key = 'id="metrics-json"'
    i = html.find(key)
    if i < 0:
        raise SystemExit("metrics-json script not found")
    start = html.find(">", i) + 1
    end = html.find("</script>", start)
    metrics = json.loads(html[start:end])
    out = {}
    for rec in metrics.get("across") or []:
        if rec.get("o") != "trace" or rec.get("l") != "mse":
            continue
        pair = SHORT_TO_PAIR.get(rec.get("m"))
        if not pair:
            continue
        model, inp = pair
        r2 = rec.get("r2") or {}
        out[(rec.get("e"), model, inp)] = {
            "n_folds": int(r2.get("n") or rec.get("nf") or 0),
            "concat_mean": r2.get("mean"),
            "concat_sem": r2.get("sem"),
            "concat_median": r2.get("med"),
            "concat_p25": r2.get("p25"),
            "concat_p75": r2.get("p75"),
            "concat_std": r2.get("std"),
        }
    return out, metrics.get("meta") or {}


def eval_at(pos: int, eval_pos: dict[str, int]) -> str | None:
    best_ev, best_p = None, -1
    for ev, p in eval_pos.items():
        if p >= 0 and p <= pos and p > best_p:
            best_ev, best_p = ev, p
    return best_ev


def last_fid_before(data: bytes, pos: int, prev_fid_pos: int, prev_fid: str | None) -> tuple[int, str | None]:
    """Advance fid scan up to pos; return (last_mark_pos, fid)."""
    search_from = prev_fid_pos + 1 if prev_fid_pos >= 0 else 0
    fid_pos, fid = prev_fid_pos, prev_fid
    while True:
        hit = data.find(FID_MARK, search_from, pos)
        if hit < 0:
            break
        q0 = hit + len(FID_MARK)
        q1 = data.find(b'"', q0)
        if q1 < 0:
            break
        fid_pos = hit
        fid = data[q0:q1].decode("ascii")
        search_from = q1 + 1
    return fid_pos, fid


def stream_trial_r(data: bytes) -> tuple[dict, int]:
    """Extract per-trial r dicts without loading prediction curves."""
    eval_pos = {ev: data.find(mark) for ev, mark in EVAL_MARKS.items()}
    missing = [ev for ev, p in eval_pos.items() if p < 0]
    if missing:
        raise SystemExit(f"missing eval packs markers: {missing}")

    # trials[ev][short] -> list[float]
    trials = {ev: {k: [] for k in KEYS} for ev in EVALS}
    # fold_trials[ev][fid][short] -> list[float]
    fold_trials: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    n_r = 0
    fid_pos, fid = -1, None
    start = 0
    while True:
        hit = data.find(R_MARK, start)
        if hit < 0:
            break
        ev = eval_at(hit, eval_pos)
        if ev is None:
            start = hit + len(R_MARK)
            continue
        brace_open = hit + len(R_MARK) - 1  # '{'
        brace_close = matching_brace(data, brace_open)
        blob = data[brace_open : brace_close + 1]
        rec = json.loads(blob)
        fid_pos, fid = last_fid_before(data, hit, fid_pos, fid)
        if not fid:
            start = brace_close + 1
            continue
        for k in KEYS:
            v = rec.get(k)
            if v is None:
                continue
            fv = float(v)
            if math.isfinite(fv):
                trials[ev][k].append(fv)
                fold_trials[ev][fid][k].append(fv)
        n_r += 1
        start = brace_close + 1
    return {"trials": trials, "fold_trials": fold_trials}, n_r


def fold_median_arr(fold_map: dict, short: str) -> np.ndarray:
    meds = []
    for fid, by_key in fold_map.items():
        vals = by_key.get(short) or []
        if not vals:
            continue
        meds.append(float(np.median(np.asarray(vals, dtype=np.float64))))
    return np.asarray(meds, dtype=np.float64)


def main() -> None:
    scores_exists = SCORES_CSV.exists()
    print(f"scores.csv exists={scores_exists} path={SCORES_CSV}", flush=True)
    concat, meta = load_metrics_concat()
    print(f"metrics html cells={len(concat)} meta_n_folds={meta.get('n_folds')}", flush=True)

    print(f"reading traces bytes {TRACES_JS} ({TRACES_JS.stat().st_size} bytes)", flush=True)
    data = TRACES_JS.read_bytes()
    scanned, n_r = stream_trial_r(data)
    print(f"parsed {n_r} trial r-dicts", flush=True)
    trials = scanned["trials"]
    fold_trials = scanned["fold_trials"]

    rows = []
    for ev in EVALS:
        for short_m, long_m, disp_m in MODELS:
            for inp in INPUTS:
                short = SHORT[(short_m, inp)]
                tarr = np.asarray(trials[ev][short], dtype=np.float64)
                tst = summarize(tarr)
                farr = fold_median_arr(fold_trials[ev], short)
                fst = summarize(farr)
                c = concat.get((ev, short_m, inp)) or {}
                rows.append(
                    {
                        "ev": ev,
                        "model": short_m,
                        "model_long": long_m,
                        "model_disp": disp_m,
                        "input": inp,
                        "n_trials": tst["n"],
                        "n_folds_concat": c.get("n_folds"),
                        "n_folds_median_trial": fst["n"],
                        "concat_mean_r2": c.get("concat_mean"),
                        "concat_median_r2": c.get("concat_median"),
                        "concat_p25": c.get("concat_p25"),
                        "concat_p75": c.get("concat_p75"),
                        "concat_iqr": r4(
                            None
                            if c.get("concat_p25") is None or c.get("concat_p75") is None
                            else float(c["concat_p75"]) - float(c["concat_p25"])
                        ),
                        "concat_sem": c.get("concat_sem"),
                        "fold_median_r2_median": fst["median"],
                        "fold_median_r2_mean": fst["mean"],
                        "fold_median_r2_p25": fst["p25"],
                        "fold_median_r2_p75": fst["p75"],
                        "fold_median_r2_iqr": fst["iqr"],
                        "trial_median_r2": tst["median"],
                        "trial_mean_r2": tst["mean"],
                        "trial_p25": tst["p25"],
                        "trial_p75": tst["p75"],
                        "trial_iqr": tst["iqr"],
                    }
                )

    pooled = []
    for short_m, long_m, disp_m in MODELS:
        for inp in INPUTS:
            sub = [r for r in rows if r["model"] == short_m and r["input"] == inp]
            concat_meds = [r["concat_median_r2"] for r in sub]
            fold_meds = [r["fold_median_r2_median"] for r in sub]
            trial_meds = [r["trial_median_r2"] for r in sub]
            short = SHORT[(short_m, inp)]
            all_trials = np.concatenate(
                [np.asarray(trials[ev][short], dtype=np.float64) for ev in EVALS]
            )
            tst = summarize(all_trials)
            pooled.append(
                {
                    "model": short_m,
                    "model_long": long_m,
                    "model_disp": disp_m,
                    "input": inp,
                    "n_trials": tst["n"],
                    "n_evals": 3,
                    "median_of_eval_concat_medians": r4(np.median(np.asarray(concat_meds, dtype=float))),
                    "median_of_eval_fold_median_r2": r4(np.median(np.asarray(fold_meds, dtype=float))),
                    "median_of_eval_trial_medians": r4(np.median(np.asarray(trial_meds, dtype=float))),
                    "trial_median_r2_pooled": tst["median"],
                    "trial_p25": tst["p25"],
                    "trial_p75": tst["p75"],
                    "eval_concat_medians": concat_meds,
                    "eval_fold_median_r2": fold_meds,
                    "eval_trial_medians": trial_meds,
                }
            )

    payload = {
        "scores_csv": str(SCORES_CSV),
        "scores_csv_exists": scores_exists,
        "filter": {
            "objective": "trace",
            "loss": "mse",
            "models": ["a1_gru", "a1_transformer", "anat_transformer"],
            "model_short_in_html": ["gru", "a1tf", "anat"],
            "inputs": ["spikes", "lfp", "spike_lfp"],
            "evals": list(EVALS),
            "html_fields": {
                "r2": "fold_concat_r2 stats (mean/med/p25/p75/n)",
                "r2_med": "fold_mean_r2 — NOT fold_median_r2; unused as median trial R²",
            },
            "note": "scores.csv missing; used metrics HTML + traces byte scan",
        },
        "source_metrics": str(METRICS_HTML),
        "source_traces": str(TRACES_JS),
        "n_r_dicts": n_r,
        "metrics_meta": meta,
        "note": (
            "concat_* from HTML r2 = stats of fold_concat_r2 across folds. "
            "fold_median_r2_* = per-fold median of trial R², then stats across folds "
            "(from traces 'r' objects; trial R² stored at 3 decimals). "
            "trial_median_r2 = median of per-trial R² pooled across folds of that eval. "
            "r2_med in HTML is fold_mean_r2 and is not reported as median trial R². "
            "pooled_across_evals medians are the median of the three eval medians."
        ),
        "grid": rows,
        "pooled_across_evals": pooled,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}", flush=True)

    hdr = (
        f"{'eval':<5} {'model':<16} {'input':<10} "
        f"{'nf':>3} {'ntr':>6} "
        f"{'c_mean':>8} {'c_med':>8} {'c_p25':>8} {'c_p75':>8} "
        f"{'fm_med':>8} {'fm_p25':>8} {'fm_p75':>8} "
        f"{'tr_med':>8}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for r in rows:
        print(
            f"{r['ev']:<5} {r['model_long']:<16} {r['input']:<10} "
            f"{r['n_folds_concat']:>3} {r['n_trials']:>6} "
            f"{r['concat_mean_r2']:8.4f} {r['concat_median_r2']:8.4f} "
            f"{r['concat_p25']:8.4f} {r['concat_p75']:8.4f} "
            f"{r['fold_median_r2_median']:8.4f} {r['fold_median_r2_p25']:8.4f} "
            f"{r['fold_median_r2_p75']:8.4f} {r['trial_median_r2']:8.4f}",
            flush=True,
        )
    print("\npooled across evals (median of the 3 eval medians):", flush=True)
    ph = (
        f"  {'model':<16} {'input':<10} {'ntr':>6} "
        f"{'med_c_med':>10} {'med_fm_med':>11} {'med_tr_med':>11} {'pool_tr_med':>12}"
    )
    print(ph, flush=True)
    for r in pooled:
        print(
            f"  {r['model_long']:<16} {r['input']:<10} {r['n_trials']:>6} "
            f"{r['median_of_eval_concat_medians']:10.4f} "
            f"{r['median_of_eval_fold_median_r2']:11.4f} "
            f"{r['median_of_eval_trial_medians']:11.4f} "
            f"{r['trial_median_r2_pooled']:12.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
