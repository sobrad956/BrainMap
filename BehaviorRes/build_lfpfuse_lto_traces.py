#!/usr/bin/env python3
"""Build LTO hard-private traces page from named LFPFuse job packs.

Never opens model.pt. Reads holdout_trials.csv and holdout_curves.npz only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

ROOT = Path("/Users/Stefan/Desktop/BrainMap/BehaviorRes")
JOBS = ROOT / "LFPFuse" / "paw_speed" / "jobs"
OUT_JS = ROOT / "lfpfuse_lto_hard_private_traces_data.js"
DT = 0.02
MIN_CONCAT = 10

JOBS_BY_INPUT = {
    "spikes": "020_LTO_5_hard_private_atlas_instant_transformer_spikes",
    "lfp": "021_LTO_5_hard_private_atlas_instant_transformer_lfp",
    "lfp_nogamma": "022_LTO_5_hard_private_atlas_instant_transformer_lfp_nogamma",
    "spike_lfp": "023_LTO_5_hard_private_atlas_instant_transformer_spike_lfp",
    "spike_lfp_nogamma": "024_LTO_5_hard_private_atlas_instant_transformer_spike_lfp_nogamma",
}
INPUTS = tuple(JOBS_BY_INPUT)


def r4(x):
    if x is None or (isinstance(x, (float, np.floating)) and (not math.isfinite(float(x)))):
        return None
    return round(float(x), 4)


def r1(x):
    if x is None or (isinstance(x, (float, np.floating)) and (not math.isfinite(float(x)))):
        return None
    return round(float(x), 1)


def pair_key(eid, trial_index):
    try:
        ti = int(float(trial_index))
    except (TypeError, ValueError):
        return None
    e = str(eid or "").strip()
    return (e, ti) if e else None


def dur_of(n_bins):
    n = int(n_bins)
    if n <= 17:
        return "short"
    if n <= 27:
        return "medium"
    return "long"


def load_pack(name):
    jdir = JOBS / name
    csv_path = jdir / "holdout_trials.csv"
    npz_path = jdir / "holdout_curves.npz"
    if not csv_path.is_file() or not npz_path.is_file():
        raise SystemExit(f"missing pack in {jdir}")
    df = pd.read_csv(csv_path)
    z = np.load(npz_path)
    ids = np.asarray(z["trial_i"], dtype=int).reshape(-1)
    n_bins = np.asarray(z["n_bins"], dtype=int).reshape(-1)
    y = np.asarray(z["y"], dtype=np.float64).reshape(-1)
    pred = np.asarray(z["pred"], dtype=np.float64).reshape(-1)
    curves = {}
    off = 0
    for tid, n in zip(ids, n_bins):
        n = int(n)
        curves[int(tid)] = (y[off : off + n], pred[off : off + n])
        off += n
    rows = {}
    for rec in df.itertuples(index=False):
        k = pair_key(rec.eid, rec.trial_index)
        if k is None:
            continue
        tid = int(rec.trial_i)
        cy, cp = curves.get(tid, (None, None))
        rows[k] = {
            "trial_i": tid,
            "eid": str(rec.eid),
            "mouse": str(rec.mouse_id),
            "trial_index": int(float(rec.trial_index)),
            "n_bins": int(rec.n_bins),
            "r2": r4(rec.r2),
            "onset_abs": r4(rec.onset_abs_s),
            "onset_err": r4(rec.onset_err_s),
            "onset_true": r4(rec.onset_true_s),
            "onset_pred": r4(rec.onset_pred_s),
            "rt_bin": str(getattr(rec, "rt_bin", "") or ""),
            "y": cy,
            "pred": cp,
        }
    return rows


def arr_js(a):
    if a is None:
        return []
    out = []
    for v in np.asarray(a, dtype=np.float64).reshape(-1):
        if not np.isfinite(v):
            out.append(None)
        else:
            out.append(r1(v))
    return out


def concat_r2(ys, ps):
    if not ys:
        return None
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    m = np.isfinite(y) & np.isfinite(p)
    if int(m.sum()) < MIN_CONCAT:
        return None
    return r4(float(r2_score(y[m], p[m])))


def mean_med(xs):
    a = np.asarray([v for v in xs if v is not None and math.isfinite(float(v))], dtype=float)
    if a.size == 0:
        return None, None
    return r4(float(a.mean())), r4(float(np.median(a)))


def main():
    packs = {inp: load_pack(JOBS_BY_INPUT[inp]) for inp in INPUTS}
    keys = set.intersection(*[set(p.keys()) for p in packs.values()])
    if not keys:
        raise SystemExit("no matched (eid, trial_index) across the five hard_private LTO jobs")
    keys = sorted(keys, key=lambda k: packs["spikes"][k]["trial_i"])
    print(f"matched trials {len(keys)}")

    trials = []
    key_of = []
    for k in keys:
        sp = packs["spikes"][k]
        n = int(sp["n_bins"])
        rec = {
            "i": sp["trial_i"],
            "e": sp["eid"][:8],
            "m": sp["mouse"],
            "ti": sp["trial_index"],
            "n": n,
            "dur": dur_of(n),
            "rt": sp["rt_bin"],
            "on_t": sp["onset_true"],
            "y": arr_js(sp["y"]),
            "p": {},
            "r": {},
            "oa": {},
            "oe": {},
            "op": {},
        }
        for inp in INPUTS:
            row = packs[inp][k]
            rec["p"][inp] = arr_js(row["pred"])
            rec["r"][inp] = row["r2"]
            rec["oa"][inp] = row["onset_abs"]
            rec["oe"][inp] = row["onset_err"]
            rec["op"][inp] = row["onset_pred"]
        rs, rl, rf = rec["r"]["spikes"], rec["r"]["lfp"], rec["r"]["spike_lfp"]
        others = [rec["r"][inp] for inp in INPUTS if inp != "spikes"]
        rec["w"] = {
            "f": int(rf is not None and rs is not None and rf > rs),
            "l": int(rl is not None and rs is not None and rl > rs),
            "s": int(
                rs is not None
                and all(o is not None for o in others)
                and all(rs > o for o in others)
            ),
        }
        trials.append(rec)
        key_of.append(k)

    dur_ids = {
        "all": list(range(len(trials))),
        "short": [i for i, t in enumerate(trials) if t["dur"] == "short"],
        "medium": [i for i, t in enumerate(trials) if t["dur"] == "medium"],
        "long": [i for i, t in enumerate(trials) if t["dur"] == "long"],
    }
    win_ids = {
        "all": list(range(len(trials))),
        "fuse": [i for i, t in enumerate(trials) if t["w"]["f"]],
        "lfp": [i for i, t in enumerate(trials) if t["w"]["l"]],
        "spk": [i for i, t in enumerate(trials) if t["w"]["s"]],
    }

    def pack_agg(idxs):
        lst = [trials[i] for i in idxs]
        out = {"n": len(lst)}
        for inp in INPUTS:
            r2s = [t["r"][inp] for t in lst]
            oas = [t["oa"][inp] for t in lst]
            mean_r2, med_r2 = mean_med(r2s)
            mean_on, med_on = mean_med(oas)
            ys, ps = [], []
            for i in idxs:
                row = packs[inp][key_of[i]]
                if row["y"] is None or row["pred"] is None:
                    continue
                ys.append(np.asarray(row["y"], dtype=float))
                ps.append(np.asarray(row["pred"], dtype=float))
            out[inp] = {
                "n": len(lst),
                "mean_r2": mean_r2,
                "med_r2": med_r2,
                "concat_r2": concat_r2(ys, ps),
                "mean_on": mean_on,
                "med_on": med_on,
            }
        return out

    agg = {}
    for dname, didx in dur_ids.items():
        wsets = {wname: set(widx) for wname, widx in win_ids.items()}
        agg[dname] = {}
        for wname, wset in wsets.items():
            agg[dname][wname] = pack_agg([i for i in didx if i in wset])

    payload = {
        "note": (
            "LFPFuse LTO fold 5 · hard_private atlas instant transformer. "
            "Jobs 020–024. Native 20 ms bins. Onset = sticky |paw speed|≥150 px/s for 40 ms. "
            "Duration: short ≤17 bins (≤340 ms), medium 18–27 (360–540 ms), long ≥28 (≥560 ms). "
            "Win groups use strict trial R²: spikes+LFP > spikes; LFP > spikes; spikes > all four other inputs."
        ),
        "dt": DT,
        "n": len(trials),
        "inputs": list(INPUTS),
        "dur": {
            "short": "≤17 bins · ≤340 ms",
            "medium": "18–27 bins · 360–540 ms",
            "long": "≥28 bins · ≥560 ms",
        },
        "counts": {
            "dur": {g: len(dur_ids[g]) for g in dur_ids},
            "win": {g: len(win_ids[g]) for g in win_ids},
        },
        "agg": agg,
        "trials": trials,
        "jobs": JOBS_BY_INPUT,
    }
    OUT_JS.write_text("window.TRACE_DATA=" + json.dumps(payload, separators=(",", ":")) + ";\n")
    print(f"wrote {OUT_JS} bytes={OUT_JS.stat().st_size}")
    for w in ("all", "fuse", "lfp", "spk"):
        a0 = agg["all"][w]
        print(f"\nwin={w} n={a0['n']}")
        for inp in INPUTS:
            a = a0[inp]
            print(
                f"  {inp:22s} meanR2={a['mean_r2']} medR2={a['med_r2']} "
                f"concat={a['concat_r2']} mean|on|={a['mean_on']} med|on|={a['med_on']}"
            )


if __name__ == "__main__":
    main()
