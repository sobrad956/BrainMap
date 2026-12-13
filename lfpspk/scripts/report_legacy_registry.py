#!/usr/bin/env python3
"""Numbers for prompt-3 follow-up 2. Reads the registry; does not retrain."""

from __future__ import annotations

import argparse
import io
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from lfpspk.config import load_config, repo_root
from lfpspk.io.legacy import (
    LFP_INPUT_VARIANTS,
    SOURCE_CSV,
    SOURCE_DEFAULT_SPIKES,
    SOURCE_JOB_TOKEN,
    input_label_source,
    legacy_root,
    load_behaviour,
    load_registry,
    row_count_mismatch_reason,
    scores_field,
)
from lfpspk.provenance import begin_run, write_run_file, write_run_files

_MIN_BINS = 13
_ONSET_CUT = 0.4
_LFP_NAMES = frozenset(LFP_INPUT_VARIANTS) | {"fused"}


def _tree(path: Path) -> str:
    parts = Path(path).parts
    for name in ("ExperimentsClean", "LFPFuse", "Graph"):
        if name in parts:
            return name
    return "other"


def _trial_ids(csv_path: Path) -> pd.DataFrame:
    cols = pd.read_csv(csv_path, nrows=0).columns
    use = [c for c in ("eid", "trial_index", "onset_true_s") if c in cols]
    if "eid" not in use or "trial_index" not in use:
        return pd.DataFrame(columns=["eid", "trial_index", "onset_true_s", "trial_id"])
    df = pd.read_csv(csv_path, usecols=use)
    df["eid"] = df["eid"].astype(str)
    df["trial_index"] = df["trial_index"].astype(str)
    df["trial_id"] = df["eid"].str.cat(df["trial_index"], sep=":")
    if "onset_true_s" not in df.columns:
        df["onset_true_s"] = np.nan
    return df


def _metrics_input(csv_path: Path) -> object:
    path = Path(csv_path).with_name("metrics.json")
    if not path.exists():
        return None
    blob = json.loads(path.read_text(encoding="utf-8"))
    cfg = blob.get("cfg") if isinstance(blob, dict) else None
    if not isinstance(cfg, dict) or "input" not in cfg:
        return None
    val = cfg.get("input")
    if val is None or str(val).strip().lower() in {"", "nan", "none"}:
        return None
    return str(val).strip().lower()


def _status_input(csv_path: Path) -> object:
    path = Path(csv_path).with_name("status.json")
    if not path.exists():
        return None
    blob = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(blob, dict) or "input" not in blob:
        return None
    val = blob.get("input")
    if val is None or str(val).strip().lower() in {"", "nan", "none"}:
        return None
    return str(val).strip().lower()


def _csv_input_column(csv_path: Path) -> object:
    cols = pd.read_csv(csv_path, nrows=0).columns
    if "input" not in cols:
        return None
    header = pd.read_csv(csv_path, nrows=1)
    val = header.iloc[0]["input"]
    if pd.isna(val) or str(val).strip().lower() in {"", "nan", "none"}:
        return None
    return str(val).strip().lower()


def pickle_cluster_summary(root: Path) -> dict:
    sess_dir = Path(root) / "ModelDataRightContra" / "sessions"
    out = {
        "n_pickles": 0,
        "n_trials": 0,
        "keys_with_hits": {},
        "has_kmeans_ids": False,
        "long_delayed_449": None,
        "long_delayed_147": None,
        "note": (
            "Session pickles were scanned for paw_c, atlas_c, cluster, kmeans, "
            "regime. Per-bin dlc_paw_state / lp_paw_state are pose-state labels, "
            "not the k=6 long-delayed clusters."
        ),
    }
    if not sess_dir.exists():
        out["note"] = f"sessions dir missing: {sess_dir}"
        return out
    want = ("paw_c", "atlas_c", "atlas_name", "cluster", "kmeans", "regime")
    hits = {k: 0 for k in want}
    hits["dlc_paw_state"] = 0
    hits["lp_paw_state"] = 0
    n_trials = 0
    pkls = sorted(p for p in sess_dir.glob("*.pkl") if not p.name.endswith(".tmp"))
    for path in pkls:
        with path.open("rb") as fh:
            payload = pickle.load(fh)
        for t in payload.get("trials") or []:
            if not isinstance(t, dict):
                continue
            n_trials += 1
            for k in hits:
                if k in t:
                    hits[k] += 1
    out["n_pickles"] = len(pkls)
    out["n_trials"] = n_trials
    out["keys_with_hits"] = hits
    out["has_kmeans_ids"] = bool(hits["paw_c"] or hits["atlas_c"] or hits["kmeans"])
    return out


def write_report(dest: Path, tables: dict[str, pd.DataFrame], extras: dict) -> Path:
    class_tot = tables["class_totals"]
    inferred = tables["inferred_sources"]
    disag = tables["default_lfp_disagreements"]
    lso = tables["lso_rowcounts"]
    lmo = tables["lmo_fail_by_variant_model"]
    delayed = tables["delayed_onset"]
    mean_pair = tables["mean_pairing"]
    base = tables["baseline_counts"]
    subset = tables["lmo_trial_id_checks"]
    lines = [
        "# Legacy registry follow-up (prompt 3 / 2)",
        "",
        "Every number below is from parquet in this run directory.",
        "",
        "## Class totals by protocol × input",
        "",
        "| protocol | input | n |",
        "|---|---|---:|",
    ]
    proto_input = (
        class_tot.groupby(["protocol", "input"], dropna=False)["n"].sum().reset_index()
    )
    for _, row in proto_input.iterrows():
        lines.append(f"| {row['protocol']} | {row['input']} | {int(row['n'])} |")
    lines += [
        "",
        "### With input_variant",
        "",
        "| protocol | input | input_variant | n |",
        "|---|---|---|---:|",
    ]
    for _, row in class_tot.iterrows():
        lines.append(
            f"| {row['protocol']} | {row['input']} | {row['input_variant']} | {int(row['n'])} |"
        )
    inf_csv = int(inferred.loc[inferred["source"] == SOURCE_CSV, "n"].sum())
    inf_tok = int(inferred.loc[inferred["source"] == SOURCE_JOB_TOKEN, "n"].sum())
    inf_def = int(inferred.loc[inferred["source"] == SOURCE_DEFAULT_SPIKES, "n"].sum())
    inf_n = int(inferred.loc[inferred["inferred"], "n"].sum())
    lines += [
        "",
        "## Inferred input",
        "",
        f"- Inferred labels (no CSV/scores `input` field): {inf_n}.",
        f"- Of those, job-directory token: {inf_tok}.",
        f"- Of those, default else-spikes branch: {inf_def}.",
        f"- Named in CSV/scores (`csv`): {inf_csv}.",
        f"- Default-branch feature set held in metrics.json `cfg.input`: "
        f"{extras['default_metrics_holds_input']}.",
        f"- Default-branch feature set held in scores.csv `input`: "
        f"{extras['default_scores_holds_input']}.",
        f"- Default-branch disagreements (LFP label on a default-spikes job): "
        f"{int(disag['n'].sum()) if len(disag) else 0}.",
        "",
        "## LSO row counts",
        "",
        f"- LSO files: {int(lso['n_files'].iloc[0])}.",
        f"- Session is a full eid (contains `-`): {int(lso['n_full_eid'].iloc[0])}.",
        f"- Match eligible session trial count: {int(lso['n_match'].iloc[0])}.",
        f"- Mismatch: {int(lso['n_mismatch'].iloc[0])}.",
        f"- Unexplained mismatch: {int(lso['n_unexplained'].iloc[0])}.",
        "",
        "## LMO row counts",
        "",
        f"- LMO files: {int(extras['lmo_n'])}.",
        f"- Mismatch vs mouse eligible (`n_bins >= {_MIN_BINS}`): {int(extras['lmo_n_fail'])}.",
        "",
        "| input_variant | model | n_fail | n_total |",
        "|---|---|---:|---:|",
    ]
    for _, row in lmo.iterrows():
        lines.append(
            f"| {row['input_variant']} | {row['model']} | "
            f"{int(row['n_fail'])} | {int(row['n_total'])} |"
        )
    rat = tables["lmo_fail_ratios"]
    lines += [
        "",
        "Failing-file n_trials / mouse eligible trials:",
        f"- min {float(rat['ratio_min'].iloc[0])}",
        f"- median {float(rat['ratio_median'].iloc[0])}",
        f"- max {float(rat['ratio_max'].iloc[0])}",
        "",
        f"- Failing files whose trial ids are a subset of the mouse eligible set: "
        f"{int(subset['n_subset'].iloc[0])} / {int(subset['n_fail_checked'].iloc[0])}.",
        f"- Mice with spikes + spike_lfp (same protocol/model/fold/trace-mse): "
        f"{int(subset['n_pairs'].iloc[0])}; identical trial ids: "
        f"{int(subset['n_identical'].iloc[0])}.",
        "",
        "## Baselines",
        "",
        "| protocol | model | n |",
        "|---|---|---:|",
    ]
    for _, row in base.iterrows():
        lines.append(f"| {row['protocol']} | {row['model']} | {int(row['n'])} |")
    lines += [
        "",
        f"- LMO/LSO non-mean files with a mean file on the same fold: "
        f"{int(mean_pair['n_with_mean'].iloc[0])} / {int(mean_pair['n_model_files'].iloc[0])}.",
        f"- Of those, identical trial ids: {int(mean_pair['n_identical_ids'].iloc[0])}.",
        "",
        "## Delayed onset (one ExperimentsClean spike model, 20 LTO blocks)",
        "",
        f"- Model: `{delayed['model'].iloc[0]}` objective `{delayed['objective'].iloc[0]}` "
        f"loss `{delayed['loss'].iloc[0]}`.",
        f"- LTO files unioned: {int(delayed['n_files'].iloc[0])}.",
        f"- Distinct trials: {int(delayed['n_distinct'].iloc[0])}.",
        f"- Detectable onset (finite `onset_true_s`): {int(delayed['n_detectable'].iloc[0])}.",
        f"- Onset ≥ {_ONSET_CUT} s: {int(delayed['n_onset_ge_400ms'].iloc[0])}.",
        "",
        "## Session pickle clusters",
        "",
        extras["pickle_note"],
        "",
    ]
    write_run_file(dest, "report.md", "\n".join(lines) + "\n", reason="legacy registry report.md")
    return dest / "report.md"


def _parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    root = repo_root()
    br = legacy_root()
    config = load_config(args.config or root / "configs" / "legacy_map.yaml")
    reg = load_registry()
    beh = load_behaviour()
    eligible = beh[pd.to_numeric(beh["n_bins"], errors="coerce") >= _MIN_BINS].copy()
    eligible["eid"] = eligible["eid"].astype(str)
    eligible["mouse_id"] = eligible["mouse_id"].astype(str)
    eligible["trial_index"] = eligible["trial_index"].astype(str)
    eligible["trial_id"] = eligible["eid"].str.cat(eligible["trial_index"], sep=":")
    sess_n = eligible.groupby("eid").size()
    mouse_n = eligible.groupby("mouse_id").size()
    mouse_ids = {
        m: set(g["trial_id"]) for m, g in eligible.groupby("mouse_id", sort=False)
    }

    class_totals = (
        reg.groupby(["protocol", "input", "input_variant"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
        .sort_values(["protocol", "input", "input_variant"])
    )

    source_rows = []
    default_dis = []
    n_default_metrics = 0
    n_default_scores = 0
    n_default = 0
    for _, row in reg.iterrows():
        path = Path(str(row["path"]))
        csv_in = _csv_input_column(path)
        sc_in = scores_field(path, "input")
        sc_in = None if sc_in is None else str(sc_in).strip().lower()
        named = csv_in or sc_in
        _raw, source = input_label_source(path.parent.name, named)
        inferred = source != SOURCE_CSV
        source_rows.append(
            {
                "protocol": str(row["protocol"]),
                "input": str(row["input"]),
                "input_variant": str(row["input_variant"]),
                "model": str(row["model"]),
                "source": source,
                "inferred": inferred,
                "tree": _tree(path),
            }
        )
        if source != SOURCE_DEFAULT_SPIKES:
            continue
        n_default += 1
        met = _metrics_input(path)
        st = _status_input(path)
        if met is not None:
            n_default_metrics += 1
        if sc_in is not None:
            n_default_scores += 1
        held = met or sc_in or st
        if held is not None and str(held) in _LFP_NAMES:
            default_dis.append(
                {
                    "model": str(row["model"]),
                    "held_input": str(held),
                    "from": "metrics.json"
                    if met is not None
                    else ("scores.csv" if sc_in is not None else "status.json"),
                }
            )
    src_df = pd.DataFrame(source_rows)
    inferred_sources = (
        src_df.groupby(["source", "inferred"], dropna=False).size().rename("n").reset_index()
    )
    if default_dis:
        disag = (
            pd.DataFrame(default_dis)
            .groupby(["model", "held_input", "from"])
            .size()
            .rename("n")
            .reset_index()
        )
    else:
        disag = pd.DataFrame(columns=["model", "held_input", "from", "n"])

    lso = reg[reg["protocol"].astype(str).str.upper() == "LSO"]
    lso_match = lso_mis = lso_unex = 0
    lso_full = 0
    lso_reasons: dict[str, int] = {}
    for _, row in lso.iterrows():
        sess = str(row["session"]) if pd.notna(row["session"]) else ""
        if "-" in sess and len(sess) > 8:
            lso_full += 1
        n = int(row["n_trials"]) if pd.notna(row["n_trials"]) else -1
        exp = int(sess_n.get(sess, -1))
        path = Path(str(row["path"]))
        obj = scores_field(path, "objective")
        reason = row_count_mismatch_reason(
            n_trials=n,
            expected=exp if exp >= 0 else -1,
            path=path,
            input_variant=str(row["input_variant"]),
            objective=None if obj is None else str(obj),
        )
        if reason is None:
            lso_match += 1
        else:
            lso_mis += 1
            lso_reasons[reason] = lso_reasons.get(reason, 0) + 1
            if reason == "unexplained":
                lso_unex += 1
    lso_rowcounts = pd.DataFrame(
        [
            {
                "n_files": int(len(lso)),
                "n_full_eid": lso_full,
                "n_match": lso_match,
                "n_mismatch": lso_mis,
                "n_unexplained": lso_unex,
            }
        ]
    )
    lso_reason_df = pd.DataFrame(
        [{"reason": k, "n": v} for k, v in sorted(lso_reasons.items())]
    )
    if lso_reason_df.empty:
        lso_reason_df = pd.DataFrame(columns=["reason", "n"])

    lmo = reg[reg["protocol"].astype(str).str.upper() == "LMO"].copy()
    fail_rows = []
    ratios = []
    subset_ok = 0
    fail_checked = 0
    totals = (
        lmo.groupby(["input_variant", "model"], dropna=False).size().rename("n_total")
    )
    for _, row in lmo.iterrows():
        mouse = str(row["mouse"]) if pd.notna(row["mouse"]) else ""
        n = int(row["n_trials"]) if pd.notna(row["n_trials"]) else -1
        exp = int(mouse_n.get(mouse, -1))
        path = Path(str(row["path"]))
        obj = scores_field(path, "objective")
        reason = row_count_mismatch_reason(
            n_trials=n,
            expected=exp if exp >= 0 else -1,
            path=path,
            input_variant=str(row["input_variant"]),
            objective=None if obj is None else str(obj),
        )
        if reason is None:
            continue
        fail_rows.append(
            {
                "input_variant": str(row["input_variant"]),
                "model": str(row["model"]),
                "reason": reason,
                "n_trials": n,
                "n_eligible": exp,
                "ratio": (n / exp) if exp > 0 else np.nan,
                "path": str(path),
                "mouse": mouse,
            }
        )
        if exp > 0:
            ratios.append(n / exp)
        elig = mouse_ids.get(mouse, set())
        ids = set(_trial_ids(path)["trial_id"])
        fail_checked += 1
        if ids.issubset(elig):
            subset_ok += 1
    fail_df = pd.DataFrame(fail_rows)
    if fail_df.empty:
        lmo_fail = pd.DataFrame(columns=["input_variant", "model", "n_fail", "n_total"])
        ratio_df = pd.DataFrame(
            [{"ratio_min": np.nan, "ratio_median": np.nan, "ratio_max": np.nan}]
        )
    else:
        lmo_fail = (
            fail_df.groupby(["input_variant", "model"], dropna=False)
            .size()
            .rename("n_fail")
            .reset_index()
        )
        lmo_fail = lmo_fail.merge(
            totals.reset_index(), on=["input_variant", "model"], how="left"
        )
        arr = np.asarray(ratios, dtype=float)
        ratio_df = pd.DataFrame(
            [
                {
                    "ratio_min": float(np.nanmin(arr)) if arr.size else np.nan,
                    "ratio_median": float(np.nanmedian(arr)) if arr.size else np.nan,
                    "ratio_max": float(np.nanmax(arr)) if arr.size else np.nan,
                }
            ]
        )

    pair_identical = 0
    pair_n = 0
    lmo_ec = lmo[lmo["path"].astype(str).str.contains("ExperimentsClean")]
    spike_slfp = lmo_ec[lmo_ec["input_variant"].astype(str).isin(["spikes", "spike_lfp"])]
    buckets: dict[tuple, dict[str, Path]] = {}
    for _, row in spike_slfp.iterrows():
        path = Path(str(row["path"]))
        obj = str(scores_field(path, "objective") or "")
        loss = str(scores_field(path, "loss") or "")
        if obj != "trace" or loss != "mse":
            continue
        key = (
            str(row["model"]),
            int(row["fold"]) if pd.notna(row["fold"]) else -1,
            str(row["mouse"]),
        )
        buckets.setdefault(key, {})[str(row["input_variant"])] = path
    for rec in buckets.values():
        if "spikes" in rec and "spike_lfp" in rec:
            pair_n += 1
            a = set(_trial_ids(rec["spikes"])["trial_id"])
            b = set(_trial_ids(rec["spike_lfp"])["trial_id"])
            if a == b:
                pair_identical += 1
    subset_df = pd.DataFrame(
        [
            {
                "n_fail_checked": fail_checked,
                "n_subset": subset_ok,
                "n_pairs": pair_n,
                "n_identical": pair_identical,
            }
        ]
    )

    base = (
        reg[reg["model"].astype(str).isin(["mean", "ar"])]
        .groupby(["protocol", "model"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
    )
    mean_idx: dict[tuple, Path] = {}
    for _, row in reg.iterrows():
        if str(row["model"]) != "mean":
            continue
        proto = str(row["protocol"]).upper()
        if proto not in {"LMO", "LSO"}:
            continue
        path = Path(str(row["path"]))
        ident = str(row["mouse"]) if proto == "LMO" else str(row["session"])
        obj = str(scores_field(path, "objective") or "")
        key = (proto, int(row["fold"]) if pd.notna(row["fold"]) else -1, ident, obj)
        mean_idx[key] = path
    n_model = n_with = n_ident = 0
    for _, row in reg.iterrows():
        proto = str(row["protocol"]).upper()
        if proto not in {"LMO", "LSO"}:
            continue
        if str(row["model"]) == "mean":
            continue
        path = Path(str(row["path"]))
        if "ExperimentsClean" not in path.parts:
            continue
        n_model += 1
        ident = str(row["mouse"]) if proto == "LMO" else str(row["session"])
        obj = str(scores_field(path, "objective") or "")
        key = (proto, int(row["fold"]) if pd.notna(row["fold"]) else -1, ident, obj)
        mean_path = mean_idx.get(key)
        if mean_path is None:
            continue
        n_with += 1
        a = set(_trial_ids(path)["trial_id"])
        b = set(_trial_ids(mean_path)["trial_id"])
        if a == b:
            n_ident += 1
    mean_pair = pd.DataFrame(
        [{"n_model_files": n_model, "n_with_mean": n_with, "n_identical_ids": n_ident}]
    )

    lto_mask = (
        (reg["protocol"].astype(str).str.upper() == "LTO")
        & (reg["model"].astype(str) == "attn_a1_gru")
        & (reg["input"].astype(str) == "spikes")
        & reg["path"].astype(str).str.contains("ExperimentsClean")
        & ~reg["path"].astype(str).str.contains("/dummy/")
        & reg["config_id"].astype(str).str.endswith("_attn_a1_gru_trace_mse")
    )
    lto_files = reg.loc[lto_mask].copy()
    lto_files["_fid"] = lto_files["config_id"].astype(str).str.extract(r"(lto\d{2})", expand=False)
    lto_files = (
        lto_files[lto_files["_fid"].notna()]
        .sort_values(["_fid", "config_id"])
        .drop_duplicates(subset=["_fid"], keep="first")
        .drop(columns=["_fid"])
    )
    frames = [_trial_ids(Path(p)) for p in lto_files["path"].tolist()]
    if frames:
        union = pd.concat(frames, ignore_index=True)
        union = union.drop_duplicates(subset=["trial_id"])
        onset = pd.to_numeric(union["onset_true_s"], errors="coerce")
        n_det = int(onset.notna().sum())
        n_ge = int((onset >= _ONSET_CUT).sum())
        n_dist = int(len(union))
    else:
        n_det = n_ge = n_dist = 0
    delayed = pd.DataFrame(
        [
            {
                "model": "attn_a1_gru",
                "objective": "trace",
                "loss": "mse",
                "n_files": int(len(lto_files)),
                "n_distinct": n_dist,
                "n_detectable": n_det,
                "n_onset_ge_400ms": n_ge,
            }
        ]
    )

    pickle_info = pickle_cluster_summary(br)
    pickle_df = pd.DataFrame(
        [{"key": k, "n_trials_with_key": v} for k, v in pickle_info["keys_with_hits"].items()]
    )
    pickle_meta = pd.DataFrame(
        [
            {
                "n_pickles": pickle_info["n_pickles"],
                "n_trials": pickle_info["n_trials"],
                "has_kmeans_ids": pickle_info["has_kmeans_ids"],
                "note": pickle_info["note"],
            }
        ]
    )

    proto_input = (
        class_totals.groupby(["protocol", "input"], dropna=False)["n"]
        .sum()
        .reset_index()
        .sort_values(["protocol", "input"])
    )
    extras = {
        "default_metrics_holds_input": n_default_metrics > 0,
        "default_scores_holds_input": n_default_scores > 0,
        "n_default_spikes": n_default,
        "lmo_n": int(len(lmo)),
        "lmo_n_fail": int(len(fail_df)),
        "pickle_note": (
            f"Pickles={pickle_info['n_pickles']}, trials={pickle_info['n_trials']}. "
            f"k-means ids present: {pickle_info['has_kmeans_ids']}. "
            f"{pickle_info['note']}"
        ),
    }

    tables = {
        "class_totals": class_totals,
        "inferred_sources": inferred_sources,
        "inferred_rows": src_df.groupby(
            ["source", "inferred", "tree", "input_variant"], dropna=False
        )
        .size()
        .rename("n")
        .reset_index(),
        "default_lfp_disagreements": disag,
        "lso_rowcounts": lso_rowcounts,
        "lso_mismatch_reasons": lso_reason_df,
        "lmo_fail_by_variant_model": lmo_fail,
        "lmo_fail_ratios": ratio_df,
        "lmo_trial_id_checks": subset_df,
        "baseline_counts": base,
        "mean_pairing": mean_pair,
        "delayed_onset": delayed,
        "pickle_keys": pickle_df,
        "pickle_meta": pickle_meta,
    }

    with begin_run(config, args.seed) as ctx:
        dest = ctx.directory
        batch: list[tuple[str, str | bytes]] = [
            (f"{name}.parquet", _parquet_bytes(df)) for name, df in tables.items()
        ]
        batch.append(
            ("extras.json", json.dumps(extras, indent=2, sort_keys=True) + "\n")
        )
        write_run_files(dest, batch, reason="legacy registry report tables")
        write_report(dest, tables, extras)
        print(f"wrote {dest}", flush=True)
        print("class totals by protocol x input:", flush=True)
        print(proto_input.to_string(index=False), flush=True)
        print(class_totals.to_string(index=False), flush=True)
        print("inferred:", inferred_sources.to_string(index=False), flush=True)
        print("LSO:", lso_rowcounts.to_string(index=False), flush=True)
        print("LMO fail n=", extras["lmo_n_fail"], flush=True)
        print("delayed:", delayed.to_string(index=False), flush=True)
        print("mean pairing:", mean_pair.to_string(index=False), flush=True)
        print("baselines:", base.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
