#!/usr/bin/env python3
"""Print cells that differ by more than 1e-9 between two RG-0 run directories.

Read only. Takes two run directories. Prints every cell of
per_mouse_table.csv, headline_table.csv and power_tables.csv and every
number in margins.json that differs by more than 1e-9, with both values,
and the files and columns present in only one directory.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TOL = 1e-9
COMPARE_CSV = (
    "per_mouse_table.csv",
    "headline_table.csv",
    "power_tables.csv",
    "pairs.csv",
    "pair_checks.csv",
    "fig5_fold_level.csv",
    "delayed_agreement.csv",
    "selection_audit.csv",
    "variance_components.csv",
)
BIN_MATCHING_COLUMNS = {
    "n_bins_spike",
    "n_bins_fused",
    "n_bins_template",
    "n_bins_common",
    "n_trials_bins_differ",
}
TARGET_CHECK_COLUMNS = {
    "n_finite_dropped_spike",
    "n_finite_dropped_fused",
    "n_finite_dropped_template",
    "scored",
    "reason",
}
FILE_CLASS = {
    "pair_checks.csv": "target check and finite-bin counts",
    "fig5_fold_level.csv": "fig5 job selection",
    "cross_fold_matched.json": "cross_fold_matched",
    "delayed_agreement.csv": "delayed population",
    "selection_audit.csv": "selection audit",
    "variance_components.csv": "variance optimiser",
}
SEED_COLUMNS = {
    "wcb_low",
    "wcb_high",
    "sign_flip_p",
    "cluster_low",
    "cluster_high",
    "n_boot",
}
POWER_FOLLOW_COLUMNS = {
    "sd",
    "tau",
    "se_mouse",
    "mde_12",
    "mde_20",
    "mde_32",
    "mice_needed_0.02",
    "mice_needed_0.05",
    "mice_needed_0.10",
    "tost_power_0.02_12",
    "tost_power_0.02_20",
    "tost_power_0.02_32",
    "tost_power_0.05_12",
    "tost_power_0.05_20",
    "tost_power_0.05_32",
    "tost_power_0.10_12",
    "tost_power_0.10_20",
    "tost_power_0.10_32",
}


def _diff_class(filename: str, column: str) -> str:
    """Label a changed cell. Empty class is reported as unclassified."""
    if filename == "pair_checks.csv" or column in TARGET_CHECK_COLUMNS:
        return "target check and finite-bin counts"
    if column in BIN_MATCHING_COLUMNS:
        return "bin matching"
    if filename == "fig5_fold_level.csv":
        return "fig5 job selection"
    if filename == "cross_fold_matched.json":
        return "cross_fold_matched"
    if filename == "delayed_agreement.csv":
        return "delayed population"
    if filename == "selection_audit.csv":
        return "selection audit"
    if filename == "variance_components.csv":
        return "variance optimiser"
    if column in SEED_COLUMNS or filename in {"curve_test.json"}:
        return "seed"
    if filename == "power_tables.csv" or filename == "margins.json" or column in POWER_FOLLOW_COLUMNS:
        return "power or margins follow-on"
    if filename == "pairs.csv":
        return "bin matching"
    return FILE_CLASS.get(filename, "")


def _print_diff(filename: str, text: str, *, column: str = "") -> None:
    klass = _diff_class(filename, column)
    if klass:
        print(f"class {klass}: {text}")
        return
    print(text)


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _load_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _is_number(val: object) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _json_numbers(blob: object, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(blob, dict):
        for key, val in blob.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            out.update(_json_numbers(val, path))
    elif isinstance(blob, list):
        for i, val in enumerate(blob):
            out.update(_json_numbers(val, f"{prefix}[{i}]"))
    elif _is_number(blob):
        out[prefix] = float(blob)
    return out


def _row_key(row: pd.Series, cols: list[str]) -> tuple[str, ...]:
    return tuple(str(row.get(c, "")) for c in cols)


def compare_csv(name: str, a: pd.DataFrame, b: pd.DataFrame) -> None:
    cols_a = set(a.columns)
    cols_b = set(b.columns)
    only_a = sorted(cols_a - cols_b)
    only_b = sorted(cols_b - cols_a)
    if only_a:
        _print_diff(name, f"{name} columns only in first: {only_a}")
    if only_b:
        target_cols = [c for c in only_b if c in TARGET_CHECK_COLUMNS]
        other_cols = [c for c in only_b if c not in TARGET_CHECK_COLUMNS]
        if target_cols:
            _print_diff(
                name,
                f"{name} columns only in second: {target_cols}",
                column=target_cols[0],
            )
        if other_cols:
            _print_diff(name, f"{name} columns only in second: {other_cols}")
    shared_cols = [c for c in a.columns if c in cols_b]
    key_pref = [
        c
        for c in (
            "protocol",
            "model",
            "objective",
            "comparison",
            "denominator",
            "mouse",
            "endpoint",
            "unit",
            "source_tree",
            "input_variant_a",
            "input_variant_b",
        )
        if c in shared_cols
    ]
    numeric = [
        c
        for c in shared_cols
        if c not in key_pref
        and pd.api.types.is_numeric_dtype(a[c])
        and pd.api.types.is_numeric_dtype(b[c])
    ]
    if a.empty and b.empty:
        return
    if key_pref:
        map_a = {_row_key(row, key_pref): row for _, row in a.iterrows()}
        map_b = {_row_key(row, key_pref): row for _, row in b.iterrows()}
    else:
        map_a = { (i,): row for i, row in a.iterrows() }
        map_b = { (i,): row for i, row in b.iterrows() }
    only_rows_a = sorted(set(map_a) - set(map_b))
    only_rows_b = sorted(set(map_b) - set(map_a))
    for key in only_rows_a:
        _print_diff(name, f"{name} row only in first: {key}")
    for key in only_rows_b:
        _print_diff(name, f"{name} row only in second: {key}")
    for key in sorted(set(map_a) & set(map_b)):
        ra, rb = map_a[key], map_b[key]
        for col in numeric:
            va, vb = ra.get(col), rb.get(col)
            if pd.isna(va) and pd.isna(vb):
                continue
            if pd.isna(va) or pd.isna(vb):
                _print_diff(
                    name,
                    f"{name} {key} {col}: {va} vs {vb}",
                    column=str(col),
                )
                continue
            fa, fb = float(va), float(vb)
            if abs(fa - fb) > TOL:
                _print_diff(
                    name,
                    f"{name} {key} {col}: {fa} vs {fb} delta={fa - fb}",
                    column=str(col),
                )


def compare_margins(a: dict, b: dict) -> None:
    na, nb = _json_numbers(a), _json_numbers(b)
    only_a = sorted(set(na) - set(nb))
    only_b = sorted(set(nb) - set(na))
    for key in only_a:
        print(f"margins.json key only in first: {key}={na[key]}")
    for key in only_b:
        print(f"margins.json key only in second: {key}={nb[key]}")
    for key in sorted(set(na) & set(nb)):
        if abs(na[key] - nb[key]) > TOL:
            print(
                f"margins.json {key}: {na[key]} vs {nb[key]} delta={na[key] - nb[key]}"
            )


def list_files(run_dir: Path) -> set[str]:
    return {p.name for p in run_dir.iterdir() if p.is_file()}


def compare_per_mouse_skill(
    a_dir: Path,
    b_dir: Path,
    *,
    protocol: str = "LMO",
    comparison: str = "spikes_vs_spike_lfp",
) -> None:
    """C3: print mice whose fused-minus-spikes skill differs by more than 1e-9."""
    path_a = a_dir / "per_mouse_skill.csv"
    path_b = b_dir / "per_mouse_skill.csv"
    if not path_a.is_file() or not path_b.is_file():
        print("per_mouse_skill.csv missing in one or both runs")
        return
    a = pd.read_csv(path_a)
    b = pd.read_csv(path_b)
    for den in sorted(
        set(a.get("denominator", pd.Series(dtype=str)).astype(str))
        | set(b.get("denominator", pd.Series(dtype=str)).astype(str))
    ):
        sa = a[
            (a["protocol"].astype(str).str.upper() == protocol)
            & (a.get("comparison", "") == comparison)
            & (a["denominator"].astype(str) == den)
        ]
        sb = b[
            (b["protocol"].astype(str).str.upper() == protocol)
            & (b.get("comparison", "") == comparison)
            & (b["denominator"].astype(str) == den)
        ]
        ma = {
            str(r["mouse"]): float(r["delta_r2_fold_sst"])
            for _, r in sa.iterrows()
            if pd.notna(r.get("delta_r2_fold_sst"))
        }
        mb = {
            str(r["mouse"]): float(r["delta_r2_fold_sst"])
            for _, r in sb.iterrows()
            if pd.notna(r.get("delta_r2_fold_sst"))
        }
        mice = sorted(set(ma) | set(mb))
        print(f"C3 {protocol} {den}: n_mice first={len(ma)} second={len(mb)}")
        n_diff = 0
        for mouse in mice:
            if mouse not in ma:
                print(f"C3 {protocol} {den} {mouse}: only in second")
                n_diff += 1
                continue
            if mouse not in mb:
                print(f"C3 {protocol} {den} {mouse}: only in first")
                n_diff += 1
                continue
            delta = abs(ma[mouse] - mb[mouse])
            if delta > TOL:
                print(
                    f"C3 {protocol} {den} {mouse}: {ma[mouse]} vs {mb[mouse]} "
                    f"abs={delta}"
                )
                n_diff += 1
        print(f"C3 {protocol} {den} n_differing={n_diff}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument(
        "--per-mouse-skill",
        action="store_true",
        help="Also print C3 per-mouse fused-minus-spikes differences",
    )
    args = parser.parse_args()
    first = Path(args.first)
    second = Path(args.second)
    files_a, files_b = list_files(first), list_files(second)
    for name in sorted(files_a - files_b):
        klass = FILE_CLASS.get(name) or _diff_class(name, "")
        if klass:
            print(f"class {klass}: file only in first: {name}")
        else:
            print(f"file only in first: {name}")
    for name in sorted(files_b - files_a):
        klass = FILE_CLASS.get(name) or _diff_class(name, "")
        if klass:
            print(f"class {klass}: file only in second: {name}")
        else:
            print(f"file only in second: {name}")
    for name in COMPARE_CSV:
        compare_csv(name, _load_csv(first / name), _load_csv(second / name))
    compare_margins(_load_json(first / "margins.json"), _load_json(second / "margins.json"))
    xf_a = _load_json(first / "cross_fold_matched.json")
    xf_b = _load_json(second / "cross_fold_matched.json")
    if xf_a or xf_b:
        na, nb = _json_numbers(xf_a), _json_numbers(xf_b)
        for key in sorted(set(na) | set(nb)):
            if key not in na:
                print(f"class cross_fold_matched: cross_fold_matched.json key only in second: {key}")
            elif key not in nb:
                print(f"class cross_fold_matched: cross_fold_matched.json key only in first: {key}")
            elif abs(na[key] - nb[key]) > TOL:
                print(
                    f"class cross_fold_matched: cross_fold_matched.json {key}: "
                    f"{na[key]} vs {nb[key]} delta={na[key] - nb[key]}"
                )
    if args.per_mouse_skill:
        for proto in ("LMO", "LSO", "LTO"):
            compare_per_mouse_skill(first, second, protocol=proto)


if __name__ == "__main__":
    main()
