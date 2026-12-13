#!/usr/bin/env python3
"""Add derived census files from existing parquet. Downloads nothing.

Writes new files only (convention j). Existing names in the run directory
are never overwritten; a clash uses `{stem}.amendment.{utc}{suffix}` and one
`amendments.jsonl` line.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from lfpspk.config import load_config, repo_root
from lfpspk.experiments.census import write_report
from lfpspk.provenance import unused_run_relative, write_run_files

PROMPT1_TESTS = (
    "tests/test_config.py",
    "tests/test_one_access.py",
    "tests/test_provenance.py",
)
ORIGINAL_CENSUS_TEST_NAMES = (
    "test_np24_model_detection",
    "test_fixtures_two_probe_np24_and_short_session",
    "test_eligibility_edges",
    "test_run_twice_identical",
    "test_prompt3_hook",
    "test_no_silent_drop_exclusions",
)

SOURCE_FOR_REPORT = (
    "insertions.parquet",
    "lf_files.parquet",
    "trials.parquet",
    "two_probe_sessions.parquet",
    "passive.parquet",
    "region_eligibility.parquet",
    "motor.parquet",
    "units_by_region.parquet",
    "exclusions.parquet",
)
DERIVED_OUTPUTS = (
    "motor_definitions.parquet",
    "rfm_mapping.parquet",
    "trial_session_stats.parquet",
    "exclusion_reason_counts.parquet",
    "exclusion_accounting.parquet",
    "report.md",
)


def _collect(files: list[str], cwd: Path) -> list[str]:
    # pyproject addopts includes -q; a second -q prints counts only, not nodeids.
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-o",
        "addopts=",
        "--collect-only",
        "-q",
        *files,
    ]
    out = subprocess.check_output(cmd, cwd=cwd, text=True)
    names: list[str] = []
    for line in out.splitlines():
        if "::" not in line:
            continue
        node = line.strip()
        func = node.split("::")[-1].split("[")[0]
        names.append(func)
    return names


def census_tests_frame(*, root: Path) -> pd.DataFrame:
    prompt1 = _collect(list(PROMPT1_TESTS), root)
    census = _collect(["tests/test_census.py"], root)
    n_prompt1 = len(prompt1)
    n_orig = len(ORIGINAL_CENSUS_TEST_NAMES)
    rows = []
    for name in census:
        rows.append(
            {
                "name": name,
                "new_since_prompt_1": True,
                "in_original_census": name in ORIGINAL_CENSUS_TEST_NAMES,
                "prompt_1_count": n_prompt1,
                "original_census_count": n_orig,
            }
        )
    return pd.DataFrame(rows)


def write_census_tests(out_dir: Path, *, root: Path) -> Path:
    """Write census_tests.parquet under out_dir (caller must use a temp dir)."""
    dest = out_dir / "census_tests.parquet"
    census_tests_frame(root=root).to_parquet(dest, index=False)
    return dest


def refresh_census_report(
    dest: Path,
    *,
    config,
    root: Path,
    record_tests: bool,
    reason: str,
) -> list[Path]:
    """Write derived tables and a report as new files in dest. No overwrites."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for name in SOURCE_FOR_REPORT:
            src = dest / name
            if src.exists():
                shutil.copy2(src, tmp_path / name)
        if record_tests:
            write_census_tests(tmp_path, root=root)
        write_report(tmp_path, config=config)
        names = list(DERIVED_OUTPUTS)
        if record_tests:
            names.append("census_tests.parquet")
        files: list[tuple[str, bytes]] = []
        for name in names:
            src = tmp_path / name
            if not src.exists():
                continue
            rel = unused_run_relative(dest, name)
            files.append((rel, src.read_bytes()))
        if not files:
            return []
        return write_run_files(dest, files, reason=reason)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--record-tests",
        action="store_true",
        help="Collect pytest census names into a new census_tests parquet.",
    )
    args = parser.parse_args()
    root = repo_root()
    dest = args.out_dir or root / "results" / "census" / "161cec156872"
    if not dest.exists():
        raise SystemExit(f"census run directory missing: {dest}")
    config = load_config(args.config or root / "configs" / "census.yaml")
    written = refresh_census_report(
        dest,
        config=config,
        root=root,
        record_tests=args.record_tests,
        reason="refresh_census_report from existing parquet (new files only)",
    )
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
