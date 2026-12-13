#!/usr/bin/env python3
"""Verify append-only run directories against manifests and amendments.

Writes nothing. Exit 0 only when every checked run is CLOSED_OK.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lfpspk.provenance import current_completed_runs, iter_result_runs, verify_run


def _problem_files(files: dict[str, str]) -> dict[str, str]:
    return {path: status for path, status in files.items() if status != "OK"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?", default=None)
    parser.add_argument(
        "--all",
        action="store_true",
        help="Check every run directory under results/.",
    )
    parser.add_argument(
        "--current",
        type=Path,
        default=None,
        metavar="PARENT_DIR",
        help=(
            "Print completed runs under PARENT_DIR that no amendment "
            "supersedes. Exit 0 only if exactly one exists."
        ),
    )
    args = parser.parse_args()
    if args.current is not None:
        if args.all or args.run_dir is not None:
            raise SystemExit("pass a run directory, --all, or --current PARENT_DIR")
        cands = current_completed_runs(args.current)
        print(f"parent: {args.current}")
        print(f"n_current: {len(cands)}")
        for path in cands:
            print(path.name)
        sys.exit(0 if len(cands) == 1 else 1)
    if args.all == bool(args.run_dir):
        raise SystemExit("pass a run directory, --all, or --current PARENT_DIR")
    runs = iter_result_runs() if args.all else [Path(args.run_dir)]
    print(
        f"{'experiment':<16} {'run_id':<16} {'status':<16} "
        f"{'outcome':<12} {'superseded_by':<16} {'code_commit':<12} "
        f"{'files':>6} {'ok':>6} {'problems':>8}"
    )
    all_ok = True
    listed: list[tuple[Path, dict]] = []
    for run in runs:
        result = verify_run(run)
        listed.append((run, result))
        files = result["files"]
        problems = _problem_files(files)
        n_ok = sum(1 for status in files.values() if status == "OK")
        status = result["run_status"]
        if status != "CLOSED_OK":
            all_ok = False
        outcome = result.get("outcome") or ""
        superseded = result.get("superseded_by") or "-"
        attached = result.get("code_commit") or ""
        code_commit = attached[:7] if attached else "-"
        print(
            f"{run.parent.name:<16} {run.name:<16} {status:<16} "
            f"{outcome:<12} {str(superseded):<16} {code_commit:<12} "
            f"{len(files):>6} {n_ok:>6} {len(problems):>8}"
        )
    for run, result in listed:
        if result.get("outcome") == "abandoned":
            print(
                f"{run.parent.name}/{run.name} abandoned: "
                f"{result.get('abandon_reason')}"
            )
    for run, result in listed:
        problems = _problem_files(result["files"])
        errors = result.get("amendment_errors") or []
        if not problems and not errors:
            continue
        print(f"\n{run.parent.name}/{run.name} {result['run_status']}")
        for path, status in sorted(problems.items()):
            print(f"  {status:12} {path}")
        for err in errors:
            print(f"  AMENDMENT    {err}")
        print(
            f"  amendments.jsonl size={result['amendments_size']} "
            f"sha256={result['amendments_sha256']}"
        )
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
