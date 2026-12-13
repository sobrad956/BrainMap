#!/usr/bin/env python3
"""Run the BWM metadata census. Downloads no LF or AP binaries."""

from __future__ import annotations

import argparse
from pathlib import Path

from lfpspk.config import load_config, repo_root
from lfpspk.experiments.census import run_census
from lfpspk.io.one_access import get_one
from lfpspk.provenance import begin_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=repo_root() / "configs" / "census.yaml",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=("online", "offline"), default="online")
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument(
        "--skip-quality",
        action="store_true",
        help="Do not download ephysTimeRmsLF / ephysSpectralDensityLF objects.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.skip_quality:
        config.extras["download_quality"] = False
    with begin_run(config, args.seed, results_root=args.results_root) as ctx:
        one = get_one(args.mode)
        tables = run_census(one=one, config=config, out_dir=ctx.directory)
        print(f"wrote {ctx.directory} tables={sorted(tables)}")
        print(ctx.directory / "report.md")


if __name__ == "__main__":
    main()
