#!/usr/bin/env python3
"""Index existing BehaviorRes holdout_trials.csv files. Does not retrain."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lfpspk.io.legacy import (  # noqa: E402
    build_saved_outputs_registry,
    legacy_root,
    registry_path,
    saved_output_tree,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Build registry/saved_outputs.parquet from BehaviorRes")
    p.add_argument(
        "--root", type=Path, default=None, help="BehaviorRes root (default: sibling of lfpspk)"
    )
    p.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Output parquet (default: registry/saved_outputs.parquet)",
    )
    args = p.parse_args()
    root = args.root if args.root is not None else legacy_root()
    dest = args.dest if args.dest is not None else registry_path()
    print(f"scanning {root}", flush=True)
    df = build_saved_outputs_registry(dest, root=root)
    print(f"wrote {dest}  rows={len(df)}", flush=True)
    if len(df):
        print(
            df.groupby(["protocol", "input", "input_variant"], dropna=False).size().to_string(),
            flush=True,
        )
        print("input_source:", flush=True)
        print(df.groupby("input_source", dropna=False).size().to_string(), flush=True)
        print("input_source_field:", flush=True)
        print(df.groupby("input_source_field", dropna=False).size().to_string(), flush=True)
        print("input x protocol:", flush=True)
        print(df.groupby(["input", "protocol"], dropna=False).size().to_string(), flush=True)
        trees = df["path"].map(lambda p: saved_output_tree(Path(str(p))))
        print("tree:", flush=True)
        print(trees.value_counts(dropna=False).to_string(), flush=True)
        print("baseline_kind x protocol:", flush=True)
        print(
            df.groupby(["baseline_kind", "protocol"], dropna=False).size().to_string(),
            flush=True,
        )


if __name__ == "__main__":
    main()
