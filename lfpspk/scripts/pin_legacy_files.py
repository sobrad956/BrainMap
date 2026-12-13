#!/usr/bin/env python3
"""Write registry/legacy_pins.json for BehaviorRes files this repo depends on.

Reads BehaviorRes only. Refuses if the pin file already exists.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lfpspk.config import repo_root  # noqa: E402
from lfpspk.io.legacy import legacy_root  # noqa: E402
from lfpspk.io.legacy_pins import (  # noqa: E402
    PIN_NAME,
    cited_code_files,
    cohort_data_files,
    default_pin_targets,
    write_legacy_pins,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--dest", type=Path, default=None)
    args = parser.parse_args()
    base = args.root if args.root is not None else legacy_root()
    dest = args.dest if args.dest is not None else repo_root() / "registry" / PIN_NAME
    if dest.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        raise SystemExit(
            f"pin file already exists: {dest}. "
            f"A later re-pin is a new file named with the UTC time "
            f"(for example {dest.stem}.{stamp}{dest.suffix}) plus a dated GAPS.md entry."
        )
    code = cited_code_files()
    data = cohort_data_files(base)
    print("code files (line citations in docs/EXISTING_PIPELINE.md and docs/GAPS.md):", flush=True)
    for rel in code:
        print(f"  {rel}", flush=True)
    print(f"n_code={len(code)}", flush=True)
    print(
        "data files (load_behaviour / load_cohort_sessions open "
        "ModelDataRightContra/trials.parquet and units.parquet; "
        "session pickles under ModelDataRightContra/sessions/*.pkl):",
        flush=True,
    )
    print(f"n_data={len(data)}", flush=True)
    write_legacy_pins(dest, root=base, targets=default_pin_targets(base))
    print(f"wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
