#!/usr/bin/env python3
"""Mark a completed run as replaced by a sibling completed run.

Writes one amendments.jsonl line (kind superseded). Writes nothing else.
Refuses when manifest.json is absent, when the reason is empty, when
by_run_id equals the run's own id, when the replacing run is not a
completed sibling, or when either run is already superseded.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lfpspk.provenance import SupersedeRefusedError, supersede_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("by_run_id")
    parser.add_argument("reason")
    args = parser.parse_args()
    try:
        dest = supersede_run(args.run_dir, args.by_run_id, args.reason)
    except SupersedeRefusedError as exc:
        raise SystemExit(str(exc)) from exc
    print(dest)


if __name__ == "__main__":
    main()
