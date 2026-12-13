#!/usr/bin/env python3
"""Close a failed open run: write manifest.json with outcome abandoned.

Writes nothing else. Refuses when run_open.json is absent, when
manifest.json exists, or when the reason is empty.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lfpspk.provenance import (  # noqa: E402
    AbandonRefusedError,
    ManifestExistsError,
    abandon_run,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("reason")
    args = parser.parse_args()
    try:
        dest = abandon_run(args.run_dir, args.reason)
    except (AbandonRefusedError, ManifestExistsError) as exc:
        raise SystemExit(str(exc)) from exc
    print(dest)


if __name__ == "__main__":
    main()
