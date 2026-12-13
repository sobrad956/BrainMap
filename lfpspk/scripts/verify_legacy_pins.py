#!/usr/bin/env python3
"""Verify BehaviorRes files against registry/legacy_pins.json. Writes nothing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lfpspk.config import repo_root  # noqa: E402
from lfpspk.io.legacy import legacy_root  # noqa: E402
from lfpspk.io.legacy_pins import PIN_NAME, verify_legacy_pins  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args()
    pin = args.pin if args.pin is not None else repo_root() / "registry" / PIN_NAME
    base = args.root if args.root is not None else legacy_root()
    result = verify_legacy_pins(pin, root=base)
    print(f"{'role':<8} {'ok':>6} {'changed':>8} {'missing':>8}")
    for role, counts in sorted(result["by_role"].items()):
        print(
            f"{role:<8} {counts.get('OK', 0):>6} "
            f"{counts.get('CHANGED', 0):>8} {counts.get('MISSING', 0):>8}"
        )
    problems = {rel: st for rel, st in result["files"].items() if st != "OK"}
    for rel, status in sorted(problems.items()):
        print(f"  {status:8} {rel}")
    sys.exit(0 if result["all_ok"] else 1)


if __name__ == "__main__":
    main()
