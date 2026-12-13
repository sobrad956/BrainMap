#!/usr/bin/env python3
"""Re-hash every saved output named in the registry. Writes nothing in BehaviorRes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lfpspk.io.legacy import load_registry, verify_registry_files  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=None)
    args = parser.parse_args()
    table = load_registry(args.registry) if args.registry is not None else load_registry()
    result = verify_registry_files(table)
    print(
        f"ok={result['ok']} changed={result['changed']} missing={result['missing']} "
        f"n={result['n']} total_bytes={result['total_bytes']} "
        f"elapsed_s={result['elapsed_s']:.3f}",
        flush=True,
    )
    for status, path in result["problems"]:
        print(f"  {status:8} {path}", flush=True)
    sys.exit(0 if result["all_ok"] else 1)


if __name__ == "__main__":
    main()
