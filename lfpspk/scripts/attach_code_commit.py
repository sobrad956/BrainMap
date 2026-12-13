#!/usr/bin/env python3
"""Attach a git commit that matches a completed run's recorded code_files.

Writes one amendments.jsonl line (kind code_commit). Writes nothing else.
Refuses when manifest.json is absent, when the outcome is not completed,
when run_open.json has no code_files, when a code_commit amendment already
exists, when the commit does not resolve to one commit object, when a
recorded path is absent from that commit, or when a recorded path hashes
differently. Runs only read-only git commands.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lfpspk.provenance import CodeCommitRefusedError, attach_code_commit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("commit")
    args = parser.parse_args()
    try:
        dest = attach_code_commit(args.run_dir, args.commit)
    except CodeCommitRefusedError as exc:
        raise SystemExit(str(exc)) from exc
    print(dest)


if __name__ == "__main__":
    main()
