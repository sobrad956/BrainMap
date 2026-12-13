#!/usr/bin/env python3
"""Run RG-0 after verifying the cited legacy-map run, pins, and registry hashes.

Checks run before begin_run. A failed check names every CHANGED or MISSING
file and does not create a run directory. Checks are never made to pass by
re-pinning, re-hashing, or rebuilding the registry.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lfpspk.config import load_config, repo_root, rng_for  # noqa: E402
from lfpspk.experiments.rg0 import (  # noqa: E402
    DuplicateJobsError,
    check_target_pairs,
    print_failed_target_checks,
    prepare_kept_table,
    run_rg0,
)
from lfpspk.io.legacy import (  # noqa: E402
    legacy_root,
    load_registry,
    registry_path,
    verify_registry_files,
)
from lfpspk.io.legacy_pins import PIN_NAME, verify_legacy_pins  # noqa: E402
from lfpspk.provenance import begin_run, verify_run, write_run_file  # noqa: E402

CITED_LEGACY_MAP = ("legacy_map", "30d065d6d0e9")


def _problem_lines(files: dict[str, str]) -> list[str]:
    return [
        f"{status} {path}"
        for path, status in sorted(files.items())
        if status in {"CHANGED", "MISSING"}
    ]


def run_input_checks(
    *,
    legacy_map: Path,
    pin: Path,
    pin_root: Path,
    registry: Path,
) -> dict[str, object]:
    """Run the three input checks. Writes nothing."""
    vr = verify_run(legacy_map)
    vr_ok = vr["run_status"] == "CLOSED_OK"
    vr_problems = _problem_lines(vr.get("files") or {})
    pins = verify_legacy_pins(pin, root=pin_root)
    pin_problems = _problem_lines(pins.get("files") or {})
    table = load_registry(registry)
    reg = verify_registry_files(table)
    reg_problems = [f"{status} {path}" for status, path in reg.get("problems") or []]
    checks = {
        "verify_run_legacy_map": {
            "ok": vr_ok,
            "exit": 0 if vr_ok else 1,
            "status": vr["run_status"],
            "problems": vr_problems,
            "run_dir": str(legacy_map),
        },
        "verify_legacy_pins": {
            "ok": bool(pins.get("all_ok")),
            "exit": 0 if pins.get("all_ok") else 1,
            "problems": pin_problems,
        },
        "verify_registry_files": {
            "ok": bool(reg.get("all_ok")),
            "exit": 0 if reg.get("all_ok") else 1,
            "problems": reg_problems,
            "ok_n": reg.get("ok"),
            "changed": reg.get("changed"),
            "missing": reg.get("missing"),
        },
    }
    all_ok = all(bool(c["ok"]) for c in checks.values())
    return {"all_ok": all_ok, "checks": checks}


def _print_failures(payload: dict[str, object]) -> None:
    print("RG-0 input checks failed. No run directory was created.", flush=True)
    checks = payload.get("checks") or {}
    for name, rec in checks.items():
        if rec.get("ok"):
            continue
        print(f"{name} exit={rec.get('exit')} status={rec.get('status')}", flush=True)
        for line in rec.get("problems") or []:
            print(line, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=repo_root() / "configs" / "rg0.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument(
        "--legacy-map",
        type=Path,
        default=repo_root() / "results" / CITED_LEGACY_MAP[0] / CITED_LEGACY_MAP[1],
    )
    parser.add_argument("--pin", type=Path, default=None)
    parser.add_argument("--pin-root", type=Path, default=None)
    parser.add_argument("--registry", type=Path, default=None)
    args = parser.parse_args()
    pin = args.pin if args.pin is not None else repo_root() / "registry" / PIN_NAME
    pin_root = args.pin_root if args.pin_root is not None else legacy_root()
    registry = args.registry if args.registry is not None else registry_path()
    payload = run_input_checks(
        legacy_map=args.legacy_map,
        pin=pin,
        pin_root=pin_root,
        registry=registry,
    )
    if not payload["all_ok"]:
        _print_failures(payload)
        raise SystemExit(1)
    pair_checks = pd.DataFrame()
    raw = load_registry(registry)
    needed = {"protocol", "input_variant", "model", "config_id", "path"}
    if len(raw) and needed.issubset(set(raw.columns)):
        try:
            _kept, table, cache = prepare_kept_table(registry)
            pair_checks, blocking_failed = check_target_pairs(table, cache)
        except DuplicateJobsError as exc:
            print(str(exc), flush=True)
            raise SystemExit(1) from exc
        if blocking_failed:
            print_failed_target_checks(blocking_failed)
            raise SystemExit(1)
    config = load_config(args.config)
    with begin_run(config, args.seed, results_root=args.results_root) as ctx:
        write_run_file(
            ctx.directory,
            "input_checks.json",
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            reason="RG-0 preflight input checks",
        )
        rng = rng_for(args.seed, str(config.experiment), 0, 0)
        run_rg0(
            config=config,
            out_dir=ctx.directory,
            rng=rng,
            input_checks=payload,
            registry=registry,
            pair_checks=pair_checks,
        )
        print(ctx.directory, flush=True)
        print(ctx.directory / "rg0_report.md", flush=True)


if __name__ == "__main__":
    main()
