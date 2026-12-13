"""Pin and verify BehaviorRes files that this repository cites or loads.

Does not write inside BehaviorRes. Paths in the pin file are relative to
the BehaviorRes root.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lfpspk.config import repo_root
from lfpspk.io.legacy import legacy_root

CHUNK = 1 << 20
PIN_NAME = "legacy_pins.json"
_CODE_LINE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\.py:\d+")
_CODE_LINE_WORDS = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*\.py)`[^.\n]{0,160}(?:at\s+)?line\s+\d+")


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def cited_code_files(*, docs_root: Path | None = None) -> list[str]:
    """BehaviorRes `.py` files cited by line number in EXISTING_PIPELINE or GAPS."""
    base = Path(docs_root) if docs_root is not None else repo_root() / "docs"
    names: set[str] = set()
    for name in ("EXISTING_PIPELINE.md", "GAPS.md"):
        path = base / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        names.update(f"{stem}.py" for stem in _CODE_LINE.findall(text))
        names.update(_CODE_LINE_WORDS.findall(text))
        if "at line 749" in text:
            names.add("ExperimentsClean.py")
    return sorted(names)


def cohort_data_files(root: Path) -> list[str]:
    """Tables `load_behaviour` / `load_cohort_sessions` open, plus session pickles."""
    rels = [
        "ModelDataRightContra/trials.parquet",
        "ModelDataRightContra/units.parquet",
    ]
    sess = Path(root) / "ModelDataRightContra" / "sessions"
    if sess.is_dir():
        for path in sorted(sess.glob("*.pkl")):
            if path.name.endswith(".tmp") or not path.is_file():
                continue
            rels.append(path.relative_to(root).as_posix())
    return rels


def default_pin_targets(root: Path, *, docs_root: Path | None = None) -> list[tuple[str, str]]:
    out = [(rel, "code") for rel in cited_code_files(docs_root=docs_root)]
    out.extend((rel, "data") for rel in cohort_data_files(root))
    return out


def _record_file(root: Path, rel: str, role: str, read_time: str) -> dict[str, Any]:
    path = Path(root) / rel
    rec: dict[str, Any] = {
        "path": rel,
        "role": role,
        "size_bytes": int(path.stat().st_size),
        "sha256": _sha256_path(path),
        "read_time_utc": read_time,
    }
    if role == "code":
        rec["n_lines"] = len(path.read_text(encoding="utf-8").splitlines())
    return rec


def write_legacy_pins(
    dest: Path,
    *,
    root: Path | None = None,
    targets: list[tuple[str, str]] | None = None,
    docs_root: Path | None = None,
) -> Path:
    """Write a pin file. Refuses if `dest` already exists."""
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(f"pin file already exists: {dest}")
    base = Path(root) if root is not None else legacy_root()
    rows = targets if targets is not None else default_pin_targets(base, docs_root=docs_root)
    read_time = _iso_now()
    files = [_record_file(base, rel, role, read_time) for rel, role in rows]
    payload = {"files": files, "read_time_utc": read_time}
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dest


def verify_legacy_pins(
    pin_path: Path,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """One status per file (OK, CHANGED, MISSING). Writes nothing."""
    pin_path = Path(pin_path)
    base = Path(root) if root is not None else legacy_root()
    blob = json.loads(pin_path.read_text(encoding="utf-8"))
    files_in = blob.get("files") or []
    files: dict[str, str] = {}
    by_role: dict[str, dict[str, int]] = {}
    code_changed: list[str] = []
    for rec in files_in:
        rel = str(rec["path"])
        role = str(rec.get("role") or "data")
        by_role.setdefault(role, {"OK": 0, "CHANGED": 0, "MISSING": 0})
        path = base / rel
        if not path.is_file():
            status = "MISSING"
        elif _sha256_path(path) != rec.get("sha256"):
            status = "CHANGED"
        else:
            status = "OK"
        files[rel] = status
        by_role[role][status] = by_role[role].get(status, 0) + 1
        if role == "code" and status == "CHANGED":
            code_changed.append(rel)
            print(
                f"{rel} CHANGED: line references in docs/EXISTING_PIPELINE.md "
                "that name this file must be checked again.",
                flush=True,
            )
    all_ok = bool(files) and all(st == "OK" for st in files.values())
    return {
        "files": files,
        "by_role": by_role,
        "all_ok": all_ok,
        "code_changed": code_changed,
    }
