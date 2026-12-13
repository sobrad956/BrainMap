from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from lfpspk.io.legacy_pins import verify_legacy_pins, write_legacy_pins


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(directory: Path) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file():
            out[path.relative_to(directory).as_posix()] = path.read_bytes()
    return out


def _toy_behaviorres(tmp_path: Path) -> tuple[Path, list[tuple[str, str]]]:
    root = tmp_path / "BehaviorRes"
    (root / "lib").mkdir(parents=True)
    (root / "lib" / "a.py").write_text("SPIKE_REVISION = 'x'\n", encoding="utf-8")
    (root / "lib" / "b.py").write_text("def mean_curve():\n    return 0\n", encoding="utf-8")
    data = root / "ModelDataRightContra"
    data.mkdir()
    (data / "d1.bin").write_bytes(b"trials-table")
    (data / "d2.bin").write_bytes(b"units-table")
    targets = [
        ("lib/a.py", "code"),
        ("lib/b.py", "code"),
        ("ModelDataRightContra/d1.bin", "data"),
        ("ModelDataRightContra/d2.bin", "data"),
    ]
    return root, targets


def test_legacy_pins_hash_verify_refuse_and_no_absolute_path(tmp_path: Path) -> None:
    root, targets = _toy_behaviorres(tmp_path)
    dest = tmp_path / "legacy_pins.json"
    write_legacy_pins(dest, root=root, targets=targets)
    blob = json.loads(dest.read_text(encoding="utf-8"))
    assert "files" in blob
    text = dest.read_text(encoding="utf-8")
    assert str(root.resolve()) not in text
    for rec in blob["files"]:
        assert not str(rec["path"]).startswith("/")
        assert rec["sha256"] == _sha256(root / rec["path"])
        if rec["role"] == "code":
            assert rec["n_lines"] == len((root / rec["path"]).read_text().splitlines())
    tree = tmp_path
    before = _fingerprint(tree)
    result = verify_legacy_pins(dest, root=root)
    assert result["all_ok"]
    assert set(result["files"]) == {rel for rel, _ in targets}
    assert all(st == "OK" for st in result["files"].values())
    assert _fingerprint(tree) == before

    (root / "lib" / "a.py").write_bytes((root / "lib" / "a.py").read_bytes() + b"#")
    changed = verify_legacy_pins(dest, root=root)
    assert changed["files"]["lib/a.py"] == "CHANGED"
    assert changed["files"]["lib/b.py"] == "OK"
    assert changed["files"]["ModelDataRightContra/d1.bin"] == "OK"
    assert changed["files"]["ModelDataRightContra/d2.bin"] == "OK"
    assert not changed["all_ok"]

    (root / "lib" / "a.py").write_text("SPIKE_REVISION = 'x'\n", encoding="utf-8")
    (root / "ModelDataRightContra" / "d1.bin").unlink()
    missing = verify_legacy_pins(dest, root=root)
    assert missing["files"]["ModelDataRightContra/d1.bin"] == "MISSING"
    assert missing["files"]["lib/a.py"] == "OK"
    assert not missing["all_ok"]

    with pytest.raises(FileExistsError):
        write_legacy_pins(dest, root=root, targets=targets)
