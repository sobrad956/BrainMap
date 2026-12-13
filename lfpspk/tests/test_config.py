from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from lfpspk.config import load_config, repo_root, rng_for, run_id_for


def test_run_id_stable_across_processes() -> None:
    cfg = repo_root() / "configs" / "default.yaml"
    snippet = (
        "from lfpspk.config import load_config, run_id_for, repo_root; "
        "c = load_config(repo_root() / 'configs' / 'default.yaml'); "
        "print(run_id_for(c, 7), end='')"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root())
    a = subprocess.check_output([sys.executable, "-c", snippet], env=env, text=True)
    b = subprocess.check_output([sys.executable, "-c", snippet], env=env, text=True)
    assert a == b
    assert len(a) == 12
    assert int(a, 16) >= 0
    same = run_id_for(load_config(cfg), 7)
    assert same == a


def test_run_id_changes_with_seed_or_config(tmp_path: Path) -> None:
    cfg = load_config(repo_root() / "configs" / "default.yaml")
    a = run_id_for(cfg, 1)
    b = run_id_for(cfg, 2)
    other = tmp_path / "other.yaml"
    other.write_text("experiment: other\n", encoding="utf-8")
    c = run_id_for(load_config(other), 1)
    assert a != b
    assert a != c
    assert b != c


def test_data_pins_come_from_data_yaml() -> None:
    data_path = repo_root() / "configs" / "data.yaml"
    raw = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    cfg = load_config(repo_root() / "configs" / "default.yaml")
    assert cfg.data.release == raw["release"]
    assert cfg.data.aggregate_table_tag == raw["aggregate_table_tag"]
    assert cfg.data.spike_sorting_revision == raw["spike_sorting_revision"]
    needles = [
        raw["release"],
        str(raw["aggregate_table_tag"]).split("_IBL", 1)[0],
        raw["spike_sorting_revision"],
    ]
    skip_dirs = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
    hits: list[str] = []
    for folder in ("lfpspk", "scripts", "tests"):
        root = repo_root() / folder
        for path in root.rglob("*"):
            if any(part in skip_dirs for part in path.parts):
                continue
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for needle in needles:
                if needle in text:
                    rel = path.relative_to(repo_root()).as_posix()
                    hits.append(f"{rel}: {needle}")
    assert not hits, hits


def test_rng_for_identical_keys_match() -> None:
    a = rng_for(1, "exp", 0, 0).random(32)
    b = rng_for(1, "exp", 0, 0).random(32)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "key",
    [
        (2, "exp", 0, 0),
        (1, "other", 0, 0),
        (1, "exp", 1, 0),
        (1, "exp", 0, 1),
    ],
)
def test_rng_for_different_keys_diverge(key: tuple[int, str, int, int]) -> None:
    base = rng_for(1, "exp", 0, 0).random(32)
    other = rng_for(*key).random(32)
    assert not np.array_equal(base, other)
