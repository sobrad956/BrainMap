"""YAML configs, canonical hashing, run ids, and independent RNG streams.

Every run takes a config path and an integer seed.
`run_id` is the first 12 hex characters of SHA-256(canonical config JSON + seed).
IBL release pins are always read from `configs/data.yaml` and nowhere else.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DATA_YAML = _REPO_ROOT / "configs" / "data.yaml"


def repo_root() -> Path:
    """Directory that contains `pyproject.toml`."""
    return _REPO_ROOT


class DataSettings(BaseModel):
    """Cache location and IBL release pins from `configs/data.yaml`."""

    model_config = ConfigDict(extra="forbid")

    release: str
    aggregate_table_tag: str
    spike_sorting_revision: str
    cache_dir: str
    openalyx_url: str
    password_env: str


class AppConfig(BaseModel):
    """Run configuration. Extra keys are allowed for later experiments."""

    model_config = ConfigDict(extra="allow")

    experiment: str
    data: DataSettings
    extras: dict[str, Any] = Field(default_factory=dict)


def load_data_settings(path: Path | None = None) -> DataSettings:
    """Load IBL pins and cache settings from YAML (default `configs/data.yaml`)."""
    src = Path(path) if path is not None else _DATA_YAML
    raw = yaml.safe_load(src.read_text(encoding="utf-8")) or {}
    return DataSettings.model_validate(raw)


def load_config(path: str | Path) -> AppConfig:
    """Load an experiment YAML and inject `configs/data.yaml` pins."""
    src = Path(path)
    raw = yaml.safe_load(src.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"config {src} must be a mapping")
    if "experiment" not in raw:
        raise ValueError(f"config {src} is missing 'experiment'")
    data = load_data_settings()
    payload = dict(raw)
    payload["data"] = data.model_dump(mode="json")
    known = {"experiment", "data", "extras"}
    extras = {k: v for k, v in payload.items() if k not in known}
    payload["extras"] = extras
    for k in extras:
        payload.pop(k, None)
    return AppConfig.model_validate(payload)


def canonical_config_json(config: AppConfig) -> str:
    """Stable JSON used for hashing: sorted keys, no extra whitespace."""
    return json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


def config_hash(config: AppConfig) -> str:
    """SHA-256 of the canonical config JSON."""
    return hashlib.sha256(canonical_config_json(config).encode("utf-8")).hexdigest()


def run_id_for(config: AppConfig, seed: int) -> str:
    """First 12 hex chars of SHA-256(canonical config JSON + seed)."""
    blob = canonical_config_json(config).encode("utf-8") + str(int(seed)).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def cache_path(settings: DataSettings | None = None) -> Path:
    """Resolve the ONE cache directory against the repository root."""
    data = settings if settings is not None else load_data_settings()
    p = Path(data.cache_dir)
    if not p.is_absolute():
        p = repo_root() / p
    return p


def rng_for(
    global_seed: int,
    experiment: str,
    fold: int,
    repeat: int,
) -> np.random.Generator:
    """Independent `numpy` Generator for one (seed, experiment, fold, repeat) key.

    Built on `numpy.random.SeedSequence` so streams with different keys do not
    alias and identical keys replay.
    """
    digest = hashlib.sha256(experiment.encode("utf-8")).digest()
    exp_ints = [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 16, 4)]
    ss = np.random.SeedSequence(
        entropy=[int(global_seed), int(fold), int(repeat), *exp_ints],
    )
    return np.random.default_rng(ss)
