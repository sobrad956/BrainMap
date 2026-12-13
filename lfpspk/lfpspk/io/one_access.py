"""All network access in this repository goes through this module.

`get_one("online")` talks to public OpenAlyx with retries.
`get_one("offline")` never opens a socket: empty cache raises `DataUnavailable`.
Passwords are read from the environment variable named in `configs/data.yaml`.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, TypeVar

import numpy as np
import pandas as pd

from lfpspk.config import cache_path, load_data_settings
from lfpspk.provenance import record_dataset

Mode = Literal["online", "offline"]
T = TypeVar("T")

_OPENALYX = "https://openalyx.internationalbrainlab.org"
_MAX_TRIES = 5
_BACKOFF_SEC = 0.5


class DataUnavailable(Exception):
    """Requested dataset is not in the local cache (offline mode)."""

    def __init__(self, dataset_id: str):
        self.dataset_id = dataset_id
        super().__init__(dataset_id)


def _cache_dir() -> Path:
    return cache_path()


def _cache_has_payload(cache_dir: Path) -> bool:
    if not cache_dir.is_dir():
        return False
    for p in cache_dir.rglob("*"):
        if p.is_file() and p.name != ".gitkeep":
            return True
    return False


def _retry(fn: Callable[[], T], *, tries: int = _MAX_TRIES, base: float = _BACKOFF_SEC) -> T:
    last: BaseException | None = None
    for attempt in range(tries):
        try:
            return fn()
        except (OSError, ConnectionError, TimeoutError) as exc:
            last = exc
            if attempt == tries - 1:
                break
            time.sleep(base * (2**attempt))
    assert last is not None
    raise last


def _password(env_name: str) -> str:
    value = os.environ.get(env_name)
    if not value:
        raise RuntimeError(
            f"Set ${env_name} to the OpenAlyx password; credentials are never written to disk."
        )
    return value


class OfflineOne:
    """Local-cache stand-in. Never opens a socket. Missing data raises."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.mode = "offline"

    def load_dataset(self, eid: str, dataset_id: str, **kwargs: Any) -> Any:
        raise DataUnavailable(dataset_id)

    def load_object(self, eid: str, obj: str, **kwargs: Any) -> Any:
        raise DataUnavailable(obj)

    def list_datasets(self, eid: str | None = None) -> list[str]:
        raise DataUnavailable("list_datasets")

    def search(self, **kwargs: Any) -> list[str]:
        raise DataUnavailable("search")


class OnlineOne:
    """Thin retrying wrapper around `one.api.ONE` for the public OpenAlyx server."""

    def __init__(self, one: Any, *, collection: str | None = None, revision: str | None = None):
        self._one = one
        self.mode = "online"
        self.cache_dir = Path(getattr(one, "cache_dir", _cache_dir()))
        self.default_collection = collection
        self.default_revision = revision

    def __getattr__(self, name: str) -> Any:
        return getattr(self._one, name)

    def load_dataset(self, eid: str, dataset_id: str, **kwargs: Any) -> Any:
        collection = kwargs.get("collection", self.default_collection)
        revision = kwargs.get("revision", self.default_revision)
        kwargs.setdefault("collection", collection)
        kwargs.setdefault("revision", revision)

        def _call() -> Any:
            return self._one.load_dataset(eid, dataset_id, **kwargs)

        out = _retry(_call)
        record_dataset(dataset_id, collection=collection, revision=revision)
        return out

    def load_object(self, eid: str, obj: str, **kwargs: Any) -> Any:
        collection = kwargs.get("collection", self.default_collection)
        revision = kwargs.get("revision", self.default_revision)
        kwargs.setdefault("collection", collection)
        kwargs.setdefault("revision", revision)

        def _call() -> Any:
            return self._one.load_object(eid, obj, **kwargs)

        out = _retry(_call)
        record_dataset(obj, collection=collection, revision=revision)
        return out


class _FakeAlyx:
    def __init__(self, insertions: dict[str, dict[str, Any]]):
        self._insertions = {str(k): v for k, v in insertions.items()}

    def rest(self, endpoint: str, action: str, id: str | None = None, **kwargs: Any) -> Any:
        if endpoint != "insertions":
            raise DataUnavailable(endpoint)
        if action == "read":
            rec = self._insertions.get(str(id))
            if rec is None:
                raise DataUnavailable(str(id))
            return rec
        if action == "list":
            django = str(kwargs.get("django") or "")
            recs = list(self._insertions.values())
            if "id__in," in django:
                wanted = {p.strip() for p in django.split("id__in,", 1)[1].split(",") if p.strip()}
                recs = [r for r in recs if str(r.get("id")) in wanted]
            return recs
        raise DataUnavailable(action)


class FakeOne:
    """In-memory ONE stand-in with deterministic fixtures. No network."""

    def __init__(
        self,
        fixtures: dict[str, dict[str, Any]] | None = None,
        *,
        dataset_records: Any = None,
        insertions: dict[str, dict[str, Any]] | None = None,
        aggregates: dict[str, Any] | None = None,
    ):
        self.mode = "fake"
        self.cache_dir = Path(".")
        self._fixtures = fixtures if fixtures is not None else _default_fixtures()
        self._records = dataset_records
        self._insertions = insertions or {}
        self._aggregates = aggregates or {}
        self.alyx = _FakeAlyx(self._insertions)

    def search(self, **kwargs: Any) -> list[str]:
        if self._records is not None:
            return sorted(self._records["eid"].astype(str).unique().tolist())
        return list(self._fixtures.keys())

    def list_datasets(
        self,
        eid: str | None = None,
        filename: str | None = None,
        collection: str | None = None,
        revision: str | None = None,
        details: bool = False,
        **kwargs: Any,
    ) -> Any:
        if self._records is not None:
            df = self._records
            if eid is not None:
                df = df[df["eid"].astype(str) == str(eid)]
            if collection:
                df = df[df["rel_path"].astype(str).str.startswith(str(collection))]
            if filename:
                needle = str(filename).replace("*", "")
                df = df[df["rel_path"].astype(str).str.contains(needle, regex=False)]
            if details:
                return df.copy()
            return df["rel_path"].astype(str).tolist()
        if eid is None:
            names: set[str] = set()
            for datasets in self._fixtures.values():
                names.update(datasets)
            return sorted(names)
        if eid not in self._fixtures:
            return []
        return sorted(self._fixtures[eid])

    def load_dataset(self, eid: str, dataset_id: str, **kwargs: Any) -> Any:
        import fnmatch

        table = self._fixtures.get(eid, {})
        if dataset_id in table:
            value = table[dataset_id]
        else:
            hits = [k for k in table if fnmatch.fnmatch(k, str(dataset_id))]
            if not hits:
                raise DataUnavailable(dataset_id)
            value = table[hits[0]]
        record_dataset(
            dataset_id,
            collection=kwargs.get("collection"),
            revision=kwargs.get("revision"),
        )
        return _clone(value)

    def load_object(self, eid: str, obj: str, **kwargs: Any) -> Any:
        prefix = f"{obj}."
        hit = {
            k.split(".", 1)[1]: v
            for k, v in self._fixtures.get(eid, {}).items()
            if k.startswith(prefix)
        }
        if not hit:
            raise DataUnavailable(obj)
        record_dataset(obj, collection=kwargs.get("collection"), revision=kwargs.get("revision"))
        return {k: _clone(v) for k, v in hit.items()}

    def eid2path(self, eid: str) -> Path:
        return Path("fake") / eid


def _clone(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {k: _clone(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone(v) for v in value]
    if isinstance(value, pd.DataFrame):
        return value.copy()
    return value


def _default_fixtures() -> dict[str, dict[str, Any]]:
    eid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    return {
        eid: {
            "spikes.times": np.array([0.00, 0.02, 0.04, 0.10], dtype=np.float64),
            "spikes.clusters": np.array([0, 0, 1, 1], dtype=np.int32),
            "clusters.metrics": np.array([1.0, 0.5], dtype=np.float64),
            "trials.goCue_times": np.array([0.5, 1.5], dtype=np.float64),
            "trials.feedback_times": np.array([1.0, 2.0], dtype=np.float64),
        }
    }


def get_one(mode: Mode) -> OfflineOne | OnlineOne:
    """Return a ONE client for public OpenAlyx.

    Parameters
    ----------
    mode:
        ``"online"`` uses the network with exponential backoff.
        ``"offline"`` never touches the network. If the cache is empty,
        raises ``DataUnavailable("cache")``.
    """
    if mode not in ("online", "offline"):
        raise ValueError(f"mode must be 'online' or 'offline', got {mode!r}")
    settings = load_data_settings()
    cache = _cache_dir()
    if mode == "offline":
        if not _cache_has_payload(cache):
            raise DataUnavailable("cache")
        return OfflineOne(cache)
    password = _password(settings.password_env)
    cache.mkdir(parents=True, exist_ok=True)

    def _build() -> Any:
        from one.api import ONE

        return ONE(
            base_url=settings.openalyx_url or _OPENALYX,
            password=password,
            cache_dir=str(cache),
            mode="remote",
            silent=True,
        )

    one = _retry(_build)
    return OnlineOne(
        one,
        collection=None,
        revision=settings.spike_sorting_revision,
    )


def unwrap_one(one: Any) -> Any:
    """Return the underlying ONE client if `one` is an OnlineOne wrapper."""
    return getattr(one, "_one", one)


def download_bwm_aggregate(one: Any, kind: str, tag: str, dest_dir: Path) -> Path:
    """Download a BWM aggregate parquet (clusters or trials) via the ONE Alyx/AWS path."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    raw = unwrap_one(one)
    if isinstance(one, FakeOne) or getattr(one, "mode", None) == "fake":
        table = one._aggregates.get(kind)
        if table is None:
            raise DataUnavailable(kind)
        path = dest_dir / f"{kind}.pqt"
        table.to_parquet(path, index=False)
        record_dataset(f"{kind}.pqt", collection="aggregates", revision=tag)
        return path
    from brainwidemap.bwm_loading import download_aggregate_tables

    def _call() -> Path:
        out = download_aggregate_tables(raw, target_path=dest_dir, type=kind, tag=tag)
        if out is None:
            raise DataUnavailable(kind)
        return Path(out)

    path = _retry(_call)
    record_dataset(f"{kind}.pqt", collection="aggregates", revision=tag)
    return path
