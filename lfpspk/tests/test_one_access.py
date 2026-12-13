from __future__ import annotations

import socket

import numpy as np
import pytest
from lfpspk.io.one_access import DataUnavailable, FakeOne, get_one


def test_offline_get_one_raises_and_opens_no_socket(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("lfpspk.io.one_access._cache_dir", lambda: tmp_path)

    def boom(*_a, **_k):
        raise AssertionError("socket opened")

    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    with pytest.raises(DataUnavailable) as exc:
        get_one("offline")
    assert exc.value.dataset_id == "cache"


def test_fake_one_deterministic_fixtures() -> None:
    a = FakeOne()
    b = FakeOne()
    eids = a.search()
    assert eids == b.search()
    assert eids == ["aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"]
    eid = eids[0]
    times_a = a.load_dataset(eid, "spikes.times")
    times_b = b.load_dataset(eid, "spikes.times")
    np.testing.assert_array_equal(times_a, times_b)
    np.testing.assert_array_equal(times_a, np.array([0.00, 0.02, 0.04, 0.10], dtype=np.float64))
    clusters = a.load_dataset(eid, "spikes.clusters")
    np.testing.assert_array_equal(clusters, np.array([0, 0, 1, 1], dtype=np.int32))
    times_a[0] = 99.0
    np.testing.assert_array_equal(
        b.load_dataset(eid, "spikes.times"),
        np.array([0.00, 0.02, 0.04, 0.10], dtype=np.float64),
    )
    obj = a.load_object(eid, "spikes")
    np.testing.assert_array_equal(obj["times"], np.array([0.00, 0.02, 0.04, 0.10]))
    assert "spikes.times" in a.list_datasets(eid)
    with pytest.raises(DataUnavailable):
        a.load_dataset(eid, "does.not.exist")
