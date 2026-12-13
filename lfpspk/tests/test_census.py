from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from iblatlas.atlas import BrainRegions
from lfpspk.config import load_config, repo_root
from lfpspk.experiments.census import (
    MOTOR_DEFINITION_A,
    MOTOR_DEFINITION_B,
    MOTOR_DEFINITION_C,
    PASSIVE_FILE,
    REVIEW_MAPPING_INSERTIONS,
    REVIEW_MOTOR_MICE,
    REVIEW_MOTOR_SESSIONS,
    TOP30_SESSION_CUT,
    attach_prompt3_cohort,
    build_census_tables,
    exclusion_reason_counts,
    is_np24,
    motor_definitions,
    region_eligibility,
    rfm_mapping_counts,
    run_census,
    trial_session_stats,
    write_report,
    write_tables,
)
from lfpspk.io.one_access import FakeOne
from lfpspk.provenance import FileExistsInRunError, begin_run, end_run


def _ids() -> dict[str, int]:
    br = BrainRegions()
    return {
        "MOp": int(br.acronym2id("MOp")[0]),
        "MOs": int(br.acronym2id("MOs")[0]),
        "VISp": int(br.acronym2id("VISp")[0]),
        "CA1": int(br.acronym2id("CA1")[0]),
    }


def _units(n: int, pid: str, atlas_id: int, label: float, x: float, start: int = 0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pid": [pid] * n,
            "cluster_id": list(range(start, start + n)),
            "label": [label] * n,
            "atlas_id": [atlas_id] * n,
            "x": [x] * n,
        }
    )


def _index_row(eid: str, rel: str, size: int) -> dict:
    from lfpspk.experiments.census import split_rel_path

    coll, rev, fn = split_rel_path(rel)
    return {
        "eid": eid,
        "rel_path": rel,
        "file_size": size,
        "collection": coll,
        "revision": rev,
        "filename": fn,
    }


def _lf_bundle(eid: str, probe: str, *, segments: int = 1) -> list[dict]:
    rows = []
    for t in range(segments):
        rows.append(
            _index_row(
                eid,
                f"raw_ephys_data/{probe}/_spikeglx_ephysData_g0_t{t}.imec0.lf.cbin",
                1000,
            )
        )
    rev = load_config(repo_root() / "configs" / "census.yaml").data.spike_sorting_revision
    rows += [
        _index_row(eid, f"raw_ephys_data/{probe}/_iblqc_ephysSpectralDensityLF.power.npy", 100),
        _index_row(eid, f"raw_ephys_data/{probe}/_iblqc_ephysSpectralDensityLF.freqs.npy", 10),
        _index_row(eid, f"raw_ephys_data/{probe}/_iblqc_ephysTimeRmsLF.rms.npy", 100),
        _index_row(eid, f"raw_ephys_data/{probe}/_iblqc_ephysTimeRmsLF.timestamps.npy", 10),
        _index_row(
            eid,
            f"alf/{probe}/pykilosort/#{rev}#/channels.brainLocationIds_ccf_2017.npy",
            50,
        ),
        _index_row(eid, "alf/_ibl_passivePeriods.intervalsTable.csv", 200),
    ]
    return rows


def _passive_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "passiveProtocol": [0.0, 100.0],
            "spontaneousActivity": [10.0, 40.0],
            "RFM": [40.0, 70.0],
            "taskReplay": [70.0, 100.0],
        },
        index=["start", "stop"],
    )


def census_world() -> dict:
    """One two-probe session, one NP 2.4 insertion, one session below 400 trials."""
    ids = _ids()
    e_two = "eid-two"
    e_np = "eid-np24"
    e_short = "eid-short"
    insertions = pd.DataFrame(
        [
            {
                "pid": "pid-a0",
                "eid": e_two,
                "subject": "mouseA",
                "lab": "lab1",
                "probe_name": "probe00",
                "probe_model": "3B2",
                "is_np24": False,
            },
            {
                "pid": "pid-a1",
                "eid": e_two,
                "subject": "mouseA",
                "lab": "lab1",
                "probe_name": "probe01",
                "probe_model": "3B2",
                "is_np24": False,
            },
            {
                "pid": "pid-np",
                "eid": e_np,
                "subject": "mouseB",
                "lab": "lab2",
                "probe_name": "probe00",
                "probe_model": "NP2010",
                "is_np24": True,
            },
            {
                "pid": "pid-short",
                "eid": e_short,
                "subject": "mouseC",
                "lab": "lab1",
                "probe_name": "probe00",
                "probe_model": "3B2",
                "is_np24": False,
            },
        ]
    )
    index = pd.DataFrame(
        _lf_bundle(e_two, "probe00")
        + _lf_bundle(e_two, "probe01")
        + _lf_bundle(e_np, "probe00")
        + _lf_bundle(e_short, "probe00")
    )
    clusters = pd.concat(
        [
            _units(12, "pid-a0", ids["MOp"], 1.0, -1000.0),
            _units(12, "pid-a1", ids["VISp"], 1.0, 1200.0, start=100),
            _units(12, "pid-np", ids["MOs"], 1.0, -800.0, start=200),
            _units(12, "pid-short", ids["CA1"], 1.0, 500.0, start=300),
        ],
        ignore_index=True,
    )
    trial_rows = []
    for eid, n in ((e_two, 500), (e_np, 450), (e_short, 120)):
        for i in range(n):
            trial_rows.append(
                {
                    "eid": eid,
                    "bwm_include": True,
                    "firstMovement_times": 0.2,
                    "stimOn_times": 0.0,
                }
            )
    trials = pd.DataFrame(trial_rows)
    fixtures = {}
    for eid in (e_two, e_np, e_short):
        fixtures[eid] = {
            PASSIVE_FILE: _passive_table(),
            "passivePeriods.intervalsTable": _passive_table(),
            "ephysTimeRmsLF.rms": np.ones((5, 4)),
            "ephysSpectralDensityLF.power": np.ones((8, 4)),
        }
    recs = []
    for pid, model in (
        ("pid-a0", "3B2"),
        ("pid-a1", "3B2"),
        ("pid-np", "NP2010"),
        ("pid-short", "3B2"),
    ):
        recs.append({"id": pid, "model": model, "name": "probe00"})
    one = FakeOne(
        fixtures=fixtures,
        dataset_records=index,
        insertions={r["id"]: r for r in recs},
        aggregates={"clusters": clusters, "trials": trials},
    )
    return {
        "insertions": insertions,
        "dataset_index": index,
        "clusters": clusters,
        "trials": trials,
        "one": one,
    }


def test_np24_model_detection() -> None:
    assert is_np24("NP2010")
    assert not is_np24("3B2")
    assert not is_np24("NP1010")


def test_fixtures_two_probe_np24_and_short_session() -> None:
    world = census_world()
    config = load_config(repo_root() / "configs" / "census.yaml")
    tables = build_census_tables(
        insertions=world["insertions"],
        dataset_index=world["dataset_index"],
        clusters=world["clusters"],
        trials=world["trials"],
        config=config,
        one=world["one"],
        download_quality=False,
    )
    two = tables["two_probe_sessions"]
    assert set(two["eid"]) == {"eid-two"}
    assert set(two["pid"]) == {"pid-a0", "pid-a1"}
    assert int(tables["insertions"]["is_np24"].sum()) == 1
    short = tables["trials"].set_index("eid").loc["eid-short"]
    assert int(short["n_trials"]) == 120
    assert not bool(short["at_least_400"])
    codes = set(tables["exclusions"]["reason_code"])
    assert "np24" in codes
    assert "below_400_trials" in codes


def test_eligibility_edges() -> None:
    def pack(rows: list[dict]) -> pd.DataFrame:
        return pd.DataFrame(rows)

    base = dict(atlas="beryl", eid="e", n_clusters=10)
    # 9 vs 10 good units
    u9 = pack(
        [
            {
                **base,
                "pid": f"p{i}",
                "subject": f"m{i}",
                "lab": f"l{i % 2}",
                "region": "MOp",
                "n_good": 9,
                "median_x": -1.0,
            }
            for i in range(6)
        ]
    )
    kept, excl = region_eligibility(u9, min_good=10, min_insertions=6, min_mice=3, min_labs=2)
    assert kept.empty
    assert (excl["reason_code"] == "insertion_region_lt_10_good").any()

    u10 = u9.copy()
    u10["n_good"] = 10
    kept, _ = region_eligibility(u10, min_good=10, min_insertions=6, min_mice=3, min_labs=2)
    assert list(kept["region"]) == ["MOp"]

    # 5 vs 6 qualifying insertion-regions (same 2 labs, 5 mice — wait need 3 mice 2 labs)
    five = pack(
        [
            {
                **base,
                "pid": f"p{i}",
                "subject": f"m{i}",
                "lab": "l0" if i < 3 else "l1",
                "region": "MOs",
                "n_good": 10,
                "median_x": 1.0,
            }
            for i in range(5)
        ]
    )
    kept, excl = region_eligibility(five, min_good=10, min_insertions=6, min_mice=3, min_labs=2)
    assert kept.empty
    assert (excl["reason_code"] == "region_lt_6_qualifying_insertions").any()
    six = pack(
        [
            {
                **base,
                "pid": f"p{i}",
                "subject": f"m{i}",
                "lab": "l0" if i < 3 else "l1",
                "region": "MOs",
                "n_good": 10,
                "median_x": 1.0,
            }
            for i in range(6)
        ]
    )
    kept, _ = region_eligibility(six, min_good=10, min_insertions=6, min_mice=3, min_labs=2)
    assert list(kept["region"]) == ["MOs"]

    # 2 vs 3 mice
    two_mice = pack(
        [
            {
                **base,
                "pid": f"p{i}",
                "subject": "m0" if i < 3 else "m1",
                "lab": "l0" if i < 3 else "l1",
                "region": "VISp",
                "n_good": 10,
                "median_x": 1.0,
            }
            for i in range(6)
        ]
    )
    kept, excl = region_eligibility(two_mice, min_good=10, min_insertions=6, min_mice=3, min_labs=2)
    assert kept.empty
    assert (excl["reason_code"] == "region_lt_3_mice").any()
    three_mice = two_mice.copy()
    three_mice.loc[5, "subject"] = "m2"
    kept, _ = region_eligibility(three_mice, min_good=10, min_insertions=6, min_mice=3, min_labs=2)
    assert list(kept["region"]) == ["VISp"]

    # 1 vs 2 labs
    one_lab = pack(
        [
            {
                **base,
                "pid": f"p{i}",
                "subject": f"m{i}",
                "lab": "only",
                "region": "CA1",
                "n_good": 10,
                "median_x": 1.0,
            }
            for i in range(6)
        ]
    )
    kept, excl = region_eligibility(one_lab, min_good=10, min_insertions=6, min_mice=3, min_labs=2)
    assert kept.empty
    assert (excl["reason_code"] == "region_lt_2_labs").any()
    two_labs = one_lab.copy()
    two_labs.loc[3:, "lab"] = "other"
    kept, _ = region_eligibility(two_labs, min_good=10, min_insertions=6, min_mice=3, min_labs=2)
    assert list(kept["region"]) == ["CA1"]


def test_run_twice_identical(tmp_path: Path) -> None:
    world = census_world()
    config = load_config(repo_root() / "configs" / "census.yaml")
    config.extras["download_quality"] = False

    def once(root: Path) -> dict[str, pd.DataFrame]:
        ctx = begin_run(config, 99, results_root=root)
        try:
            return run_census(
                one=world["one"],
                config=config,
                out_dir=ctx.directory,
                clusters=world["clusters"],
                trials=world["trials"],
                insertions=world["insertions"],
                dataset_index=world["dataset_index"],
                download_quality=False,
            )
        finally:
            end_run(ctx)

    a = once(tmp_path / "a")
    b = once(tmp_path / "b")
    for key in a:
        left, right = a[key], b[key]
        if left.empty and right.empty:
            continue
        pd.testing.assert_frame_equal(left, right, check_dtype=False)


def test_prompt3_hook() -> None:
    motor = pd.DataFrame({"eid": ["a", "b"], "region": ["MOp", "MOs"]})
    out = attach_prompt3_cohort(motor, ["a"])
    assert bool(out.loc[0, "in_prompt3_cohort"])
    assert not bool(out.loc[1, "in_prompt3_cohort"])
    bare = attach_prompt3_cohort(motor.drop(columns="eid"), None)
    assert bare["in_prompt3_cohort"].isna().all()


def test_no_silent_drop_exclusions() -> None:
    world = census_world()
    config = load_config(repo_root() / "configs" / "census.yaml")
    tables = build_census_tables(
        insertions=world["insertions"],
        dataset_index=world["dataset_index"],
        clusters=world["clusters"],
        trials=world["trials"],
        config=config,
        one=world["one"],
        download_quality=False,
    )
    assert len(tables["insertions"]) == 4
    assert "reason_code" in tables["exclusions"].columns
    assert tables["exclusions"]["reason_code"].notna().all()


def test_motor_three_definitions() -> None:
    units = pd.DataFrame(
        [
            {
                "atlas": "beryl",
                "region": "MOp",
                "eid": "eA",
                "subject": "mA",
                "lab": "l1",
                "pid": "pA",
                "n_clusters": 20,
                "n_good": 0,
                "median_x": -1.0,
            },
            {
                "atlas": "beryl",
                "region": "MOp",
                "eid": "eB",
                "subject": "mB",
                "lab": "l1",
                "pid": "pB",
                "n_clusters": 3,
                "n_good": 3,
                "median_x": -1.0,
            },
            {
                "atlas": "beryl",
                "region": "MOp",
                "eid": "eC",
                "subject": "mC",
                "lab": "l2",
                "pid": "pC",
                "n_clusters": 12,
                "n_good": 12,
                "median_x": -1.0,
            },
            {
                "atlas": "beryl",
                "region": "MOs",
                "eid": "eD",
                "subject": "mD",
                "lab": "l2",
                "pid": "pD",
                "n_clusters": 12,
                "n_good": 12,
                "median_x": 1.0,
            },
            {
                "atlas": "cosmos",
                "region": "MOp",
                "eid": "eC",
                "subject": "mC",
                "lab": "l2",
                "pid": "pC",
                "n_clusters": 12,
                "n_good": 12,
                "median_x": -1.0,
            },
        ]
    )
    defs = motor_definitions(units).set_index("definition")
    assert int(defs.loc["a", "n_sessions"]) == 4
    assert int(defs.loc["b", "n_sessions"]) == 3
    assert int(defs.loc["c", "n_sessions"]) == 2
    assert int(defs.loc["a", "n_mice"]) == 4
    assert int(defs.loc["b", "n_mice"]) == 3
    assert int(defs.loc["c", "n_mice"]) == 2
    assert int(defs.loc["a", "n_labs"]) == 2
    assert int(defs.loc["a", "n_left"]) == 3
    assert int(defs.loc["a", "n_right"]) == 1
    assert int(defs.loc["a", "n_both"]) == 0
    assert int(defs.loc["c", "n_left"]) == 1
    assert int(defs.loc["c", "n_right"]) == 1
    assert str(defs.loc["a", "meaning"]) == MOTOR_DEFINITION_A
    assert str(defs.loc["b", "meaning"]) == MOTOR_DEFINITION_B
    assert str(defs.loc["c", "meaning"]) == MOTOR_DEFINITION_C


def test_motor_definition_a_matches_motor_summary() -> None:
    world = census_world()
    config = load_config(repo_root() / "configs" / "census.yaml")
    tables = build_census_tables(
        insertions=world["insertions"],
        dataset_index=world["dataset_index"],
        clusters=world["clusters"],
        trials=world["trials"],
        config=config,
        one=world["one"],
        download_quality=False,
    )
    combo = tables["motor"][tables["motor"]["region"] == "MOp+MOs"].iloc[0]
    arow = tables["motor_definitions"].set_index("definition").loc["a"]
    for col in ("n_sessions", "n_mice", "n_labs", "n_left", "n_right", "n_both"):
        assert int(combo[col]) == int(arow[col])


def test_rfm_interval_not_any_passive_table() -> None:
    passive = pd.DataFrame(
        [
            {
                "eid": "e1",
                "has_passive_periods": True,
                "rfm_s": 300.0,
                "spontaneous_s": 1.0,
                "task_replay_s": 1.0,
            },
            {
                "eid": "e2",
                "has_passive_periods": True,
                "rfm_s": np.nan,
                "spontaneous_s": 1.0,
                "task_replay_s": 1.0,
            },
            {
                "eid": "e3",
                "has_passive_periods": False,
                "rfm_s": np.nan,
                "spontaneous_s": np.nan,
                "task_replay_s": np.nan,
            },
        ]
    )
    insertions = pd.DataFrame(
        [
            {"pid": "p1", "eid": "e1"},
            {"pid": "p2", "eid": "e1"},
            {"pid": "p3", "eid": "e2"},
            {"pid": "p4", "eid": "e3"},
        ]
    )
    row = rfm_mapping_counts(passive, insertions).iloc[0]
    assert int(row["n_sessions_any_passive"]) == 2
    assert int(row["n_insertions_any_passive"]) == 3
    assert int(row["n_sessions_rfm_interval"]) == 1
    assert int(row["n_insertions_rfm_interval"]) == 2


def test_exclusion_reason_counts_partition() -> None:
    world = census_world()
    config = load_config(repo_root() / "configs" / "census.yaml")
    tables = build_census_tables(
        insertions=world["insertions"],
        dataset_index=world["dataset_index"],
        clusters=world["clusters"],
        trials=world["trials"],
        config=config,
        one=world["one"],
        download_quality=False,
    )
    reasons, acct = exclusion_reason_counts(
        tables["exclusions"],
        insertions=tables["insertions"],
        trials=tables["trials"],
        units=tables["units_by_region"],
        kept=tables["region_eligibility"],
    )
    assert not acct.empty
    assert acct["accounting_ok"].all()
    assert (acct["n_kept"] + acct["n_excluded"] == acct["n_input"]).all()
    ins_codes = set(reasons.loc[reasons["table"] == "insertions", "reason_code"])
    sess_codes = set(reasons.loc[reasons["table"] == "sessions", "reason_code"])
    assert "np24" in ins_codes
    assert "below_400_trials" in sess_codes
    assert "motor_definitions" in tables
    assert "exclusion_accounting" in tables


def test_trial_session_min_median() -> None:
    trials = pd.DataFrame({"eid": ["a", "b", "c"], "n_trials": [120, 450, 500]})
    row = trial_session_stats(trials).iloc[0]
    assert int(row["min_trials"]) == 120
    assert float(row["median_trials"]) == 450.0
    assert int(row["n_sessions"]) == 3


def test_write_report_definition_b_and_rfm_vs_review(tmp_path: Path) -> None:
    world = census_world()
    config = load_config(repo_root() / "configs" / "census.yaml")
    tables = build_census_tables(
        insertions=world["insertions"],
        dataset_index=world["dataset_index"],
        clusters=world["clusters"],
        trials=world["trials"],
        config=config,
        one=world["one"],
        download_quality=False,
    )
    write_tables(tables, tmp_path)
    path = write_report(tmp_path, config=config)
    text = path.read_text(encoding="utf-8")
    assert MOTOR_DEFINITION_A in text
    assert MOTOR_DEFINITION_B in text
    assert MOTOR_DEFINITION_C in text
    assert TOP30_SESSION_CUT in text
    assert "definition (a)" in text
    assert "definition (b)" in text
    bdef = tables["motor_definitions"].set_index("definition").loc["b"]
    assert f"sessions {int(bdef['n_sessions'])} − {REVIEW_MOTOR_SESSIONS}" in text
    assert f"mice {int(bdef['n_mice'])} − {REVIEW_MOTOR_MICE}" in text
    rfm_n = int(tables["rfm_mapping"].iloc[0]["n_insertions_rfm_interval"])
    any_n = int(tables["rfm_mapping"].iloc[0]["n_insertions_any_passive"])
    review_rfm = (
        "insertions whose passivePeriods table has an RFM interval "
        f"{rfm_n} − {REVIEW_MAPPING_INSERTIONS}"
    )
    assert review_rfm in text
    assert f"any passivePeriods table, which is {any_n}" in text
    assert "min trials per session=" in text
    assert "accounting_ok" in text


def test_second_write_report_on_closed_run_refused(tmp_path: Path) -> None:
    world = census_world()
    config = load_config(repo_root() / "configs" / "census.yaml")
    tables = build_census_tables(
        insertions=world["insertions"],
        dataset_index=world["dataset_index"],
        clusters=world["clusters"],
        trials=world["trials"],
        config=config,
        one=world["one"],
        download_quality=False,
    )
    ctx = begin_run(config, 12, results_root=tmp_path)
    write_tables(tables, ctx.directory)
    write_report(ctx.directory, config=config)
    dest = end_run(ctx)
    before = {
        p.relative_to(dest).as_posix(): p.read_bytes() for p in dest.rglob("*") if p.is_file()
    }
    with pytest.raises(FileExistsInRunError):
        write_report(dest, config=config)
    after = {p.relative_to(dest).as_posix(): p.read_bytes() for p in dest.rglob("*") if p.is_file()}
    assert after == before


def test_refresh_census_report_writes_amendment_files_only(tmp_path: Path) -> None:
    """Refresh against a synthetic run dir must not rewrite existing files."""
    world = census_world()
    config = load_config(repo_root() / "configs" / "census.yaml")
    tables = build_census_tables(
        insertions=world["insertions"],
        dataset_index=world["dataset_index"],
        clusters=world["clusters"],
        trials=world["trials"],
        config=config,
        one=world["one"],
        download_quality=False,
    )
    ctx = begin_run(config, 11, results_root=tmp_path)
    dest = ctx.directory
    write_tables(tables, dest)
    write_report(dest, config=config)
    end_run(ctx)
    before: dict[str, tuple[bytes, int]] = {}
    for path in dest.rglob("*"):
        if path.is_file():
            st = path.stat()
            before[path.relative_to(dest).as_posix()] = (path.read_bytes(), st.st_mtime_ns)
    spec = importlib.util.spec_from_file_location(
        "refresh_census_report",
        repo_root() / "scripts" / "refresh_census_report.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    written = mod.refresh_census_report(
        dest,
        config=config,
        root=repo_root(),
        record_tests=False,
        reason="synthetic refresh test",
    )
    assert written
    for rel, (data, mtime_ns) in before.items():
        path = dest / rel
        assert path.read_bytes() == data
        assert path.stat().st_mtime_ns == mtime_ns
    new_rels = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    added = [rel for rel in new_rels if rel not in before]
    assert added
    assert "amendments.jsonl" in added
    for rel in added:
        if rel == "amendments.jsonl":
            continue
        assert ".amendment." in Path(rel).name
    lines = (dest / "amendments.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["reason"] == "synthetic refresh test"
    assert len(rec["files_added"]) == len(added) - 1
    for entry in rec["files_added"]:
        assert isinstance(entry, dict)
        assert "path" in entry and "sha256" in entry
        assert ".amendment." in Path(entry["path"]).name
