from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lfpspk.io.legacy import (
    BASELINE_SAME_TRIAL,
    BASELINE_TRAIN_MEAN,
    INPUT_SOURCE_EXPLICIT,
    SOURCE_DEFAULT_SPIKES,
    SOURCE_JOB_TOKEN,
    build_saved_outputs_registry,
    canonicalize_input,
    legacy_root,
    load_behaviour,
    load_cohort_sessions,
    load_predictions,
    load_registry,
    registry_path,
    row_count_mismatch_reason,
    saved_output_tree,
    scores_field,
    sha256_file,
    verify_registry_files,
)

_OLD_REGISTRY_COLS = (
    "protocol",
    "input",
    "input_variant",
    "model",
    "config_id",
    "fold",
    "repeat",
    "mouse",
    "session",
    "path",
    "sha256",
    "n_trials",
)

_MIN_BINS = 13
_LFPFUSE_NHOLDOUT = {"LTO": 265, "LSO": 54, "LMO": 146}


def _real_legacy_available() -> bool:
    if os.environ.get("LFPSPK_LEGACY_ROOT") or os.environ.get("LFPSPK_REGISTRY"):
        return False
    return (
        registry_path().exists()
        and (legacy_root() / "ModelDataRightContra" / "trials.parquet").exists()
    )


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "legacy"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


@pytest.fixture()
def legacy_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("LFPSPK_LEGACY_ROOT", str(FIXTURES))
    dest = tmp_path / "saved_outputs.parquet"
    monkeypatch.setenv("LFPSPK_REGISTRY", str(dest))
    build_saved_outputs_registry(dest, root=FIXTURES)
    return dest


def test_canonicalize_input() -> None:
    assert canonicalize_input("spikes") == "spikes"
    assert canonicalize_input("lfp_nogamma") == "lfp"
    assert canonicalize_input("spike_lfp") == "fused"
    assert canonicalize_input("spike_lfp_nogamma") == "fused"
    assert canonicalize_input("electrode") == "electrode"


def test_registry_sha256_matches_files(legacy_env: Path) -> None:
    reg = load_registry(legacy_env)
    assert len(reg) >= 2
    for _, row in reg.iterrows():
        path = Path(str(row["path"]))
        assert path.exists()
        assert str(row["sha256"]) == _sha256(path) == sha256_file(path)
        n_csv = int(sum(1 for _ in path.open()) - 1)
        assert int(row["n_trials"]) == n_csv


def test_load_predictions_two_real_schema_files(legacy_env: Path) -> None:
    reg = load_registry(legacy_env)
    assert list(reg.columns)[: len(_OLD_REGISTRY_COLS)] == list(_OLD_REGISTRY_COLS)
    assert set(reg.columns) == set(_OLD_REGISTRY_COLS) | {
        "input_source",
        "input_source_field",
        "baseline_kind",
    }
    frames = []
    for _, row in reg.iterrows():
        df = load_predictions(
            str(row["protocol"]),
            str(row["input"]),
            str(row["model"]),
            str(row["config_id"]),
        )
        assert list(df.columns) == [
            "trial_id",
            "mouse",
            "session",
            "fold",
            "block",
            "y_true",
            "y_pred",
            "onset_true",
            "onset_pred",
        ]
        assert str(df["trial_id"].dtype) == "string"
        assert str(df["mouse"].dtype) == "string"
        assert str(df["session"].dtype) == "string"
        assert str(df["fold"].dtype) == "Int64"
        assert str(df["block"].dtype) == "string"
        assert df["onset_true"].dtype == np.float64
        assert df["onset_pred"].dtype == np.float64
        assert int(len(df)) == int(row["n_trials"])
        for y in df["y_true"]:
            assert isinstance(y, np.ndarray)
        frames.append(df)
    assert len(frames) >= 3
    neural = reg[~reg["model"].astype(str).isin(["mean", "ar"])]
    assert len(neural) >= 1
    nrow = neural.iloc[0]
    neural_df = load_predictions(
        str(nrow["protocol"]),
        str(nrow["input"]),
        str(nrow["model"]),
        str(nrow["config_id"]),
    )
    assert "onset_true" in neural_df.columns
    assert neural_df["onset_true"].notna().any()
    lso = reg[reg["protocol"].astype(str).str.upper() == "LSO"]
    if len(lso):
        sess = str(lso.iloc[0]["session"])
        assert "-" in sess and len(sess) > 8


def test_load_behaviour_and_cohort(legacy_env: Path) -> None:
    beh = load_behaviour()
    assert "eid" in beh.columns
    assert "trial_index" in beh.columns
    assert "mouse_id" in beh.columns
    sess = load_cohort_sessions()
    assert list(sess.columns) == ["eid", "pid", "subject", "lab"]
    assert sess["eid"].notna().all()
    assert sess["pid"].notna().all()
    assert set(sess["eid"]).issubset(set(beh["eid"].astype(str)))


@pytest.mark.skipif(not _real_legacy_available(), reason="full BehaviorRes registry not on disk")
def test_registry_all_sha256() -> None:
    result = verify_registry_files()
    print(
        f"registry sha256 ok={result['ok']} changed={result['changed']} "
        f"missing={result['missing']} n={result['n']}"
    )
    assert result["missing"] == 0
    assert result["changed"] == 0
    assert result["ok"] == int(result["n"])
    assert result["all_ok"]


@pytest.mark.skipif(not _real_legacy_available(), reason="full BehaviorRes registry not on disk")
def test_registry_row_counts() -> None:
    """LSO/LMO mismatches must carry a documented reason; unexplained fails.

    Expected mismatches (see docs/GAPS.md):
    - lfpfuse_single_fold: LFPFuse is one fold, not the full session/mouse.
    - lfp_idx_vs_eligible: LFP inputs keep only trials with LFP.
    - usable_idx_vs_n_bins: holdout uses finite y-bins (`usable_idx`), not parquet n_bins>=13.
    - direction_min_bins_1 / onset_min_bins_2: looser usable_idx than n_bins>=13 (n larger).
    - graph_cv: Graph jobs are not ExperimentsClean LSO/LMO folds.
    """
    beh = load_behaviour()
    eligible = beh[pd.to_numeric(beh["n_bins"], errors="coerce") >= _MIN_BINS]
    sess_n = eligible.groupby(eligible["eid"].astype(str)).size()
    mouse_n = eligible.groupby(eligible["mouse_id"].astype(str)).size()
    reg = load_registry()
    assert set(reg.loc[reg["input_variant"].astype(str) == "electrode", "input"].unique()) <= {
        "electrode"
    }
    n_proto = {k: 0 for k in ("LSO", "LMO", "LTO", "LFPFuse")}
    fuse_n = {k: set() for k in ("LTO", "LSO", "LMO")}
    unexplained: list[str] = []
    expected: dict[str, int] = {}
    lso_match = 0
    for _, row in reg.iterrows():
        proto = str(row["protocol"]).upper()
        n = int(row["n_trials"]) if pd.notna(row["n_trials"]) else -1
        path = Path(str(row["path"]))
        is_fuse = "LFPFuse" in path.parts
        if is_fuse and proto in fuse_n:
            n_proto["LFPFuse"] += 1
            fuse_n[proto].add(n)
            if n != _LFPFUSE_NHOLDOUT[proto]:
                unexplained.append(f"lfpfuse_size {path} n={n}")
        if proto == "LTO":
            n_proto["LTO"] += 1
            exp = scores_field(path, "n_holdout_trials")
            if exp is None or n != int(exp):
                unexplained.append(f"lto_vs_scores {path} n={n} exp={exp}")
            continue
        if proto not in {"LSO", "LMO"}:
            continue
        n_proto[proto] += 1
        if proto == "LSO":
            exp_n = int(sess_n.get(str(row["session"]), -1))
        else:
            exp_n = int(mouse_n.get(str(row["mouse"]), -1))
        obj = scores_field(path, "objective")
        reason = row_count_mismatch_reason(
            n_trials=n,
            expected=exp_n if exp_n >= 0 else -1,
            path=path,
            input_variant=str(row["input_variant"]),
            objective=None if obj is None else str(obj),
        )
        if reason is None:
            if proto == "LSO":
                lso_match += 1
            continue
        expected[reason] = expected.get(reason, 0) + 1
        if reason == "unexplained":
            unexplained.append(
                f"{proto} {row['input_variant']} {row['model']} n={n} exp={exp_n} {path}"
            )
    print("row-count expected mismatches:", expected, "n:", n_proto)
    print("LFPFuse n_trials by eval:", {k: sorted(v) for k, v in fuse_n.items()})
    print("LSO matches after full eid:", lso_match)
    assert not unexplained, unexplained[:20]
    assert lso_match > 0
    assert fuse_n["LTO"] == {265}
    assert fuse_n["LSO"] == {54}
    assert fuse_n["LMO"] == {146}


def _write_toy_job(
    root: Path,
    *,
    tree: str,
    job: str,
    eval_name: str,
    model: str,
    named_input: str | None,
) -> Path:
    dest = root / tree / "paw_speed" / "jobs" / job
    dest.mkdir(parents=True, exist_ok=True)
    if named_input is None:
        header = "eval,fold,fold_id,model,eid,trial_index"
        row = f"{eval_name},0,fold0,{model},aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee,1"
    else:
        header = "eval,fold,fold_id,model,input,eid,trial_index"
        row = f"{eval_name},0,fold0,{model},{named_input},aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee,1"
    (dest / "holdout_trials.csv").write_text(header + "\n" + row + "\n", encoding="utf-8")
    return dest / "holdout_trials.csv"


def test_toy_registry_input_source_and_baseline_kind(tmp_path: Path) -> None:
    _write_toy_job(
        tmp_path,
        tree="ExperimentsClean",
        job="1_LMO_0_mouse_mean_direction_none",
        eval_name="LMO",
        model="mean",
        named_input=None,
    )
    _write_toy_job(
        tmp_path,
        tree="LFPFuse",
        job="2_LSO_0_sess_transformer_spike_lfp",
        eval_name="LSO",
        model="hard_concat_probe_instant_transformer_spike_lfp",
        named_input="spike_lfp",
    )
    dest = tmp_path / "saved_outputs.parquet"
    reg = build_saved_outputs_registry(dest, root=tmp_path)
    assert len(reg) == 2
    by_job = {Path(str(p)).parent.name: row for p, row in zip(reg["path"], reg.itertuples())}
    default = by_job["1_LMO_0_mouse_mean_direction_none"]
    explicit = by_job["2_LSO_0_sess_transformer_spike_lfp"]
    assert default.input_source == SOURCE_DEFAULT_SPIKES
    assert default.input_source_field == ""
    assert default.input == "spikes"
    assert default.baseline_kind == BASELINE_TRAIN_MEAN
    assert explicit.input_source == INPUT_SOURCE_EXPLICIT
    assert explicit.input_source_field == "input"
    assert explicit.input == "fused"
    assert explicit.baseline_kind == ""


@pytest.mark.skipif(not _real_legacy_available(), reason="full BehaviorRes registry not on disk")
def test_registry_input_source_and_baseline_kind_counts() -> None:
    reg = load_registry()
    assert "input_source" in reg.columns
    assert "input_source_field" in reg.columns
    assert "baseline_kind" in reg.columns
    n_explicit = int((reg["input_source"] == INPUT_SOURCE_EXPLICIT).sum())
    n_default = int((reg["input_source"] == SOURCE_DEFAULT_SPIKES).sum())
    n_token = int((reg["input_source"] == SOURCE_JOB_TOKEN).sum())
    print("input_source", reg.groupby("input_source", dropna=False).size().to_dict())
    print(
        "input_source_field",
        reg.groupby("input_source_field", dropna=False).size().to_dict(),
    )
    print(
        "input x protocol",
        reg.groupby(["input", "protocol"], dropna=False).size().to_dict(),
    )
    trees = reg["path"].map(lambda p: saved_output_tree(Path(str(p))))
    print("tree", trees.value_counts(dropna=False).to_dict())
    print(
        "baseline_kind x protocol",
        reg.groupby(["baseline_kind", "protocol"], dropna=False).size().to_dict(),
    )
    assert n_explicit + n_default == int(len(reg))
    assert n_explicit == 1200
    assert n_default == 4403
    assert n_token == 0
    defaults = reg[reg["input_source"] == SOURCE_DEFAULT_SPIKES]
    assert set(defaults["input"].astype(str).unique()) <= {"spikes"}
    mean_n = int((reg["baseline_kind"] == BASELINE_TRAIN_MEAN).sum())
    ar_n = int((reg["baseline_kind"] == BASELINE_SAME_TRIAL).sum())
    assert mean_n == int((reg["model"].astype(str) == "mean").sum())
    assert ar_n == int((reg["model"].astype(str) == "ar").sum())


@pytest.mark.skipif(not _real_legacy_available(), reason="full BehaviorRes registry not on disk")
def test_registry_existing_columns_unchanged(tmp_path: Path) -> None:
    on_disk = load_registry()
    rebuilt = build_saved_outputs_registry(tmp_path / "saved_outputs.parquet")
    for col in _OLD_REGISTRY_COLS:
        assert col in rebuilt.columns
        assert on_disk[col].dtype == rebuilt[col].dtype
        pd.testing.assert_series_equal(on_disk[col], rebuilt[col], check_names=True)
    assert list(rebuilt.columns[: len(_OLD_REGISTRY_COLS)]) == list(_OLD_REGISTRY_COLS)


def _toy_registry_table(tmp_path: Path) -> tuple[pd.DataFrame, Path]:
    rows = []
    for i in range(3):
        path = tmp_path / f"holdout_{i}.csv"
        path.write_text(f"trial,{i}\n", encoding="utf-8")
        rows.append(
            {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    table = pd.DataFrame(rows)
    dest = tmp_path / "saved_outputs.parquet"
    table.to_parquet(dest, index=False)
    return table, dest


def _run_verify_registry_script(parquet: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    return subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "scripts" / "verify_registry_files.py"),
            "--registry",
            str(parquet),
        ],
        check=False,
        text=True,
        capture_output=True,
        env=env,
    )


def test_verify_registry_files_toy_ok_changed_missing(tmp_path: Path) -> None:
    table, parquet = _toy_registry_table(tmp_path)
    result = verify_registry_files(table)
    assert result["ok"] == 3
    assert result["changed"] == 0
    assert result["missing"] == 0
    assert result["all_ok"]
    proc = _run_verify_registry_script(parquet)
    assert proc.returncode == 0

    target = Path(str(table.loc[0, "path"]))
    original = target.read_bytes()
    target.write_bytes(original + b"!")
    changed = verify_registry_files(pd.read_parquet(parquet))
    assert changed["ok"] == 2
    assert changed["changed"] == 1
    assert changed["missing"] == 0
    assert not changed["all_ok"]
    proc = _run_verify_registry_script(parquet)
    assert proc.returncode != 0

    target.write_bytes(original)
    Path(str(table.loc[1, "path"])).unlink()
    missing = verify_registry_files(pd.read_parquet(parquet))
    assert missing["ok"] == 2
    assert missing["changed"] == 0
    assert missing["missing"] == 1
    assert not missing["all_ok"]
    proc = _run_verify_registry_script(parquet)
    assert proc.returncode != 0
