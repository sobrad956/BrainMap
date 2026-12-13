from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lfpspk.config import load_config, repo_root
from lfpspk.experiments.rg0 import fold_identity_of, pair_config_of, sticky_onset_s
from lfpspk.io.legacy_pins import write_legacy_pins
from lfpspk.provenance import begin_run, end_run, write_run_file


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _toy_pins(tmp_path: Path) -> tuple[Path, Path]:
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
    dest = tmp_path / "legacy_pins.json"
    write_legacy_pins(dest, root=root, targets=targets)
    return root, dest


def _toy_registry(tmp_path: Path) -> Path:
    files_dir = tmp_path / "saved"
    files_dir.mkdir()
    rows = []
    for i in range(3):
        path = files_dir / f"f{i}.bin"
        path.write_bytes(bytes([i, i, i, i]))
        rows.append({"path": str(path), "sha256": _sha256(path)})
    dest = tmp_path / "saved_outputs.parquet"
    pd.DataFrame(rows).to_parquet(dest, index=False)
    return dest


def _toy_legacy_map(tmp_path: Path) -> Path:
    config = load_config(repo_root() / "configs" / "legacy_map.yaml")
    ctx = begin_run(config, 77, results_root=tmp_path / "legacy_results")
    write_run_file(ctx.directory, "note.txt", "ok\n", reason="toy")
    return end_run(ctx)


def _run_rg0(
    tmp_path: Path,
    *,
    root: Path,
    pin: Path,
    registry: Path,
    legacy_map: Path,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root())
    env["LFPSPK_LEGACY_ROOT"] = str(root)
    env["LFPSPK_REGISTRY"] = str(registry)
    results = tmp_path / "rg0_results"
    return subprocess.run(
        [
            sys.executable,
            str(repo_root() / "scripts" / "run_rg0.py"),
            "--config",
            str(repo_root() / "configs" / "rg0.yaml"),
            "--seed",
            "0",
            "--results-root",
            str(results),
            "--legacy-map",
            str(legacy_map),
            "--pin",
            str(pin),
            "--pin-root",
            str(root),
            "--registry",
            str(registry),
        ],
        check=False,
        text=True,
        capture_output=True,
        env=env,
    )


def test_pair_config_strips_index_and_input() -> None:
    assert pair_config_of("12_attn_a1_transformer_lto_trace_mse_spike_lfp") == (
        "attn_a1_transformer_lto_trace_mse"
    )
    assert pair_config_of("3_attn_a1_gru_lmo_onset_mae") == "attn_a1_gru_lmo_onset_mae"


def test_fold_identity_handles_pandas_na() -> None:
    row = pd.Series({"protocol": "LMO", "mouse": pd.NA, "session": pd.NA, "fold": 3})
    assert fold_identity_of(row, fold_id="PL033") == "PL033"
    row2 = pd.Series({"protocol": "LSO", "mouse": pd.NA, "session": "abc-def", "fold": 1})
    assert fold_identity_of(row2) == "abc-def"


def test_sticky_onset_matches_two_bin_rule() -> None:
    y = np.zeros(10)
    y[4:6] = 200.0
    assert abs(sticky_onset_s(y, thr=150.0, sticky=2, binsize=0.02) - 0.08) < 1e-12
    y2 = np.zeros(10)
    y2[3] = 200.0
    assert np.isnan(sticky_onset_s(y2, thr=150.0, sticky=2, binsize=0.02))


def test_run_rg0_stops_on_changed_pin_or_registry(tmp_path: Path) -> None:
    root, pin = _toy_pins(tmp_path)
    registry = _toy_registry(tmp_path)
    legacy_map = _toy_legacy_map(tmp_path)

    proc = _run_rg0(tmp_path, root=root, pin=pin, registry=registry, legacy_map=legacy_map)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rg0_root = tmp_path / "rg0_results" / "rg0"
    runs = list(rg0_root.iterdir()) if rg0_root.is_dir() else []
    assert len(runs) == 1
    checks = json.loads((runs[0] / "input_checks.json").read_text(encoding="utf-8"))
    assert checks["all_ok"] is True

    before_pin = list(rg0_root.iterdir())
    (root / "lib" / "a.py").write_bytes((root / "lib" / "a.py").read_bytes() + b"#")
    proc = _run_rg0(tmp_path, root=root, pin=pin, registry=registry, legacy_map=legacy_map)
    assert proc.returncode != 0
    assert "CHANGED" in proc.stdout
    assert "lib/a.py" in proc.stdout
    assert list(rg0_root.iterdir()) == before_pin

    (root / "lib" / "a.py").write_text("SPIKE_REVISION = 'x'\n", encoding="utf-8")
    target = Path(pd.read_parquet(registry).iloc[0]["path"])
    target.write_bytes(target.read_bytes() + b"!")
    proc = _run_rg0(tmp_path, root=root, pin=pin, registry=registry, legacy_map=legacy_map)
    assert proc.returncode != 0
    assert "CHANGED" in proc.stdout
    assert list(rg0_root.iterdir()) == before_pin


def _write_holdout(
    job_dir: Path,
    *,
    trials: list[tuple[str, int, str]],
    y: list[np.ndarray],
    pred: list[np.ndarray],
    fold_id: str = "lto00",
    objective: str = "trace",
) -> Path:
    job_dir.mkdir(parents=True, exist_ok=True)
    eids = [t[0] for t in trials]
    tix = [t[1] for t in trials]
    mice = [t[2] for t in trials]
    pd.DataFrame(
        {
            "eid": eids,
            "trial_index": tix,
            "mouse_id": mice,
            "objective": objective,
            "fold_id": fold_id,
        }
    ).to_csv(job_dir / "holdout_trials.csv", index=False)
    np.savez(
        job_dir / "holdout_curves.npz",
        y=np.concatenate(y).astype(np.float32),
        pred=np.concatenate(pred).astype(np.float32),
        n_bins=np.array([int(a.size) for a in y], dtype=np.int32),
    )
    return job_dir / "holdout_trials.csv"


def _reg_row(
    path: Path,
    *,
    config_id: str,
    protocol: str = "LTO",
    input_variant: str = "spikes",
    model: str = "attn_a1_gru",
    fold: int = 0,
    session: str = "sessA",
    mouse: str = "mouseA",
) -> dict:
    from lfpspk.io.legacy import BASELINE_TRAIN_MEAN, canonicalize_input

    canon = "spikes" if input_variant == "spikes" else canonicalize_input(input_variant)
    kind = BASELINE_TRAIN_MEAN if model == "mean" else ""
    return {
        "protocol": protocol,
        "input": canon,
        "input_variant": input_variant,
        "model": model,
        "config_id": config_id,
        "fold": fold,
        "repeat": 0,
        "mouse": mouse,
        "session": session,
        "path": str(path),
        "n_trials": 2,
        "input_source": "csv",
        "baseline_kind": kind,
    }


def _toy_yp(n: int = 4, scale: float = 1.0, noise: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    y = np.arange(n, dtype=np.float64) * scale
    pred = y + noise
    return y, pred


def test_four_arm_duplicates_one_pair_and_dedupe_log(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import (
        dedupe_jobs,
        enrich_registry,
        iter_variant_pairs,
        numeric_prefix,
    )

    trials = [("sessA", 0, "mouseA"), ("sessA", 1, "mouseA")]
    y, pred = _toy_yp()
    rows = []
    specs = [
        (0, "spikes", "attn_a1_gru"),
        (100, "spikes", "attn_a1_gru"),
        (1, "lfp", "attn_a1_gru"),
        (101, "lfp", "attn_a1_gru"),
        (2, "spike_lfp", "attn_a1_gru"),
        (102, "spike_lfp", "attn_a1_gru"),
        (3, "spikes", "mean"),
        (103, "spikes", "mean"),
    ]
    for prefix, variant, model in specs:
        name = f"{prefix:03d}_LTO_5_lto00_{model}_trace_none"
        if variant == "lfp":
            name += "_lfp"
        elif variant == "spike_lfp":
            name += "_spike_lfp"
        csv = _write_holdout(tmp_path / name, trials=trials, y=[y, y], pred=[pred, pred])
        rows.append(_reg_row(csv, config_id=name, input_variant=variant, model=model))
    table = enrich_registry(pd.DataFrame(rows))
    kept, log = dedupe_jobs(table, {})
    assert len(log) == 4
    assert set(log["arm"]) == {"spikes", "lfp", "spike_lfp", "mean"}
    assert set(log["rule"]) == {"highest_numeric_prefix"}
    assert set(log["kept_prefix"]) == {100, 101, 102, 103}
    pairs = iter_variant_pairs(kept, "spikes", "spike_lfp")
    assert len(pairs) == 1
    assert numeric_prefix(str(pairs[0][0]["config_id"])) == 100
    assert numeric_prefix(str(pairs[0][1]["config_id"])) == 102


def test_duplicate_r2_1e_minus_8_accepted(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import dedupe_jobs, enrich_registry

    trials = [("sessA", 0, "mouseA")]
    y = np.linspace(0.0, 1.0, 40)
    pred_a = y.copy()
    pred_b = y.copy()
    pred_b[0] += 2e-4
    rows = []
    for prefix, pred in ((10, pred_a), (20, pred_b)):
        name = f"{prefix}_LTO_5_lto00_attn_a1_gru_trace_none"
        csv = _write_holdout(tmp_path / name, trials=trials, y=[y], pred=[pred])
        rows.append(_reg_row(csv, config_id=name))
    table = enrich_registry(pd.DataFrame(rows))
    kept, log = dedupe_jobs(table, {})
    assert len(kept) == 1
    assert len(log) == 1
    delta = float(log.iloc[0]["delta_fold_r2"])
    assert abs(delta) <= 5e-7


def test_duplicate_r2_1e_minus_3_raises(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import DuplicateJobsError, dedupe_jobs, enrich_registry

    trials = [("sessA", 0, "mouseA")]
    y = np.linspace(0, 1, 30)
    pred_a = y.copy()
    pred_b = np.zeros_like(y)
    rows = []
    for prefix, pred in ((10, pred_a), (20, pred_b)):
        name = f"{prefix}_LTO_5_lto00_attn_a1_gru_trace_none"
        csv = _write_holdout(tmp_path / name, trials=trials, y=[y], pred=[pred])
        rows.append(_reg_row(csv, config_id=name))
    table = enrich_registry(pd.DataFrame(rows))
    try:
        dedupe_jobs(table, {})
        raise AssertionError("expected DuplicateJobsError")
    except DuplicateJobsError as exc:
        msg = str(exc)
        assert "10_LTO_5_lto00_attn_a1_gru_trace_none" in msg
        assert "20_LTO_5_lto00_attn_a1_gru_trace_none" in msg


def test_three_jobs_under_one_key_raises(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import DuplicateJobsError, dedupe_jobs, enrich_registry

    trials = [("sessA", 0, "mouseA")]
    y, pred = _toy_yp()
    rows = []
    names = []
    for prefix in (1, 2, 3):
        name = f"{prefix}_LTO_5_lto00_attn_a1_gru_trace_none"
        names.append(name)
        csv = _write_holdout(tmp_path / name, trials=trials, y=[y], pred=[pred])
        rows.append(_reg_row(csv, config_id=name))
    table = enrich_registry(pd.DataFrame(rows))
    try:
        dedupe_jobs(table, {})
        raise AssertionError("expected DuplicateJobsError")
    except DuplicateJobsError as exc:
        msg = str(exc)
        for name in names:
            assert name in msg


def test_different_trial_ids_raise(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import DuplicateJobsError, dedupe_jobs, enrich_registry

    y, pred = _toy_yp()
    name_a = "10_LTO_5_lto00_attn_a1_gru_trace_none"
    name_b = "20_LTO_5_lto00_attn_a1_gru_trace_none"
    csv_a = _write_holdout(
        tmp_path / name_a, trials=[("sessA", 0, "mouseA")], y=[y], pred=[pred]
    )
    csv_b = _write_holdout(
        tmp_path / name_b, trials=[("sessA", 1, "mouseA")], y=[y], pred=[pred]
    )
    table = enrich_registry(
        pd.DataFrame(
            [_reg_row(csv_a, config_id=name_a), _reg_row(csv_b, config_id=name_b)]
        )
    )
    try:
        dedupe_jobs(table, {})
        raise AssertionError("expected DuplicateJobsError")
    except DuplicateJobsError as exc:
        assert name_a in str(exc) and name_b in str(exc)


def test_huber_move_listed_unpaired(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import enrich_registry, iter_variant_pairs, loss_variant_of

    y, pred = _toy_yp()
    name_h = "5_LTO_5_lto00_attn_a1_gru_trace_huber_move"
    name_f = "6_LTO_5_lto00_attn_a1_gru_trace_none_spike_lfp"
    csv_h = _write_holdout(
        tmp_path / name_h, trials=[("sessA", 0, "mouseA")], y=[y], pred=[pred]
    )
    csv_f = _write_holdout(
        tmp_path / name_f, trials=[("sessA", 0, "mouseA")], y=[y], pred=[pred]
    )
    table = enrich_registry(
        pd.DataFrame(
            [
                _reg_row(csv_h, config_id=name_h, input_variant="spikes"),
                _reg_row(csv_f, config_id=name_f, input_variant="spike_lfp"),
            ]
        )
    )
    assert loss_variant_of(name_h) == "huber_move"
    mse = table[table["loss_variant"] != "huber_move"]
    pairs = iter_variant_pairs(mse, "spikes", "spike_lfp")
    assert pairs == []


def test_shifted_lto_scored_on_intersection_and_cross_fold(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import (
        _intersect_score,
        cross_fold_matched_score,
        enrich_registry,
        load_pack_cached,
    )

    y, pred = _toy_yp(n=3)
    spike0 = _write_holdout(
        tmp_path / "10_LTO_5_lto00_attn_a1_gru_trace_none",
        trials=[("sessA", i, "mouseA") for i in (0, 1, 2)],
        y=[y, y, y],
        pred=[pred, pred, pred],
        fold_id="lto00",
    )
    fused0 = _write_holdout(
        tmp_path / "11_LTO_5_lto00_attn_a1_gru_trace_none_spike_lfp",
        trials=[("sessA", i, "mouseA") for i in (1, 2, 3)],
        y=[y, y, y],
        pred=[pred, pred, pred],
        fold_id="lto00",
    )
    spike1 = _write_holdout(
        tmp_path / "12_LTO_5_lto01_attn_a1_gru_trace_none",
        trials=[("sessA", i, "mouseA") for i in (3, 4)],
        y=[y, y],
        pred=[pred, pred],
        fold_id="lto01",
    )
    fused1 = _write_holdout(
        tmp_path / "13_LTO_5_lto01_attn_a1_gru_trace_none_spike_lfp",
        trials=[("sessA", i, "mouseA") for i in (4, 5)],
        y=[y, y],
        pred=[pred, pred],
        fold_id="lto01",
    )
    cache: dict = {}
    scored = _intersect_score(
        load_pack_cached(str(spike0), cache), load_pack_cached(str(fused0), cache)
    )
    assert scored["n_trials"] == 2
    assert set(scored["ids"]) == {"sessA:1", "sessA:2"}
    table = enrich_registry(
        pd.DataFrame(
            [
                _reg_row(spike0, config_id=spike0.parent.name, fold=0),
                _reg_row(
                    fused0,
                    config_id=fused0.parent.name,
                    input_variant="spike_lfp",
                    fold=0,
                ),
                _reg_row(spike1, config_id=spike1.parent.name, fold=1),
                _reg_row(
                    fused1,
                    config_id=fused1.parent.name,
                    input_variant="spike_lfp",
                    fold=1,
                ),
            ]
        )
    )
    spikes = table[table["input_variant"] == "spikes"]
    fused = table[table["input_variant"] == "spike_lfp"]
    xf = cross_fold_matched_score(spikes, fused, cache)
    assert xf["n_trials"] == 4
    assert xf["n_spike_union"] == 5
    assert xf["n_fused_union"] == 5


def test_consistency_audit_toy_run_review_counts_wording(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import consistency_audit_unit_counts_block

    text = consistency_audit_unit_counts_block(0, 0)
    for token in ("31,344", "62,857", "67,160"):
        assert token in text
    assert "taken over from the review" in text
    root, pin = _toy_pins(tmp_path)
    registry = _toy_registry(tmp_path)
    legacy_map = _toy_legacy_map(tmp_path)
    proc = _run_rg0(tmp_path, root=root, pin=pin, registry=registry, legacy_map=legacy_map)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rg0_root = tmp_path / "rg0_results" / "rg0"
    runs = list(rg0_root.iterdir())
    audit = (runs[0] / "consistency_audit.md").read_text(encoding="utf-8")
    for token in ("31,344", "62,857", "67,160", "31344", "62857", "67160"):
        if token in audit:
            assert "taken over from the review" in audit


def _ec_holdout(tmp_path: Path, name: str, **kwargs):
    return _write_holdout(tmp_path / "ExperimentsClean" / name, **kwargs)


def test_fig5_fold_level_one_spike_job_per_fold(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import enrich_registry, fig5_fold_level_table

    y, pred = _toy_yp(n=8)
    rows = []
    # fold lto00: mse trace spike + three other spike jobs, fused, template, lfp, spike_lfp
    specs = [
        ("10_LTO_0_lto00_attn_a1_gru_trace_mse", "spikes", "attn_a1_gru", "trace"),
        ("11_LTO_0_lto00_attn_a1_gru_trace_huber_move", "spikes", "attn_a1_gru", "trace"),
        ("12_LTO_0_lto00_attn_a1_gru_mixed_mse", "spikes", "attn_a1_gru", "mixed"),
        ("13_LTO_0_lto00_attn_a1_gru_onset_mse", "spikes", "attn_a1_gru", "onset"),
        ("14_LTO_0_lto00_attn_a1_gru_trace_mse_spike_lfp", "spike_lfp", "attn_a1_gru", "trace"),
        ("15_LTO_0_lto00_attn_a1_gru_trace_mse_lfp", "lfp", "attn_a1_gru", "trace"),
        ("16_LTO_0_lto00_mean_trace_none", "spikes", "mean", "trace"),
    ]
    trials = [("sessA", 0, "mouseA"), ("sessA", 1, "mouseA")]
    for name, variant, model, obj in specs:
        csv = _ec_holdout(
            tmp_path,
            name,
            trials=trials,
            y=[y, y],
            pred=[pred, pred],
            fold_id="lto00",
            objective=obj,
        )
        rows.append(
            _reg_row(csv, config_id=name, input_variant=variant, model=model, fold=0)
        )
    # fold lto01: lfp and spike_lfp only
    for name, variant in (
        ("20_LTO_1_lto01_attn_a1_gru_trace_mse_lfp", "lfp"),
        ("21_LTO_1_lto01_attn_a1_gru_trace_mse_spike_lfp", "spike_lfp"),
    ):
        csv = _ec_holdout(
            tmp_path,
            name,
            trials=trials,
            y=[y, y],
            pred=[pred, pred],
            fold_id="lto01",
            objective="trace",
        )
        rows.append(_reg_row(csv, config_id=name, input_variant=variant, fold=1))
    table = enrich_registry(pd.DataFrame(rows))
    cache: dict = {}
    out = fig5_fold_level_table(table, cache)
    spike = out[(out["decoder"] == "attn_a1_gru") & (out["input"] == "spikes")]
    assert len(spike) == 1
    assert int(spike.iloc[0]["n_folds"]) == 1
    tmpl = out[(out["decoder"] == "mean") & (out["input"] == "mean")]
    assert len(tmpl) == 1
    assert int(tmpl.iloc[0]["n_folds"]) == 1
    lfp = out[(out["decoder"] == "attn_a1_gru") & (out["input"] == "lfp")]
    fused = out[(out["decoder"] == "attn_a1_gru") & (out["input"] == "spike_lfp")]
    assert int(lfp.iloc[0]["n_folds"]) == 2
    assert int(fused.iloc[0]["n_folds"]) == 2


def test_pair_scored_on_common_bins_not_trial_ids_alone(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import (
        _intersect_score,
        enrich_registry,
        fold_concat_r2,
        load_pack_cached,
        pair_bin_columns,
    )

    y_long = np.arange(5, dtype=np.float64)
    pred_s = y_long + 1.0
    y_short = y_long[:3]
    pred_f = y_short + 0.5
    y_b = np.array([10.0, 11.0])
    pred_b = y_b + 1.0
    pred_fb = y_b + 0.5
    trials = [("sessA", 0, "mouseA"), ("sessA", 1, "mouseA")]
    spike = _ec_holdout(
        tmp_path,
        "10_LTO_0_lto00_attn_a1_gru_trace_mse",
        trials=trials,
        y=[y_long, y_b],
        pred=[pred_s, pred_b],
        objective="trace",
    )
    fused = _ec_holdout(
        tmp_path,
        "11_LTO_0_lto00_attn_a1_gru_trace_mse_spike_lfp",
        trials=trials,
        y=[y_short, y_b],
        pred=[pred_f, pred_fb],
        objective="trace",
    )
    tmpl = _ec_holdout(
        tmp_path,
        "12_LTO_0_lto00_mean_trace_none",
        trials=trials,
        y=[y_long, y_b],
        pred=[np.zeros(5), np.zeros(2)],
        objective="trace",
    )
    cache: dict = {}
    sa = load_pack_cached(str(spike), cache)
    sb = load_pack_cached(str(fused), cache)
    sm = load_pack_cached(str(tmpl), cache)
    r2_s = fold_concat_r2(sa)
    r2_f = fold_concat_r2(sb)
    scored = _intersect_score(sa, sb, template=sm)
    common_y = np.concatenate([y_long[:3], y_b])
    ybar = float(common_y.mean())
    sst = float(np.sum((common_y - ybar) ** 2))
    sse_a = float(np.sum((common_y - np.concatenate([pred_s[:3], pred_b])) ** 2))
    sse_b = float(np.sum((common_y - np.concatenate([pred_f, pred_fb])) ** 2))
    assert scored["n_bins_common"] == 5
    assert scored["n_trials_bins_differ"] == 1
    tot_a = sum(t["sse_a"] for t in scored["trials"])
    tot_b = sum(t["sse_b"] for t in scored["trials"])
    tot_sst = sum(t["sst"] for t in scored["trials"])
    tot_t = sum(t["sse_tmpl"] for t in scored["trials"])
    assert abs(tot_a - sse_a) < 1e-9
    assert abs(tot_b - sse_b) < 1e-9
    assert abs(tot_sst - sst) < 1e-9
    sse_t = float(np.sum((common_y - np.concatenate([np.zeros(3), np.zeros(2)])) ** 2))
    assert abs(tot_t - sse_t) < 1e-9
    ids_only_y = np.concatenate([y_long, y_b])
    ids_ybar = float(ids_only_y.mean())
    ids_sst = float(np.sum((ids_only_y - ids_ybar) ** 2))
    assert abs(tot_sst - ids_sst) > 1e-6
    assert abs(fold_concat_r2(sa) - r2_s) < 1e-15
    assert abs(fold_concat_r2(sb) - r2_f) < 1e-15
    cols = pair_bin_columns(sa, sb, sm)
    assert cols["n_bins_common"] == 5
    assert cols["n_trials_bins_differ"] == 1
    assert cols["n_bins_spike"] == 7
    assert cols["n_bins_fused"] == 5
    assert cols["n_bins_template"] == 7
    enrich_registry(
        pd.DataFrame(
            [
                _reg_row(spike, config_id=spike.parent.name),
                _reg_row(fused, config_id=fused.parent.name, input_variant="spike_lfp"),
                _reg_row(tmpl, config_id=tmpl.parent.name, model="mean"),
            ]
        )
    )


def test_cross_fold_uses_kept_mse_only_and_duplicate_raises(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import (
        DuplicateJobsError,
        cross_fold_matched_from_table,
        enrich_registry,
        load_pack_cached,
        sse_sst,
    )

    y, pred_s = _toy_yp(n=4, noise=0.0)
    pred_f = y + 0.5
    trials01 = [("sessA", 0, "mouseA"), ("sessA", 1, "mouseA")]
    spike_kept = _ec_holdout(
        tmp_path,
        "10_LTO_0_lto00_attn_a1_gru_trace_mse",
        trials=trials01,
        y=[y, y],
        pred=[pred_s, pred_s],
        fold_id="lto00",
        objective="trace",
    )
    fused_kept = _ec_holdout(
        tmp_path,
        "11_LTO_0_lto00_attn_a1_gru_trace_mse_spike_lfp",
        trials=trials01,
        y=[y, y],
        pred=[pred_f, pred_f],
        fold_id="lto00",
        objective="trace",
    )
    extra = _ec_holdout(
        tmp_path,
        "12_LTO_1_lto01_attn_a1_gru_mixed_mse",
        trials=[("sessA", 0, "mouseA")],
        y=[y],
        pred=[np.zeros(4)],
        fold_id="lto01",
        objective="mixed",
    )
    table = enrich_registry(
        pd.DataFrame(
            [
                _reg_row(spike_kept, config_id=spike_kept.parent.name, fold=0),
                _reg_row(
                    fused_kept,
                    config_id=fused_kept.parent.name,
                    input_variant="spike_lfp",
                    fold=0,
                ),
                _reg_row(extra, config_id=extra.parent.name, fold=1),
            ]
        )
    )
    cache: dict = {}
    xf = cross_fold_matched_from_table(table, cache)
    gru = xf["blocks"][0]
    assert gru["n_spike_union"] == 2
    assert gru["n_fused_union"] == 2
    assert gru["n_trials"] == 2
    sa = load_pack_cached(str(spike_kept), cache)
    sb = load_pack_cached(str(fused_kept), cache)
    y_all = np.concatenate([y, y])
    ybar = float(y_all.mean())
    sse_s, sst, _, _ = sse_sst(y_all, np.concatenate([pred_s, pred_s]), ybar=ybar)
    sse_f, _, _, _ = sse_sst(y_all, np.concatenate([pred_f, pred_f]), ybar=ybar)
    want = (sse_s - sse_f) / sst
    assert abs(gru["pooled_ratio"] - want) < 1e-9
    dup = _ec_holdout(
        tmp_path,
        "13_LTO_2_lto02_attn_a1_gru_trace_mse",
        trials=[("sessA", 0, "mouseA")],
        y=[y],
        pred=[pred_s],
        fold_id="lto02",
        objective="trace",
    )
    table2 = enrich_registry(
        pd.DataFrame(
            [
                _reg_row(spike_kept, config_id=spike_kept.parent.name, fold=0),
                _reg_row(
                    fused_kept,
                    config_id=fused_kept.parent.name,
                    input_variant="spike_lfp",
                    fold=0,
                ),
                _reg_row(dup, config_id=dup.parent.name, fold=2),
            ]
        )
    )
    try:
        cross_fold_matched_from_table(table2, {})
        raise AssertionError("expected DuplicateJobsError")
    except DuplicateJobsError as exc:
        msg = str(exc)
        assert spike_kept.parent.name in msg
        assert dup.parent.name in msg


def test_delayed_agreement_lto_union_spike_and_fused(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import (
        enrich_registry,
        gru_lto_holdout_union_ids,
    )
    from lfpspk.stats.mouse_level import delayed_agreement_2x2

    y, pred = _toy_yp()
    spike = _ec_holdout(
        tmp_path,
        "10_LTO_0_lto00_attn_a1_gru_trace_mse",
        trials=[("sessA", 0, "mouseA"), ("sessA", 1, "mouseA")],
        y=[y, y],
        pred=[pred, pred],
        fold_id="lto00",
    )
    fused = _ec_holdout(
        tmp_path,
        "11_LTO_0_lto00_attn_a1_gru_trace_mse_spike_lfp",
        trials=[("sessA", 1, "mouseA"), ("sessA", 2, "mouseA")],
        y=[y, y],
        pred=[pred, pred],
        fold_id="lto00",
    )
    table = enrich_registry(
        pd.DataFrame(
            [
                _reg_row(spike, config_id=spike.parent.name),
                _reg_row(fused, config_id=fused.parent.name, input_variant="spike_lfp"),
            ]
        )
    )
    ids = gru_lto_holdout_union_ids(table, {})
    assert ids == {"sessA:0", "sessA:1", "sessA:2"}
    paw = {"sessA:0"}
    fm = {"sessA:1"}
    out = delayed_agreement_2x2(sorted(ids), paw, fm, population="lto_holdout_union")
    assert int(out["n"].sum()) == 3
    assert int(out["n_pop"].iloc[0]) == 3
    assert int(out["population_size"].iloc[0]) == 3
    counts = dict(zip(out["cell"], out["n"], strict=True))
    assert counts["paw_only"] == 1
    assert counts["first_movement_only"] == 1
    assert counts["neither"] == 1
    assert counts["both"] == 0


def test_selection_audit_lfpfuse_and_ec_minmax(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import enrich_registry, selection_audit_lto, sse_sst

    y = np.arange(6, dtype=np.float64)
    pred_s = y + 1.0
    pred_f = y + 0.25
    trials_own = [("sessA", i, "mouseA") for i in range(3)]
    trials_shared = [("sessA", i, "mouseA") for i in (0, 1)]
    rows = []
    for cfg, prefix in (("hard_private", "0"), ("hard_concat", "5")):
        sp = _write_holdout(
            tmp_path / "LFPFuse" / f"{prefix}_{cfg}_atlas_instant_transformer_spikes",
            trials=trials_own,
            y=[y, y, y],
            pred=[pred_s, pred_s, pred_s],
            fold_id="lto05",
            objective="trace",
        )
        fu = _write_holdout(
            tmp_path / "LFPFuse" / f"{prefix}_{cfg}_atlas_instant_transformer_spike_lfp",
            trials=trials_own,
            y=[y, y, y],
            pred=[pred_f, pred_f, pred_f],
            fold_id="lto05",
            objective="trace",
        )
        rows.append(_reg_row(sp, config_id=sp.parent.name, fold=5))
        rows.append(
            _reg_row(fu, config_id=fu.parent.name, input_variant="spike_lfp", fold=5)
        )
    ec_spike = _ec_holdout(
        tmp_path,
        "100_LTO_5_lto05_attn_a1_gru_trace_mse",
        trials=trials_shared,
        y=[y, y],
        pred=[pred_s, pred_s],
        fold_id="lto05",
        objective="trace",
    )
    ec_fused = _ec_holdout(
        tmp_path,
        "101_LTO_5_lto05_attn_a1_gru_trace_mse_spike_lfp",
        trials=trials_shared,
        y=[y, y],
        pred=[pred_f, pred_f],
        fold_id="lto05",
        objective="trace",
    )
    # second EC block for min/max
    ec_spike0 = _ec_holdout(
        tmp_path,
        "102_LTO_0_lto00_attn_a1_gru_trace_mse",
        trials=trials_shared,
        y=[y, y],
        pred=[pred_s, pred_s],
        fold_id="lto00",
        objective="trace",
    )
    pred_f2 = y + 2.0
    ec_fused0 = _ec_holdout(
        tmp_path,
        "103_LTO_0_lto00_attn_a1_gru_trace_mse_spike_lfp",
        trials=trials_shared,
        y=[y, y],
        pred=[pred_f2, pred_f2],
        fold_id="lto00",
        objective="trace",
    )
    rows.extend(
        [
            _reg_row(ec_spike, config_id=ec_spike.parent.name, fold=5),
            _reg_row(
                ec_fused,
                config_id=ec_fused.parent.name,
                input_variant="spike_lfp",
                fold=5,
            ),
            _reg_row(ec_spike0, config_id=ec_spike0.parent.name, fold=0),
            _reg_row(
                ec_fused0,
                config_id=ec_fused0.parent.name,
                input_variant="spike_lfp",
                fold=0,
            ),
        ]
    )
    table = enrich_registry(pd.DataFrame(rows))
    audit = selection_audit_lto(table, {})
    enc = audit[audit["fusion_type"] == "encoded_fusion"]
    cfgs = enc[enc["configuration"].isin(["hard_private", "hard_concat"])]
    assert set(cfgs["configuration"]) == {"hard_private", "hard_concat"}
    hp = cfgs[cfgs["configuration"] == "hard_private"].iloc[0]
    assert bool(hp["review_selected"]) is True
    hc = cfgs[cfgs["configuration"] == "hard_concat"].iloc[0]
    assert bool(hc["review_selected"]) is False
    y_own = np.concatenate([y, y, y])
    ybar = float(y_own.mean())
    sse_s, sst, _, _ = sse_sst(y_own, np.concatenate([pred_s, pred_s, pred_s]), ybar=ybar)
    sse_f, _, _, _ = sse_sst(y_own, np.concatenate([pred_f, pred_f, pred_f]), ybar=ybar)
    own = (sse_s - sse_f) / sst
    assert abs(float(hp["gain_own"]) - own) < 1e-9
    y_sh = np.concatenate([y, y])
    ybar_s = float(y_sh.mean())
    sse_ss, sst_s, _, _ = sse_sst(y_sh, np.concatenate([pred_s, pred_s]), ybar=ybar_s)
    sse_fs, _, _, _ = sse_sst(y_sh, np.concatenate([pred_f, pred_f]), ybar=ybar_s)
    shared = (sse_ss - sse_fs) / sst_s
    assert abs(float(hp["gain_shared"]) - shared) < 1e-9
    assert "encoded_fusion_summary_own" in set(enc["variant"].astype(str))
    ec_rows = audit[audit["fusion_type"] == "naive_fusion"]
    assert "minimum" in ec_rows.columns
    assert "maximum" in ec_rows.columns
    summary = ec_rows[ec_rows["gain_mean"].notna()].iloc[0]
    assert np.isfinite(summary["minimum"])
    assert np.isfinite(summary["maximum"])
    assert float(summary["minimum"]) <= float(summary["maximum"])


B16_CHECK_COLS = {
    "pair_key",
    "job_a",
    "job_b",
    "limit",
    "blocking",
    "passed",
    "scored",
    "reason",
    "n_keys",
    "n_y_finite_mismatch",
    "n_finite_y_nonfinite_pred",
    "n_y_true_differ",
    "max_abs_y_true",
    "r2_a_own",
    "r2_a_other",
    "abs_change_r2_a",
    "r2_b_own",
    "r2_b_other",
    "abs_change_r2_b",
    "skill_convention",
    "skill_y_spike",
    "skill_y_other",
    "max_abs_skill_change",
}


def _jobs_registry(tmp_path: Path, rows: list[dict]) -> Path:
    recs = []
    for row in rows:
        recs.append({**row, "sha256": _sha256(Path(row["path"]))})
    dest = tmp_path / "saved_outputs.parquet"
    pd.DataFrame(recs).to_parquet(dest, index=False)
    return dest


def _run_jobs(tmp_path: Path, rows: list[dict]) -> subprocess.CompletedProcess[str]:
    root, pin = _toy_pins(tmp_path)
    legacy_map = _toy_legacy_map(tmp_path)
    registry = _jobs_registry(tmp_path, rows)
    return _run_rg0(
        tmp_path, root=root, pin=pin, registry=registry, legacy_map=legacy_map
    )


def _rg0_runs(tmp_path: Path) -> list[Path]:
    root = tmp_path / "rg0_results" / "rg0"
    if not root.is_dir():
        return []
    return sorted(root.iterdir())


def _yp_pack(trials: list[tuple[str, int, str]], y: list[np.ndarray], pred: list[np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trial_id": [f"{eid}:{tix}" for eid, tix, _ in trials],
            "mouse": [m for _, _, m in trials],
            "session": [eid for eid, _, _ in trials],
            "y_true": y,
            "y_pred": pred,
        }
    )


def test_target_check_1e_minus_4_at_8000_passes(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import TARGET_EFFECT_TOL, score_target_pair

    trials = [("sessA", i, "mouseA") for i in range(3)]
    y = np.array([8000.0, 8125.5, 7900.25, 8050.0], dtype=np.float64)
    y_f = y.copy()
    y_f[1] += 1e-4
    pred = y + 12.0
    scored = score_target_pair(
        _yp_pack(trials, [y, y, y], [pred, pred, pred]),
        _yp_pack(trials, [y_f, y_f, y_f], [pred, pred, pred]),
    )
    assert abs(float(scored["max_abs_y_true"]) - 1e-4) < 1e-12
    assert float(scored["max_abs_change"]) < TARGET_EFFECT_TOL
    assert float(scored["abs_change_r2_a"]) < TARGET_EFFECT_TOL
    assert bool(scored["passed"])

    spike = _ec_holdout(
        tmp_path,
        "10_LTO_0_lto00_attn_a1_gru_trace_mse",
        trials=trials,
        y=[y, y, y],
        pred=[pred, pred, pred],
    )
    fused = _ec_holdout(
        tmp_path,
        "11_LTO_0_lto00_attn_a1_gru_trace_mse_spike_lfp",
        trials=trials,
        y=[y_f, y_f, y_f],
        pred=[pred, pred, pred],
    )
    tmpl = _ec_holdout(
        tmp_path,
        "12_LTO_0_lto00_mean_trace_none",
        trials=trials,
        y=[y, y, y],
        pred=[np.full_like(y, y.mean()), np.full_like(y, y.mean()), np.full_like(y, y.mean())],
        objective="trace",
    )
    proc = _run_jobs(
        tmp_path,
        [
            _reg_row(spike, config_id=spike.parent.name),
            _reg_row(fused, config_id=fused.parent.name, input_variant="spike_lfp"),
            _reg_row(tmpl, config_id=tmpl.parent.name, model="mean"),
        ],
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    runs = _rg0_runs(tmp_path)
    assert len(runs) == 1
    checks = pd.read_csv(runs[0] / "pair_checks.csv")
    fused_row = checks[checks["arm_pair"] == "spike_vs_spike_lfp"].iloc[0]
    assert bool(fused_row["passed"])
    assert bool(fused_row["blocking"])
    assert bool(fused_row["scored"])
    assert _reason_of(fused_row.get("reason")) == ""
    assert float(fused_row["max_abs_change"]) < TARGET_EFFECT_TOL
    pairs = pd.read_csv(runs[0] / "pairs.csv")
    for col in (
        "n_finite_dropped_spike",
        "n_finite_dropped_fused",
        "n_finite_dropped_template",
    ):
        assert col in pairs.columns
        assert int(pairs.iloc[0][col]) == 0


def test_target_check_shifted_bin_stops_before_run_dir(tmp_path: Path) -> None:
    trials = [("sessA", 0, "mouseA"), ("sessA", 1, "mouseA")]
    y = np.arange(6, dtype=np.float64) + 10.0
    y_shift = np.concatenate([[y[0]], y[:-1]])
    pred = y + 0.5
    spike = _ec_holdout(
        tmp_path,
        "10_LTO_0_lto00_attn_a1_gru_trace_mse",
        trials=trials,
        y=[y, y],
        pred=[pred, pred],
    )
    fused = _ec_holdout(
        tmp_path,
        "11_LTO_0_lto00_attn_a1_gru_trace_mse_spike_lfp",
        trials=trials,
        y=[y_shift, y],
        pred=[pred, pred],
    )
    proc = _run_jobs(
        tmp_path,
        [
            _reg_row(spike, config_id=spike.parent.name),
            _reg_row(fused, config_id=fused.parent.name, input_variant="spike_lfp"),
        ],
    )
    assert proc.returncode != 0
    assert "TARGET_CHECK_FAILED" in proc.stdout
    assert spike.parent.name in proc.stdout or "spike_vs_spike_lfp" in proc.stdout
    assert "max_abs_change" in proc.stdout
    assert _rg0_runs(tmp_path) == []


def test_target_check_finite_mismatch_and_nan_pred_fail(tmp_path: Path) -> None:
    trials = [("sessA", 0, "mouseA")]
    y = np.array([1.0, 2.0, 3.0, 4.0])
    pred = y + 0.1
    y_nan = y.copy()
    y_nan[1] = np.nan
    spike = _ec_holdout(
        tmp_path,
        "10_LTO_0_lto00_attn_a1_gru_trace_mse",
        trials=trials,
        y=[y],
        pred=[pred],
    )
    fused = _ec_holdout(
        tmp_path,
        "11_LTO_0_lto00_attn_a1_gru_trace_mse_spike_lfp",
        trials=trials,
        y=[y_nan],
        pred=[pred],
    )
    proc = _run_jobs(
        tmp_path,
        [
            _reg_row(spike, config_id=spike.parent.name),
            _reg_row(fused, config_id=fused.parent.name, input_variant="spike_lfp"),
        ],
    )
    assert proc.returncode != 0
    assert "n_y_finite_mismatch=1" in proc.stdout
    assert _rg0_runs(tmp_path) == []

    tmp2 = tmp_path / "nan_pred"
    tmp2.mkdir()
    pred_nan = pred.copy()
    pred_nan[2] = np.nan
    spike2 = _ec_holdout(
        tmp2,
        "10_LTO_0_lto00_attn_a1_gru_trace_mse",
        trials=trials,
        y=[y],
        pred=[pred],
    )
    fused2 = _ec_holdout(
        tmp2,
        "11_LTO_0_lto00_attn_a1_gru_trace_mse_spike_lfp",
        trials=trials,
        y=[y],
        pred=[pred_nan],
    )
    proc2 = _run_jobs(
        tmp2,
        [
            _reg_row(spike2, config_id=spike2.parent.name),
            _reg_row(fused2, config_id=fused2.parent.name, input_variant="spike_lfp"),
        ],
    )
    assert proc2.returncode != 0
    assert "n_finite_y_nonfinite_pred=1" in proc2.stdout
    rg2 = tmp2 / "rg0_results" / "rg0"
    assert (not rg2.is_dir()) or list(rg2.iterdir()) == []


def test_template_nan_y_finite_pred_scored_on_neural_keys(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import _intersect_score, _trial_yp, load_pack_cached, sse_sst

    y = np.array([1.0, np.nan, 3.0, 4.0])
    pred_s = np.array([1.2, np.nan, 2.7, 4.1])
    pred_t = np.array([0.5, 99.0, 0.4, 0.3])
    trials = [("sessA", 0, "mouseA")]
    spike = _ec_holdout(
        tmp_path,
        "10_LTO_0_lto00_attn_a1_gru_trace_mse",
        trials=trials,
        y=[y],
        pred=[pred_s],
    )
    fused = _ec_holdout(
        tmp_path,
        "11_LTO_0_lto00_attn_a1_gru_trace_mse_spike_lfp",
        trials=trials,
        y=[y],
        pred=[pred_s],
    )
    tmpl = _ec_holdout(
        tmp_path,
        "12_LTO_0_lto00_mean_trace_none",
        trials=trials,
        y=[y],
        pred=[pred_t],
        objective="trace",
    )
    cache: dict = {}
    sa = load_pack_cached(str(spike), cache)
    sb = load_pack_cached(str(fused), cache)
    sm = load_pack_cached(str(tmpl), cache)
    scored = _intersect_score(sa, sb, template=sm)
    ya, pa = _trial_yp(sa.iloc[0])
    yt, pt = _trial_yp(sm.iloc[0])
    mask = np.isfinite(ya) & np.isfinite(pa)
    ybar = float(ya[mask].mean())
    sse_s, sst, _, _ = sse_sst(ya, pa, ybar=ybar)
    sse_t, _, _, _ = sse_sst(yt, pt, ybar=ybar)
    tot_s = sum(t["sse_a"] for t in scored["trials"])
    tot_t = sum(t["sse_tmpl"] for t in scored["trials"])
    tot_sst = sum(t["sst"] for t in scored["trials"])
    assert abs(tot_s - sse_s) < 1e-12
    assert abs(tot_t - sse_t) < 1e-12
    assert abs(tot_sst - sst) < 1e-12
    skill = (sse_t - sse_s) / sst
    got = (tot_t - tot_s) / tot_sst
    assert abs(got - skill) < 1e-12
    assert not np.isfinite(ya[1])
    assert np.isfinite(pt[1])


def test_finite_dropped_trailing_nan_versus_finite_bin(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import (
        _intersect_score,
        _trial_yp,
        finite_dropped_columns,
        load_pack_cached,
        sse_sst,
    )

    trials = [("sessA", 0, "mouseA")]
    y_long_nan = np.array([1.0, 2.0, np.nan])
    p_long_nan = np.array([1.1, 2.1, np.nan])
    y_short = np.array([1.0, 2.0])
    p_short = np.array([1.1, 2.1])
    spike = _ec_holdout(
        tmp_path,
        "10_LTO_0_lto00_attn_a1_gru_trace_mse",
        trials=trials,
        y=[y_long_nan],
        pred=[p_long_nan],
    )
    fused = _ec_holdout(
        tmp_path,
        "11_LTO_0_lto00_attn_a1_gru_trace_mse_spike_lfp",
        trials=trials,
        y=[y_short],
        pred=[p_short],
    )
    tmpl = _ec_holdout(
        tmp_path,
        "12_LTO_0_lto00_mean_trace_none",
        trials=trials,
        y=[y_long_nan],
        pred=[np.zeros(3)],
        objective="trace",
    )
    cache: dict = {}
    sa = load_pack_cached(str(spike), cache)
    sb = load_pack_cached(str(fused), cache)
    sm = load_pack_cached(str(tmpl), cache)
    dropped = finite_dropped_columns(sa, sb, sm)
    assert dropped["n_finite_dropped_spike"] == 0
    assert dropped["n_finite_dropped_fused"] == 0
    assert dropped["n_finite_dropped_template"] == 0
    scored = _intersect_score(sa, sb, template=sm)
    yb, pb = _trial_yp(sb.iloc[0])
    ybar = float(yb[np.isfinite(yb)].mean())
    sse_s, sst, _, _ = sse_sst(yb, pb, ybar=ybar)
    assert abs(sum(t["sse_a"] for t in scored["trials"]) - sse_s) < 1e-12
    assert abs(sum(t["sst"] for t in scored["trials"]) - sst) < 1e-12

    y_fin = np.array([1.0, 2.0, 3.0])
    p_fin = np.array([1.1, 2.1, 3.1])
    spike_f = _ec_holdout(
        tmp_path,
        "20_LTO_1_lto01_attn_a1_gru_trace_mse",
        trials=trials,
        y=[y_fin],
        pred=[p_fin],
        fold_id="lto01",
    )
    fused_f = _ec_holdout(
        tmp_path,
        "21_LTO_1_lto01_attn_a1_gru_trace_mse_spike_lfp",
        trials=trials,
        y=[y_short],
        pred=[p_short],
        fold_id="lto01",
    )
    tmpl_f = _ec_holdout(
        tmp_path,
        "22_LTO_1_lto01_mean_trace_none",
        trials=trials,
        y=[y_fin],
        pred=[np.zeros(3)],
        fold_id="lto01",
        objective="trace",
    )
    cache2: dict = {}
    sa2 = load_pack_cached(str(spike_f), cache2)
    sb2 = load_pack_cached(str(fused_f), cache2)
    sm2 = load_pack_cached(str(tmpl_f), cache2)
    dropped2 = finite_dropped_columns(sa2, sb2, sm2)
    assert dropped2["n_finite_dropped_spike"] == 1
    assert dropped2["n_finite_dropped_fused"] == 0
    assert dropped2["n_finite_dropped_template"] == 1
    scored2 = _intersect_score(sa2, sb2, template=sm2)
    assert scored2["n_bins_common"] == 2
    ya2, pa2 = _trial_yp(sa2.iloc[0])
    yb2, pb2 = _trial_yp(sb2.iloc[0])
    n = min(ya2.size, yb2.size)
    ybar2 = float(ya2[:n][np.isfinite(ya2[:n])].mean())
    sse_s2, sst2, _, _ = sse_sst(ya2[:n], pa2[:n], ybar=ybar2)
    assert abs(sum(t["sse_a"] for t in scored2["trials"]) - sse_s2) < 1e-12
    assert abs(sum(t["sst"] for t in scored2["trials"]) - sst2) < 1e-12


def test_nonblocking_lfpfuse_flagged_pair_checks_and_compare_runs(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import TARGET_EFFECT_TOL

    trials = [("sessA", 0, "mouseA"), ("sessA", 1, "mouseA")]
    y = np.array([8000.0, 8100.0, 7900.0, 8050.0])
    pred = y + 5.0
    spike = _ec_holdout(
        tmp_path,
        "10_LTO_0_lto00_attn_a1_gru_trace_mse",
        trials=trials,
        y=[y, y],
        pred=[pred, pred],
    )
    fused = _ec_holdout(
        tmp_path,
        "11_LTO_0_lto00_attn_a1_gru_trace_mse_spike_lfp",
        trials=trials,
        y=[y, y],
        pred=[pred, pred],
    )
    y_lf = np.arange(6, dtype=np.float64) + 1.0
    y_lf_shift = np.concatenate([[y_lf[0]], y_lf[:-1]])
    pred_lf = y_lf + 0.25
    lf_s = _write_holdout(
        tmp_path / "LFPFuse" / "0_hard_private_atlas_instant_transformer_spikes",
        trials=trials,
        y=[y_lf, y_lf],
        pred=[pred_lf, pred_lf],
        fold_id="lto05",
    )
    lf_f = _write_holdout(
        tmp_path / "LFPFuse" / "0_hard_private_atlas_instant_transformer_spike_lfp",
        trials=trials,
        y=[y_lf_shift, y_lf],
        pred=[pred_lf, pred_lf],
        fold_id="lto05",
    )
    proc = _run_jobs(
        tmp_path,
        [
            _reg_row(spike, config_id=spike.parent.name),
            _reg_row(fused, config_id=fused.parent.name, input_variant="spike_lfp"),
            _reg_row(lf_s, config_id=lf_s.parent.name, fold=5),
            _reg_row(
                lf_f,
                config_id=lf_f.parent.name,
                input_variant="spike_lfp",
                fold=5,
            ),
        ],
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    runs = _rg0_runs(tmp_path)
    assert len(runs) == 1
    checks = pd.read_csv(runs[0] / "pair_checks.csv")
    for col in B16_CHECK_COLS:
        assert col in checks.columns
    blocked = checks[checks["blocking"].astype(bool)]
    assert len(blocked) >= 1
    assert bool(blocked["passed"].all())
    nb = checks[~checks["blocking"].astype(bool)]
    assert len(nb) == 1
    assert not bool(nb.iloc[0]["passed"])
    assert float(nb.iloc[0]["max_abs_change"]) > TARGET_EFFECT_TOL
    audit = pd.read_csv(runs[0] / "selection_audit.csv")
    lf_rows = audit[audit["source_tree"].astype(str) == "LFPFuse"]
    if len(lf_rows):
        assert "target_check_failed" in set(lf_rows["target_check"].astype(str))

    old = tmp_path / "old_run"
    old.mkdir()
    (old / "pairs.csv").write_text("protocol\nLTO\n", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root())
    cmp = subprocess.run(
        [
            sys.executable,
            str(repo_root() / "scripts" / "compare_runs.py"),
            str(old),
            str(runs[0]),
        ],
        check=False,
        text=True,
        capture_output=True,
        env=env,
    )
    assert cmp.returncode == 0, cmp.stdout + cmp.stderr
    assert "pair_checks.csv" in cmp.stdout
    assert "target check and finite-bin counts" in cmp.stdout


def _flag(val: object) -> bool:
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes"}
    if pd.isna(val):
        return False
    return bool(val)


def _reason_of(val: object) -> str:
    try:
        if val is None or pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(val).strip()
    if text.lower() in {"", "nan", "none"}:
        return ""
    return text


def test_onset_unscored_pair_does_not_stop_run(tmp_path: Path) -> None:
    from lfpspk.experiments.rg0 import UNSCORED_Y_TRUE_REASON

    trials = [("sessA", 0, "mouseA"), ("sessA", 1, "mouseA")]
    y_ind = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    y_spd = np.array([8000.0, 8125.5, 7900.25, 8050.0], dtype=np.float64)
    pred = np.array([0.1, 0.2, 0.85, 0.9], dtype=np.float64)
    spike = _ec_holdout(
        tmp_path,
        "10_LTO_0_lto00_attn_a1_gru_onset_mse",
        trials=trials,
        y=[y_ind, y_ind],
        pred=[pred, pred],
        objective="onset",
    )
    tmpl = _ec_holdout(
        tmp_path,
        "12_LTO_0_lto00_mean_onset_none",
        trials=trials,
        y=[y_spd, y_spd],
        pred=[pred, pred],
        objective="onset",
    )
    proc = _run_jobs(
        tmp_path,
        [
            _reg_row(spike, config_id=spike.parent.name),
            _reg_row(tmpl, config_id=tmpl.parent.name, model="mean"),
        ],
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "TARGET_CHECK_FAILED" not in proc.stdout
    runs = _rg0_runs(tmp_path)
    assert len(runs) == 1
    checks = pd.read_csv(runs[0] / "pair_checks.csv")
    onset = checks[checks["objective"].astype(str) == "onset"]
    assert len(onset) >= 1
    for _, row in onset.iterrows():
        assert not _flag(row["scored"])
        assert not _flag(row["blocking"])
        assert not _flag(row["passed"])
        assert _reason_of(row["reason"]) == UNSCORED_Y_TRUE_REASON["onset"]


def test_trace_shifted_bin_names_pair_and_change(tmp_path: Path) -> None:
    trials = [("sessA", 0, "mouseA"), ("sessA", 1, "mouseA")]
    y = np.arange(6, dtype=np.float64) + 10.0
    y_shift = np.concatenate([[y[0]], y[:-1]])
    pred = y + 0.5
    spike = _ec_holdout(
        tmp_path,
        "10_LTO_0_lto00_attn_a1_gru_trace_mse",
        trials=trials,
        y=[y, y],
        pred=[pred, pred],
    )
    fused = _ec_holdout(
        tmp_path,
        "11_LTO_0_lto00_attn_a1_gru_trace_mse_spike_lfp",
        trials=trials,
        y=[y_shift, y],
        pred=[pred, pred],
    )
    proc = _run_jobs(
        tmp_path,
        [
            _reg_row(spike, config_id=spike.parent.name),
            _reg_row(fused, config_id=fused.parent.name, input_variant="spike_lfp"),
        ],
    )
    assert proc.returncode != 0
    assert "TARGET_CHECK_FAILED" in proc.stdout
    assert "spike_vs_spike_lfp" in proc.stdout
    assert spike.parent.name in proc.stdout or fused.parent.name in proc.stdout
    assert "max_abs_change" in proc.stdout
    assert _rg0_runs(tmp_path) == []


def test_scored_and_unscored_objectives_pair_checks_and_compare_runs(
    tmp_path: Path,
) -> None:
    from lfpspk.experiments.rg0 import SCORED_OBJECTIVES, UNSCORED_Y_TRUE_REASON

    assert SCORED_OBJECTIVES == frozenset({"trace", "mixed"})
    trials = [("sessA", 0, "mouseA"), ("sessA", 1, "mouseA")]
    y = np.array([8000.0, 8100.0, 7900.0, 8050.0])
    pred = y + 5.0
    y_ind = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    y_spd = np.array([8000.0, 8125.5, 7900.25, 8050.0], dtype=np.float64)
    pred_on = np.array([0.1, 0.2, 0.85, 0.9], dtype=np.float64)
    spike = _ec_holdout(
        tmp_path,
        "10_LTO_0_lto00_attn_a1_gru_trace_mse",
        trials=trials,
        y=[y, y],
        pred=[pred, pred],
        objective="trace",
    )
    fused = _ec_holdout(
        tmp_path,
        "11_LTO_0_lto00_attn_a1_gru_trace_mse_spike_lfp",
        trials=trials,
        y=[y, y],
        pred=[pred, pred],
        objective="trace",
    )
    onset_s = _ec_holdout(
        tmp_path,
        "20_LTO_0_lto00_attn_a1_gru_onset_mse",
        trials=trials,
        y=[y_ind, y_ind],
        pred=[pred_on, pred_on],
        objective="onset",
    )
    onset_m = _ec_holdout(
        tmp_path,
        "21_LTO_0_lto00_mean_onset_none",
        trials=trials,
        y=[y_spd, y_spd],
        pred=[pred_on, pred_on],
        objective="onset",
    )
    proc = _run_jobs(
        tmp_path,
        [
            _reg_row(spike, config_id=spike.parent.name),
            _reg_row(fused, config_id=fused.parent.name, input_variant="spike_lfp"),
            _reg_row(onset_s, config_id=onset_s.parent.name),
            _reg_row(onset_m, config_id=onset_m.parent.name, model="mean"),
        ],
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    runs = _rg0_runs(tmp_path)
    assert len(runs) == 1
    checks = pd.read_csv(runs[0] / "pair_checks.csv")
    for col in ("scored", "reason"):
        assert col in checks.columns
    inside = checks[checks["objective"].astype(str).isin(SCORED_OBJECTIVES)]
    outside = checks[~checks["objective"].astype(str).isin(SCORED_OBJECTIVES)]
    assert len(inside) >= 1
    assert len(outside) >= 1
    for _, row in inside.iterrows():
        assert _flag(row["scored"])
        assert _reason_of(row.get("reason")) == ""
        assert str(row["objective"]) in SCORED_OBJECTIVES
    for _, row in outside.iterrows():
        assert not _flag(row["scored"])
        assert not _flag(row["blocking"])
        obj = str(row["objective"])
        if obj in UNSCORED_Y_TRUE_REASON:
            assert _reason_of(row["reason"]) == UNSCORED_Y_TRUE_REASON[obj]

    old = tmp_path / "old_run"
    old.mkdir()
    old_checks = checks.drop(columns=["scored", "reason"])
    old_checks.to_csv(old / "pair_checks.csv", index=False)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root())
    cmp = subprocess.run(
        [
            sys.executable,
            str(repo_root() / "scripts" / "compare_runs.py"),
            str(old),
            str(runs[0]),
        ],
        check=False,
        text=True,
        capture_output=True,
        env=env,
    )
    assert cmp.returncode == 0, cmp.stdout + cmp.stderr
    assert "scored" in cmp.stdout
    assert "reason" in cmp.stdout
    assert "target check and finite-bin counts" in cmp.stdout

