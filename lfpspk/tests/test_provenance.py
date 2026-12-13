from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from lfpspk.config import load_config, repo_root, run_id_for
from lfpspk.provenance import (
    AbandonRefusedError,
    BaselineRefusedError,
    CodeCommitRefusedError,
    FileExistsInRunError,
    ManifestExistsError,
    RunExistsError,
    SupersedeRefusedError,
    abandon_run,
    attach_code_commit,
    begin_run,
    code_commit_of,
    current_completed_runs,
    end_run,
    git_dirty,
    record_amendment,
    record_dataset,
    snapshot_code_tree,
    supersede_run,
    unused_run_relative,
    verify_run,
    write_baseline,
    write_run_file,
)

REQUIRED = {
    "git_commit",
    "git_dirty",
    "config_hash",
    "package_versions",
    "datasets_loaded",
    "seed",
    "start_time",
    "end_time",
    "hostname",
    "gpu_name",
}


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


def test_begin_run_writes_run_open_not_manifest(tmp_path: Path) -> None:
    config = load_config(repo_root() / "configs" / "default.yaml")
    ctx = begin_run(config, 3, results_root=tmp_path)
    dest = ctx.directory
    assert (dest / "run_open.json").is_file()
    assert not (dest / "manifest.json").exists()
    payload = json.loads((dest / "run_open.json").read_text(encoding="utf-8"))
    for key in (
        "git_commit",
        "git_dirty",
        "config_hash",
        "package_versions",
        "seed",
        "start_time",
        "hostname",
        "gpu_name",
        "code_files",
        "code_tree_sha256",
    ):
        assert key in payload
    assert isinstance(payload["code_files"], dict)
    assert payload["code_tree_sha256"]
    assert "closed" not in payload
    assert "outputs" not in payload
    assert payload["seed"] == 3
    end_run(ctx)


def test_manifest_fields_and_refuse_overwrite(tmp_path: Path) -> None:
    config = load_config(repo_root() / "configs" / "default.yaml")
    seed = 13
    ctx = begin_run(config, seed, results_root=tmp_path)
    record_dataset("spikes.times", collection="alf", revision=config.data.spike_sorting_revision)
    dest = end_run(ctx)
    expected = tmp_path / config.experiment / run_id_for(config, seed)
    assert dest == expected
    assert (dest / "run_open.json").is_file()
    payload = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    missing = REQUIRED - set(payload)
    assert not missing, missing
    assert payload["seed"] == seed
    assert payload["end_time"]
    assert payload["start_time"]
    assert payload["config_hash"]
    assert payload["hostname"]
    assert payload["closed"] is True
    assert isinstance(payload["outputs"], dict)
    assert "lfpspk" in payload["package_versions"]
    assert payload["datasets_loaded"][0]["dataset_id"] == "spikes.times"
    assert payload["datasets_loaded"][0]["revision"] == config.data.spike_sorting_revision
    with pytest.raises(RunExistsError):
        begin_run(config, seed, results_root=tmp_path)


def test_end_run_outputs_map_matches_hashlib_and_skips_ds_store(tmp_path: Path) -> None:
    config = load_config(repo_root() / "configs" / "default.yaml")
    ctx = begin_run(config, 21, results_root=tmp_path)
    write_run_file(ctx.directory, "note.txt", "hello\n", reason="toy output")
    (ctx.directory / ".DS_Store").write_bytes(b"finder")
    (ctx.directory / "._note.txt").write_bytes(b"appledouble")
    dest = end_run(ctx)
    payload = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    outputs = payload["outputs"]
    assert outputs["note.txt"] == hashlib.sha256(b"hello\n").hexdigest()
    assert outputs["run_open.json"] == _sha256(dest / "run_open.json")
    for rel, digest in outputs.items():
        assert digest == _sha256(dest / rel)
    assert ".DS_Store" not in outputs
    assert "._note.txt" not in outputs
    assert "manifest.json" not in outputs
    assert "amendments.jsonl" not in outputs
    result = verify_run(dest)
    assert result["run_status"] == "CLOSED_OK"
    assert ".DS_Store" not in result["files"]
    assert "._note.txt" not in result["files"]


def test_second_begin_and_end_run_refused_files_unchanged(tmp_path: Path) -> None:
    config = load_config(repo_root() / "configs" / "default.yaml")
    ctx = begin_run(config, 5, results_root=tmp_path)
    write_run_file(ctx.directory, "a.txt", "a\n", reason="keep")
    dest = end_run(ctx)
    before = _fingerprint(dest)
    with pytest.raises(ManifestExistsError):
        end_run(ctx)
    with pytest.raises(RunExistsError):
        begin_run(config, 5, results_root=tmp_path)
    assert _fingerprint(dest) == before


def test_write_run_file_open_run_has_no_amendment(tmp_path: Path) -> None:
    run_dir = tmp_path / "census" / "abc123"
    run_dir.mkdir(parents=True)
    path = write_run_file(run_dir, "note.txt", "one\n", reason="first add")
    assert path.read_text(encoding="utf-8") == "one\n"
    assert unused_run_relative(run_dir, "note.txt").startswith("note.amendment.")
    assert unused_run_relative(run_dir, "other.txt") == "other.txt"
    with pytest.raises(FileExistsInRunError):
        write_run_file(run_dir, "note.txt", "two\n", reason="should fail")
    assert path.read_text(encoding="utf-8") == "one\n"
    assert not (run_dir / "amendments.jsonl").exists()


def test_write_run_file_closed_run_records_amendment(tmp_path: Path) -> None:
    config = load_config(repo_root() / "configs" / "default.yaml")
    ctx = begin_run(config, 9, results_root=tmp_path)
    dest = end_run(ctx)
    path = write_run_file(dest, "note.txt", "one\n", reason="first add")
    assert path.read_text(encoding="utf-8") == "one\n"
    with pytest.raises(FileExistsInRunError):
        write_run_file(dest, "note.txt", "two\n", reason="should fail")
    lines = (dest / "amendments.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["files_added"] == [
        {"path": "note.txt", "sha256": hashlib.sha256(b"one\n").hexdigest()}
    ]
    assert rec["reason"] == "first add"
    assert rec["time_utc"]
    assert "git_commit" in rec


def test_context_manager_exception_leaves_run_open(tmp_path: Path) -> None:
    config = load_config(repo_root() / "configs" / "default.yaml")
    dest: Path | None = None
    with pytest.raises(RuntimeError, match="boom"):
        with begin_run(config, 8, results_root=tmp_path) as ctx:
            dest = ctx.directory
            write_run_file(dest, "x.txt", "x\n", reason="before crash")
            raise RuntimeError("boom")
    assert dest is not None
    assert (dest / "run_open.json").is_file()
    assert not (dest / "manifest.json").exists()
    assert not (dest / "amendments.jsonl").exists()
    result = verify_run(dest)
    assert result["run_status"] == "OPEN"


def test_verify_run_statuses_and_writes_nothing(tmp_path: Path) -> None:
    config = load_config(repo_root() / "configs" / "default.yaml")
    ctx = begin_run(config, 17, results_root=tmp_path)
    write_run_file(ctx.directory, "keep.txt", "keep\n", reason="base")
    dest = end_run(ctx)
    before = _fingerprint(dest)
    clean = verify_run(dest)
    assert clean["run_status"] == "CLOSED_OK"
    assert clean["files"]["keep.txt"] == "OK"
    assert "manifest.json" not in clean["files"]
    assert _fingerprint(dest) == before

    keep = dest / "keep.txt"
    keep.write_bytes(keep.read_bytes() + b"!")
    changed = verify_run(dest)
    assert changed["files"]["keep.txt"] == "CHANGED"
    assert changed["run_status"] == "CLOSED_PROBLEM"
    keep.write_bytes(b"keep\n")

    keep.unlink()
    missing = verify_run(dest)
    assert missing["files"]["keep.txt"] == "MISSING"
    assert missing["run_status"] == "CLOSED_PROBLEM"
    keep.write_bytes(b"keep\n")

    (dest / "hand.txt").write_text("hand\n", encoding="utf-8")
    unlisted = verify_run(dest)
    assert unlisted["files"]["hand.txt"] == "UNLISTED"
    assert unlisted["run_status"] == "CLOSED_PROBLEM"
    (dest / "hand.txt").unlink()

    write_run_file(dest, "added.txt", "added\n", reason="via api")
    after_add = _fingerprint(dest)
    ok_again = verify_run(dest)
    assert ok_again["files"]["added.txt"] == "OK"
    assert ok_again["files"]["keep.txt"] == "OK"
    assert ok_again["run_status"] == "CLOSED_OK"
    assert _fingerprint(dest) == after_add
    man_digest = _sha256(dest / "manifest.json")
    record_amendment(
        dest,
        files_hashed=[{"path": "manifest.json", "sha256": man_digest}],
        reason="baseline includes manifest",
        time_utc=(datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat(),
    )
    listed_manifest = verify_run(dest)
    assert listed_manifest["files"]["manifest.json"] == "OK"
    assert listed_manifest["run_status"] == "CLOSED_OK"


def test_verify_run_amendment_forms_and_hash_conflict(tmp_path: Path) -> None:
    config = load_config(repo_root() / "configs" / "default.yaml")
    ctx = begin_run(config, 19, results_root=tmp_path)
    dest = end_run(ctx)
    (dest / "old.txt").write_text("old\n", encoding="utf-8")
    stamp = datetime.now(timezone.utc).isoformat()
    with (dest / "amendments.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "files_added": ["old.txt"],
                    "git_commit": None,
                    "reason": "old form",
                    "time_utc": stamp,
                },
                sort_keys=True,
            )
            + "\n"
        )
    old_form = verify_run(dest)
    assert old_form["files"]["old.txt"] == "NO_BASELINE"

    digest = hashlib.sha256(b"old\n").hexdigest()
    record_amendment(
        dest,
        files_added=[{"path": "old.txt", "sha256": digest}],
        reason="new form",
        time_utc=(datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat(),
    )
    new_form = verify_run(dest)
    assert new_form["files"]["old.txt"] == "OK"

    record_amendment(
        dest,
        files_added=[{"path": "old.txt", "sha256": "0" * 64}],
        reason="conflict",
        time_utc=(datetime.now(timezone.utc) + timedelta(seconds=2)).isoformat(),
    )
    conflict = verify_run(dest)
    assert conflict["files"]["old.txt"] == "CHANGED"
    assert conflict["run_status"] == "CLOSED_PROBLEM"


def test_git_dirty_ignored_untracked_and_modified(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    env = os.environ.copy()
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_SYSTEM"] = os.devnull

    def git(*args: str) -> None:
        subprocess.check_call(
            [
                "git",
                "-c",
                "user.name=lfpspk-test",
                "-c",
                "user.email=lfpspk-test@example.invalid",
                *args,
            ],
            cwd=repo,
            env=env,
        )

    git("init", "-b", "main")
    git("commit", "--allow-empty", "-m", "init")
    (repo / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    git("add", ".gitignore")
    git("commit", "-m", "ignore")
    assert git_dirty(repo) is False
    (repo / "ignored.txt").write_text("secret\n", encoding="utf-8")
    assert git_dirty(repo) is False
    (repo / "untracked.txt").write_text("new\n", encoding="utf-8")
    assert git_dirty(repo) is True
    git("add", "untracked.txt")
    git("commit", "-m", "track")
    assert git_dirty(repo) is False
    (repo / "untracked.txt").write_text("changed\n", encoding="utf-8")
    assert git_dirty(repo) is True


def test_write_baseline_closed_ok_then_refuses_on_changed(tmp_path: Path) -> None:
    run = tmp_path / "legacy_map" / "toyrun"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "experiment": "legacy_map",
                "run_id": "toyrun",
                "seed": 0,
                "config_hash": "abc",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (run / "note.txt").write_text("ok\n", encoding="utf-8")
    write_baseline(
        run,
        "manifest had no outputs map; toy baseline",
    )
    result = verify_run(run)
    assert result["run_status"] == "CLOSED_OK"
    assert result["files"]["note.txt"] == "OK"

    (run / "note.txt").write_text("changed\n", encoding="utf-8")
    before = _fingerprint(run)
    with pytest.raises(BaselineRefusedError) as exc:
        write_baseline(run, "should refuse")
    assert "note.txt" in exc.value.problems
    assert exc.value.problems["note.txt"] == "CHANGED"
    assert _fingerprint(run) == before


def _run_verify_script(run_dir: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root())
    return subprocess.run(
        [
            sys.executable,
            str(repo_root() / "scripts" / "verify_run.py"),
            str(run_dir),
        ],
        check=False,
        text=True,
        capture_output=True,
        env=env,
    )


def test_abandon_run_closes_open_run(tmp_path: Path) -> None:
    config = load_config(repo_root() / "configs" / "default.yaml")
    ctx = begin_run(config, 31, results_root=tmp_path)
    write_run_file(ctx.directory, "note.txt", "partial\n", reason="before fail")
    dest = abandon_run(ctx.directory, "unit test failure")
    payload = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    assert payload["closed"] is True
    assert payload["outcome"] == "abandoned"
    assert payload["abandon_reason"] == "unit test failure"
    assert payload["abandon_time_utc"]
    assert payload["outputs"]["note.txt"] == hashlib.sha256(b"partial\n").hexdigest()
    assert "manifest.json" not in payload["outputs"]
    assert "amendments.jsonl" not in payload["outputs"]
    result = verify_run(dest)
    assert result["run_status"] == "CLOSED_OK"
    assert result["outcome"] == "abandoned"
    assert result["abandon_reason"] == "unit test failure"
    assert result["files"]["note.txt"] == "OK"
    proc = _run_verify_script(dest)
    assert proc.returncode == 0
    assert "abandoned" in proc.stdout
    assert "unit test failure" in proc.stdout


def test_abandon_run_refusals_and_no_reuse(tmp_path: Path) -> None:
    config = load_config(repo_root() / "configs" / "default.yaml")
    empty = tmp_path / "not_a_run"
    empty.mkdir()
    with pytest.raises(AbandonRefusedError):
        abandon_run(empty, "no opening record")
    with pytest.raises(AbandonRefusedError):
        abandon_run(tmp_path / "missing", "absent dir")

    ctx = begin_run(config, 33, results_root=tmp_path)
    with pytest.raises(AbandonRefusedError):
        abandon_run(ctx.directory, "")
    with pytest.raises(AbandonRefusedError):
        abandon_run(ctx.directory, "   ")
    dest = abandon_run(ctx.directory, "first abandon")
    before = _fingerprint(dest)
    with pytest.raises(AbandonRefusedError):
        abandon_run(dest, "second call")
    with pytest.raises(ManifestExistsError):
        end_run(ctx)
    with pytest.raises(RunExistsError):
        begin_run(config, 33, results_root=tmp_path)
    assert _fingerprint(dest) == before

    ctx2 = begin_run(config, 34, results_root=tmp_path)
    dest2 = end_run(ctx2)
    with pytest.raises(AbandonRefusedError):
        abandon_run(dest2, "already closed")


def test_abandon_run_changed_file_is_closed_problem(tmp_path: Path) -> None:
    config = load_config(repo_root() / "configs" / "default.yaml")
    ctx = begin_run(config, 35, results_root=tmp_path)
    write_run_file(ctx.directory, "note.txt", "ok\n", reason="partial")
    dest = abandon_run(ctx.directory, "failed mid-run")
    (dest / "note.txt").write_bytes((dest / "note.txt").read_bytes() + b"!")
    result = verify_run(dest)
    assert result["files"]["note.txt"] == "CHANGED"
    assert result["run_status"] == "CLOSED_PROBLEM"
    assert result["outcome"] == "abandoned"


def test_outcome_completed_and_missing_field_counts_as_completed(tmp_path: Path) -> None:
    config = load_config(repo_root() / "configs" / "default.yaml")
    ctx = begin_run(config, 36, results_root=tmp_path)
    write_run_file(ctx.directory, "note.txt", "ok\n", reason="normal")
    dest = end_run(ctx)
    payload = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    assert payload["outcome"] == "completed"
    result = verify_run(dest)
    assert result["run_status"] == "CLOSED_OK"
    assert result["outcome"] == "completed"

    old = tmp_path / "legacy_map" / "oldform"
    old.mkdir(parents=True)
    (old / "note.txt").write_text("ok\n", encoding="utf-8")
    digest = hashlib.sha256(b"ok\n").hexdigest()
    (old / "manifest.json").write_text(
        json.dumps(
            {
                "closed": True,
                "experiment": "legacy_map",
                "outputs": {"note.txt": digest},
                "run_id": "oldform",
                "seed": 0,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    old_result = verify_run(old)
    assert "outcome" not in json.loads((old / "manifest.json").read_text())
    assert old_result["run_status"] == "CLOSED_OK"
    assert old_result["outcome"] == "completed"
    assert old_result["files"]["note.txt"] == "OK"
    assert old_result["superseded_by"] is None


def _complete_run(tmp_path: Path, seed: int, body: str = "ok\n") -> Path:
    config = load_config(repo_root() / "configs" / "default.yaml")
    ctx = begin_run(config, seed, results_root=tmp_path)
    write_run_file(ctx.directory, "note.txt", body, reason="toy output")
    return end_run(ctx)


def _abandon_run(tmp_path: Path, seed: int, reason: str = "toy fail") -> Path:
    config = load_config(repo_root() / "configs" / "default.yaml")
    ctx = begin_run(config, seed, results_root=tmp_path)
    write_run_file(ctx.directory, "note.txt", "partial\n", reason="before fail")
    return abandon_run(ctx.directory, reason)


def _run_verify_current(parent: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root())
    return subprocess.run(
        [
            sys.executable,
            str(repo_root() / "scripts" / "verify_run.py"),
            "--current",
            str(parent),
        ],
        check=False,
        text=True,
        capture_output=True,
        env=env,
    )


def test_supersede_run_refuses_absent_manifest(tmp_path: Path) -> None:
    empty = tmp_path / "not_a_run"
    empty.mkdir()
    with pytest.raises(SupersedeRefusedError):
        supersede_run(empty, "other", "defective tables")


def test_supersede_run_refuses_empty_reason(tmp_path: Path) -> None:
    dest = _complete_run(tmp_path, 201)
    other = _complete_run(tmp_path, 202)
    with pytest.raises(SupersedeRefusedError):
        supersede_run(dest, other.name, "")


def test_supersede_run_refuses_whitespace_reason(tmp_path: Path) -> None:
    dest = _complete_run(tmp_path, 203)
    other = _complete_run(tmp_path, 204)
    with pytest.raises(SupersedeRefusedError):
        supersede_run(dest, other.name, "   ")


def test_supersede_run_refuses_self(tmp_path: Path) -> None:
    dest = _complete_run(tmp_path, 205)
    with pytest.raises(SupersedeRefusedError):
        supersede_run(dest, dest.name, "cannot replace itself")


def test_supersede_run_refuses_non_sibling(tmp_path: Path) -> None:
    dest = _complete_run(tmp_path, 206)
    other = _complete_run(tmp_path / "elsewhere", 207)
    with pytest.raises(SupersedeRefusedError):
        supersede_run(dest, other.name, "not a sibling")


def test_supersede_run_refuses_replacing_without_manifest(tmp_path: Path) -> None:
    dest = _complete_run(tmp_path, 208)
    ghost = dest.parent / "ghostid000001"
    ghost.mkdir()
    with pytest.raises(SupersedeRefusedError):
        supersede_run(dest, ghost.name, "replacing has no manifest")


def test_supersede_run_refuses_replacing_not_completed(tmp_path: Path) -> None:
    dest = _complete_run(tmp_path, 209)
    abandoned = _abandon_run(tmp_path, 210)
    with pytest.raises(SupersedeRefusedError):
        supersede_run(dest, abandoned.name, "replacing is abandoned")


def test_supersede_run_refuses_replacing_superseded(tmp_path: Path) -> None:
    a = _complete_run(tmp_path, 211)
    b = _complete_run(tmp_path, 212)
    c = _complete_run(tmp_path, 213)
    supersede_run(b, c.name, "B replaced by C")
    with pytest.raises(SupersedeRefusedError):
        supersede_run(a, b.name, "B is itself superseded")


def test_supersede_run_refuses_already_superseded(tmp_path: Path) -> None:
    dest = _complete_run(tmp_path, 214)
    other = _complete_run(tmp_path, 215)
    supersede_run(dest, other.name, "first replacement")
    with pytest.raises(SupersedeRefusedError):
        supersede_run(dest, other.name, "second replacement")


def test_supersede_run_records_amendment_and_leaves_files(tmp_path: Path) -> None:
    dest = _complete_run(tmp_path, 216)
    other = _complete_run(tmp_path, 217)
    before = {
        rel: data
        for rel, data in _fingerprint(dest).items()
        if rel != "amendments.jsonl"
    }
    man_before = (dest / "manifest.json").read_bytes()
    note_before = (dest / "note.txt").read_bytes()
    path = supersede_run(
        dest,
        other.name,
        "variance and power tables empty",
    )
    assert path == dest / "amendments.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["kind"] == "superseded"
    assert rec["by"] == other.name
    assert rec["reason"] == "variance and power tables empty"
    stamp = datetime.fromisoformat(rec["time_utc"])
    assert stamp.tzinfo is not None
    assert (dest / "manifest.json").read_bytes() == man_before
    assert (dest / "note.txt").read_bytes() == note_before
    after = {
        rel: data
        for rel, data in _fingerprint(dest).items()
        if rel != "amendments.jsonl"
    }
    assert after == before
    result = verify_run(dest)
    assert result["run_status"] == "CLOSED_OK"
    assert result["superseded_by"] == other.name
    assert result["files"]["note.txt"] == "OK"


def test_verify_run_current_two_one_none(tmp_path: Path) -> None:
    a = _complete_run(tmp_path, 218)
    b = _complete_run(tmp_path, 219)
    parent = a.parent
    two = _run_verify_current(parent)
    assert two.returncode == 1
    assert "n_current: 2" in two.stdout
    assert a.name in two.stdout
    assert b.name in two.stdout
    supersede_run(a, b.name, "A replaced by B")
    one = _run_verify_current(parent)
    assert one.returncode == 0
    assert "n_current: 1" in one.stdout
    assert b.name in one.stdout
    assert a.name not in one.stdout.splitlines()[2:]
    empty_parent = tmp_path / "empty_exp"
    empty_parent.mkdir()
    none = _run_verify_current(empty_parent)
    assert none.returncode == 1
    assert "n_current: 0" in none.stdout


def test_verify_run_current_abandoned_not_candidate(tmp_path: Path) -> None:
    abandoned = _abandon_run(tmp_path, 220)
    parent = abandoned.parent
    proc = _run_verify_current(parent)
    assert proc.returncode == 1
    assert "n_current: 0" in proc.stdout
    assert abandoned.name not in proc.stdout.split("n_current:")[-1]
    kept = _complete_run(tmp_path, 221)
    proc2 = _run_verify_current(parent)
    assert proc2.returncode == 0
    assert "n_current: 1" in proc2.stdout
    assert kept.name in proc2.stdout
    assert current_completed_runs(parent) == [kept]


def test_verify_run_current_chain_a_b_c(tmp_path: Path) -> None:
    a = _complete_run(tmp_path, 222)
    b = _complete_run(tmp_path, 223)
    c = _complete_run(tmp_path, 224)
    parent = a.parent
    supersede_run(a, b.name, "A replaced by B")
    supersede_run(b, c.name, "B replaced by C")
    proc = _run_verify_current(parent)
    assert proc.returncode == 0
    assert "n_current: 1" in proc.stdout
    assert proc.stdout.strip().splitlines()[-1] == c.name
    assert current_completed_runs(parent) == [c]


def test_superseded_run_changed_file_is_changed(tmp_path: Path) -> None:
    dest = _complete_run(tmp_path, 225)
    other = _complete_run(tmp_path, 226)
    supersede_run(dest, other.name, "replaced")
    (dest / "note.txt").write_bytes((dest / "note.txt").read_bytes() + b"!")
    result = verify_run(dest)
    assert result["files"]["note.txt"] == "CHANGED"
    assert result["run_status"] == "CLOSED_PROBLEM"
    assert result["superseded_by"] == other.name


def _git_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("GIT_"):
            del env[key]
    env["GIT_AUTHOR_NAME"] = "test"
    env["GIT_AUTHOR_EMAIL"] = "test@example.com"
    env["GIT_COMMITTER_NAME"] = "test"
    env["GIT_COMMITTER_EMAIL"] = "test@example.com"
    return env


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    cmd = ["git", "-C", str(cwd)]
    if args and args[0] == "commit":
        cmd.extend(
            [
                "-c",
                "commit.gpgsign=false",
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.com",
            ]
        )
    cmd.extend(args)
    return subprocess.run(cmd, check=True, capture_output=True, text=True, env=_git_env())


def _toy_code_tree(tmp_path: Path) -> Path:
    root = tmp_path / "code"
    (root / "lfpspk").mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "configs").mkdir()
    (root / "lfpspk" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (root / "scripts" / "run.py").write_text("print(1)\n", encoding="utf-8")
    (root / "configs" / "c.yaml").write_text("a: 1\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\nname = 't'\n", encoding="utf-8")
    cache = root / "lfpspk" / "__pycache__"
    cache.mkdir()
    (cache / "mod.cpython-311.pyc").write_bytes(b"pyc")
    (root / "scripts" / "skip.pyc").write_bytes(b"pyc")
    return root


def _init_git(root: Path) -> str:
    _git(root, "init", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-m", "init")
    return _git(root, "rev-parse", "HEAD").stdout.strip()


def test_begin_run_records_code_files_on_toy_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    toy = _toy_code_tree(tmp_path)
    monkeypatch.setattr("lfpspk.provenance.repo_root", lambda: toy)
    config = load_config(repo_root() / "configs" / "default.yaml")
    seed = 301
    ctx = begin_run(config, seed, results_root=tmp_path / "r1")
    payload = json.loads((ctx.directory / "run_open.json").read_text(encoding="utf-8"))
    files = payload["code_files"]
    assert "lfpspk/mod.py" in files
    assert "scripts/run.py" in files
    assert "configs/c.yaml" in files
    assert "pyproject.toml" in files
    assert all("__pycache__" not in p for p in files)
    assert all(not p.endswith(".pyc") for p in files)
    expected_files, expected_tree = snapshot_code_tree(toy)
    assert files == expected_files
    assert payload["code_tree_sha256"] == expected_tree
    run_id = ctx.run_id
    assert run_id == run_id_for(config, seed)
    end_run(ctx)

    (toy / "lfpspk" / "mod.py").write_text("x = 2\n", encoding="utf-8")
    ctx2 = begin_run(config, seed, results_root=tmp_path / "r2")
    payload2 = json.loads((ctx2.directory / "run_open.json").read_text(encoding="utf-8"))
    assert ctx2.run_id == run_id
    assert payload2["code_tree_sha256"] != expected_tree
    end_run(ctx2)

    (toy / "scripts" / "new.py").write_text("print(2)\n", encoding="utf-8")
    ctx3 = begin_run(config, seed, results_root=tmp_path / "r3")
    payload3 = json.loads((ctx3.directory / "run_open.json").read_text(encoding="utf-8"))
    assert ctx3.run_id == run_id
    assert payload3["code_tree_sha256"] != payload2["code_tree_sha256"]
    assert "scripts/new.py" in payload3["code_files"]
    end_run(ctx3)


def test_attach_code_commit_refuses_no_manifest(tmp_path: Path) -> None:
    config = load_config(repo_root() / "configs" / "default.yaml")
    ctx = begin_run(config, 302, results_root=tmp_path)
    dest = ctx.directory
    before = _fingerprint(dest)
    with pytest.raises(CodeCommitRefusedError, match="manifest.json is absent"):
        attach_code_commit(dest, "HEAD")
    assert _fingerprint(dest) == before


def test_attach_code_commit_refuses_abandoned(tmp_path: Path) -> None:
    config = load_config(repo_root() / "configs" / "default.yaml")
    ctx = begin_run(config, 303, results_root=tmp_path)
    dest = abandon_run(ctx.directory, "unit test abandon")
    before = _fingerprint(dest)
    with pytest.raises(CodeCommitRefusedError, match="outcome is not completed"):
        attach_code_commit(dest, "HEAD")
    assert _fingerprint(dest) == before


def test_attach_code_commit_refuses_no_code_files(tmp_path: Path) -> None:
    dest = _complete_run(tmp_path, 304)
    open_path = dest / "run_open.json"
    body = json.loads(open_path.read_text(encoding="utf-8"))
    body.pop("code_files", None)
    body.pop("code_tree_sha256", None)
    open_path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    before = _fingerprint(dest)
    with pytest.raises(CodeCommitRefusedError, match="no code_files"):
        attach_code_commit(dest, "HEAD")
    assert _fingerprint(dest) == before


def test_attach_code_commit_refuses_unknown_commit(tmp_path: Path) -> None:
    dest = _complete_run(tmp_path, 305)
    before = _fingerprint(dest)
    with pytest.raises(CodeCommitRefusedError, match="does not resolve to one commit object"):
        attach_code_commit(dest, "not-a-commit")
    assert _fingerprint(dest) == before


def test_attach_code_commit_refuses_absent_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    toy = _toy_code_tree(tmp_path)
    commit = _init_git(toy)
    (toy / "scripts" / "extra.py").write_text("print('extra')\n", encoding="utf-8")
    monkeypatch.setattr("lfpspk.provenance.repo_root", lambda: toy)
    config = load_config(repo_root() / "configs" / "default.yaml")
    ctx = begin_run(config, 306, results_root=tmp_path / "results")
    write_run_file(ctx.directory, "note.txt", "ok\n", reason="note")
    dest = end_run(ctx)
    before = _fingerprint(dest)
    with pytest.raises(CodeCommitRefusedError, match="scripts/extra.py") as exc:
        attach_code_commit(dest, commit)
    assert "scripts/extra.py" in exc.value.missing
    assert _fingerprint(dest) == before


def test_attach_code_commit_refuses_differing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    toy = _toy_code_tree(tmp_path)
    commit = _init_git(toy)
    (toy / "lfpspk" / "mod.py").write_text("x = 9\n", encoding="utf-8")
    monkeypatch.setattr("lfpspk.provenance.repo_root", lambda: toy)
    config = load_config(repo_root() / "configs" / "default.yaml")
    ctx = begin_run(config, 307, results_root=tmp_path / "results")
    write_run_file(ctx.directory, "note.txt", "ok\n", reason="note")
    dest = end_run(ctx)
    before = _fingerprint(dest)
    with pytest.raises(CodeCommitRefusedError, match="lfpspk/mod.py") as exc:
        attach_code_commit(dest, commit)
    assert "lfpspk/mod.py" in exc.value.differing
    assert _fingerprint(dest) == before


def test_attach_code_commit_valid_then_refuses_second(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    toy = _toy_code_tree(tmp_path)
    commit = _init_git(toy)
    assert len(commit) == 40
    monkeypatch.setattr("lfpspk.provenance.repo_root", lambda: toy)
    config = load_config(repo_root() / "configs" / "default.yaml")
    ctx = begin_run(config, 308, results_root=tmp_path / "results")
    write_run_file(ctx.directory, "note.txt", "ok\n", reason="note")
    dest = end_run(ctx)
    before = {rel: data for rel, data in _fingerprint(dest).items() if rel != "amendments.jsonl"}
    attached = attach_code_commit(dest, commit)
    assert attached == dest / "amendments.jsonl"
    lines = [
        json.loads(line)
        for line in attached.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    code_lines = [rec for rec in lines if rec.get("kind") == "code_commit"]
    assert len(code_lines) == 1
    rec = code_lines[0]
    assert rec["commit"] == commit
    assert rec["files_checked"] == len(
        json.loads((dest / "run_open.json").read_text(encoding="utf-8"))["code_files"]
    )
    stamp = datetime.fromisoformat(rec["time_utc"])
    assert stamp.tzinfo is not None
    after = {rel: data for rel, data in _fingerprint(dest).items() if rel != "amendments.jsonl"}
    assert after == before
    result = verify_run(dest)
    assert result["run_status"] == "CLOSED_OK"
    assert result["code_commit"] == commit
    assert code_commit_of(dest) == commit
    with pytest.raises(CodeCommitRefusedError, match="already exists"):
        attach_code_commit(dest, commit)
    lines2 = [
        json.loads(line)
        for line in attached.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len([rec for rec in lines2 if rec.get("kind") == "code_commit"]) == 1

