"""Append-only run directories under `results/{experiment}/{run_id}/`.

`begin_run` writes `run_open.json` once. `end_run` writes `manifest.json`
once, with an outputs SHA-256 map. Later writes use `write_run_file` /
`write_run_files` (convention j): never overwrite; after the run is closed,
record one `amendments.jsonl` line.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from lfpspk import __version__
from lfpspk.config import AppConfig, config_hash, repo_root, run_id_for

_TRACKED_PACKAGES = (
    "numpy",
    "scipy",
    "pandas",
    "pyarrow",
    "statsmodels",
    "scikit-learn",
    "matplotlib",
    "pyyaml",
    "pydantic",
    "torch",
    "ONE-api",
    "ibllib",
    "ibl-neuropixel",
    "iblatlas",
    "brainwidemap",
    "lfpspk",
)

CHUNK = 1 << 20
AMENDMENTS_NAME = "amendments.jsonl"
RUN_OPEN_NAME = "run_open.json"
MANIFEST_NAME = "manifest.json"
_RESERVED_WRITE = frozenset({AMENDMENTS_NAME, MANIFEST_NAME, RUN_OPEN_NAME})


class RunExistsError(FileExistsError):
    """Raised when a `run_id` directory already exists."""


class FileExistsInRunError(FileExistsError):
    """Raised when a write would replace a file already in a run directory."""


class ManifestExistsError(FileExistsError):
    """Raised when `end_run` would replace an existing `manifest.json`."""


class BaselineRefusedError(RuntimeError):
    """Raised when `write_baseline` would record hashes over a bad run."""

    def __init__(self, message: str, *, problems: dict[str, str] | None = None):
        super().__init__(message)
        self.problems = problems or {}


class AbandonRefusedError(RuntimeError):
    """Raised when `abandon_run` would write a closing manifest it must not."""


class SupersedeRefusedError(RuntimeError):
    """Raised when `supersede_run` would record a replacement it must not."""


class CodeCommitRefusedError(RuntimeError):
    """Raised when `attach_code_commit` would record a commit it must not."""

    def __init__(
        self,
        message: str,
        *,
        missing: list[str] | None = None,
        differing: list[str] | None = None,
    ):
        super().__init__(message)
        self.missing = list(missing or [])
        self.differing = list(differing or [])


@dataclass
class RunContext:
    experiment: str
    run_id: str
    directory: Path
    seed: int
    config_hash: str
    start_time: str
    datasets: list[dict[str, Any]] = field(default_factory=list)
    token: Any = None

    def __enter__(self) -> RunContext:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: Any,
    ) -> bool:
        if exc_type is None:
            end_run(self)
        else:
            _release_context(self)
        return False


_CURRENT: ContextVar[RunContext | None] = ContextVar("lfpspk_run", default=None)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ignore_run_name(name: str) -> bool:
    base = Path(name).name
    return base == ".DS_Store" or base.startswith("._")


def git_dirty(root: Path | None = None) -> bool:
    """True when `git status --porcelain` is non-empty (ignored files omitted)."""
    return _git_dirty(Path(root) if root is not None else repo_root())


def _git_dirty(root: Path) -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return bool(out.strip())


def _git_state(root: Path) -> tuple[str | None, bool]:
    commit: str | None
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            or None
        )
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return commit, _git_dirty(root)


_CODE_TREE_DIRS = ("lfpspk", "scripts", "configs")
_CODE_TREE_ROOT_FILES = ("pyproject.toml", "requirements.txt", "environment.yml")
_GIT_READONLY = frozenset({"rev-parse", "cat-file", "show"})


def _is_regular_file(path: Path) -> bool:
    try:
        return path.is_file() and not path.is_symlink()
    except OSError:
        return False


def snapshot_code_tree(root: Path | None = None) -> tuple[dict[str, str], str]:
    """SHA-256 every tracked source file; return `{path: hash}` and the tree hash.

    Walks `lfpspk/`, `scripts/` and `configs/`, skipping `__pycache__`
    directories and `.pyc` files, and adds `pyproject.toml`,
    `requirements.txt` and `environment.yml` when they exist. Neither
    hash enters `run_id`. BehaviorRes is not included.
    """
    base = Path(root) if root is not None else repo_root()
    files: dict[str, str] = {}
    for dirname in _CODE_TREE_DIRS:
        folder = base / dirname
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if "__pycache__" in path.parts:
                continue
            if path.suffix == ".pyc":
                continue
            if not _is_regular_file(path):
                continue
            rel = path.relative_to(base).as_posix()
            digest = _sha256_path(path)
            if digest is None:
                continue
            files[rel] = digest
    for name in _CODE_TREE_ROOT_FILES:
        path = base / name
        if not _is_regular_file(path):
            continue
        digest = _sha256_path(path)
        if digest is None:
            continue
        files[name] = digest
    tree = "".join(f"{rel} {files[rel]}\n" for rel in sorted(files))
    tree_hash = hashlib.sha256(tree.encode("utf-8")).hexdigest()
    return files, tree_hash


def _git_readonly(root: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    if not args or args[0] not in _GIT_READONLY:
        raise ValueError(f"git subcommand not allowed: {args[:1]!r}")
    env = os.environ.copy()
    for key in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    ):
        env.pop(key, None)
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        check=False,
        env=env,
    )


def _package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in _TRACKED_PACKAGES:
        if name == "lfpspk":
            out[name] = __version__
            continue
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _gpu_name() -> str | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    try:
        return str(torch.cuda.get_device_name(0))
    except Exception:
        return None


def record_dataset(
    dataset_id: str,
    collection: str | None = None,
    revision: str | None = None,
) -> None:
    """Record a loaded ONE dataset on the active run, if any."""
    ctx = _CURRENT.get()
    if ctx is None:
        return
    ctx.datasets.append(
        {
            "dataset_id": dataset_id,
            "collection": collection,
            "revision": revision,
        }
    )


def _opening_body(ctx: RunContext) -> dict[str, Any]:
    root = repo_root()
    commit, dirty = _git_state(root)
    code_files, tree_hash = snapshot_code_tree(root)
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "config_hash": ctx.config_hash,
        "package_versions": _package_versions(),
        "seed": ctx.seed,
        "start_time": ctx.start_time,
        "hostname": socket.gethostname(),
        "gpu_name": _gpu_name(),
        "experiment": ctx.experiment,
        "run_id": ctx.run_id,
        "code_files": code_files,
        "code_tree_sha256": tree_hash,
    }


def _dump_json(path: Path, body: dict[str, Any]) -> None:
    path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _release_context(ctx: RunContext) -> None:
    if ctx.token is not None:
        _CURRENT.reset(ctx.token)
        ctx.token = None


def run_is_closed(directory: Path) -> bool:
    return (Path(directory) / MANIFEST_NAME).exists()


def begin_run(
    config: AppConfig,
    seed: int,
    *,
    results_root: Path | None = None,
) -> RunContext:
    """Create `results/{experiment}/{run_id}/` and write `run_open.json` once."""
    run_id = run_id_for(config, seed)
    root = Path(results_root) if results_root is not None else repo_root() / "results"
    dest = root / config.experiment / run_id
    if dest.exists():
        raise RunExistsError(f"run_id {run_id} already exists at {dest}")
    dest.mkdir(parents=True, exist_ok=False)
    if (dest / RUN_OPEN_NAME).exists() or (dest / MANIFEST_NAME).exists():
        raise RunExistsError(
            f"run_id {run_id} already holds an opening or closing record at {dest}"
        )
    ctx = RunContext(
        experiment=config.experiment,
        run_id=run_id,
        directory=dest,
        seed=int(seed),
        config_hash=config_hash(config),
        start_time=_iso_now(),
    )
    _dump_json(dest / RUN_OPEN_NAME, _opening_body(ctx))
    ctx.token = _CURRENT.set(ctx)
    return ctx


def _write_closing_manifest(ctx: RunContext, extra: dict[str, Any]) -> Path:
    """Write `manifest.json` once. Shared by `end_run` and `abandon_run`."""
    manifest = ctx.directory / MANIFEST_NAME
    if manifest.exists():
        raise ManifestExistsError(f"{MANIFEST_NAME} already exists at {manifest}")
    outputs = {
        rel: digest
        for rel, digest in _hash_run_files(ctx.directory)
        if rel not in {MANIFEST_NAME, AMENDMENTS_NAME}
    }
    open_path = ctx.directory / RUN_OPEN_NAME
    if open_path.is_file():
        body = json.loads(open_path.read_text(encoding="utf-8"))
        if not isinstance(body, dict):
            body = _opening_body(ctx)
    else:
        body = _opening_body(ctx)
    body.update(
        {
            "datasets_loaded": list(ctx.datasets),
            "end_time": _iso_now(),
            "closed": True,
            "outputs": outputs,
            "start_time": ctx.start_time,
            "seed": ctx.seed,
            "config_hash": ctx.config_hash,
            "experiment": ctx.experiment,
            "run_id": ctx.run_id,
        }
    )
    body.update(extra)
    _dump_json(manifest, body)
    _release_context(ctx)
    return ctx.directory


def end_run(ctx: RunContext) -> Path:
    """Write `manifest.json` once with `closed`, the outputs map, and outcome completed."""
    return _write_closing_manifest(ctx, {"outcome": "completed"})


def _context_from_open(directory: Path) -> RunContext:
    directory = Path(directory)
    current = _CURRENT.get()
    if current is not None and Path(current.directory).resolve() == directory.resolve():
        return current
    body = _load_json(directory / RUN_OPEN_NAME) or {}
    return RunContext(
        experiment=str(body.get("experiment") or directory.parent.name),
        run_id=str(body.get("run_id") or directory.name),
        directory=directory,
        seed=int(body.get("seed") or 0),
        config_hash=str(body.get("config_hash") or ""),
        start_time=str(body.get("start_time") or _iso_now()),
    )


def abandon_run(run_dir: Path, reason: str) -> Path:
    """Close an open run as abandoned. Writes `manifest.json` once, nothing else.

    Refuses when `run_open.json` is absent, when `manifest.json` exists, or
    when `reason` is empty.
    """
    directory = Path(run_dir)
    text = str(reason or "").strip()
    if not text:
        raise AbandonRefusedError("reason is empty")
    if not (directory / RUN_OPEN_NAME).is_file():
        raise AbandonRefusedError(f"{RUN_OPEN_NAME} is absent")
    if (directory / MANIFEST_NAME).exists():
        raise AbandonRefusedError(f"{MANIFEST_NAME} already exists")
    now = _iso_now()
    ctx = _context_from_open(directory)
    return _write_closing_manifest(
        ctx,
        {
            "outcome": "abandoned",
            "abandon_reason": text,
            "abandon_time_utc": now,
        },
    )


def results_dir(experiment: str, run_id: str, *, results_root: Path | None = None) -> Path:
    root = Path(results_root) if results_root is not None else repo_root() / "results"
    return root / experiment / run_id


def _resolve_in_run(directory: Path, relative: str) -> Path:
    directory = Path(directory).resolve()
    rel = Path(relative)
    if rel.is_absolute():
        raise ValueError(f"relative path required, got {relative!r}")
    path = (directory / rel).resolve()
    try:
        path.relative_to(directory)
    except ValueError as exc:
        raise ValueError(f"{relative} is outside the run directory {directory}") from exc
    if path == directory:
        raise ValueError("refusing to replace the run directory")
    return path


def unused_run_relative(directory: Path, name: str) -> str:
    """Canonical `name` if absent, else `{stem}.amendment.{utc}{suffix}`."""
    directory = Path(directory)
    if not (directory / name).exists():
        return name
    path = Path(name)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for extra in ("", *[f".{i}" for i in range(2, 1000)]):
        candidate = f"{path.stem}.amendment.{stamp}{extra}{path.suffix}"
        if not (directory / candidate).exists():
            return candidate
    raise FileExistsInRunError(f"no unused name for {name} in {directory}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_path(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def iter_run_files(directory: Path) -> list[Path]:
    """Regular files in a run dir, skipping AppleDouble / .DS_Store."""
    directory = Path(directory)
    out: list[Path] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        if _ignore_run_name(path.name):
            continue
        out.append(path)
    return out


def _rel_in_run(directory: Path, path: Path) -> str:
    return path.resolve().relative_to(Path(directory).resolve()).as_posix()


def _hash_run_files(directory: Path) -> list[tuple[str, str]]:
    directory = Path(directory)
    rows: list[tuple[str, str]] = []
    for path in iter_run_files(directory):
        rel = _rel_in_run(directory, path)
        if rel in {MANIFEST_NAME, AMENDMENTS_NAME}:
            continue
        digest = _sha256_path(path)
        if digest is None:
            continue
        rows.append((rel, digest))
    return rows


def _files_added_entries(
    directory: Path, files_added: list[str | dict[str, Any]]
) -> list[dict[str, str | None]]:
    """Normalise files_added to `{path, sha256}` for new amendment lines."""
    directory = Path(directory)
    entries: list[dict[str, str | None]] = []
    for item in files_added:
        if isinstance(item, dict):
            rel = str(item["path"])
            digest = item.get("sha256")
            if not digest:
                digest = _sha256_path(directory / rel)
            entries.append({"path": rel, "sha256": digest})
        else:
            rel = str(item)
            entries.append({"path": rel, "sha256": _sha256_path(directory / rel)})
    return entries


def record_amendment(
    directory: Path,
    *,
    files_added: list[str | dict[str, Any]] | None = None,
    files_hashed: list[str | dict[str, Any]] | None = None,
    reason: str,
    time_utc: str | None = None,
    git_commit: str | None = None,
    kind: str | None = None,
    by: str | None = None,
    commit: str | None = None,
    files_checked: int | None = None,
) -> Path:
    """Append one JSON line to `amendments.jsonl`. Does not rewrite other files."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / AMENDMENTS_NAME
    git_hash = git_commit
    if git_hash is None:
        git_hash, _dirty = _git_state(repo_root())
    rec: dict[str, Any] = {
        "git_commit": git_hash,
        "reason": reason,
        "time_utc": time_utc or _iso_now(),
    }
    if kind is not None:
        rec["kind"] = kind
    if by is not None:
        rec["by"] = by
    if commit is not None:
        rec["commit"] = commit
    if files_checked is not None:
        rec["files_checked"] = int(files_checked)
    if files_hashed is not None:
        rec["files_hashed"] = _files_added_entries(directory, files_hashed)
    if files_added is not None:
        rec["files_added"] = _files_added_entries(directory, files_added)
    elif files_hashed is None:
        rec["files_added"] = []
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    return path


def _amendment_records(directory: Path) -> list[dict[str, Any]]:
    path = Path(directory) / AMENDMENTS_NAME
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def superseded_by(run_dir: Path) -> str | None:
    """Id of the replacing run from a `kind=superseded` amendment, or None."""
    last: str | None = None
    for rec in _amendment_records(run_dir):
        if rec.get("kind") != "superseded":
            continue
        by = rec.get("by")
        if isinstance(by, str) and by.strip():
            last = by.strip()
    return last


def code_commit_of(run_dir: Path) -> str | None:
    """Full hash from a `kind=code_commit` amendment, or None."""
    last: str | None = None
    for rec in _amendment_records(run_dir):
        if rec.get("kind") != "code_commit":
            continue
        val = rec.get("commit")
        if isinstance(val, str) and val.strip():
            last = val.strip()
    return last


def _resolve_commit(root: Path, spec: str) -> str:
    text = str(spec or "").strip()
    if not text or text.startswith("-"):
        raise CodeCommitRefusedError("commit does not resolve to one commit object")
    proc = _git_readonly(
        root, "rev-parse", "--verify", "--end-of-options", f"{text}^{{commit}}"
    )
    if proc.returncode != 0:
        raise CodeCommitRefusedError("commit does not resolve to one commit object")
    full = proc.stdout.decode("ascii", "replace").strip()
    if len(full) != 40 or any(ch not in "0123456789abcdef" for ch in full.lower()):
        raise CodeCommitRefusedError("commit does not resolve to one commit object")
    return full


def attach_code_commit(run_dir: Path, commit: str) -> Path:
    """Attach a git commit that matches the run's recorded `code_files`.

    Appends one `amendments.jsonl` line (`kind` code_commit). Writes
    nothing else. Uses only `git rev-parse`, `git cat-file` and
    `git show`. Never changes the repository.
    """
    directory = Path(run_dir)
    man_path = directory / MANIFEST_NAME
    if not man_path.is_file():
        raise CodeCommitRefusedError(f"{MANIFEST_NAME} is absent")
    man = _load_json(man_path) or {}
    if man.get("outcome") != "completed":
        raise CodeCommitRefusedError("outcome is not completed")
    open_body = _load_json(directory / RUN_OPEN_NAME) or {}
    code_files = open_body.get("code_files")
    if not isinstance(code_files, dict) or not code_files:
        raise CodeCommitRefusedError("run_open.json has no code_files")
    if code_commit_of(directory) is not None:
        raise CodeCommitRefusedError("code_commit amendment already exists")
    root = repo_root()
    full = _resolve_commit(root, commit)
    missing: list[str] = []
    differing: list[str] = []
    for rel in sorted(str(p) for p in code_files):
        expected = str(code_files[rel])
        named = f"{full}:{rel}"
        exists = _git_readonly(root, "cat-file", "-e", named)
        if exists.returncode != 0:
            missing.append(rel)
            continue
        blob = _git_readonly(root, "cat-file", "blob", named)
        if blob.returncode != 0:
            show = _git_readonly(root, "show", named)
            if show.returncode != 0:
                missing.append(rel)
                continue
            data = show.stdout
        else:
            data = blob.stdout
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected:
            differing.append(rel)
    if missing or differing:
        parts: list[str] = []
        if missing:
            parts.append("absent from that commit: " + ", ".join(missing))
        if differing:
            parts.append("hash differs: " + ", ".join(differing))
        raise CodeCommitRefusedError(
            "; ".join(parts), missing=missing, differing=differing
        )
    return record_amendment(
        directory,
        kind="code_commit",
        commit=full,
        files_checked=len(code_files),
        reason="attached recorded code_files to git commit",
    )


def current_completed_runs(parent_dir: Path) -> list[Path]:
    """Completed sibling runs under `parent_dir` that no amendment supersedes.

    Abandoned runs are never candidates.
    """
    parent = Path(parent_dir)
    if not parent.is_dir():
        return []
    found: list[Path] = []
    for child in sorted(p for p in parent.iterdir() if p.is_dir()):
        man_path = child / MANIFEST_NAME
        if not man_path.is_file():
            continue
        man = _load_json(man_path)
        if not man:
            continue
        if man.get("outcome") == "abandoned":
            continue
        if superseded_by(child):
            continue
        found.append(child)
    return found


def supersede_run(run_dir: Path, by_run_id: str, reason: str) -> Path:
    """Mark a completed run as replaced by a sibling completed run.

    Appends one `amendments.jsonl` line (`kind` superseded, field `by`)
    through `record_amendment`. Writes nothing else. `manifest.json` and
    the outputs map do not change.
    """
    directory = Path(run_dir)
    man_path = directory / MANIFEST_NAME
    if not man_path.is_file():
        raise SupersedeRefusedError(f"{MANIFEST_NAME} is absent")
    text = str(reason or "").strip()
    if not text:
        raise SupersedeRefusedError("reason is empty")
    by = str(by_run_id or "").strip()
    if not by:
        raise SupersedeRefusedError("by_run_id is empty")
    man = _load_json(man_path) or {}
    own_id = str(man.get("run_id") or directory.name)
    if by == own_id:
        raise SupersedeRefusedError("by_run_id equals the run's own id")
    if superseded_by(directory):
        raise SupersedeRefusedError(f"{own_id} is already superseded")
    parent = directory.parent.resolve()
    replacing = (directory.parent / by).resolve()
    if not replacing.is_dir() or replacing.parent != parent:
        raise SupersedeRefusedError(f"replacing run {by} is not a sibling directory")
    repl_man_path = replacing / MANIFEST_NAME
    if not repl_man_path.is_file():
        raise SupersedeRefusedError(f"replacing run {by} has no {MANIFEST_NAME}")
    repl_man = _load_json(repl_man_path) or {}
    if repl_man.get("outcome") == "abandoned":
        raise SupersedeRefusedError(f"replacing run {by} has outcome abandoned, not completed")
    if repl_man.get("outcome") not in {None, "completed"}:
        raise SupersedeRefusedError(
            f"replacing run {by} has outcome {repl_man.get('outcome')!r}, not completed"
        )
    if superseded_by(replacing):
        raise SupersedeRefusedError(f"replacing run {by} is itself superseded")
    record_amendment(
        directory,
        reason=text,
        kind="superseded",
        by=by,
        files_added=[],
    )
    return directory / AMENDMENTS_NAME


def write_run_files(
    directory: Path,
    files: list[tuple[str, str | bytes]],
    *,
    reason: str,
) -> list[Path]:
    """Write new files in a run directory. Refuses if any target already exists.

    Open run (no `manifest.json`): write-once, no amendment line.
    Closed run: write-once and one amendment line with path and sha256.
    """
    directory = Path(directory)
    if not files:
        return []
    rels = [rel for rel, _ in files]
    for rel in rels:
        if Path(rel).name in _RESERVED_WRITE:
            raise ValueError(f"{Path(rel).name} is reserved; use the provenance API")
    paths = [_resolve_in_run(directory, rel) for rel in rels]
    for rel, path in zip(rels, paths, strict=True):
        if path.exists():
            raise FileExistsInRunError(f"{rel} already exists in {directory}")
    written: list[Path] = []
    added: list[dict[str, str | None]] = []
    for (rel, contents), path in zip(files, paths, strict=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = contents if isinstance(contents, bytes) else contents.encode("utf-8")
        if isinstance(contents, bytes):
            path.write_bytes(contents)
        else:
            path.write_text(contents, encoding="utf-8")
        written.append(path)
        added.append({"path": rel, "sha256": _sha256_bytes(raw)})
    if run_is_closed(directory):
        record_amendment(directory, files_added=added, reason=reason)
    return written


def write_run_file(
    directory: Path,
    relative: str,
    contents: str | bytes,
    *,
    reason: str,
) -> Path:
    """Write one new file in a run directory. Refuses to overwrite."""
    return write_run_files(directory, [(relative, contents)], reason=reason)[0]


def _parse_amendment_entries(rec: dict[str, Any]) -> list[tuple[str, str | None]]:
    rows: list[tuple[str, str | None]] = []
    for key in ("files_added", "files_hashed"):
        blob = rec.get(key)
        if not blob:
            continue
        if not isinstance(blob, list):
            continue
        for item in blob:
            if isinstance(item, dict):
                rows.append((str(item.get("path")), item.get("sha256")))
            else:
                rows.append((str(item), None))
    return rows


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def verify_run(run_dir: Path) -> dict[str, Any]:
    """Return per-file and run statuses. Writes nothing."""
    directory = Path(run_dir)
    open_path = directory / RUN_OPEN_NAME
    manifest_path = directory / MANIFEST_NAME
    amend_path = directory / AMENDMENTS_NAME
    files: dict[str, str] = {}
    amendment_errors: list[str] = []
    if not directory.is_dir() or (not open_path.exists() and not manifest_path.exists()):
        return {
            "run_dir": str(directory),
            "run_status": "NOT_A_RUN",
            "outcome": None,
            "abandon_reason": None,
            "superseded_by": None,
            "code_commit": None,
            "files": files,
            "amendments_size": None,
            "amendments_sha256": None,
            "amendment_errors": amendment_errors,
        }

    listed: set[str] = set()
    hashes: dict[str, set[str]] = {}
    manifest = _load_json(manifest_path)
    if manifest and isinstance(manifest.get("outputs"), dict):
        for rel, digest in manifest["outputs"].items():
            rel_s = str(rel)
            listed.add(rel_s)
            if digest:
                hashes.setdefault(rel_s, set()).add(str(digest))

    prev_time: datetime | None = None
    if amend_path.is_file():
        for i, line in enumerate(amend_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                amendment_errors.append(f"line {i}: invalid JSON ({exc})")
                continue
            if not isinstance(rec, dict):
                amendment_errors.append(f"line {i}: not an object")
                continue
            raw_time = rec.get("time_utc")
            if not raw_time:
                amendment_errors.append(f"line {i}: missing time_utc")
            else:
                try:
                    stamp = datetime.fromisoformat(str(raw_time))
                except ValueError:
                    amendment_errors.append(f"line {i}: time_utc is not ISO-8601")
                    stamp = None
                if stamp is not None:
                    if stamp.tzinfo is None:
                        amendment_errors.append(f"line {i}: time_utc is not UTC-aware")
                    if prev_time is not None and stamp < prev_time:
                        amendment_errors.append(f"line {i}: time_utc decreases")
                    if stamp is not None:
                        prev_time = stamp
            for rel, digest in _parse_amendment_entries(rec):
                listed.add(rel)
                if digest:
                    hashes.setdefault(rel, set()).add(str(digest))

    present: dict[str, Path] = {}
    for path in iter_run_files(directory):
        rel = _rel_in_run(directory, path)
        if rel == AMENDMENTS_NAME:
            continue
        present[rel] = path

    for rel in sorted(set(present) | listed):
        if _ignore_run_name(rel):
            continue
        on_disk = rel in present
        in_index = rel in listed
        recorded = hashes.get(rel, set())
        if on_disk and not in_index:
            if rel == MANIFEST_NAME:
                continue
            files[rel] = "UNLISTED"
        elif in_index and not on_disk:
            files[rel] = "MISSING"
        elif on_disk and not recorded:
            files[rel] = "NO_BASELINE"
        elif on_disk:
            current = _sha256_path(present[rel])
            if len(recorded) > 1 or current not in recorded:
                files[rel] = "CHANGED"
            else:
                files[rel] = "OK"
        else:
            files[rel] = "MISSING"

    outcome: str | None = None
    abandon_reason: str | None = None
    if manifest_path.exists():
        problem = any(st != "OK" for st in files.values()) or bool(amendment_errors)
        run_status = "CLOSED_PROBLEM" if problem else "CLOSED_OK"
        if manifest and manifest.get("outcome") == "abandoned":
            outcome = "abandoned"
            raw_reason = manifest.get("abandon_reason")
            abandon_reason = None if raw_reason is None else str(raw_reason)
        else:
            outcome = "completed"
    elif open_path.exists():
        run_status = "OPEN"
    else:
        run_status = "NOT_A_RUN"

    amend_size = amend_path.stat().st_size if amend_path.is_file() else None
    amend_hash = _sha256_path(amend_path) if amend_path.is_file() else None
    print(f"amendments.jsonl size={amend_size} sha256={amend_hash}", flush=True)
    return {
        "run_dir": str(directory),
        "run_status": run_status,
        "outcome": outcome,
        "abandon_reason": abandon_reason,
        "superseded_by": superseded_by(directory),
        "code_commit": code_commit_of(directory),
        "files": files,
        "amendments_size": amend_size,
        "amendments_sha256": amend_hash,
        "amendment_errors": amendment_errors,
    }


def write_baseline(run_dir: Path, reason: str) -> Path:
    """Append one `baseline_hash` line. Writes nothing else.

    Refuses when `manifest.json` holds an outputs map, when any file differs
    from a recorded hash, or when a recorded file is missing.
    """
    directory = Path(run_dir)
    manifest = _load_json(directory / MANIFEST_NAME)
    if manifest and isinstance(manifest.get("outputs"), dict):
        raise BaselineRefusedError("manifest already has an outputs map")
    result = verify_run(directory)
    problems = {
        path: status for path, status in result["files"].items() if status in {"CHANGED", "MISSING"}
    }
    if problems:
        raise BaselineRefusedError(
            "recorded hashes disagree with files on disk",
            problems=problems,
        )
    files_hashed: list[dict[str, str | None]] = []
    for path in iter_run_files(directory):
        rel = _rel_in_run(directory, path)
        if rel == AMENDMENTS_NAME:
            continue
        digest = _sha256_path(path)
        files_hashed.append({"path": rel, "sha256": digest})
    return record_amendment(
        directory,
        files_hashed=files_hashed,
        kind="baseline_hash",
        reason=reason,
    )


def iter_result_runs(results_root: Path | None = None) -> list[Path]:
    root = Path(results_root) if results_root is not None else repo_root() / "results"
    if not root.is_dir():
        return []
    found: list[Path] = []
    for exp in sorted(p for p in root.iterdir() if p.is_dir()):
        for run in sorted(p for p in exp.iterdir() if p.is_dir()):
            if (run / MANIFEST_NAME).exists() or (run / RUN_OPEN_NAME).exists():
                found.append(run)
    return found
