"""Read-only access to existing BehaviorRes analysis artefacts.

Does not modify files outside this package. Paths default to the sibling
`BrainMap/BehaviorRes` tree; tests override them with `LFPSPK_LEGACY_ROOT`
and `LFPSPK_REGISTRY`.

Canonical `input` values: `spikes`, `lfp`, `fused`, `electrode`.
`input_variant` keeps the raw label (`lfp_nogamma`, `spike_lfp`,
`electrode`, …). Mapping: `lfp_nogamma` → `lfp`; `spike_lfp` and
`spike_lfp_nogamma` → `fused`; `electrode` stays `electrode` (channel
tokens via `ExperimentsClean.ChannelEncoder`, not unit-token fusion).

`input_source` is `explicit` when a job file names the input label
(`input_source_field` is that field) and `default_spikes` when the
label came from the default branch (`input_source_field` empty).

`ar` predicts each bin from the previous observed bin of the same test
trial, so it is not data-free and is never used as a skill-score
baseline; the train-mean template is the only data-free baseline saved.
`baseline_kind` is `train_mean_template` for model `mean`,
`same_trial_history` for model `ar`, and empty otherwise.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lfpspk.config import repo_root

_INPUT_CANON = {
    "spikes": "spikes",
    "lfp": "lfp",
    "lfp_nogamma": "lfp",
    "spike_lfp": "fused",
    "spike_lfp_nogamma": "fused",
    "electrode": "electrode",
    "fused": "fused",
}

LFP_INPUT_VARIANTS = frozenset(
    {"lfp", "lfp_nogamma", "spike_lfp", "spike_lfp_nogamma", "electrode"}
)
SOURCE_CSV = "csv"
SOURCE_JOB_TOKEN = "job_token"
SOURCE_DEFAULT_SPIKES = "default_spikes"
INPUT_SOURCE_EXPLICIT = "explicit"
BASELINE_TRAIN_MEAN = "train_mean_template"
BASELINE_SAME_TRIAL = "same_trial_history"
_JOB_INPUT_TOKENS = (
    "spike_lfp_nogamma",
    "lfp_nogamma",
    "spike_lfp",
    "electrode",
    "_lfp",
    "_spikes",
)

_PRED_COLS = (
    "trial_id",
    "mouse",
    "session",
    "fold",
    "block",
    "y_true",
    "y_pred",
    "onset_true",
    "onset_pred",
)

_REGISTRY_COLS = (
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
    "input_source",
    "input_source_field",
    "baseline_kind",
)

_SKIP_PARTS = frozenset({"dummy", "__pycache__"})
_HOLD_NAME = "holdout_trials.csv"
_CURVE_NAME = "holdout_curves.npz"
_SCORES_NAME = "scores.csv"


def legacy_root() -> Path:
    """BehaviorRes tree (or a fixture tree that mirrors it)."""
    env = os.environ.get("LFPSPK_LEGACY_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return (repo_root().parent / "BehaviorRes").resolve()


def registry_path() -> Path:
    env = os.environ.get("LFPSPK_REGISTRY")
    if env:
        return Path(env).expanduser().resolve()
    return repo_root() / "registry" / "saved_outputs.parquet"


def canonicalize_input(name: str | None) -> str:
    raw = str(name or "spikes").strip().lower()
    if raw in _INPUT_CANON:
        return _INPUT_CANON[raw]
    if raw.endswith("nogamma"):
        return "lfp" if raw.startswith("lfp") else "fused"
    if "spike" in raw and "lfp" in raw:
        return "fused"
    if raw == "electrode":
        return "electrode"
    if raw in {"fuse", "fused"}:
        return "fused"
    if "lfp" in raw:
        return "lfp"
    return "spikes"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_registry_files(reg: pd.DataFrame | None = None) -> dict[str, object]:
    """Stream each registry path and compare with the sha256 column. Writes nothing."""
    table = load_registry() if reg is None else reg
    ok = changed = missing = 0
    total_bytes = 0
    problems: list[tuple[str, str]] = []
    t0 = time.perf_counter()
    for row in table.itertuples(index=False):
        path = Path(str(row.path))
        expected = str(row.sha256)
        if not path.is_file():
            missing += 1
            problems.append(("MISSING", str(path)))
            continue
        try:
            total_bytes += int(path.stat().st_size)
        except OSError:
            pass
        digest = sha256_file(path)
        if digest == expected:
            ok += 1
        else:
            changed += 1
            problems.append(("CHANGED", str(path)))
    elapsed = time.perf_counter() - t0
    return {
        "ok": ok,
        "changed": changed,
        "missing": missing,
        "n": int(len(table)),
        "total_bytes": total_bytes,
        "elapsed_s": elapsed,
        "problems": problems,
        "all_ok": changed == 0 and missing == 0 and ok == int(len(table)),
    }


def _empty_predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trial_id": pd.Series(dtype="string"),
            "mouse": pd.Series(dtype="string"),
            "session": pd.Series(dtype="string"),
            "fold": pd.Series(dtype="Int64"),
            "block": pd.Series(dtype="string"),
            "y_true": pd.Series(dtype="object"),
            "y_pred": pd.Series(dtype="object"),
            "onset_true": pd.Series(dtype="float64"),
            "onset_pred": pd.Series(dtype="float64"),
        }
    )


def _raw_input_label(job_name: str, csv_input: str | None) -> tuple[str, str]:
    """Return (raw input label, source).

    source is `csv` when the job CSV/scores had an `input` field,
    `job_token` when the label is taken from the job directory name,
    and `default_spikes` for the else-spikes branch.
    """
    if (
        csv_input
        and str(csv_input).strip()
        and str(csv_input).strip().lower() not in {"nan", "none"}
    ):
        return str(csv_input).strip().lower(), SOURCE_CSV
    low = job_name.lower()
    for token in _JOB_INPUT_TOKENS:
        if token in low:
            return token.strip("_"), SOURCE_JOB_TOKEN
    return "spikes", SOURCE_DEFAULT_SPIKES


def input_label_source(job_name: str, csv_input: str | None) -> tuple[str, str]:
    """Raw input label and source (`csv`, `job_token`, `default_spikes`)."""
    return _raw_input_label(job_name, csv_input)


def _nonempty_label(val: object) -> str | None:
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    text = str(val).strip().lower()
    if not text or text in {"nan", "none"}:
        return None
    return text


def saved_output_tree(path: Path) -> str:
    """ExperimentsClean, LFPFuse, Graph, or other."""
    parts = Path(path).parts
    for name in ("ExperimentsClean", "LFPFuse", "Graph"):
        if name in parts:
            return name
    return "other"


def baseline_kind_for_model(model: str | None) -> str:
    name = str(model or "").strip().lower()
    if name == "mean":
        return BASELINE_TRAIN_MEAN
    if name == "ar":
        return BASELINE_SAME_TRIAL
    return ""


def _infer_input_from_name(job_name: str, csv_input: str | None) -> str:
    raw, _source = _raw_input_label(job_name, csv_input)
    return canonicalize_input(raw)


def _protocol_of(row: dict, job: str) -> str:
    ev = str(row.get("eval") or "").strip().upper()
    if ev in {"LTO", "LSO", "LMO"}:
        return ev
    proto = str(row.get("protocol") or "").strip().upper()
    if proto in {"LTO", "LSO", "LMO"}:
        return proto
    task = str(row.get("task") or "").strip().lower()
    if "loso" in task:
        return "LSO"
    if "lomo" in task:
        return "LMO"
    for token in job.replace("-", "_").split("_"):
        if token.upper() in {"LTO", "LSO", "LMO"}:
            return token.upper()
    if task:
        return task
    if proto:
        return proto.lower()
    return "UNKNOWN"


def _split_curves(
    npz: np.lib.npyio.NpzFile, n_rows: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    y_cat = np.asarray(npz["y"])
    p_cat = np.asarray(npz["pred"])
    n_bins = np.asarray(npz["n_bins"]).reshape(-1)
    y_parts: list[np.ndarray] = []
    p_parts: list[np.ndarray] = []
    cursor = 0
    n_use = min(int(n_rows), int(n_bins.size))
    for i in range(n_use):
        n = int(n_bins[i])
        y_parts.append(np.asarray(y_cat[cursor : cursor + n], dtype=np.float32))
        p_parts.append(np.asarray(p_cat[cursor : cursor + n], dtype=np.float32))
        cursor += n
    while len(y_parts) < n_rows:
        y_parts.append(np.array([], dtype=np.float32))
        p_parts.append(np.array([], dtype=np.float32))
    return y_parts, p_parts


def _unique_csv_eids(csv_path: Path) -> list[str]:
    cols = pd.read_csv(csv_path, nrows=0).columns
    if "eid" not in cols:
        return []
    series = pd.read_csv(csv_path, usecols=["eid"])["eid"].astype(str)
    return [e for e in series.unique().tolist() if e and e.lower() not in {"nan", "none"}]


def cohort_eid_prefix_map(root: Path | None = None) -> dict[str, str]:
    """Map unique 8-character prefixes of cohort eids to full eids.

    Raises if a prefix is shared by two cohort eids.
    """
    base = Path(root) if root is not None else legacy_root()
    path = base / "ModelDataRightContra" / "trials.parquet"
    if not path.exists():
        return {}
    eids = pd.read_parquet(path, columns=["eid"])["eid"].astype(str).unique().tolist()
    buckets: dict[str, list[str]] = {}
    for eid in eids:
        buckets.setdefault(str(eid)[:8], []).append(str(eid))
    out: dict[str, str] = {}
    for pref, vals in sorted(buckets.items()):
        uniq = sorted(set(vals))
        if len(uniq) > 1:
            raise RuntimeError(f"ambiguous 8-character eid prefix {pref!r}: {uniq}")
        out[pref] = uniq[0]
    return out


def _expand_eid_prefix(pref: str, prefix_map: dict[str, str], src: Path) -> str:
    raw = str(pref)
    if len(raw) > 8:
        return raw
    if raw in prefix_map:
        return prefix_map[raw]
    if prefix_map:
        raise RuntimeError(f"LSO prefix {raw!r} is not among the cohort eids ({src})")
    return raw


def _lso_session(
    csv_path: Path,
    fold_id: str,
    prefix_map: dict[str, str],
) -> object:
    eids = _unique_csv_eids(csv_path)
    if len(eids) > 1:
        raise RuntimeError(f"LSO file {csv_path} has multiple eids: {eids}")
    if len(eids) == 1:
        return _expand_eid_prefix(eids[0], prefix_map, csv_path)
    if fold_id:
        return _expand_eid_prefix(str(fold_id), prefix_map, csv_path)
    return pd.NA


def _job_meta(
    csv_path: Path,
    root: Path,
    *,
    eid_prefix_map: dict[str, str] | None = None,
) -> dict[str, object]:
    scores = csv_path.with_name(_SCORES_NAME)
    header = pd.read_csv(csv_path, nrows=1)
    n_trials = int(sum(1 for _ in csv_path.open()) - 1)
    if n_trials < 0:
        n_trials = 0
    row = header.iloc[0].to_dict() if len(header) else {}
    if scores.exists():
        sc = pd.read_csv(scores, nrows=1)
        if len(sc):
            for key in (
                "eval",
                "fold",
                "fold_id",
                "model",
                "input",
                "n_holdout_trials",
            ):
                if key in sc.columns and key not in row:
                    row[key] = sc.iloc[0][key]
            if "n_holdout_trials" in sc.columns and pd.notna(sc.iloc[0]["n_holdout_trials"]):
                n_from_scores = int(sc.iloc[0]["n_holdout_trials"])
                if n_from_scores == n_trials or n_trials == 0:
                    n_trials = n_from_scores
    job = csv_path.parent.name
    protocol = _protocol_of(row, job)
    fold_raw = row.get("fold")
    try:
        fold = int(fold_raw)
    except (TypeError, ValueError):
        fold = pd.NA
    fold_id = str(row.get("fold_id") or "")
    model = str(row.get("model") or row.get("formulation") or "")
    csv_input = row.get("input")
    raw, infer_source = _raw_input_label(job, None if csv_input is None else str(csv_input))
    canon = canonicalize_input(raw)
    if infer_source == SOURCE_CSV:
        input_source = INPUT_SOURCE_EXPLICIT
        holdout_named = None
        if "input" in header.columns and len(header):
            holdout_named = _nonempty_label(header.iloc[0]["input"])
        input_source_field = "input" if holdout_named else "scores.csv:input"
    elif infer_source == SOURCE_DEFAULT_SPIKES:
        input_source = SOURCE_DEFAULT_SPIKES
        input_source_field = ""
    else:
        input_source = infer_source
        input_source_field = ""
    kind = baseline_kind_for_model(model)
    mouse = pd.NA
    session = pd.NA
    if protocol == "LMO" and fold_id:
        mouse = str(fold_id)
    elif protocol == "LSO":
        session = _lso_session(csv_path, fold_id, eid_prefix_map or {})
    repeat = 0
    fid_l = fold_id.lower()
    if "rep" in fid_l:
        digits = "".join(ch for ch in fid_l.split("rep", 1)[-1] if ch.isdigit())
        if digits:
            repeat = int(digits)
    try:
        rel = csv_path.resolve().parent.relative_to(Path(root).resolve())
        config_id = str(rel.as_posix())
    except ValueError:
        config_id = job
    return {
        "protocol": protocol or "UNKNOWN",
        "input": canon,
        "input_variant": raw,
        "model": model or job,
        "config_id": config_id,
        "fold": fold,
        "repeat": repeat,
        "mouse": mouse,
        "session": session,
        "path": str(csv_path.resolve()),
        "n_trials": int(n_trials),
        "job": job,
        "input_source": input_source,
        "input_source_field": input_source_field,
        "baseline_kind": kind,
    }


def iter_holdout_csvs(root: Path | None = None) -> list[Path]:
    """Saved per-fold prediction tables, excluding dummy self-tests."""
    base = Path(root) if root is not None else legacy_root()
    out: list[Path] = []
    for path in sorted(base.rglob(_HOLD_NAME)):
        if any(part in _SKIP_PARTS for part in path.parts):
            continue
        if "jobs" not in path.parts:
            continue
        out.append(path)
    return out


def build_saved_outputs_registry(
    dest: Path | None = None,
    *,
    root: Path | None = None,
) -> pd.DataFrame:
    """One row per `holdout_trials.csv`. Writes `registry/saved_outputs.parquet`."""
    base = Path(root) if root is not None else legacy_root()
    files = iter_holdout_csvs(base)
    prefix_map = cohort_eid_prefix_map(base)
    rows = []
    for path in files:
        rec = _job_meta(path, base, eid_prefix_map=prefix_map)
        rec["sha256"] = sha256_file(path)
        rows.append({k: rec[k] for k in _REGISTRY_COLS})
    df = pd.DataFrame(rows, columns=list(_REGISTRY_COLS))
    if df.empty:
        df = pd.DataFrame(columns=list(_REGISTRY_COLS))
    else:
        df["protocol"] = df["protocol"].astype("string")
        df["input"] = df["input"].astype("string")
        df["input_variant"] = df["input_variant"].astype("string")
        df["model"] = df["model"].astype("string")
        df["config_id"] = df["config_id"].astype("string")
        df["fold"] = pd.to_numeric(df["fold"], errors="coerce").astype("Int64")
        df["repeat"] = pd.to_numeric(df["repeat"], errors="coerce").astype("Int64")
        df["mouse"] = df["mouse"].astype("string")
        df["session"] = df["session"].astype("string")
        df["path"] = df["path"].astype("string")
        df["sha256"] = df["sha256"].astype("string")
        df["n_trials"] = pd.to_numeric(df["n_trials"], errors="coerce").astype("Int64")
        df["input_source"] = df["input_source"].astype("string")
        df["input_source_field"] = df["input_source_field"].astype("string")
        df["baseline_kind"] = df["baseline_kind"].astype("string")
    out = Path(dest) if dest is not None else registry_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def load_registry(path: Path | None = None) -> pd.DataFrame:
    src = Path(path) if path is not None else registry_path()
    if not src.exists():
        raise FileNotFoundError(f"saved-output registry missing: {src}")
    return pd.read_parquet(src)


def _load_one_prediction_file(csv_path: Path) -> pd.DataFrame:
    table = pd.read_csv(csv_path)
    n = int(len(table))
    npz_path = csv_path.with_name(_CURVE_NAME)
    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as npz:
            y_parts, p_parts = _split_curves(npz, n)
    else:
        y_parts = [np.array([], dtype=np.float32) for _ in range(n)]
        p_parts = [np.array([], dtype=np.float32) for _ in range(n)]
    eid = table["eid"].astype(str) if "eid" in table.columns else pd.Series([""] * n)
    tix = (
        table["trial_index"].astype(str)
        if "trial_index" in table.columns
        else pd.Series([str(i) for i in range(n)])
    )
    trial_id = eid.str.cat(tix, sep=":")
    mouse = (
        table["mouse_id"].astype(str)
        if "mouse_id" in table.columns
        else pd.Series(pd.NA, index=table.index)
    )
    session = eid
    fold = (
        pd.to_numeric(table["fold"], errors="coerce")
        if "fold" in table.columns
        else pd.Series(pd.NA, index=table.index)
    )
    block = (
        table["fold_id"].astype(str)
        if "fold_id" in table.columns
        else pd.Series(pd.NA, index=table.index)
    )
    onset_true = (
        pd.to_numeric(table["onset_true_s"], errors="coerce")
        if "onset_true_s" in table.columns
        else pd.Series(np.nan, index=table.index, dtype="float64")
    )
    onset_pred = (
        pd.to_numeric(table["onset_pred_s"], errors="coerce")
        if "onset_pred_s" in table.columns
        else pd.Series(np.nan, index=table.index, dtype="float64")
    )
    out = pd.DataFrame(
        {
            "trial_id": trial_id.astype("string"),
            "mouse": mouse.astype("string"),
            "session": session.astype("string"),
            "fold": fold.astype("Int64"),
            "block": block.astype("string"),
            "y_true": y_parts,
            "y_pred": p_parts,
            "onset_true": onset_true.astype("float64"),
            "onset_pred": onset_pred.astype("float64"),
        }
    )
    return out.loc[:, list(_PRED_COLS)]


def load_holdout_pack(path: Path) -> pd.DataFrame:
    """Held-out trials for one `holdout_trials.csv` path."""
    return _load_one_prediction_file(Path(path))


def load_holdout_onsets(path: Path) -> pd.DataFrame:
    """Identity and onset columns from `holdout_trials.csv` (no curves)."""
    csv_path = Path(path)
    header = pd.read_csv(csv_path, nrows=0)
    want = [
        c
        for c in (
            "eid",
            "trial_index",
            "mouse_id",
            "onset_true_s",
            "onset_pred_s",
            "fold",
            "fold_id",
        )
        if c in header.columns
    ]
    table = pd.read_csv(csv_path, usecols=want) if want else pd.read_csv(csv_path, nrows=0)
    n = int(len(table))
    eid = table["eid"].astype(str) if "eid" in table.columns else pd.Series([""] * n)
    tix = (
        table["trial_index"].astype(str)
        if "trial_index" in table.columns
        else pd.Series([str(i) for i in range(n)])
    )
    mouse = (
        table["mouse_id"].astype(str)
        if "mouse_id" in table.columns
        else pd.Series(pd.NA, index=table.index)
    )
    onset_true = (
        pd.to_numeric(table["onset_true_s"], errors="coerce")
        if "onset_true_s" in table.columns
        else pd.Series(np.nan, index=table.index, dtype="float64")
    )
    onset_pred = (
        pd.to_numeric(table["onset_pred_s"], errors="coerce")
        if "onset_pred_s" in table.columns
        else pd.Series(np.nan, index=table.index, dtype="float64")
    )
    return pd.DataFrame(
        {
            "trial_id": eid.str.cat(tix, sep=":").astype("string"),
            "mouse": mouse.astype("string"),
            "session": eid.astype("string"),
            "onset_true": onset_true.astype("float64"),
            "onset_pred": onset_pred.astype("float64"),
        }
    )


def load_predictions(protocol: str, input: str, model: str, config_id: str) -> pd.DataFrame:
    """Held-out trials for one saved pack.

    Returns `trial_id`, `mouse`, `session`, `fold`, `block`, `y_true`, `y_pred`,
    and `onset_true` / `onset_pred` when those columns exist on disk.
    `y_true` / `y_pred` are per-trial float32 arrays reconstructed from
    `holdout_curves.npz` (concatenated bins split by `n_bins`).
    """
    empty = _empty_predictions()
    reg = load_registry()
    want_p = str(protocol).strip().upper()
    want_i = canonicalize_input(input)
    want_m = str(model)
    want_c = str(config_id)
    hit = reg[
        (reg["protocol"].astype(str).str.upper() == want_p)
        & (reg["input"].astype(str) == want_i)
        & (reg["model"].astype(str) == want_m)
        & (reg["config_id"].astype(str) == want_c)
    ]
    if hit.empty:
        stem_hit = reg["config_id"].astype(str).str.endswith("/" + want_c) | (
            reg["config_id"].astype(str) == want_c
        )
        hit = reg[
            (reg["protocol"].astype(str).str.upper() == want_p)
            & (reg["input"].astype(str) == want_i)
            & (reg["model"].astype(str) == want_m)
            & stem_hit
        ]
    if hit.empty:
        return empty
    frames = [_load_one_prediction_file(Path(p)) for p in hit["path"].tolist()]
    return pd.concat(frames, ignore_index=True)[list(_PRED_COLS)]


def _contra_dir() -> Path:
    return legacy_root() / "ModelDataRightContra"


def scores_field(csv_path: Path, name: str) -> object:
    scores = Path(csv_path).with_name(_SCORES_NAME)
    if not scores.exists():
        return None
    sc = pd.read_csv(scores, nrows=1)
    if name not in sc.columns or not len(sc) or pd.isna(sc.iloc[0][name]):
        return None
    return sc.iloc[0][name]


def row_count_mismatch_reason(
    *,
    n_trials: int,
    expected: int,
    path: Path,
    input_variant: str,
    objective: str | None,
) -> str | None:
    """Documented reason when `n_trials != expected`, else None.

    `unexplained` means the mismatch has no recorded cause and must fail a test.
    """
    if int(n_trials) == int(expected):
        return None
    parts = set(Path(path).parts)
    if "LFPFuse" in parts:
        return "lfpfuse_single_fold"
    if "Graph" in parts:
        return "graph_cv"
    obj = str(objective or "").strip().lower()
    if int(n_trials) > int(expected):
        if obj == "direction":
            return "direction_min_bins_1"
        if obj == "onset":
            return "onset_min_bins_2"
        return "unexplained"
    if str(input_variant) in LFP_INPUT_VARIANTS:
        return "lfp_idx_vs_eligible"
    return "usable_idx_vs_n_bins"


def load_behaviour() -> pd.DataFrame:
    """Per-trial behaviour table from `ModelDataRightContra/trials.parquet`.

    Session pickles carry per-bin `dlc_paw_state` / `lp_paw_state`, not the
    k=6 long-delayed cluster ids (449 + 147). Those labels are not joined here.
    """
    path = _contra_dir() / "trials.parquet"
    if not path.exists():
        raise FileNotFoundError(f"behaviour table missing: {path}")
    return pd.read_parquet(path)


def load_cohort_sessions() -> pd.DataFrame:
    """Cohort insertions: `eid`, `pid`, `subject`, `lab`.

    One row per (session, probe). `subject` is `mouse_id` from the trial index.
    `pid` comes from `units.parquet`.
    """
    trials_path = _contra_dir() / "trials.parquet"
    units_path = _contra_dir() / "units.parquet"
    if not trials_path.exists():
        raise FileNotFoundError(f"cohort trials missing: {trials_path}")
    if not units_path.exists():
        raise FileNotFoundError(f"cohort units missing: {units_path}")
    trials = pd.read_parquet(trials_path, columns=["eid", "mouse_id", "lab"])
    sess = (
        trials.drop_duplicates(subset=["eid"])
        .rename(columns={"mouse_id": "subject"})
        .loc[:, ["eid", "subject", "lab"]]
    )
    units = pd.read_parquet(units_path, columns=["eid", "pid"])
    units["eid"] = units["eid"].astype(str)
    units["pid"] = units["pid"].astype(str)
    sess["eid"] = sess["eid"].astype(str)
    out = units.drop_duplicates(subset=["eid", "pid"]).merge(sess, on="eid", how="left")
    return out.loc[:, ["eid", "pid", "subject", "lab"]].reset_index(drop=True)
