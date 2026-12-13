"""Brain-Wide Map census from metadata only.

Does not download `.lf.cbin` or `.ap.cbin`. Quality objects smaller than
`quality_max_bytes` are loaded. Dataset names were confirmed in
`docs/CENSUS_NOTES.md`.
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lfpspk.config import AppConfig
from lfpspk.io.one_access import DataUnavailable, download_bwm_aggregate
from lfpspk.provenance import write_run_file, write_run_files

# Confirmed on OpenAlyx (see docs/CENSUS_NOTES.md).
LF_CBIN_SUFFIX = ".lf.cbin"
SPECTRAL_OBJECT = "ephysSpectralDensityLF"
RMS_OBJECT = "ephysTimeRmsLF"
SPECTRAL_POWER = "_iblqc_ephysSpectralDensityLF.power.npy"
SPECTRAL_FREQS = "_iblqc_ephysSpectralDensityLF.freqs.npy"
RMS_FILE = "_iblqc_ephysTimeRmsLF.rms.npy"
RMS_TIMES = "_iblqc_ephysTimeRmsLF.timestamps.npy"
HISTOLOGY_FILE = "channels.brainLocationIds_ccf_2017.npy"
PASSIVE_FILE = "_ibl_passivePeriods.intervalsTable.csv"
TRIALS_FILE = "_ibl_trials.table.pqt"

GOOD_UNIT_RULE = "label >= 1 (IBL good / label 1)"
BWM_TRIAL_RULE = "bwm_include (NaN-free events, firstMovement-stimOn in [0.08, 2] s)"

REVIEW_INSERTIONS = 699
REVIEW_SESSIONS = 459
REVIEW_MICE = 139
REVIEW_LABS = 12
REVIEW_TWO_PROBE = 240
REVIEW_MAPPING_INSERTIONS = 504
REVIEW_MOTOR_SESSIONS = 67
REVIEW_MOTOR_MICE = 39

NP24_MODELS = {"NP2010", "NP2.4", "NP24", "2.4", "NEUROPIXELS2.4", "NP2"}

TOP30_SESSION_CUT = (
    "unique sessions among insertion-regions with at least 10 good units "
    "(label >= 1) in that kept Beryl region (region-eligibility cut; same "
    "threshold as motor definition (c) per named region, not definition (a) "
    "any cluster)"
)


def freeze_from_release(release: str) -> str:
    """Map the data.yaml release pin to a brainwidemap freeze filename stem."""
    if release.endswith("_bwm_release"):
        return release
    return f"{release}_bwm_release"


def is_np24(model: str | None) -> bool:
    raw = str(model or "").strip().upper().replace(" ", "")
    if raw in {"NP1010", "3A", "3B2", "PRB_1_4_0480_1", "PRB_1_4_0480_1_C"}:
        return False
    if raw in NP24_MODELS:
        return True
    return "NP2010" in raw or "NP2.4" in raw or raw.startswith("NP2")


def split_rel_path(rel: str) -> tuple[str, str | None, str]:
    parts = Path(str(rel)).as_posix().split("/")
    revision = None
    kept: list[str] = []
    for part in parts:
        if len(part) >= 3 and part.startswith("#") and part.endswith("#"):
            revision = part[1:-1]
        else:
            kept.append(part)
    filename = kept[-1] if kept else str(rel)
    collection = "/".join(kept[:-1])
    return collection, revision, filename


def _extra(config: AppConfig, key: str, default: Any) -> Any:
    if key in config.extras:
        return config.extras[key]
    return default


def _reason_row(
    entity_type: str,
    entity_id: str,
    reason_code: str,
    **details: Any,
) -> dict[str, Any]:
    row = {
        "entity_type": entity_type,
        "entity_id": str(entity_id),
        "reason_code": reason_code,
    }
    row.update(details)
    return row


def collect_dataset_index(one: Any, eids: list[str]) -> pd.DataFrame:
    """List dataset records for sessions. Metadata only; does not download binaries."""
    frames: list[pd.DataFrame] = []
    eids = list(eids)
    for i, eid in enumerate(eids):
        if i % 50 == 0:
            print(f"dataset listings {i}/{len(eids)}", flush=True)
        rec = one.list_datasets(str(eid), details=True)
        if rec is None:
            continue
        if not isinstance(rec, pd.DataFrame):
            rec = pd.DataFrame({"rel_path": list(rec), "eid": str(eid)})
        else:
            rec = rec.reset_index()
            rec["eid"] = str(eid)
        frames.append(rec)
    if not frames:
        return pd.DataFrame(
            columns=["eid", "rel_path", "file_size", "collection", "revision", "filename"]
        )
    df = pd.concat(frames, ignore_index=True)
    if "rel_path" not in df.columns:
        raise RuntimeError("list_datasets details table has no rel_path")
    parsed = df["rel_path"].map(split_rel_path)
    df["collection"] = [p[0] for p in parsed]
    df["revision"] = [p[1] for p in parsed]
    df["filename"] = [p[2] for p in parsed]
    if "file_size" not in df.columns:
        df["file_size"] = pd.NA
    return df


def _rest_records(recs: Any) -> list[dict[str, Any]]:
    if recs is None:
        return []
    if not isinstance(recs, list):
        recs = list(recs)
    return [r for r in recs if isinstance(r, dict)]


def fetch_insertion_models(one: Any, pids: list[str]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    pids = [str(p) for p in pids]
    wanted = set(pids)

    def _absorb(recs: Any) -> None:
        for rec in _rest_records(recs):
            pid = rec.get("id")
            if pid is None:
                continue
            key = str(pid)
            if key in wanted:
                out[key] = rec.get("model")

    print(f"insertion models listing {len(pids)} pids", flush=True)
    try:
        _absorb(
            one.alyx.rest(
                "insertions",
                "list",
                project="ibl_neuropixel_brainwide_01",
            )
        )
    except Exception:
        pass
    print(f"insertion models after project list {len(out)}/{len(pids)}", flush=True)
    for start in range(0, len(pids), 40):
        chunk = [p for p in pids[start : start + 40] if p not in out]
        if not chunk:
            continue
        for django in ("pk__in," + ",".join(chunk), "id__in," + ",".join(chunk)):
            try:
                _absorb(one.alyx.rest("insertions", "list", django=django))
            except Exception:
                continue
            if all(p in out for p in chunk):
                break
    missing = [p for p in pids if p not in out]
    print(
        f"insertion models before per-pid {len(out)}/{len(pids)} missing={len(missing)}", flush=True
    )
    for i, pid in enumerate(missing):
        if i % 25 == 0:
            print(f"insertion models read {i}/{len(missing)}", flush=True)
        try:
            rec = one.alyx.rest("insertions", "read", id=pid)
        except Exception:
            rec = None
        out[pid] = rec.get("model") if isinstance(rec, dict) else None
    return out


def _probe_lf_rows(index: pd.DataFrame, eid: str, probe: str) -> pd.DataFrame:
    coll = f"raw_ephys_data/{probe}"
    hit = index[(index["eid"].astype(str) == str(eid)) & (index["collection"] == coll)]
    return hit


def lf_file_row(
    index: pd.DataFrame,
    eid: str,
    pid: str,
    probe: str,
    revision: str,
) -> dict[str, Any]:
    hit = _probe_lf_rows(index, eid, probe)
    cbin = hit[hit["filename"].astype(str).str.endswith(LF_CBIN_SUFFIX)]
    spectral = hit[hit["filename"].astype(str).isin([SPECTRAL_POWER, SPECTRAL_FREQS])]
    rms = hit[hit["filename"].astype(str).isin([RMS_FILE, RMS_TIMES])]
    hist = index[
        (index["eid"].astype(str) == str(eid))
        & (index["filename"].astype(str) == HISTOLOGY_FILE)
        & index["collection"].astype(str).map(lambda c, p=probe: p in Path(c).parts)
    ]
    hist_rev = hist[hist["revision"].astype(str) == str(revision)]
    sizes = cbin["file_size"]
    lf_bytes = int(pd.to_numeric(sizes, errors="coerce").fillna(0).sum()) if len(cbin) else 0
    spec_bytes = (
        int(pd.to_numeric(spectral["file_size"], errors="coerce").fillna(0).sum())
        if len(spectral)
        else 0
    )
    rms_bytes = (
        int(pd.to_numeric(rms["file_size"], errors="coerce").fillna(0).sum()) if len(rms) else 0
    )
    return {
        "pid": pid,
        "eid": eid,
        "probe_name": probe,
        "has_lf_cbin": bool(len(cbin)),
        "n_lf_segments": int(len(cbin)),
        "lf_bytes": lf_bytes,
        "has_spectral_qc": SPECTRAL_POWER in set(spectral["filename"].astype(str))
        and SPECTRAL_FREQS in set(spectral["filename"].astype(str)),
        "has_rms_qc": RMS_FILE in set(rms["filename"].astype(str)),
        "has_spectral_quality_objects": (
            SPECTRAL_POWER in set(spectral["filename"].astype(str))
            and RMS_FILE in set(rms["filename"].astype(str))
        ),
        "spectral_bytes": spec_bytes,
        "rms_bytes": rms_bytes,
        "has_histology": bool(len(hist)),
        "has_histology_revision": bool(len(hist_rev)),
        "n_histology_files": int(len(hist)),
    }


def summarise_quality_object(obj: Any) -> dict[str, Any]:
    """Per-channel summaries from ephysTimeRmsLF / ephysSpectralDensityLF."""
    out: dict[str, Any] = {}
    if obj is None:
        return out
    if isinstance(obj, dict):
        rms = obj.get("rms")
        power = obj.get("power")
        if isinstance(rms, np.ndarray) and rms.size:
            arr = np.asarray(rms, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
            med = np.nanmedian(arr, axis=0)
            out["n_rms_channels"] = int(med.size)
            out["median_channel_rms"] = float(np.nanmedian(med))
            out["frac_nan_rms"] = float(np.mean(~np.isfinite(arr)))
        if isinstance(power, np.ndarray) and power.size:
            arr = np.asarray(power, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
            med = np.nanmedian(arr, axis=0)
            out["n_psd_channels"] = int(med.size)
            out["median_channel_psd"] = float(np.nanmedian(med))
    return out


def load_quality(
    one: Any,
    eid: str,
    probe: str,
    *,
    max_bytes: int,
    spectral_bytes: int,
    rms_bytes: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    notes: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    collection = f"raw_ephys_data/{probe}"
    for obj_name, nbytes in ((RMS_OBJECT, rms_bytes), (SPECTRAL_OBJECT, spectral_bytes)):
        if nbytes <= 0:
            continue
        if nbytes > max_bytes:
            notes.append(
                _reason_row(
                    "insertion",
                    eid,
                    "quality_skipped_too_large",
                    probe_name=probe,
                    object=obj_name,
                    nbytes=nbytes,
                )
            )
            continue
        try:
            obj = one.load_object(eid, obj_name, collection=collection, revision=None)
        except Exception as exc:
            notes.append(
                _reason_row(
                    "insertion",
                    eid,
                    "quality_load_failed",
                    probe_name=probe,
                    object=obj_name,
                    error=str(exc),
                )
            )
            continue
        summary.update(summarise_quality_object(obj if isinstance(obj, dict) else {"rms": obj}))
        if isinstance(obj, dict):
            summary.update(summarise_quality_object(obj))
    return summary, notes


def load_passive(one: Any, eid: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    notes: list[dict[str, Any]] = []
    try:
        table = one.load_dataset(
            eid,
            PASSIVE_FILE,
            collection="alf",
            revision=None,
        )
    except (DataUnavailable, Exception) as exc:
        try:
            table = one.load_dataset(eid, "*passivePeriods*", collection="alf", revision=None)
        except Exception as exc2:
            notes.append(_reason_row("session", eid, "passive_load_failed", error=f"{exc}; {exc2}"))
            return {
                "eid": eid,
                "has_passive_periods": False,
                "spontaneous_s": np.nan,
                "rfm_s": np.nan,
                "task_replay_s": np.nan,
            }, notes
    df = table if isinstance(table, pd.DataFrame) else pd.DataFrame(table)

    def _dur(col: str) -> float:
        if col not in df.columns:
            return float("nan")
        series = df[col]
        if "start" in df.index and "stop" in df.index:
            return float(series.loc["stop"] - series.loc["start"])
        if len(series) >= 2:
            return float(series.iloc[-1] - series.iloc[0])
        return float("nan")

    return {
        "eid": eid,
        "has_passive_periods": True,
        "spontaneous_s": _dur("spontaneousActivity"),
        "rfm_s": _dur("RFM"),
        "task_replay_s": _dur("taskReplay"),
    }, notes


def add_atlas_maps(clusters: pd.DataFrame) -> pd.DataFrame:
    from iblatlas.atlas import BrainRegions

    br = BrainRegions()
    out = clusters.copy()
    ids = out["atlas_id"].to_numpy()
    out["beryl"] = br.id2acronym(ids, mapping="Beryl")
    out["cosmos"] = br.id2acronym(ids, mapping="Cosmos")
    return out


def units_by_region(clusters: pd.DataFrame, insertions: pd.DataFrame) -> pd.DataFrame:
    mapped = add_atlas_maps(clusters)
    mapped["pid"] = mapped["pid"].astype(str)
    meta = insertions[["pid", "eid", "subject", "lab"]].drop_duplicates().copy()
    meta["pid"] = meta["pid"].astype(str)
    meta["eid"] = meta["eid"].astype(str)
    drop = [c for c in ("eid", "subject", "lab") if c in mapped.columns]
    mapped = mapped.drop(columns=drop).merge(meta, on="pid", how="left")
    mapped["good"] = pd.to_numeric(mapped["label"], errors="coerce") >= 1.0
    rows = []
    for atlas in ("beryl", "cosmos"):
        grp = mapped.groupby(
            ["pid", "eid", "subject", "lab", atlas],
            dropna=False,
            observed=True,
        )
        for keys, part in grp:
            pid, eid, subject, lab, region = keys
            rows.append(
                {
                    "pid": pid,
                    "eid": eid,
                    "subject": subject,
                    "lab": lab,
                    "atlas": atlas,
                    "region": region,
                    "n_good": int(part["good"].sum()),
                    "n_clusters": int(len(part)),
                    "median_x": float(pd.to_numeric(part.get("x"), errors="coerce").median())
                    if "x" in part.columns
                    else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def region_eligibility(
    units: pd.DataFrame,
    *,
    atlas: str = "beryl",
    min_good: int = 10,
    min_insertions: int = 6,
    min_mice: int = 3,
    min_labs: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return kept-region table and exclusion rows. Nothing is dropped silently."""
    sub = units[(units["atlas"] == atlas) & (~units["region"].isin(["void", "root"]))]
    exclusions: list[dict[str, Any]] = []
    for _, row in units[units["atlas"] == atlas].iterrows():
        if row["region"] in {"void", "root"}:
            exclusions.append(
                _reason_row(
                    "insertion_region",
                    f"{row['pid']}:{row['region']}",
                    "void_or_root",
                    atlas=atlas,
                )
            )
        elif int(row["n_good"]) < min_good:
            exclusions.append(
                _reason_row(
                    "insertion_region",
                    f"{row['pid']}:{row['region']}",
                    "insertion_region_lt_10_good",
                    atlas=atlas,
                    n_good=int(row["n_good"]),
                    min_good=min_good,
                )
            )
    qualifying = sub[sub["n_good"] >= min_good]
    kept_rows = []
    for region, part in qualifying.groupby("region"):
        n_ins = int(part["pid"].nunique())
        n_mice = int(part["subject"].nunique())
        n_labs = int(part["lab"].nunique())
        n_sess = int(part["eid"].nunique())
        reasons = []
        if n_ins < min_insertions:
            reasons.append("region_lt_6_qualifying_insertions")
        if n_mice < min_mice:
            reasons.append("region_lt_3_mice")
        if n_labs < min_labs:
            reasons.append("region_lt_2_labs")
        if reasons:
            for code in reasons:
                exclusions.append(
                    _reason_row(
                        "region",
                        str(region),
                        code,
                        atlas=atlas,
                        n_qualifying_insertions=n_ins,
                        n_mice=n_mice,
                        n_labs=n_labs,
                        n_sessions=n_sess,
                    )
                )
            continue
        kept_rows.append(
            {
                "atlas": atlas,
                "region": region,
                "n_qualifying_insertions": n_ins,
                "n_sessions": n_sess,
                "n_mice": n_mice,
                "n_labs": n_labs,
                "n_good_units": int(part["n_good"].sum()),
                "kept": True,
            }
        )
    kept = pd.DataFrame(kept_rows)
    excl = pd.DataFrame(exclusions)
    return kept, excl


def _hemi_counts(part: pd.DataFrame) -> tuple[int, int, int]:
    n_left = n_right = n_both = 0
    if part is None or part.empty or "eid" not in part.columns:
        return 0, 0, 0
    for _, sp in part.groupby("eid"):
        xs = pd.to_numeric(sp["median_x"], errors="coerce")
        left = bool((xs < 0).any())
        right = bool((xs > 0).any())
        if left and right:
            n_both += 1
        elif left:
            n_left += 1
        elif right:
            n_right += 1
    return n_left, n_right, n_both


def _motor_units(units: pd.DataFrame) -> pd.DataFrame:
    return units[(units["atlas"] == "beryl") & (units["region"].isin(["MOp", "MOs"]))].copy()


MOTOR_DEFINITION_A = "any cluster in MOp or MOs"
MOTOR_DEFINITION_B = "at least 1 good unit (label >= 1) in MOp or MOs"
MOTOR_DEFINITION_C = "at least 10 good units in one MOp/MOs insertion-region"


def motor_summary(units: pd.DataFrame, insertions: pd.DataFrame) -> pd.DataFrame:
    """Definition (a): any MOp/MOs cluster. Kept unchanged as the 75/41 line."""
    motor = _motor_units(units)
    cols = [
        "region",
        "n_sessions",
        "n_mice",
        "n_labs",
        "n_insertions",
        "n_left",
        "n_right",
        "n_both",
        "in_prompt3_cohort",
    ]
    if motor.empty:
        return pd.DataFrame(columns=cols)

    rows = []
    for region, part in motor.groupby("region"):
        n_left, n_right, n_both = _hemi_counts(part)
        rows.append(
            {
                "region": region,
                "n_sessions": int(part["eid"].nunique()),
                "n_mice": int(part["subject"].nunique()),
                "n_labs": int(part["lab"].nunique()),
                "n_insertions": int(part["pid"].nunique()),
                "n_left": n_left,
                "n_right": n_right,
                "n_both": n_both,
                "in_prompt3_cohort": pd.NA,
            }
        )
    n_left, n_right, n_both = _hemi_counts(motor)
    rows.append(
        {
            "region": "MOp+MOs",
            "n_sessions": int(motor["eid"].nunique()),
            "n_mice": int(motor["subject"].nunique()),
            "n_labs": int(motor["lab"].nunique()),
            "n_insertions": int(motor["pid"].nunique()),
            "n_left": n_left,
            "n_right": n_right,
            "n_both": n_both,
            "in_prompt3_cohort": pd.NA,
        }
    )
    return pd.DataFrame(rows)


def motor_definitions(units: pd.DataFrame) -> pd.DataFrame:
    """Three stated motor-session cuts from units_by_region. Does not change motor.parquet."""
    motor = _motor_units(units)
    if len(motor):
        n_clusters = pd.to_numeric(motor["n_clusters"], errors="coerce").fillna(0)
        n_good = pd.to_numeric(motor["n_good"], errors="coerce").fillna(0)
    else:
        n_clusters = pd.Series(dtype=float)
        n_good = pd.Series(dtype=float)
    specs = (
        ("a", MOTOR_DEFINITION_A, n_clusters >= 1),
        ("b", MOTOR_DEFINITION_B, n_good >= 1),
        ("c", MOTOR_DEFINITION_C, n_good >= 10),
    )
    rows = []
    for code, meaning, mask in specs:
        part = motor.loc[mask] if len(motor) else motor.iloc[0:0]
        n_left, n_right, n_both = _hemi_counts(part)
        rows.append(
            {
                "definition": code,
                "meaning": meaning,
                "n_sessions": int(part["eid"].nunique()) if len(part) else 0,
                "n_mice": int(part["subject"].nunique()) if len(part) else 0,
                "n_labs": int(part["lab"].nunique()) if len(part) else 0,
                "n_insertions": int(part["pid"].nunique()) if len(part) else 0,
                "n_left": n_left,
                "n_right": n_right,
                "n_both": n_both,
            }
        )
    return pd.DataFrame(rows)


def rfm_mapping_counts(passive: pd.DataFrame, insertions: pd.DataFrame) -> pd.DataFrame:
    """Insertions/sessions whose loaded passivePeriods table has an RFM interval."""
    p = passive.copy()
    ins = insertions.copy()
    p["eid"] = p["eid"].astype(str)
    ins["eid"] = ins["eid"].astype(str)
    rfm = (
        pd.to_numeric(p["rfm_s"], errors="coerce")
        if "rfm_s" in p.columns
        else pd.Series(np.nan, index=p.index)
    )
    p["has_rfm_interval"] = rfm.notna()
    any_pass = (
        p["has_passive_periods"].fillna(False).astype(bool)
        if "has_passive_periods" in p.columns
        else pd.Series(False, index=p.index)
    )
    rfm_eids = set(p.loc[p["has_rfm_interval"], "eid"].astype(str))
    pass_eids = set(p.loc[any_pass, "eid"].astype(str))
    n_ins_rfm = int(ins["eid"].isin(rfm_eids).sum())
    n_ins_any = int(ins["eid"].isin(pass_eids).sum())
    return pd.DataFrame(
        [
            {
                "n_sessions_any_passive": int(any_pass.sum()),
                "n_insertions_any_passive": n_ins_any,
                "n_sessions_rfm_interval": int(p["has_rfm_interval"].sum()),
                "n_insertions_rfm_interval": n_ins_rfm,
            }
        ]
    )


def trial_session_stats(trials: pd.DataFrame) -> pd.DataFrame:
    n = (
        pd.to_numeric(trials["n_trials"], errors="coerce")
        if len(trials)
        else pd.Series(dtype=float)
    )
    return pd.DataFrame(
        [
            {
                "n_sessions": int(len(trials)),
                "min_trials": int(n.min()) if n.notna().any() else pd.NA,
                "median_trials": float(n.median()) if n.notna().any() else pd.NA,
            }
        ]
    )


def exclusion_reason_counts(
    exclusions: pd.DataFrame,
    *,
    insertions: pd.DataFrame,
    trials: pd.DataFrame,
    units: pd.DataFrame,
    kept: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-reason tallies and kept+excluded=input checks. Flags are not silent drops."""
    excl = (
        exclusions.copy()
        if exclusions is not None and len(exclusions)
        else pd.DataFrame(columns=["entity_type", "entity_id", "reason_code"])
    )
    reason_rows = []
    acct_rows = []

    def _reasons(table: str, subset: pd.DataFrame) -> None:
        if subset.empty or "reason_code" not in subset.columns:
            return
        tagged = subset.assign(_reason=subset["reason_code"].astype(str))
        for code, part in tagged.groupby("_reason", sort=True):
            reason_rows.append(
                {
                    "table": table,
                    "reason_code": str(code),
                    "n": int(len(part)),
                    "n_unique_entities": int(part["entity_id"].nunique())
                    if "entity_id" in part.columns
                    else int(len(part)),
                }
            )

    ins_ex = (
        excl[excl["entity_type"] == "insertion"]
        if "entity_type" in excl.columns
        else excl.iloc[0:0]
    )
    _reasons("insertions", ins_ex)
    n_ins = int(len(insertions))
    pids = (
        set(insertions["pid"].astype(str))
        if len(insertions) and "pid" in insertions.columns
        else set()
    )
    flagged_ins = set(ins_ex["entity_id"].astype(str)) if len(ins_ex) else set()
    n_ins_excl = len(flagged_ins & pids)
    n_ins_kept = n_ins - n_ins_excl
    n_unmatched = len(flagged_ins - pids)
    acct_rows.append(
        {
            "table": "insertions",
            "n_input": n_ins,
            "n_kept": n_ins_kept,
            "n_excluded": n_ins_excl,
            "n_kept_plus_excluded": n_ins_kept + n_ins_excl,
            "n_reason_rows": int(len(ins_ex)),
            "n_unmatched_entity_ids": n_unmatched,
            "accounting_ok": n_ins_kept + n_ins_excl == n_ins,
        }
    )

    sess_ex = (
        excl[excl["entity_type"] == "session"] if "entity_type" in excl.columns else excl.iloc[0:0]
    )
    _reasons("sessions", sess_ex)
    n_sess = int(trials["eid"].nunique()) if len(trials) else 0
    eids = set(trials["eid"].astype(str)) if len(trials) and "eid" in trials.columns else set()
    flagged_sess = set(sess_ex["entity_id"].astype(str)) if len(sess_ex) else set()
    n_sess_excl = len(flagged_sess & eids) if eids else len(flagged_sess)
    n_sess_kept = n_sess - n_sess_excl
    acct_rows.append(
        {
            "table": "sessions",
            "n_input": n_sess,
            "n_kept": n_sess_kept,
            "n_excluded": n_sess_excl,
            "n_kept_plus_excluded": n_sess_kept + n_sess_excl,
            "n_reason_rows": int(len(sess_ex)),
            "n_unmatched_entity_ids": len(flagged_sess - eids) if eids else 0,
            "accounting_ok": n_sess_kept + n_sess_excl == n_sess,
        }
    )

    for atlas in ("beryl", "cosmos"):
        ir = (
            units[units["atlas"] == atlas]
            if len(units) and "atlas" in units.columns
            else units.iloc[0:0]
        )
        n_ir = int(len(ir))
        ir_ex = (
            excl[excl["entity_type"] == "insertion_region"]
            if "entity_type" in excl.columns
            else excl.iloc[0:0]
        )
        if "atlas" in ir_ex.columns:
            ir_ex = ir_ex[ir_ex["atlas"].astype(str) == atlas]
        _reasons(f"region_eligibility_insertion_region_{atlas}", ir_ex)
        n_ir_excl = int(ir_ex["entity_id"].nunique()) if len(ir_ex) else 0
        n_ir_kept = n_ir - n_ir_excl
        acct_rows.append(
            {
                "table": f"region_eligibility_insertion_region_{atlas}",
                "n_input": n_ir,
                "n_kept": n_ir_kept,
                "n_excluded": n_ir_excl,
                "n_kept_plus_excluded": n_ir_kept + n_ir_excl,
                "n_reason_rows": int(len(ir_ex)),
                "n_unmatched_entity_ids": 0,
                "accounting_ok": n_ir_kept + n_ir_excl == n_ir,
            }
        )
        void = {"void", "root"}
        qual = (
            ir[(~ir["region"].isin(void)) & (pd.to_numeric(ir["n_good"], errors="coerce") >= 10)]
            if len(ir)
            else ir
        )
        n_reg_in = int(qual["region"].nunique()) if len(qual) else 0
        kept_a = (
            kept[kept["atlas"] == atlas]
            if len(kept) and "atlas" in kept.columns
            else kept.iloc[0:0]
        )
        n_reg_kept = int(len(kept_a))
        reg_ex = (
            excl[excl["entity_type"] == "region"]
            if "entity_type" in excl.columns
            else excl.iloc[0:0]
        )
        if "atlas" in reg_ex.columns:
            reg_ex = reg_ex[reg_ex["atlas"].astype(str) == atlas]
        _reasons(f"region_eligibility_region_{atlas}", reg_ex)
        n_reg_excl = int(reg_ex["entity_id"].nunique()) if len(reg_ex) else 0
        acct_rows.append(
            {
                "table": f"region_eligibility_region_{atlas}",
                "n_input": n_reg_in,
                "n_kept": n_reg_kept,
                "n_excluded": n_reg_excl,
                "n_kept_plus_excluded": n_reg_kept + n_reg_excl,
                "n_reason_rows": int(len(reg_ex)),
                "n_unmatched_entity_ids": 0,
                "accounting_ok": n_reg_kept + n_reg_excl == n_reg_in,
            }
        )

    reasons = pd.DataFrame(reason_rows)
    accounting = pd.DataFrame(acct_rows)
    return reasons, accounting


def attach_prompt3_cohort(motor: pd.DataFrame, session_eids: list[str] | None) -> pd.DataFrame:
    """Hook for prompt 3: mark motor sessions that sit in the 52-session list."""
    out = motor.copy()
    if session_eids is None:
        out["in_prompt3_cohort"] = pd.NA
        return out
    wanted = {str(e) for e in session_eids}
    if "eid" in out.columns:
        out["in_prompt3_cohort"] = out["eid"].astype(str).isin(wanted)
    return out


def trial_counts(trials: pd.DataFrame, eids: list[str]) -> pd.DataFrame:
    rows = []
    trials = trials.copy()
    trials["eid"] = trials["eid"].astype(str)
    has_include = "bwm_include" in trials.columns
    has_rt = {"firstMovement_times", "stimOn_times"}.issubset(trials.columns)
    for eid in eids:
        part = trials[trials["eid"] == str(eid)]
        n = int(len(part))
        if has_include:
            n_mask = int(part["bwm_include"].fillna(False).astype(bool).sum())
        elif has_rt:
            rt = part["firstMovement_times"] - part["stimOn_times"]
            n_mask = int(((rt >= 0.08) & (rt <= 2.0)).sum())
        else:
            n_mask = 0
        rows.append(
            {
                "eid": str(eid),
                "n_trials": n,
                "n_bwm_mask": n_mask,
                "at_least_400": n >= 400,
            }
        )
    return pd.DataFrame(rows)


def two_probe_table(insertions: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    counts = insertions.groupby("eid").size()
    eids = counts[counts >= 2].index.astype(str)
    beryl = units[(units["atlas"] == "beryl") & (~units["region"].isin(["void", "root"]))]
    rows = []
    for eid in eids:
        probes = insertions[insertions["eid"].astype(str) == str(eid)]
        for _, ins in probes.iterrows():
            regs = beryl[beryl["pid"].astype(str) == str(ins["pid"])]["region"].dropna().unique()
            rows.append(
                {
                    "eid": str(eid),
                    "pid": ins["pid"],
                    "probe_name": ins["probe_name"],
                    "n_probes_in_session": int(counts.loc[eid]),
                    "beryl_regions": ",".join(sorted(map(str, regs))),
                }
            )
    return pd.DataFrame(rows)


def build_census_tables(
    *,
    insertions: pd.DataFrame,
    dataset_index: pd.DataFrame,
    clusters: pd.DataFrame,
    trials: pd.DataFrame,
    config: AppConfig,
    one: Any | None = None,
    download_quality: bool = False,
    load_passive_fn=None,
) -> dict[str, pd.DataFrame]:
    settings = config.data
    revision = settings.spike_sorting_revision
    min_good = int(_extra(config, "min_good_units", 10))
    min_ins = int(_extra(config, "min_qualifying_insertions", 6))
    min_mice = int(_extra(config, "min_mice", 3))
    min_labs = int(_extra(config, "min_labs", 2))
    max_bytes = int(_extra(config, "quality_max_bytes", 20_000_000))

    exclusions: list[dict[str, Any]] = []
    lf_rows = []
    quality_rows = []
    n_ins = len(insertions)
    for i, (_, ins) in enumerate(insertions.iterrows()):
        if download_quality and i % 25 == 0:
            print(f"quality/listings {i}/{n_ins}", flush=True)
        row = lf_file_row(
            dataset_index,
            str(ins["eid"]),
            str(ins["pid"]),
            str(ins["probe_name"]),
            revision,
        )
        row["is_np24"] = bool(ins.get("is_np24", False))
        if row["is_np24"]:
            exclusions.append(
                _reason_row("insertion", ins["pid"], "np24", probe_model=ins.get("probe_model"))
            )
        if not row["has_lf_cbin"]:
            exclusions.append(_reason_row("insertion", ins["pid"], "no_lf_cbin"))
        if row["n_lf_segments"] > 1:
            exclusions.append(
                _reason_row(
                    "insertion",
                    ins["pid"],
                    "multiple_lf_segments",
                    n_lf_segments=row["n_lf_segments"],
                )
            )
        if not row["has_spectral_quality_objects"]:
            exclusions.append(_reason_row("insertion", ins["pid"], "no_spectral_quality_objects"))
        if not row["has_histology"]:
            exclusions.append(_reason_row("insertion", ins["pid"], "no_histology"))
        if download_quality and one is not None:
            summary, notes = load_quality(
                one,
                str(ins["eid"]),
                str(ins["probe_name"]),
                max_bytes=max_bytes,
                spectral_bytes=int(row["spectral_bytes"]),
                rms_bytes=int(row["rms_bytes"]),
            )
            exclusions.extend(notes)
            quality_rows.append({"pid": ins["pid"], "eid": ins["eid"], **summary})
        lf_rows.append(row)
    lf_files = pd.DataFrame(lf_rows)

    trial_tbl = trial_counts(trials, insertions["eid"].astype(str).unique().tolist())
    for _, tr in trial_tbl.iterrows():
        if not tr["at_least_400"]:
            exclusions.append(
                _reason_row("session", tr["eid"], "below_400_trials", n_trials=int(tr["n_trials"]))
            )

    passive_rows = []
    for eid in insertions["eid"].astype(str).unique():
        listed = dataset_index[
            (dataset_index["eid"].astype(str) == eid)
            & (dataset_index["filename"].astype(str) == PASSIVE_FILE)
        ]
        rec = {
            "eid": eid,
            "has_passive_periods": bool(len(listed)),
            "spontaneous_s": np.nan,
            "rfm_s": np.nan,
            "task_replay_s": np.nan,
        }
        notes: list[dict[str, Any]] = []
        if rec["has_passive_periods"] and one is not None:
            fn = load_passive_fn or load_passive
            rec, notes = fn(one, eid)
        exclusions.extend(notes)
        if not rec.get("has_passive_periods"):
            exclusions.append(_reason_row("session", eid, "no_passive_periods"))
        passive_rows.append(rec)
    passive = pd.DataFrame(passive_rows)

    units = units_by_region(clusters, insertions)
    missing_pids = set(insertions["pid"].astype(str)) - set(units["pid"].astype(str).unique())
    for pid in sorted(missing_pids):
        exclusions.append(_reason_row("insertion", pid, "cluster_table_missing_pid"))

    kept_b, excl_b = region_eligibility(
        units,
        atlas="beryl",
        min_good=min_good,
        min_insertions=min_ins,
        min_mice=min_mice,
        min_labs=min_labs,
    )
    kept_c, excl_c = region_eligibility(
        units,
        atlas="cosmos",
        min_good=min_good,
        min_insertions=min_ins,
        min_mice=min_mice,
        min_labs=min_labs,
    )
    kept = pd.concat([kept_b, kept_c], ignore_index=True)
    exclusions.extend(excl_b.to_dict("records") if len(excl_b) else [])
    exclusions.extend(excl_c.to_dict("records") if len(excl_c) else [])

    two = two_probe_table(insertions, units)
    if two.empty:
        two = pd.DataFrame(
            columns=["eid", "pid", "probe_name", "n_probes_in_session", "beryl_regions"]
        )
    motor = motor_summary(units, insertions)
    quality = pd.DataFrame(quality_rows) if quality_rows else pd.DataFrame(columns=["pid", "eid"])
    excl_df = (
        pd.DataFrame(exclusions)
        if exclusions
        else pd.DataFrame(columns=["entity_type", "entity_id", "reason_code"])
    )
    defs = motor_definitions(units)
    rfm = rfm_mapping_counts(passive, insertions)
    tstats = trial_session_stats(trial_tbl)
    reasons, acct = exclusion_reason_counts(
        excl_df,
        insertions=insertions,
        trials=trial_tbl,
        units=units,
        kept=kept,
    )

    insertions_out = insertions.copy()
    if "pid" in lf_files.columns:
        insertions_out = insertions_out.merge(
            lf_files[
                [
                    "pid",
                    "has_lf_cbin",
                    "has_spectral_quality_objects",
                    "has_histology",
                    "n_lf_segments",
                    "lf_bytes",
                ]
            ],
            on="pid",
            how="left",
        )

    tables = {
        "insertions": insertions_out,
        "lf_files": lf_files,
        "units_by_region": units,
        "trials": trial_tbl,
        "two_probe_sessions": two,
        "passive": passive,
        "region_eligibility": kept,
        "motor": motor,
        "quality": quality,
        "exclusions": excl_df,
        "motor_definitions": defs,
        "rfm_mapping": rfm,
        "trial_session_stats": tstats,
        "exclusion_reason_counts": reasons,
        "exclusion_accounting": acct,
    }
    return {k: _stable(v) for k, v in tables.items()}


def _stable(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df if df is not None else pd.DataFrame()
    cols = [
        c
        for c in df.columns
        if c
        in {
            "table",
            "definition",
            "pid",
            "eid",
            "atlas",
            "region",
            "reason_code",
            "entity_id",
            "probe_name",
        }
    ]
    if not cols:
        cols = list(df.columns[:3])
    return df.sort_values(cols, kind="mergesort").reset_index(drop=True)


FOLLOWUP_TABLE_NAMES = frozenset(
    {
        "motor_definitions",
        "rfm_mapping",
        "trial_session_stats",
        "exclusion_reason_counts",
        "exclusion_accounting",
    }
)


def _parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    files = [
        (f"{name}.parquet", _parquet_bytes(df))
        for name, df in tables.items()
        if name not in FOLLOWUP_TABLE_NAMES
    ]
    write_run_files(out_dir, files, reason="census tables")


def persist_followup_tables(out_dir: Path) -> dict[str, pd.DataFrame]:
    """Derive motor a/b/c, RFM, exclusion, and trial stats from existing parquet."""
    dest = Path(out_dir)
    units = pd.read_parquet(dest / "units_by_region.parquet")
    insertions = pd.read_parquet(dest / "insertions.parquet")
    trials = pd.read_parquet(dest / "trials.parquet")
    passive = pd.read_parquet(dest / "passive.parquet")
    kept = pd.read_parquet(dest / "region_eligibility.parquet")
    excl_path = dest / "exclusions.parquet"
    exclusions = pd.read_parquet(excl_path) if excl_path.exists() else pd.DataFrame()
    reasons, acct = exclusion_reason_counts(
        exclusions,
        insertions=insertions,
        trials=trials,
        units=units,
        kept=kept,
    )
    out = {
        "motor_definitions": _stable(motor_definitions(units)),
        "rfm_mapping": _stable(rfm_mapping_counts(passive, insertions)),
        "trial_session_stats": _stable(trial_session_stats(trials)),
        "exclusion_reason_counts": _stable(reasons),
        "exclusion_accounting": _stable(acct),
    }
    tests_path = dest / "census_tests.parquet"
    if tests_path.exists():
        out["census_tests"] = pd.read_parquet(tests_path)
    write_run_files(
        dest,
        [
            (f"{name}.parquet", _parquet_bytes(df))
            for name, df in out.items()
            if name != "census_tests"
        ],
        reason="census follow-up tables",
    )
    return out


def _int_cell(val: Any) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "NA"
    try:
        if pd.isna(val):
            return "NA"
    except (TypeError, ValueError):
        pass
    return str(int(val))


def write_report(out_dir: Path, *, config: AppConfig) -> Path:
    """One-page report. Every number is read from parquet under out_dir."""
    follow = persist_followup_tables(out_dir)
    ins = pd.read_parquet(out_dir / "insertions.parquet")
    lf = pd.read_parquet(out_dir / "lf_files.parquet")
    trials = pd.read_parquet(out_dir / "trials.parquet")
    two = pd.read_parquet(out_dir / "two_probe_sessions.parquet")
    passive = pd.read_parquet(out_dir / "passive.parquet")
    kept = pd.read_parquet(out_dir / "region_eligibility.parquet")
    motor = pd.read_parquet(out_dir / "motor.parquet")
    defs = follow["motor_definitions"]
    rfm = follow["rfm_mapping"]
    tstats = follow["trial_session_stats"]
    reasons = follow["exclusion_reason_counts"]
    acct = follow["exclusion_accounting"]
    settings = config.data

    n_ins = int(len(ins))
    n_sess = int(ins["eid"].nunique())
    n_mice = int(ins["subject"].nunique())
    n_labs = int(ins["lab"].nunique())
    n_lf = int(lf["has_lf_cbin"].fillna(False).sum())
    n_qc = int(lf["has_spectral_quality_objects"].fillna(False).sum())
    n_hist = int(lf["has_histology"].fillna(False).sum())
    n_np24 = int(ins["is_np24"].fillna(False).sum()) if "is_np24" in ins.columns else 0
    n_two = int(two["eid"].nunique()) if len(two) else 0
    n_pass = int(passive["has_passive_periods"].fillna(False).sum()) if len(passive) else 0
    med_sp = (
        float(passive.loc[passive["has_passive_periods"], "spontaneous_s"].median())
        if n_pass
        else float("nan")
    )
    med_rfm = (
        float(passive.loc[passive["has_passive_periods"], "rfm_s"].median())
        if n_pass
        else float("nan")
    )
    med_tr = (
        float(passive.loc[passive["has_passive_periods"], "task_replay_s"].median())
        if n_pass
        else float("nan")
    )
    n_400 = int(trials["at_least_400"].fillna(False).sum()) if len(trials) else 0
    kept_b = kept[kept["atlas"] == "beryl"] if len(kept) else kept
    n_kept = int(len(kept_b))
    top = (
        kept_b.sort_values(["n_sessions", "region"], ascending=[False, True]).head(30)
        if n_kept
        else kept_b
    )

    motor_combo = motor[motor["region"] == "MOp+MOs"] if len(motor) else motor
    if len(motor_combo):
        m = motor_combo.iloc[0]
        motor_line = (
            f"MOp+MOs sessions={int(m['n_sessions'])}, mice={int(m['n_mice'])}, "
            f"labs={int(m['n_labs'])}, hemisphere left={int(m['n_left'])} "
            f"right={int(m['n_right'])} both={int(m['n_both'])} "
            f"(prompt-3 cohort column is NA until prompt 3). "
            f"Definition (a): {MOTOR_DEFINITION_A}."
        )
    else:
        motor_line = (
            "MOp+MOs: no insertion-regions in the clusters table. "
            f"Definition (a): {MOTOR_DEFINITION_A}."
        )

    mapping_insertions = int(lf["pid"].nunique()) if "has_spectral_quality_objects" in lf else 0
    rfm0 = rfm.iloc[0] if len(rfm) else None
    n_sess_any = int(rfm0["n_sessions_any_passive"]) if rfm0 is not None else n_pass
    n_ins_any = int(rfm0["n_insertions_any_passive"]) if rfm0 is not None else 0
    n_sess_rfm = int(rfm0["n_sessions_rfm_interval"]) if rfm0 is not None else 0
    n_ins_rfm = int(rfm0["n_insertions_rfm_interval"]) if rfm0 is not None else 0
    ts0 = tstats.iloc[0] if len(tstats) else None
    min_trials = _int_cell(ts0["min_trials"]) if ts0 is not None else "NA"
    med_trials_val = ts0["median_trials"] if ts0 is not None else float("nan")
    med_trials = (
        f"{float(med_trials_val):.3f}" if ts0 is not None and pd.notna(med_trials_val) else "NA"
    )

    def _def_row(code: str) -> pd.Series | None:
        hit = defs[defs["definition"].astype(str) == code] if len(defs) else defs
        return hit.iloc[0] if len(hit) else None

    def_b = _def_row("b")
    b_sess = int(def_b["n_sessions"]) if def_b is not None else 0
    b_mice = int(def_b["n_mice"]) if def_b is not None else 0

    min_good = _extra(config, "min_good_units", 10)
    min_qi = _extra(config, "min_qualifying_insertions", 6)
    min_mice_r = _extra(config, "min_mice", 3)
    min_labs_r = _extra(config, "min_labs", 2)
    rev = settings.spike_sorting_revision
    agg = settings.aggregate_table_tag
    lines = [
        "# BWM census (metadata only)",
        "",
        "## Decision rules (written before looking at review estimates as targets)",
        "",
        "- Positive rule: this experiment is a census; it reports counts, "
        "it does not reject a null.",
        "- Equivalence rule: review estimates are not equivalence bounds. "
        "Differences are reported; code is not tuned to close them.",
        "",
        "## Filters (convention g)",
        "",
        f"- Good units: `{GOOD_UNIT_RULE}` on `{agg}` clusters table; "
        f"spike-sorting revision `{rev}`. No probe-QC exclusion (prompt 23).",
        f"- BWM trial mask: `{BWM_TRIAL_RULE}`.",
        f"- Region eligibility: insertion-region has ≥{min_good} good units; "
        f"region kept with ≥{min_qi} such insertion-regions from ≥{min_mice_r} "
        f"mice and ≥{min_labs_r} labs.",
        "- Neuropixels 2.4 insertions are flagged (`is_np24`) and recorded "
        "under reason `np24`; they stay in the tables.",
        "- No `.lf.cbin` or `.ap.cbin` was downloaded. LF presence is from dataset listings.",
        "",
        "## Counts",
        "",
        f"- Insertions {n_ins}, sessions {n_sess}, mice {n_mice}, labs {n_labs}.",
        f"- Insertions with an LF file: {n_lf}.",
        "- Insertions with spectral-quality objects "
        f"(`ephysSpectralDensityLF` and `ephysTimeRmsLF`): {n_qc}.",
        f"- Insertions with histology anatomy (`{HISTOLOGY_FILE}`): {n_hist}.",
        f"- Neuropixels 2.4 count: {n_np24}.",
        f"- Two-probe sessions: {n_two}.",
        f"- Sessions with passivePeriods (any table): {n_sess_any}; "
        f"insertions in those sessions: {n_ins_any}; median durations "
        f"spontaneous={med_sp:.3f} s, RFM={med_rfm:.3f} s, "
        f"task-replay={med_tr:.3f} s.",
        "- Insertions whose passivePeriods table has a receptive-field-mapping "
        f"interval: {n_ins_rfm} (matching sessions: {n_sess_rfm}).",
        f"- Sessions with at least 400 trials: {n_400} of {int(len(trials))}; "
        f"min trials per session={min_trials}; median trials per session={med_trials}.",
        f"- Kept Beryl regions: {n_kept}.",
        "",
        "### Top 30 kept Beryl regions by sessions",
        "",
        f"Session-count cut: {TOP30_SESSION_CUT}.",
        "",
    ]
    if n_kept:
        lines.append("| region | sessions | mice | labs | qualifying insertions | good units |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for _, r in top.iterrows():
            lines.append(
                f"| {r['region']} | {int(r['n_sessions'])} | {int(r['n_mice'])} | "
                f"{int(r['n_labs'])} | {int(r['n_qualifying_insertions'])} | "
                f"{int(r['n_good_units'])} |"
            )
    else:
        lines.append("(none)")
    lines += [
        "",
        "## Motor (MOp, MOs)",
        "",
        motor_line,
        "",
        "The definition (a) line above is kept from `motor.parquet`. "
        "Definitions (b) and (c) are added beside it from `motor_definitions.parquet`.",
        "",
        "| definition | meaning | sessions | mice | labs | left | right | both |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    if len(defs):
        for _, row in defs.iterrows():
            lines.append(
                f"| {row['definition']} | {row['meaning']} | "
                f"{_int_cell(row['n_sessions'])} | {_int_cell(row['n_mice'])} | "
                f"{_int_cell(row['n_labs'])} | {_int_cell(row['n_left'])} | "
                f"{_int_cell(row['n_right'])} | {_int_cell(row['n_both'])} |"
            )
    else:
        lines.append("| (none) | | | | | | | |")
    lines += [
        "",
        "## Exclusions (reason codes and partition)",
        "",
        "Reason-code counts are row counts (one entity can carry several codes). "
        "Partition rows use unique entities: kept + excluded = input.",
        "",
        "| table | reason_code | n | n_unique_entities |",
        "|---|---|---:|---:|",
    ]
    if len(reasons):
        for _, row in reasons.iterrows():
            n_unique = (
                row["n_unique_entities"] if "n_unique_entities" in reasons.columns else row["n"]
            )
            lines.append(
                f"| {row['table']} | {row['reason_code']} | "
                f"{_int_cell(row['n'])} | {_int_cell(n_unique)} |"
            )
    else:
        lines.append("| (none) | | | |")
    lines += [
        "",
        "| table | n_input | n_kept | n_excluded | n_kept_plus_excluded | accounting_ok |",
        "|---|---:|---:|---:|---:|---|",
    ]
    if len(acct):
        for _, row in acct.iterrows():
            lines.append(
                f"| {row['table']} | {_int_cell(row['n_input'])} | "
                f"{_int_cell(row['n_kept'])} | {_int_cell(row['n_excluded'])} | "
                f"{_int_cell(row['n_kept_plus_excluded'])} | {bool(row['accounting_ok'])} |"
            )
    else:
        lines.append("| (none) | | | | | |")
    lines += [
        "",
        "## Review estimates (comparison only, not targets)",
        "",
        f"- insertions {n_ins} − {REVIEW_INSERTIONS} = {n_ins - REVIEW_INSERTIONS}",
        f"- sessions {n_sess} − {REVIEW_SESSIONS} = {n_sess - REVIEW_SESSIONS}",
        f"- mice {n_mice} − {REVIEW_MICE} = {n_mice - REVIEW_MICE}",
        f"- labs {n_labs} − {REVIEW_LABS} = {n_labs - REVIEW_LABS}",
        f"- two-probe sessions {n_two} − {REVIEW_TWO_PROBE} = {n_two - REVIEW_TWO_PROBE}",
        "- insertions whose passivePeriods table has an RFM interval "
        f"{n_ins_rfm} − {REVIEW_MAPPING_INSERTIONS} = {n_ins_rfm - REVIEW_MAPPING_INSERTIONS} "
        f"(not insertions in sessions with any passivePeriods table, which is {n_ins_any})",
        "- MOp+MOs definition (b) "
        f"({MOTOR_DEFINITION_B}) sessions {b_sess} − {REVIEW_MOTOR_SESSIONS} = "
        f"{b_sess - REVIEW_MOTOR_SESSIONS}",
        "- MOp+MOs definition (b) "
        f"({MOTOR_DEFINITION_B}) mice {b_mice} − {REVIEW_MOTOR_MICE} = "
        f"{b_mice - REVIEW_MOTOR_MICE}",
        "",
        f"Unused listing count mapping_insertions_listed={mapping_insertions}.",
        "",
        "Source parquet: insertions, lf_files, trials, two_probe_sessions, "
        "passive, region_eligibility, motor, motor_definitions, rfm_mapping, "
        "trial_session_stats, exclusion_reason_counts, exclusion_accounting, exclusions.",
    ]
    tests = follow.get("census_tests")
    if tests is not None and len(tests):
        n_census = int(len(tests))
        n_new = (
            int(tests["new_since_prompt_1"].fillna(False).sum())
            if "new_since_prompt_1" in tests.columns
            else n_census
        )
        n_prompt1 = int(tests["prompt_1_count"].iloc[0]) if "prompt_1_count" in tests.columns else 0
        n_orig = (
            int(tests["original_census_count"].iloc[0])
            if "original_census_count" in tests.columns
            else 0
        )
        suite = n_prompt1 + n_orig
        lines += [
            "",
            "## Census tests",
            "",
            f"- Prompt 1 collected tests: {n_prompt1}.",
            f"- Census tests collected: {n_census}; new since prompt 1: {n_new}.",
            f"- Prompt-1 + original-census suite size: {suite}; "
            f"of those, original census tests new since prompt 1: {n_orig}.",
            "",
        ]
        for _, row in tests.iterrows():
            lines.append(f"- `{row['name']}`")
    write_run_file(
        out_dir,
        "report.md",
        "\n".join(lines) + "\n",
        reason="census report.md",
    )
    return Path(out_dir) / "report.md"


def load_bwm_insertions(one: Any, config: AppConfig) -> pd.DataFrame:
    from brainwidemap.bwm_loading import bwm_query

    freeze = freeze_from_release(config.data.release)
    bwm = bwm_query(one=unwrap_maybe(one), freeze=freeze)
    bwm = bwm.copy()
    bwm["pid"] = bwm["pid"].astype(str)
    bwm["eid"] = bwm["eid"].astype(str)
    models = fetch_insertion_models(one, bwm["pid"].tolist())
    bwm["probe_model"] = bwm["pid"].map(lambda p: models.get(str(p)))
    bwm["is_np24"] = bwm["probe_model"].map(is_np24)
    return bwm


def unwrap_maybe(one: Any) -> Any:
    from lfpspk.io.one_access import unwrap_one

    return unwrap_one(one)


def run_census(
    *,
    one: Any,
    config: AppConfig,
    out_dir: Path,
    clusters: pd.DataFrame | None = None,
    trials: pd.DataFrame | None = None,
    insertions: pd.DataFrame | None = None,
    dataset_index: pd.DataFrame | None = None,
    download_quality: bool | None = None,
) -> dict[str, pd.DataFrame]:
    settings = config.data
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    if insertions is None:
        insertions = load_bwm_insertions(one, config)
    if dataset_index is None:
        eids = insertions["eid"].astype(str).unique().tolist()
        dataset_index = collect_dataset_index(one, eids)
        write_run_file(
            dest,
            "dataset_index.parquet",
            _parquet_bytes(dataset_index),
            reason="census dataset_index",
        )
    if clusters is None:
        with tempfile.TemporaryDirectory() as tmp:
            path = download_bwm_aggregate(one, "clusters", settings.aggregate_table_tag, Path(tmp))
            rel = f"aggregates/{path.name}"
            write_run_file(dest, rel, path.read_bytes(), reason="census aggregate clusters")
            clusters = pd.read_parquet(dest / rel)
    if trials is None:
        with tempfile.TemporaryDirectory() as tmp:
            path = download_bwm_aggregate(one, "trials", settings.aggregate_table_tag, Path(tmp))
            rel = f"aggregates/{path.name}"
            write_run_file(dest, rel, path.read_bytes(), reason="census aggregate trials")
            trials = pd.read_parquet(dest / rel)
    if download_quality is None:
        download_quality = bool(_extra(config, "download_quality", True))
    tables = build_census_tables(
        insertions=insertions,
        dataset_index=dataset_index,
        clusters=clusters,
        trials=trials,
        config=config,
        one=one,
        download_quality=download_quality,
        load_passive_fn=load_passive,
    )
    write_tables(tables, dest)
    write_report(dest, config=config)
    return tables
