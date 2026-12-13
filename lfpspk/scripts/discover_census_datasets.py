#!/usr/bin/env python3
"""Print dataset records for three BWM insertions. Metadata only; no LF/AP download."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from brainwidemap.bwm_loading import bwm_query
from lfpspk.config import load_data_settings
from lfpspk.experiments.census import freeze_from_release
from lfpspk.io.one_access import get_one


def _records_frame(one, eid: str) -> pd.DataFrame:
    raw = one.list_datasets(eid, details=True)
    if isinstance(raw, pd.DataFrame):
        df = raw.reset_index()
    else:
        df = pd.DataFrame({"rel_path": list(raw)})
    df["eid"] = eid
    return df


def main() -> None:
    settings = load_data_settings()
    freeze = freeze_from_release(settings.release)
    print("pins", settings.release, settings.aggregate_table_tag, settings.spike_sorting_revision)
    print(
        "data.yaml release",
        settings.release,
        "ONE/bwm_query freeze",
        freeze,
        "(ONE needs the bwm_release stem; data.yaml holds the short release pin)",
    )
    bwm = bwm_query(freeze=freeze)
    print("bwm_query columns", list(bwm.columns), "n", len(bwm), "n_eid", bwm["eid"].nunique())
    counts = bwm.groupby("eid").size()
    two = counts[counts >= 2].index[0]
    one_probe = counts[counts == 1].index[0]
    # third: another lab if possible
    labs = bwm.groupby("lab")["eid"].nunique()
    other_lab = [lab for lab in labs.index if lab != bwm.loc[bwm["eid"] == two, "lab"].iloc[0]]
    third = bwm.loc[bwm["lab"] == other_lab[0], "eid"].iloc[0]
    eids = [str(two), str(one_probe), str(third)]
    rows = bwm[bwm["eid"].isin(eids)]
    print(rows.to_string(index=False))

    one = get_one("online")
    out_dir = Path("docs")
    chunks: list[str] = ["# Census dataset discovery\n"]
    chunks.append(
        "Metadata-only listing via `one.list_datasets(eid, details=True)` "
        "and `alyx.rest('insertions', 'read')`. No `.lf.cbin` or `.ap.cbin` was downloaded.\n"
    )
    for eid in eids:
        recs = _records_frame(one, eid)
        print(f"\n=== eid={eid} n_datasets={len(recs)} columns={list(recs.columns)} ===")
        print(recs.head(3).to_string())
        pids = bwm.loc[bwm["eid"] == eid, "pid"].tolist()
        ins_json = []
        for pid in pids:
            rec = one.alyx.rest("insertions", "read", id=str(pid))
            keys = sorted(rec.keys()) if isinstance(rec, dict) else type(rec)
            if isinstance(rec, dict):
                serial = rec.get("serial")
                name = rec.get("name")
                print(f"pid={pid} name={name} model={rec.get('model')} serial={serial} keys={keys}")
                ins_json.append(
                    {
                        "pid": pid,
                        "name": rec.get("name"),
                        "model": rec.get("model"),
                        "serial": rec.get("serial"),
                        "json_keys": list((rec.get("json") or {}).keys())[:40],
                    }
                )
        cols = list(recs.columns)
        chunks.append(f"\n## Session `{eid}`\n")
        chunks.append(f"Insertions: {ins_json}\n")
        chunks.append(f"Dataset-table columns: `{cols}`\n")
        chunks.append(f"n_datasets: {len(recs)}\n")
        blob = recs.astype(str)
        for needle in (
            "lf.cbin",
            "lf.meta",
            "ephysSpectralDensityLF",
            "ephysTimeRmsLF",
            "brainLocation",
            "passivePeriods",
            "trials.table",
            "trials.goCue",
        ):
            hit = blob[
                blob.apply(lambda r: r.str.contains(needle, case=False, na=False).any(), axis=1)
            ]
            chunks.append(f"\n### matches `{needle}` (n={len(hit)})\n")
            if len(hit):
                show_cols = [
                    c
                    for c in [
                        "rel_path",
                        "file_name",
                        "dataset_type",
                        "collection",
                        "revision",
                        "file_size",
                        "name",
                    ]
                    if c in hit.columns
                ]
                if not show_cols:
                    show_cols = hit.columns[:8].tolist()
                chunks.append(hit[show_cols].to_string(index=False))
                chunks.append("\n")
            print(f"  {needle}: {len(hit)}")

    dest = out_dir / "CENSUS_NOTES.md"
    dest.write_text("".join(chunks), encoding="utf-8")
    print("wrote", dest)


if __name__ == "__main__":
    main()
