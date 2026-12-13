# Census dataset discovery

Metadata-only listing via `one.list_datasets(eid, details=True)` and
`alyx.rest('insertions', 'read')`. No `.lf.cbin` or `.ap.cbin` was downloaded.

Pins from `configs/data.yaml`: release `2023_12`, aggregate tag
`2024_Q2_IBL_et_al_BWM`, spike-sorting revision `2024-05-06`.
`bwm_query(freeze='2023_12_bwm_release')` is a local fixture CSV
(699 insertions, 459 sessions) and does not hit the network.

## Confirmed names (do not guess; these were listed on OpenAlyx)

| Role | Confirmed path / object | Typical size | Download? |
|---|---|---|---|
| Raw LF | `raw_ephys_data/{probe}/_spikeglx_ephysData_g*_t*.imec*.lf.cbin` | 2.8–3.8 GB | **no** |
| LF meta | same stem `.lf.meta` | ~14 kB | metadata listing only |
| Spectral QC | object `ephysSpectralDensityLF` in `raw_ephys_data/{probe}`: `_iblqc_ephysSpectralDensityLF.{power,freqs}.npy` | ~790 kB + 2 kB | yes (small) |
| RMS QC | object `ephysTimeRmsLF` in `raw_ephys_data/{probe}`: `_iblqc_ephysTimeRmsLF.{rms,timestamps}.npy` | ~2–3 MB + 6 kB | yes (small) |
| Histology channels | `alf/{probe}/pykilosort/#2024-05-06#/channels.brainLocationIds_ccf_2017.npy` (also unrevised pykilosort and `electrodeSites.brainLocationIds_ccf_2017.npy`) | 3.2 kB | presence from listing |
| Passive periods | `alf/_ibl_passivePeriods.intervalsTable.csv` (object `passivePeriods`) | ~210 B | yes |
| Trials | `alf/_ibl_trials.table.pqt` (object `trials`, several revisions) | ~50–70 kB | use aggregate `trials.pqt` |
| Probe model | Alyx insertion field `model` (here `3B2`; NP 2.4 expected as `NP2010`) | — | REST metadata |

Dataset-table columns: `id`, `file_size`, `hash`, `exists`, `rel_path`,
`default_revision`, `qc`, `eid`. Collection and revision are encoded in
`rel_path` (`#2024-05-06#` folders). Insertion keys: `model`, `name`,
`serial`, `json` (extended_qc, n_units, …).

Sessions inspected:

- `03063955-2523-47bd-ae57-f7489dd40f15` SWC_038 mrsicflogellab, two probes, 237 datasets
- `004d8fd5-41e7-4f1b-a45b-0d4ad76fe446` MFD_05 churchlandlab_ucla, one probe, 142 datasets
- `6713a4a7-faed-4df2-acab-ee4e63326f8d` NYU-11 angelakilab, one probe, 143 datasets

All four insertions on these sessions have `model=3B2`.

## Session `03063955-2523-47bd-ae57-f7489dd40f15`

Insertions: probe01 `7bd5627e-…` model 3B2; probe00 `9915765e-…` model 3B2.
n_datasets: 237.

### matches `lf.cbin` (n=2)

```
raw_ephys_data/probe00/_spikeglx_ephysData_g0_t0.imec0.lf.cbin  3488460920
raw_ephys_data/probe01/_spikeglx_ephysData_g0_t0.imec1.lf.cbin  3607760709
```

### matches `ephysSpectralDensityLF` (n=4)

```
raw_ephys_data/probe00/_iblqc_ephysSpectralDensityLF.power.npy   790148
raw_ephys_data/probe00/_iblqc_ephysSpectralDensityLF.freqs.npy     2180
raw_ephys_data/probe01/_iblqc_ephysSpectralDensityLF.power.npy   790148
raw_ephys_data/probe01/_iblqc_ephysSpectralDensityLF.freqs.npy     2180
```

### matches `ephysTimeRmsLF` (n=4)

```
raw_ephys_data/probe00/_iblqc_ephysTimeRmsLF.rms.npy         2890708
raw_ephys_data/probe00/_iblqc_ephysTimeRmsLF.timestamps.npy     7636
raw_ephys_data/probe01/_iblqc_ephysTimeRmsLF.rms.npy         2890708
raw_ephys_data/probe01/_iblqc_ephysTimeRmsLF.timestamps.npy     7636
```

### matches `brainLocation` (n=6)

```
alf/probe00/pykilosort/#2024-05-06#/channels.brainLocationIds_ccf_2017.npy  3200
alf/probe01/pykilosort/#2024-05-06#/channels.brainLocationIds_ccf_2017.npy  3200
alf/probe00/pykilosort/channels.brainLocationIds_ccf_2017.npy               3200
alf/probe01/pykilosort/channels.brainLocationIds_ccf_2017.npy               3200
alf/probe00/electrodeSites.brainLocationIds_ccf_2017.npy                    3200
alf/probe01/electrodeSites.brainLocationIds_ccf_2017.npy                    3200
```

### matches `passivePeriods` (n=1)

```
alf/_ibl_passivePeriods.intervalsTable.csv  207
```

### matches `trials.table` (n=3)

```
alf/_ibl_trials.table.pqt                  66386
alf/#2024-07-15#/_ibl_trials.table.pqt     66658
alf/#2025-03-03#/_ibl_trials.table.pqt     67576
```

## Session `004d8fd5-41e7-4f1b-a45b-0d4ad76fe446`

One insertion, probe00, model 3B2. n_datasets: 142.
One `lf.cbin` (3770664359 B). Spectral + RMS QC present. Histology at
`#2024-05-06#`. `passivePeriods` 206 B. Trials table ~55 kB.

## Session `6713a4a7-faed-4df2-acab-ee4e63326f8d`

One insertion, probe00, model 3B2. n_datasets: 143.
One `lf.cbin` (2805962479 B). Spectral + RMS QC present. Histology at
`#2024-05-06#`. `passivePeriods` 210 B. Trials table ~47 kB.

## Follow-up (no re-download)

Motor sessions are reported under three cuts from `units_by_region`
(any MOp/MOs cluster; ≥1 good unit; ≥10 good units in one insertion-region).
The original `motor.parquet` row is cut (a). Top-30 session counts use the
region-eligibility cut (≥10 good units per insertion-region), not cut (a).
The review's mapping-insertion figure is compared to insertions whose loaded
`passivePeriods` table has an RFM interval, not to insertions in sessions
that have any `passivePeriods` table. Counts are in `report.md` under the
census run directory; this file does not repeat them.
