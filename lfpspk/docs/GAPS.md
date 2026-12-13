# Gaps for prompts 4, 5 and 10

What those prompts need versus what is on disk. Paths are under
`/Users/Stefan/Desktop/BrainMap/BehaviorRes` unless noted. This file does
not invent numbers that are not in the files.

## (i) Held-out predictions for every protocol and input

**Exists, incomplete relative to “every protocol × input × model”.**

Saved prediction files are `holdout_trials.csv` next to `holdout_curves.npz`.
They are registered in `lfpspk/registry/saved_outputs.parquet`.

| Tree | Files | Protocols | Inputs |
|---|---:|---|---|
| `ExperimentsClean/paw_speed/jobs` | 5,191 | LTO / LSO / LMO (full fold grids) | Spike jobs omit the `input` field (treat as spikes). Named suffixes: `lfp`, `spike_lfp`, `electrode`. |
| `LFPFuse/paw_speed/jobs` | 390 | LTO, LSO, LMO — **one fold each** (`lto05`, `cef05f87`, `PL033`) | `spikes`, `lfp`, `lfp_nogamma`, `spike_lfp`, `spike_lfp_nogamma` (78 files each) |
| `Graph/paw_speed/cv/jobs` | 22 | 20 mapped to LSO/LMO; 2 remain `trial_repeat` (interpolation CV, not Clean LTO) | spikes |
| `Modelv1/paw_speed/` | 0 `holdout_trials.csv` | LOSO / LOMO / 10% trial holdout live in `scores.csv` only | spikes |
| **Registry total** | **5,603** | see `registry/saved_outputs.parquet` | canonical `input` is spikes / lfp / fused / **electrode**; `electrode` is `ChannelEncoder` (one token per motor channel), not unit-token fusion. Raw label is `input_variant` (`lfp_nogamma` 78, `spike_lfp_nogamma` 78, `electrode` 270). |

Not found:

- LFPFuse hard-private (or any fuse) on **all 20 LTO blocks** and the remaining LSO/LMO folds. The 390-job screen is `--single-fold`.
- ExperimentsClean spike-only folders labelled `_spikes` (the spike jobs exist; the tag just does not include `input=spikes`).
- Modelv1 / Modelv1Clusters / Heirarchical / PawDiff `holdout_trials.csv`.

Per-file trial counts match that pack’s held-out set (LFPFuse LTO n=265, LSO n=54, LMO n=146; ExperimentsClean LTO block sizes vary with `usable_idx` / `lfp_idx`, e.g. 257–265 on sampled jobs). They are **not** 6,225 (that is the full eligible corpus, not one fold).

## (ii) Behaviour tables

**Exists.**

- Per-trial scalars: `ModelDataRightContra/trials.parquet` (7,191 rows; 6,225 with `n_bins >= 13`). Columns include `mouse_id`, `lab`, `eid`, `trial_index`, `brightness`, `stim_side`, `choice`, `actionTime`, `trialDuration`, `used_paw`, `wheel_paws`, `n_bins`, event times. **No contrast-as-named-column beyond `brightness`; no still/coupled/decoupled in this parquet** (those labels live on the session pickles as `dlc_paw_state` / `lp_paw_state`).
- LFP trial index: `ModelDataRightContraLFP/trials.parquet` (7,191 rows: `eid`, `mouse_id`, `lab`, `line_hz`, `trial_index`, `n_bins`, `has_lfp`).
- Adapter: `lfpspk.io.legacy.load_behaviour()`.
- Eligible (`n_bins >= 13`): 6,225. Trials with `actionTime >= 0.4` s (same count as `firstMovement_times − stimOn_times >= 0.4`): **598**. Review 596 is the size of the two long-delayed k-means clusters in the lab record (449 + 147), not a 400 ms cut, so 598 vs 596 compares two definitions. No `delayed` / `regime` / `rt_bin` / `onset_s` column on this parquet (`rt_bin` is on `holdout_trials.csv`; sticky `onset_s` is computed in `ExperimentsClean.annotate_trials`).
- Session pickles have per-bin `dlc_paw_state` / `lp_paw_state`, not k-means cluster ids. They do not yield 449 and 147, so `load_behaviour()` does not add a `regime` column. Counts from the 20 LTO holdout blocks of one spike model are in `results/legacy_map/30d065d6d0e9/delayed_onset.parquet`.

Not found in the parquet: `pid`, pose validity flags, anatomical-paw re-extraction, k-means long-delayed labels. Pose-state arrays remain in pickles (`sessions/<eid>.pkl`).

## (iii) Saved configuration files

**Mostly absent as files; present as code constants and per-job JSON.**

| Wanted | Status |
|---|---|
| YAML / JSON of the 15-assoc×fuse screen | **No.** `lfpfuse.py` `iter_core` / `iter_pilot` + `DEFAULT_HP`. Each job `metrics.json` stores the `cfg` dict. |
| ExperimentsClean grid | **No YAML.** Module tuples `MODELS`, `EVALS`, `OBJECTIVES`, `LOSSES`, `INPUTS`. `metrics.json` per job. |
| `ExperimentsClean/paw_speed/scores.csv` (aggregated) | **Missing.** Per-job `scores.csv` exist. Dummy tree has an aggregate. |
| `LFPFuse/paw_speed/scores.csv` | **Exists** (390 rows). |
| `pawdiff_config.json` | Exists; PawDiff only. |
| ModelDataRightContra builder script | **Not in the tree.** Folder + `manifest.json` exist. |

## (iv) Per-fold scores behind the manuscript headline numbers

**Partially exists.**

- ExperimentsClean full CV: per-fold `jobs/*/scores.csv` (`fold_concat_r2`, `fold_median_r2`, `n_holdout_trials`, …). There is **no** root `scores.csv`. Derived tables: `lfp_vs_spikes_analysis.json`, HTML reports under `BehaviorRes/`.
- LFPFuse single-fold screen: `LFPFuse/paw_speed/scores.csv` is the complete 390-row table (this is not 20-block LTO).
- Modelv1: `Modelv1/paw_speed/cv/scores.csv` (different protocol: LOSO/LOMO, not Clean LTO/LSO/LMO).

Not found: one file that is the manuscript headline fold list with a documented mapping from each quoted number to `(protocol, input, model, fold)`. Prompt 4/5/10 will need to select rows from the per-job CSVs / `lfp_vs_spikes_analysis.json` rather than a dedicated “headline folds” artefact.

## (v) The session list

**Exists.**

- `ModelDataRightContra/trials.parquet`: 52 `eid`, 32 `mouse_id`, 11 `lab`.
- `ModelDataRightContra/units.parquet`: 52 `eid`, 82 `pid`.
- `ModelDataRightContra/manifest.json`: `n_sessions=52`, dropped session `aad23144-0e52-4eac-80c5-c4ee2decb198`.
- Adapter: `lfpspk.io.legacy.load_cohort_sessions()` → `eid`, `pid`, `subject`, `lab`.

The warehouse cohort CSV (`MOUSELAB/BWM_2023_12_mice_with_motor_cortex_recordings.csv`) is 39 mice / 67 sessions (`fullData.py` `EXPECTED_N_*`). That is **not** the decoder list.

Joined to census `results/census/161cec156872/units_by_region.parquet` (Beryl MOp/MOs): all 52 eids meet definitions (a) and (b); 46 meet (c) (≥10 good units in one insertion-region). None fail (b).

## Other gaps the next prompts will hit

- **ModelData / hemisphere-cut builders** are not `.py` files; only the output folders.
- **Stereo-only session drop** (two one-camera eids) is not in `enrich_and_discretize.py` (that script filters pose-present sessions and `reward == 1` only). The 23,783-trial `DatasetFiltered` manifest already reflects a later cut.
- **Named skill score vs the train template** is not implemented; concat R² uses the held-out-bin mean (`ExperimentsClean.concat_metrics`, `r2_score` at line 749). Dummy self-test jobs (16 `holdout_trials.csv` under `dummy/`) are not in the registry; 4 of those 16 are `mean`/`ar` smoke tests of the baseline, not the saved skill-score predictions.
- **LSO `session` in the registry** is now the full eid (CSV `eid` column / unique 8-character prefix of the 52 cohort eids). Remaining LSO/LMO row-count mismatches vs parquet `n_bins >= 13` are documented in `results/legacy_map/30d065d6d0e9/` (`usable_idx` finite-y bins, `lfp_idx`, LFPFuse single-fold, Graph CV). `test_registry_row_counts` fails on unexplained mismatches.
- **Causal LFP** is not in the saved features (`sosfiltfilt` + Hilbert). Decoder LFP is `_legacy` zero-phase CAR power.
- **Noise cutoff** is not a BehaviorRes constant; IBL `nc_threshold=5` is inside `brainbox.metrics.single_units` when `label` was computed.

## 2026-12-08 — AR is not a data-free baseline

`ar` predicts each bin from the previous observed bin of the same test
trial, so it is not data-free and is never used as a skill-score
baseline. The train-mean template is the only data-free baseline saved.
Registry column `baseline_kind` is `train_mean_template` for model
`mean`, `same_trial_history` for model `ar`, and empty otherwise.

## 2026-12-08 — Two legacy_map runs

`results/legacy_map/30d065d6d0e9` (seed 4, `config_hash`
`83cd7404865716e907ad4f417db854bb3f5c6ef8bbe3280015ca2f4c9c8a8aa3`) is
the run this file cites (`delayed_onset.parquet`; LSO/LMO row-count
notes). `docs/EXISTING_PIPELINE.md`, `scripts/register_saved_outputs.py`,
the tests, and `registry/saved_outputs.parquet` do not name either run
id. `results/legacy_map/762a20b8c51c` (seed 3, same `config_hash`,
earlier mtimes) is not cited. Twelve artefacts have the same SHA-256 in
both directories. Five names differ in hash: `delayed_onset.parquet`,
`lso_mismatch_reasons.parquet`, `lso_rowcounts.parquet`,
`manifest.json`, `report.md`. Only `30d065d6d0e9` holds
`amendments.jsonl` and `registry_snapshot_followup3.json`. Nothing in
either directory and no document in the repository records that one of
the two runs replaces the other; the five files that differ in hash were
compared by hash only, not cell by cell. Both manifests record
`git_commit` null and `git_dirty` false; no commit existed when either
run was written, so `git_dirty` false does not show that the working
tree was clean. Two records were written after the first commit
(`0283a997f1585a8524ac2220dd8ad59f797f9ee0`) and before the next one,
while the working tree held uncommitted changes, so they name a commit
that does not contain the code that wrote them: the `baseline_hash` line
in `762a20b8c51c/amendments.jsonl` (`2026-12-08T22:21:14Z`) and
`registry_hash_check_followup4.json` in `30d065d6d0e9`
(`2026-12-08T22:22:48Z`).
