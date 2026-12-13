# Existing manuscript pipeline (BehaviorRes)

Read-only map of the code and saved outputs that already exist. Nothing
here was re-run. Paths are under `/Users/Stefan/Desktop/BrainMap/BehaviorRes`
unless noted. Sibling construction folders (`Database`, `ModelData*`) are
gitignored but present on disk.

Expected review counts (52 sessions, 32 mice, 6,225 eligible trials) are
predictions to test, not targets. Counts below are from the files.

## Where the artefacts live

| Role | Path |
|---|---|
| Warehouse (BWM motor sessions) | `Database/`, `DatabaseDiscretized/` |
| Pose + rewarded | `DatasetFiltered/`, `DatasetFilteredDiscretized/` |
| Decoder parent | `ModelData/` |
| Right-paw / left-hemisphere corpus | `ModelDataRightContra/` |
| LFP band-power pickles | `ModelDataRightContraLFP/` |
| Set-encoder CV (LTO / LSO / LMO) | `ExperimentsClean.py` → `ExperimentsClean/paw_speed/jobs/` |
| 15-assoc×fuse screen (plus extras) | `lfpfuse.py` → `LFPFuse/paw_speed/jobs/` |
| Formulation A (older CV) | `Modelv1.py` → `Modelv1/paw_speed/` (scores, no `holdout_trials.csv`) |

Do not treat nested `BehaviorRes/BehaviorRes/` copies as current.

## Entry points

Launch from `BehaviorRes/` (cluster wrappers in `slurm/`).

### Dataset construction

```
python fullData.py                  # Database: 39 mice / 67 sessions (script constants)
python fullData.py --eid <eid>
python fullData.py --index-only
python enrich_and_discretize.py     # native velocity + 20 ms bins; DatasetFiltered = pose session + reward==1
python label_wheel_paws.py          # wheel_paws on the warehouses
python rescale_paw_speed.py         # right-camera ×2, 2D hypot speed
python rebuild_wheel_paw_traces.py [--only-contra]
python build_lfp_features.py        # ModelDataRightContraLFP from OpenAlyx LF
python build_lfp_features.py --index-only
```

No `.py` in this tree writes `ModelData/`, `ModelDataLeft/`, `ModelDataRight/`,
`ModelDataLeftIpsi/`, or `ModelDataRightContra/`. Those folders exist (manifests
dated 2026-09-30). The hemisphere cut (keep `allen_x < 0`, drop session if
`< 5` MOp/MOs remain) is described in `writeup2.txt` §20, not as a script.

### Decoders

```
python Modelv1.py --self-test
python ExperimentsClean.py --self-test
python ExperimentsClean.py --single-fold --list-jobs
python ExperimentsClean.py --single-fold --job 0 --device auto
bash slurm/submit_clean.sh --single-fold
bash slurm/submit_clean.sh                 # every LTO / LSO / LMO fold
python ExperimentsClean.py --aggregate

python lfpfuse.py --self-test
python lfpfuse.py --single-fold --list-jobs
bash slurm/submit_fuse.sh --single-fold    # default/pilot grid
python lfpfuse.py --single-fold --aggregate
```

`--grid` on `lfpfuse.py`: `default`/`pilot` (assoc × fuse plus one-at-a-time
extras), `core` (15 assoc × fuse only), `arch`, `full`.

Inputs: `ExperimentsClean.py` `spikes | lfp | spike_lfp | electrode`;
`lfpfuse.py` adds `lfp_nogamma | spike_lfp_nogamma`.

### Outputs written per job (`<OUT>/jobs/<index>_<tag>/`)

`holdout_trials.csv`, `holdout_curves.npz`, `scores.csv`, `metrics.json`,
`status.json`, `epochs.log`, `canvas_questions.json`, `model.pt` (not used here).

Job directories are named by `slurm_utils.tag_of(cfg)` (joined config values).
Spike-only ExperimentsClean configs omit the `input` key, so those folders do
not end in `_spikes`.

## Inputs, outputs, formats

### `ModelDataRightContra`

- `manifest.json`: `n_mice=32`, `n_sessions=52`, `n_trials=7191`, `n_units=9597`,
  `binsize_s=0.02`, `min_motor_cortex_units=5`, dropped eid
  `aad23144-0e52-4eac-80c5-c4ee2decb198` (KS023 2019-12-10, `<5` motor units
  after the hemisphere subset).
- `trials.parquet`: one row per trial (32 columns). Includes `n_bins`,
  `used_paw`, `wheel_paws`, `brightness`, `actionTime`, `trialDuration`,
  `stimOn_times`, `feedback_times`, `firstMovement_times`. No `pid`.
- `units.parquet`: `unit_idx`, `uuid`, `pid`, `probe_name`, `brain_area`,
  CCF `allen_*`. All 9597 units have `allen_x < 0`.
- `sessions/<eid>.pkl`: units table + per-trial `spike_counts` `(n_bins, n_units)`,
  pose/wheel traces, scalars.

`used_paw` and `wheel_paws` are `right` on all 7191 rows.

### `ModelDataRightContraLFP`

- `manifest.json`: 52 sessions, 7191 trials, six bands, `fs_lfp=250`, `fs_power=50`.
- Per-session pickle: `power_car_s20` (median-referenced band power on the 20 ms
  grid). Decoders read this key (`ExperimentsClean.attach_lfp`, `lfpfuse.attach_fuse`).

### Held-out predictions

CSV columns (ExperimentsClean / LFPFuse `write_pack`): identity
(`eval`, `fold`, `fold_id`, `model`, `objective`, `loss`, optional `input`,
`eid`, `mouse_id`, `trial_index`) plus per-trial metrics and
`onset_true_s` / `onset_pred_s`. Time series are **not** in the CSV.
`holdout_curves.npz` stores concatenated `y` and `pred` with `n_bins` and
`trial_i` to split them.

`lfpspk.io.legacy.load_predictions` joins those two files.

## Configuration options (code constants, not YAML)

There is no experiment YAML for this pipeline. Knobs live in the `.py` files
and are copied into each job's `metrics.json` / `scores.csv`.

| File | Options |
|---|---|
| `fullData.py` | `SPIKE_REVISION="2024-05-06"`, `MIN_QC=1.0`, `MIN_RT=0.08`, `MAX_RT=2.0`, `LIKELIHOOD_THR=0.95` |
| `enrich_and_discretize.py` | `BINSIZE=0.02`, left-closed right-open spike bins, pose at `t_right` |
| `Modelv1.py` | `MIN_BINS=13`, `MIN_UNITS=5`, `MAX_BINS=128`, `VAL_FRAC=0.12`, `D_MODEL=64`, `SEED=0` |
| `ExperimentsClean.py` | `LTO_FRAC=0.05`, `N_LTO=20`, `ONSET_THR=150.0` px/s, `ONSET` sticky=2 bins (via `sticky_onset_s`), models / objectives / losses / inputs as module tuples; `--single-fold` uses LTO fold 5 (`lto05`), LSO `cef05f87`, LMO `PL033` |
| `lfpfuse.py` | `ASSOCIATIONS`, `FUSIONS`, `POS_MODES`, `ENCODERS`, `TEMPORALS`, `INPUT_MODES`, `DEFAULT_HP` |
| `build_lfp_features.py` | `BUTTER_ORDER=4`, `HP_HZ=0.1`, six `BANDS`, lab `LINE_HZ`, `car_median` |

## Units actually used

File/line: motor mask `Modelv1.motor_mask` at `Modelv1.py:241–243`; corpus
load `Modelv1.load_corpus` at `:333–421` (`MIN_UNITS = 5` at `:62`).
Warehouse QC `fullData.py` `MIN_QC = 1.0` at `:43`, keep `label >= MIN_QC`
at `:526` and `:551`. Counts from `ModelDataRightContra/units.parquet` are
in **Sessions, mice, trials actually used** above.

## Unit-quality filter actually applied

In `fullData.py` (the warehouse the later folders copy):

1. `SpikeSortingLoader.load_spike_sorting(revision="2024-05-06", good_units=True)`
2. After `merge_clusters`, keep rows with `label >= MIN_QC` where `MIN_QC = 1.0`
3. Intersect with BWM aggregate `clusters.pqt` uuids that also have `label >= 1.0`

There is **no** `noise_cutoff` assignment in BehaviorRes. The IBL cluster
`label` used here is produced by `brainbox.metrics.single_units` with
`METRICS_PARAMS['noise_cutoff']['nc_threshold'] = 5` (fail if
`cutoff > nc_threshold`). `brainwidemap.load_good_units` likewise filters
`clusters_labeled['label'] >= qc` with default `qc=1.0` and does not take a
noise-cutoff argument.

Decoder loaders (`Modelv1.load_corpus`) further require `>= 5` MOp/MOs units
(`brain_area` startswith `MOp` or `MOs`) and do not re-apply QC.

## Sessions, mice, trials actually used

From `ModelDataRightContra/trials.parquet` and `manifest.json`:

| Cut | Sessions | Mice | Trials | Labs |
|---|---:|---:|---:|---:|
| RightContra folder | 52 | 32 | 7,191 | 11 |
| `n_bins >= 13` (decoder-eligible) | 52 | 32 | **6,225** | 11 |

Units in `units.parquet` (52 sessions; no `label` column on this table — QC
was applied when the warehouse was built):

| Cut | n | vs manuscript |
|---|---:|---|
| Rows (all `allen_x < 0`) | 9,597 | 9,597 − 9,597 = 0 |
| Left motor `brain_area` startswith `MOp` or `MOs` | 2,408 | 2,408 − 2,408 = 0 |

Motor units per session: min 5, median 39, max 226. `pid` nunique = 82.

Spike-sorting revision / aggregate-table tag: **cannot be recovered from the
data paths**. `ModelDataRightContra/manifest.json` has no revision field;
`units.parquet` paths are local `ModelDataRightContra/{sessions,units.parquet}`.
The warehouse builder constant is `fullData.py` `SPIKE_REVISION = "2024-05-06"`
(line 42), which is code, not a path on these files.

Review prediction 52 / 32 / 6,225: **no difference** on those three numbers.
Labs in the folder are 11 (wittenlab is absent after the KS023-era cuts).
The folder itself is 7,191 trials; 966 trials with `n_bins` in 8–12 are
dropped at load time (`MIN_BINS = 13`), not stored in a separate folder.

`Modelv1.load_corpus` also drops trials that fail `paw_is_wheel_paw`
(`used_paw == "right"` and `wheel_paws == "right"`). On this folder both
fields are already `right` for every row.

## Spike-only vs fused: same units? same anatomy?

### ExperimentsClean (`bind_input`)

- `spikes` and `spike_lfp` use the **same** `unit_spikes` / `unit_xyz` /
  `unit_areas` (motor units from `load_corpus`). Fusion stacks six LFP bands
  onto each unit via `unit_to_ch`; it does not drop or add units.
- `lfp` replaces tokens with motor **electrodes** (`lfp_xyz`, `lfp_areas`).
- `electrode` is one token per motor channel (pooled spikes + bands).

Anatomy flag is a **model** choice, not an input choice:

| Model | `use_anatomy` | Spike-only | Fused (`spike_lfp`) |
|---|---|---|---|
| `attn_a1_gru` | False | no CCF / area embed | same units, still no CCF / area embed |
| `attn_a1_transformer` | False | same | same |
| `attn_anat_transformer` | True | unit CCF + area | **same unit CCF + area** |
| `hierarchical` | False | same units | same units, still no anatomy |
| `gnn_*` | region GNN uses vocab | same unit tokens | same unit tokens |

LFP-only anatomical transformer uses **electrode** CCF/areas, not the unit set.

### LFPFuse (`attach_fuse` + `FuseSequence`)

- Spike-only (`input=spikes`) and fused (`spike_lfp`, `spike_lfp_nogamma`)
  share the same motor `unit_spikes` from `load_corpus`.
- `SpikeEncoder` / `LFPEncoder` default `use_area=True` for both.
- FuseHead `pos` is **electrode** geometry (`atlas` / `probe` / `depth` /
  `local` / `none`), applied after units are scattered onto channels. Spike-only
  still scatter-pools onto electrodes, so electrode `pos` is present unless
  `pos=none`. Unit CCF xyz is stored on the batch but the default instant
  spike encoder does not consume xyz (area embedding + rate + quality only).

## Six LFP bands (`build_lfp_features.py`)

File/line: `BUTTER_ORDER = 4` at `build_lfp_features.py:45`; band edges
`BANDS` at `:49–56`; zero-phase `sosfiltfilt` in `filtfilt_sos` at `:155–158`
(`padtype="odd"`); `car_median` at `:211–219`; applied at `:645`.

| Band | Hz |
|---|---|
| delta | 0.5–4 |
| theta | 4–8 |
| alpha | 8–13 |
| beta | 13–30 |
| low_gamma | 30–55 |
| high_gamma | 65–100 |

- Butterworth SOS, **order 4**, **zero-phase** `sosfiltfilt` (`padtype="odd"`).
- Pipeline: anti-alias lowpass → resample to 250 Hz → 0.1 Hz highpass →
  lab-wise IIR notch (50 or 60 Hz and first harmonic, Q=30), all filtfilt.
- Reference used by the decoder: **common-average median** (`car_median`) then
  Hilbert envelope squared, binned by mean on `[t_left, t_right)`.
  Bipolar-adjacent (5–45 µm) is also stored (`power_bip_s20`) but models read
  `power_car_s20`.
- Not causal. lfpspk conventions mark this as `_legacy`.

## Movement onset

File/line: detector `Modelv1.sticky_onset_s` at `Modelv1.py:1464–1475`
(default `sticky=2`); threshold `ExperimentsClean.ONSET_THR = 150.0` at
`ExperimentsClean.py:94`; applied when annotating the corpus at
`ExperimentsClean.py:182`.

First time `|y|` stays `>= 150` px/s for **2 consecutive 20 ms bins** (40 ms).
NaN if it never happens. Predicted onset is the same detector on `pred`.
This is not IBL `firstMovement_times` and not the still/coupled/decoupled
state machine in `enrich_and_discretize.py`.

## Pose tracker and likelihood

File/line: decoder prefers LP then DLC in `Modelv1.trial_behaviors` at
`Modelv1.py:264–270`; warehouse load at `fullData.py:375–396`
(`load_pose(..., likelihood_thr=0.0)` then `likelihood_threshold`);
threshold `LIKELIHOOD_THR = 0.95` at `fullData.py:46`.

- Trackers: Lightning Pose and DLC. `Modelv1.trial_behaviors` prefers LP
  (`lp_speed` / `lp_vx` / …) and falls back to DLC.
- `fullData.py`: `sess_loader.load_pose(..., likelihood_thr=0.0)` then
  `brainbox.behavior.dlc.likelihood_threshold(df, LIKELIHOOD_THR)` with
  **`LIKELIHOOD_THR = 0.95`**. Sub-threshold samples become NaN; holes are not
  interpolated across.
- Speed: 2D `hypot(vx, vy)` after `rescale_paw_speed.py` (right camera ×2).

## Template baseline

File/line: `ExperimentsClean.mean_curve` at `ExperimentsClean.py:1818–1862`;
`ar_curve` at `:1865–1885`. Dispatched from the training loop at `:2071`.

`ExperimentsClean.mean_curve`: per-bin mean of training-set `paw_speed`,
truncated or last-value-padded to each test trial's length. Onset for this
baseline is the mean of finite training onsets, not the sticky detector on
the mean curve. The `ar` baseline copies `y[t-1]`.

These are models `mean` and `ar` in the ExperimentsClean grid.

## Skill score

File/line: there is **no** function named skill score. Concatenated R² is
`sklearn.metrics.r2_score` imported at `ExperimentsClean.py:70` and applied
in `concat_metrics` at `:730–749` (per-trial R² at `:707`). SST is the
held-out-bin mean, not a saved train-template file.

Headline fold numbers are `fold_concat_r2` and the median of per-trial R²
(`fold_median_r2`). Concatenated R² is 1 − SSE/SST **relative to the mean of
the concatenated held-out bins**, not relative to the train template.

## Pooled training scaler

File/line: `Modelv1.y_scaler_from` at `Modelv1.py:708–729`; called from
`ExperimentsClean.py:2038`. LFP scaler `ExperimentsClean.fit_lfp_scaler` at
`:369–386`.

`Modelv1.y_scaler_from(trials, train_idx)`: concatenate finite target bins
(and `train_bins` when set) across **training** trials; return mean and std
(std floored at `1e-6`). Applied as z-scoring of `y` during training;
metrics are reported in raw units after invert.

LFP: `ExperimentsClean.fit_lfp_scaler` does the same on `log10(power + 1)`
over training trials, then `bind_input` z-scores bands. Geometry / rate
stats (`fit_unit_stats`, `fit_fuse_stats`) are also train-only.

## Cross-validation protocols (code)

- **LTO**: 20 sequential blocks, `k = floor(0.05 × n)` trials per session in
  session order; remainder always in train (`ExperimentsClean.lto_folds`).
- **LSO**: leave one session out, only mice with `>= 2` sessions.
- **LMO**: leave one mouse out.

LFPFuse `--single-fold` (the 390 saved jobs) is **one** fold per eval, not
the 20-block LTO / full LSO / full LMO. ExperimentsClean `paw_speed/jobs`
holds the full-grid CSVs (5,191 `holdout_trials.csv`).

## Spike binning

`enrich_and_discretize.bin_spikes`: `bin_idx = floor(t / 0.02)` into
`[t_left, t_right)` (left-closed, right-open). Wheel and paw traces are
linearly interpolated at `t_right`. Decoders then use `log1p` of those
counts (`Modelv1.load_corpus`).

## Line-reference pin (2026-12-08)

Line numbers in this file hold only for the BehaviorRes files whose
SHA-256 hashes are recorded in `registry/legacy_pins.json` (paths
relative to the BehaviorRes root). Verify them with
`python scripts/verify_legacy_pins.py`. Date: 2026-12-08.
