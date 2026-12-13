# lfpspk contract

Module purposes, the prompt that fills each, and current status.
Later prompts update the **Status** column only.

Tooling added in prompt 1 (not science): `pyproject.toml`, `uv.lock`, `Makefile`, `.pre-commit-config.yaml`, `ruff`, `pytest`. Optional extra `gpu` installs `torch` (locked in `uv.lock`, not installed by `make setup`). Dev extra installs `ruff`, `pytest`, `pre-commit`.

`brainwidemap` is installed from `https://github.com/int-brain-lab/paper-brain-wide-map.git` (README: clone then `pip install -e .`). uv cannot combine `git` + `editable`, so `uv.lock` pins commit `118fc36cb3602934466ad2c6087c2b3b441f9f1f`. Transitive extras from that repo's `requirements.txt`: `ipython` (and the ibllib stack already listed). Hatchling is the build backend.

IBL release pins (`release`, `aggregate_table_tag`, `spike_sorting_revision`) live only in `configs/data.yaml`.

| Module | Purpose | Prompt | Status |
|---|---|---|---|
| `lfpspk/config.py` | Load YAML into pydantic; `run_id`; `rng_for` | 1 | done |
| `lfpspk/provenance.py` | Append-only run dirs: `run_open.json` once (`code_files`, `code_tree_sha256` next to `git_commit`); `manifest.json` once with `closed`, outputs SHA-256, and `outcome` (`completed` / `abandoned`); `write_run_file`; `verify_run` (table columns `superseded_by`, `code_commit`); `write_baseline`; `abandon_run`; `supersede_run` (amendment `kind` superseded, field `by`); `attach_code_commit` (amendment `kind` code_commit, field `commit`) | 2 | done |
| `lfpspk/io/one_access.py` | `get_one`, cache, retries, `FakeOne`, `DataUnavailable` | 1 | done |
| `lfpspk/io/cohort.py` | Session/mouse cohort for the BWM programme | later | stub |
| `lfpspk/io/legacy.py` | Load legacy analysis artefacts without rewriting them; `verify_registry_files`; `load_holdout_pack`; `load_holdout_onsets` | 3 | done |
| `lfpspk/io/legacy_pins.py` | Pin and verify BehaviorRes code/data files this repo depends on | 3 | done |
| `docs/EXISTING_PIPELINE.md` | Map of BehaviorRes entry points, filters, CV, LFP, scalers | 3 | done |
| `docs/GAPS.md` | What prompts 4/5/10 need vs what is on disk | 3 | done |
| `registry/saved_outputs.parquet` | One row per saved `holdout_trials.csv` | 3 | done |
| `scripts/register_saved_outputs.py` | Build the saved-output registry from BehaviorRes | 3 | done |
| `scripts/pin_legacy_files.py` | Write `registry/legacy_pins.json` (refuses if it exists) | 3 | done |
| `scripts/verify_legacy_pins.py` | Verify BehaviorRes files against the pin file | 3 | done |
| `scripts/verify_registry_files.py` | Re-hash every registry saved-output path | 3 | done |
| `lfpspk/features/spikes.py` | Spike-count / timing features | later | stub |
| `lfpspk/features/field.py` | Causal LFP / field features | later | stub |
| `lfpspk/features/normalise.py` | Train-only scalers and normalisation | later | stub |
| `lfpspk/baselines.py` | Baseline onset-time predictors | later | stub |
| `lfpspk/splits.py` | Mouse-aware train/holdout splits | later | stub |
| `lfpspk/stats/mouse_level.py` | Mouse-weighted inference: cluster bootstrap, wild-cluster-t, sign-flip, REML | 4 | done |
| `lfpspk/stats/power.py` | Power / sample-size: `sd_diff`, `mde`, `mice_needed`, `tost_power`, `design_effect_interval` | 4 | done |
| `lfpspk/decisions.py` | Pre-registered positive and equivalence rules | later | stub |
| `lfpspk/sim/tier_a.py` | Tier A simulations | later | stub |
| `lfpspk/sim/hybrid.py` | Hybrid simulations | later | stub |
| `lfpspk/sim/tier_b.py` | Tier B simulations | later | stub |
| `lfpspk/models/__init__.py` | Model implementations | later | stub |
| `lfpspk/experiments/__init__.py` | Experiment entry points | 2 | done |
| `lfpspk/experiments/rg0.py` | Mouse-level re-reporting, power, audits from saved outputs | 4 | done |
| `scripts/run_rg0.py` | Preflight input checks then RG-0 run under `results/rg0/{run_id}/` | 4 | done |
| `scripts/compare_runs.py` | Print cells of two RG-0 run directories that differ by more than 1e-9 | 4 | done |
| `lfpspk/experiments/census.py` | BWM metadata census (LF listings, units, trials, passive, eligibility; motor a/b/c, RFM interval, exclusion tallies) | 2 | done |
| `scripts/run_census.py` | Run census and write `results/census/{run_id}/` | 2 | done |
| `scripts/verify_run.py` | Verify run directories against manifests and amendments; table columns `outcome`, `superseded_by`, and `code_commit`; `--current PARENT_DIR` prints unsuperseded completed siblings (exit 0 iff exactly one) | 2 | done |
| `scripts/abandon_run.py` | Close a failed open run: `manifest.json` with `outcome` abandoned | 3 | done |
| `scripts/supersede_run.py` | Mark a completed run replaced: one `amendments.jsonl` line (`kind` superseded, field `by`); manifest and outputs unchanged | 4 | done |
| `scripts/attach_code_commit.py` | Attach a git commit that matches recorded `code_files`: one `amendments.jsonl` line (`kind` code_commit, field `commit`, `files_checked`); manifest and outputs unchanged | 4 | done |
| `scripts/refresh_census_report.py` | Rebuild census `report.md` from existing parquet (no download) | 2 | done |
| `scripts/discover_census_datasets.py` | Confirm dataset names on three sessions | 2 | done |
| `docs/CENSUS_NOTES.md` | Confirmed OpenAlyx dataset names and sizes | 2 | done |
| `scripts/` | Other report scripts | later | stub |
| `configs/data.yaml` | IBL release, aggregate-table tag, spike-sorting revision, cache | 1 | done |
| `docs/CONVENTIONS.md` | Replication, causality, locking, reporting rules | 1 | done |
| `docs/CONTRACT.md` | This table | 1 | done |
| `.cursor/rules/lfpspk.mdc` | Always-on Cursor rule: read contract/conventions first | 1 | done |

## RG-0 pair columns

A pair is two saved jobs that share these columns and differ only in
`input_variant`:

- `protocol`
- `fold_identity` (LMO: mouse; LSO: session eid; LTO: fold id / block)
- `model`
- `objective`
- `pair_config` (job tag with the leading index and the trailing input token removed)

A template pair matches a non-`mean` job to the `model=mean` job with the
same `protocol`, `fold_identity` and `objective`. `ar` jobs are never a
pair partner or a denominator (`baseline_kind` is `same_trial_history`).

## RG-0 B1–B7 (follow-up 3 / 4)

Written before the seed-3 run.

**B1 pairs.** `iter_variant_pairs` yields one pair per key
`(protocol, fold_identity, model, objective, pair_config)`. When two jobs
of one arm (`spikes`, `lfp`, `spike_lfp`, `model=mean` template) share a
key they are duplicates: keep the highest numeric job prefix and write the
other to `dedupe_log.csv`. Never choose by a score. Three or more jobs
under one key raise an error that names them. Trial ids that differ, or
fold concatenated-bin R-squared values (from saved predictions) that
differ by more than `5e-7`, raise an error that names both jobs.
`huber_move` jobs are unpaired (`loss_variant_huber_move`). `pairs.csv`
holds `lfp_job` (empty when the key has no lfp job) and the prefixes of
the kept spike and fused jobs.

**B2 one function.** Every per-mouse number is `pool_mouse_skill` in
`lfpspk/stats/mouse_level.py`: sum numerators and denominators, then
divide. A mouse in two pairs enters once. Fig. 5 decoder-minus-template
rows use mice that have all three inputs; leave-one-session-out also
equal-weights sessions. Fig. 5 does not average fused-minus-spikes over
the three decoders. Fold-level concatenated-bin R-squared is
`fig5_fold_level.csv`.

**B3 LTO.** Primary: same-fold intersection of the kept pair. Sensitivity
`cross_fold_matched`: trial ids held out under both arms in any fold,
scored from the kept mse spike job and the kept fused job that hold the
trial (possibly different folds). SST about the mean of the whole matched
set; equal-mouse mean and pooled ratio only; no p-value.

**B4 intervals.** Pooled ratio `R = (sum d_i) / (sum s_i)` with
`d_i = SSE_spike − SSE_fused` and `s_i` the trial's contribution to the
fold SST (template SSE for the second denominator). Trial-level SE
`sqrt(n/(n−1) × sum((d_i − R s_i)^2)) / (sum s_i)`, t on `n−1`.
Cluster-robust: sums of `d_i` and `s_i` within mouse, factor `G/(G−1)`,
t on `G−1`. Columns in order: `estimate_mouse_mean`, `t_low`, `t_high`,
`wcb_low`, `wcb_high`, `estimate_trial_pooled`, `trial_low`, `trial_high`,
`cluster_low`, `cluster_high`, `width_ratio_mouse_to_trial` (t interval of
the mouse mean over the trial-level interval), `n_trials`, `n_mice`.

**B5 delayed agreement.** One function `delayed_agreement_2x2`: four cells
(both, paw_only, first_movement_only, neither) with count and share, on
the eligible `n_bins ≥ 13` set and on the LTO hold-out union. No cell is a
literal; the four counts sum to the population size.

**B6 variance.** Per protocol, REML on per-session fused-minus-spikes
skill (fold-SST; trials of a session pooled by summing numerators and
denominators), random intercepts for mouse and session within mouse,
model as a fixed effect. Seed is not estimable. statsmodels MixedLM; R
lme4 probe is written to `lme4_probe.txt`. Prompt 4 step 3 (trial-level
`d`) stays, on the distinct trials of B1.

**B7 endpoints.** Onset window −100 to +400 ms around sticky onset when
the whole window lies in the recorded bins; mouse needs at least 5 window
trials (min1 and min10 as sensitivities). Onset Spearman per mouse with
at least 25 trials, rho and Fisher z. Tail: delayed minus other mean of
`d` for mice with at least 5 delayed trials. `power_tables.csv` one row
per endpoint; `margins.json` reads each block from the matching row
(`source_row`) and holds no number that `power_tables.csv` lacks. Review
0.10 / 0.02 stay placeholders.

**B8 selection audit.** ExperimentsClean fused arms of the three decoders
are `naive_fusion` (`bind_input` spike_lfp). LFPFuse configurations are
`encoded_fusion`. No number averages across trees.

**B9 unit counts.** 31,344, 62,857 and 67,160 are taken over from the
review; no file here holds them (A7). Package unit counts with the stated
filters of prompt 4 items 1 and 7 are printed beside that sentence.

## RG-0 B10–B15 (follow-up 5)

Written before the next run. Run `fd8b6840f6b8` is not accepted as the result.

**B10 fig5_fold_level.** One job per fold identity, decoder and input. Spikes: the kept mse-trace job of the B1 pair. LFP, `spike_lfp` and electrode: the kept job of the identity, with or without a spike partner. Template: the `model=mean` job that B1 pairs with the kept spike job. `n_folds` is the number of fold identities that have such a job (30, 35 and 20 for the spikes row of each decoder and for the one template row; 32, 35 and 20 for the lfp, `spike_lfp` and electrode rows of each decoder). Each job is scored on its own bins (`fold_concat_r2`).

**B11 pair scoring on bins.** Every pair is scored on the `(trial id, bin)` keys that all of its jobs (spike, fused and template) hold, SSE and SST both, for the headline rows, the Fig. 5 mouse-level rows, the onset-window and tail endpoints, the trial-level and cluster rows. `cross_fold_matched` uses the keys of the spike job and the fused job that hold the trial. The fold-level R-squared of `fig5_fold_level.csv` stays on each job's own bins. `pairs.csv` has columns `n_bins_spike`, `n_bins_fused`, `n_bins_template`, `n_bins_common` and `n_trials_bins_differ`. `compare_runs` reports the effect of this change as class `bin matching`.

**B12 cross_fold_matched.** Use only the kept mse-trace spike job and the kept fused job of every fold, with one block for each of the GRU, the transformer and the anatomy decoder. Write `n_spike_union`, `n_fused_union`, `n_trials`, the equal-mouse mean, the pooled ratio and `n_mice`. Two kept spike jobs or two kept fused jobs that hold one trial raise an error that names the jobs.

**B13 delayed_agreement.** The leave-one-trial-block-out population is the set of trial ids held out in any gru leave-trial-block-out job, spike or fused. Each population is labelled with its name and size. The same function `delayed_agreement_2x2` builds the eligible `n_bins ≥ 13` table and the LTO table; the four cell counts of each population sum to its size.

**B14 selection_audit.** (a) One row for each of the 15 LFPFuse configurations (`source_tree` LFPFuse, `fusion_type` `encoded_fusion`, the configuration name, `review_selected` true for `hard_private` only) with the gain at block 5 on its own trials against its own spike-only fit and on the trials shared with the ExperimentsClean spike job of `lto05`. Summary rows over the 15 configurations (mean, SD, number positive, minimum, maximum) for each of the two trial sets. (b) Every ExperimentsClean row has columns `sd`, `minimum` and `maximum` over the 20 blocks and the gain of each of the 20 blocks. Column `spread` (`spread_max_minus_min`) is the range (maximum minus minimum) of the 20 block gains; it is not the SD. (c) No number averages across trees.

**B15 variance_components.** When the REML MixedLM fit raises an error, retry with the optimisers `lbfgs`, `powell` and `nm` in that order, then write the row with the optimiser that converged or, if none did, with the error text and empty variance cells. Columns `converged` and `optimiser`. No other change to the model or starting values.

## RG-0 B16–B18 (follow-up 8 / 10)

Written before the seed-4 run. The scoring conventions are those of A18(a). The check limit is `5e-7`, the same value the duplicate check of follow-up 3 already uses; it was not chosen from A16–A19.

**Target conventions (A18(a)).** Headline pair scoring (`fold_heldout_bin_mean_sst`): on the `(trial id, bin)` keys that all jobs of the pair hold, the SSE of each job is taken against its own `y_true` and the SST against the `y_true` of the spike job on the same keys, about the mean of its finite bins. Fig. 5 mouse-level rows use the same `_intersect_score`: SSE of each job against its own `y_true`, SST from the spike job's `y_true`; decoder-minus-template skill is `(sse_tmpl − sse_job) / sst`. Onset-window endpoint: SSE of each job against its own window `y_true`; SST from the spike window about the mean of its finite bins (the fused window SST is discarded). `cross_fold_matched`: both SSE and SST use the spike job's `y_true`; the fused job's `y_true` is used only for the common-prefix length.

**B16 check of the targets of the pairs the run scores.** `scripts/run_rg0.py` calls the check for every pair of the list below before `begin_run`. The pairs are, for every decoder and for the kept jobs of the highest-prefix rule: the spike job against each of the `spike_lfp`, `lfp`, `electrode` and `model=mean` template jobs of the same protocol, fold identity, decoder and objective; and, as non-blocking rows, each LFPFuse row against its own spike-only fit. On the `(trial id, bin)` keys that both jobs hold it records the number of keys; the number at which `y_true` is finite in one job and not in the other; the number at which `y_true` is finite and `pred` is not finite in either job; the number at which `y_true` differs at all and the largest absolute difference; the fold R-squared of each job against its own `y_true` and against the other job's `y_true` (`1 − SSE/SST`, SST about the mean of the finite keys of the `y_true` used) and the absolute change; and the fold's `(SSE of the spike job − SSE of the other job) / SST` under the convention of the run and under the `y_true` of the spike job and the `y_true` of the other job as the target of both jobs, with the largest of the absolute changes. It records `n_train`, `n_val`, `n_test` and `updated_at` of both jobs as provenance only. Which of those pairs block is B18: a scored arm pair of this list blocks; an unscored pair does not. A blocking pair passes only if no key differs in finiteness, no key has a finite `y_true` and a non-finite `pred`, and every change is at most `5e-7`. If any blocking pair fails, `scripts/run_rg0.py` prints the failing rows, exits with a non-zero status and creates no run directory, so that no seed is consumed. A non-blocking row above `5e-7` is flagged, does not stop the run, and the `selection_audit` rows that use it are labelled `target_check_failed`. After `begin_run` the run writes `pair_checks.csv` with `write_run_file`.

**B17 finite bins that the intersection drops.** `pairs.csv` has columns `n_finite_dropped_spike`, `n_finite_dropped_fused` and `n_finite_dropped_template`: the number of keys that the job holds outside the keys common to all jobs of the pair and at which its `y_true` and its `pred` are both finite. A dropped finite key is reported and is never an error and never a reason to change a trial list. `scripts/compare_runs.py` reports `pair_checks.csv` as an added file, including the columns `scored` and `reason`, and the new columns of `pairs.csv` under the class `target check and finite-bin counts`.

**B18 scored objectives.** `SCORED_OBJECTIVES` is `trace` and `mixed`: the union of the objective values for which `cross_fold_matched_from_table`, `fig5_fold_level_table`, `peri_onset_curve_diff`, `selection_audit_lto`, `_headline_from_pairs` and the pair builders of `run_rg0` take two jobs of that objective together on `y_true` or on a score of the pair. The registry holds `trace`, `mixed`, `onset` and `direction` (no other). The `mse` token in `selection_audit_lto` is a value of the objective column, not of the loss (`loss_variant` is checked separately as `huber_move`); the registry holds no job with objective `mse`. Each pair of the check has columns `scored` (the objective is in `SCORED_OBJECTIVES`) and `reason` (empty, or the sentence of the table that says what the two arrays hold). A pair of the arm pairs of B16 blocks if it is scored; a pair that is not scored has its numbers computed and written, `blocking` false and `passed` as the arithmetic gives; the non-blocking rows of B16 stay non-blocking. The limit of `5e-7`, the conditions of passing, the order before `begin_run`, and the stop with a non-zero status and no run directory for a failing blocking pair stay as they are.

| objective | y_true of a neural job | y_true of a model=mean job | scoring functions that take two jobs of this objective together on y_true or on a score of the pair | check blocks |
|---|---|---|---|---|
| trace | paw speed per bin | paw speed per bin | `cross_fold_matched_from_table`, `fig5_fold_level_table`, `peri_onset_curve_diff`, `selection_audit_lto`, `_headline_from_pairs`, pair builders of `run_rg0` | yes |
| mixed | paw speed per bin | paw speed per bin | `peri_onset_curve_diff`, `selection_audit_lto`, `_headline_from_pairs`, pair builders of `run_rg0` | yes |
| onset | event indicator (0 before the sticky onset, 1 after) | paw speed per bin | none | no |
| direction | 0/1 wheel-direction label per bin | 0/1 wheel-direction label per bin | none | no |

(i) The check of B16 blocks for the objectives that a scoring function of the run takes together with another job, because only there do two jobs have to hold the same target. (ii) Where `y_true` differs by definition between a neural job and a `model=mean` job (onset: event indicator against paw speed) the pair is computed and written to `pair_checks.csv` with `scored` false and does not block. (iii) `unpaired_jobs.csv` and `dedupe_log.csv` name jobs of every objective and score nothing, `gru_lto_holdout_union_ids` takes trial ids of every objective and no `y_true`, `compare_job_predictions` compares two jobs of the same objective and arm, and `onset_repro.json` reads the onset scores that each job wrote for itself, so none of them scores one job against another on `y_true`. (iv) An analysis that scores a job of an objective outside `SCORED_OBJECTIVES` against another job needs a target check of its own, written before it is run.

No trial and no bin is removed because of a `y_true` difference.

