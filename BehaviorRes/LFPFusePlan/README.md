# LFP plan figures — what this run is

Generated from existing exports. No new training.

- **fig01**: Cohort flow from documented counts; RT histogram and RT-sorted heatmap from lto05. No contrast split (holdout CSV has no contrast).
- **fig02**: Signed error, paired Δ vs RT, mouse forest on late trials, dispersion/misses. Primary block is lto05 n=265.
- **fig03**: Risk-set counts and empirical hazard from observed onsets; retrospective sticky-onset alarms from existing speed models.
- **fig04**: Encoder |W| band shares and one-session attention lag. High-γ ablation on onset MAE if both packs pair.
- **fig05**: ExperimentsClean full CV concat R² and trial win rates from lfp_vs_spikes_analysis.json.
- **fig07**: LFPFuse hard instant-transformer fuse-head concat R² on the three existing holdouts.
- **fig08**: Parent paw-identity table, lab mains, leakage status. No CCF render.
- **extended**: Heatmaps, detector sensitivity, LSO/LMO private (same mouse), diffusion Exp 1 summary.

## Still needs data (not models)

- **trials.parquet**: Full-corpus RT × contrast × mouse, pose validity, stored vs anatomical paw re-extraction.
- **units/channels table**: CCF coverage, layer yield, unit-to-channel distance, per-session SNR for 52 sessions.
- **raw LFP**: Multitaper spectrograms, beta bursts, impulse-response of current filtfilt pipeline.
- **LFP QC**: inspect.json covers 4 sessions; plan asks for all eligible sessions.

## Still needs new models

- **exp1_full_cv**: Same locked architecture on all 20 LTO blocks and remaining LSO/LMO folds, spikes / LFP / fused, inner-val only.
- **exp2_causal_hazard**: Causal LFP features (one-sided anti-alias, IIR or trailing power, prefix-invariance test) + prior-only, prior+spikes, prior+LFP, prior+both logistic/GAM then GRU/Transformer landmark heads. Horizons 20–250 ms, primary 100 ms. Matched risk rows.
- **exp3_spectra_bands**: Raw-field multitaper/wavelet on matched trials; burst detectors from training baselines; retrain all-band / leave-one-band-out / low vs gamma / broadband controls on the locked timing model.
- **exp4_controls**: Spike-count subsampling (repeated), MOp/MOs-only LFP vs all motor channels, causal rate kernels matched to LFP history, cross-fitted LFP residual readout, within-session LFP shuffle, elapsed-time/contrast/side/block + wheel/other-paw/face if video exists.
- **exp5_state**: Train-only factor models per recording, equal latent dim by inner CV, still-vs-impending axis, held-out distance-to-onset-state, CCA/shared-private factors.
- **exp6_two_stage**: Causal two-stage (shared/private state, onset hazard head, speed head) vs direct fusion vs private fusion on the same intersection; no true onset at inference.
