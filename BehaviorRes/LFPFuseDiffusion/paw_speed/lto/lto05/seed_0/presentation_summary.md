# LFPFuse diffusion lab-meeting summary

- Split: **lto** fold **lto05** seed **0**
- Dummy: False
- Offline LFP features (filtfilt bandpower): **yes**. Do not describe Exp 1 LFP/fused as online prediction.
- Onset: sticky paw-speed |y|≥150.0 px/s for 2 bins. Not IBL firstMovement.
- Trials in this fold: train 4857 / val 662 / test 265  (32 mice, 52 sessions in corpus slice)

## Failures

- job 3 2_all_lto_lto05_0: ['experiment 2 failed']
- job 5 6_all_lto_lto05_0: ['experiment 6 failed']

## Primary numbers

 experiment            model  n_trials           r2       rmse  onset_mae  false_movement_rate       crps  brier_100ms
          1 diffusion_spikes        54 -2157.780090 472.373157   0.213120             0.130137 253.768553     0.203286
          1          det_mlp        54 -2157.780090 388.622351        NaN             0.130137        NaN     0.203286
          1        gauss_mlp        54 -2157.780090 379.206102        NaN             0.130137        NaN     0.203286
          1             task        54 -2157.780090 383.810388        NaN             0.130137        NaN     0.203286
          1          persist        54 -2157.780090 411.402412        NaN             0.130137        NaN     0.203286
          1    diffusion_lfp        54 -5480.644270 515.603585   0.215952             0.130137 260.798223     0.234990
          1          det_mlp        54 -5480.644270 389.337913        NaN             0.130137        NaN     0.234990
          1        gauss_mlp        54 -5480.644270 380.705920        NaN             0.130137        NaN     0.234990
          1             task        54 -5480.644270 385.713714        NaN             0.130137        NaN     0.234990
          1          persist        54 -5480.644270 411.402412        NaN             0.130137        NaN     0.234990
          1  diffusion_fused        54 -9038.394015 608.408245   0.206111             0.130137 350.893886     0.150391
          1          det_mlp        54 -9038.394015 391.542009        NaN             0.130137        NaN     0.150391
          1        gauss_mlp        54 -9038.394015 380.642202        NaN             0.130137        NaN     0.150391
          1             task        54 -9038.394015 385.183435        NaN             0.130137        NaN     0.150391
          1          persist        54 -9038.394015 411.402412        NaN             0.130137        NaN     0.150391
          3         original       265     0.162059 467.970057   0.103118                  NaN        NaN          NaN
          3       oversample       265     0.134335 477.261208   0.102281                  NaN        NaN          NaN
          3     conventional       265     0.143313 481.872985   0.099847                  NaN        NaN          NaN
          3    diffusion_0.5       265     0.130879 470.984083   0.105703                  NaN        NaN          NaN
          3    diffusion_1.0       265     0.133481 479.636028   0.119620                  NaN        NaN          NaN
          3         weighted       265     0.082813 499.080469   0.102738                  NaN        NaN          NaN

## Hypothesis
LFP is hypothesized to reduce premature movement predictions on long waits.
This file reports a single-fold (or dummy) pilot, not full LTO/LSO/LMO CV.

## Limitations
- LFP bandpower is noncausal at feature build time.
- Private/shared latents are not biologically identifiable.
- Diffusion is a lightweight CNN, frozen LFPFuse encoders.

## Figures
- `/common/users/so504/Desktop/BrainMap/BehaviorRes/LFPFuseDiffusion/paw_speed/lto/lto05/seed_0/presentation/lfpfuse_diffusion_summary.pdf`