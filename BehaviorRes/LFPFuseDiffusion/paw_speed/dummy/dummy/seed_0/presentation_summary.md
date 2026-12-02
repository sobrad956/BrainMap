# LFPFuse diffusion lab-meeting summary

- Split: **dummy** fold **dummy** seed **0**
- Dummy: True
- Offline LFP features (filtfilt bandpower): **yes**. Do not describe Exp 1 LFP/fused as online prediction.
- Onset: sticky paw-speed |y|≥150.0 px/s for 2 bins. Not IBL firstMovement.
- Trials in this fold: train 24 / val 3 / test 9  (2 mice, 3 sessions in corpus slice)

## Primary numbers

 experiment                  model  n_trials        r2       rmse  onset_mae  false_movement_rate      crps  brier_100ms
          6           ablation_all         9 -0.061588 111.801384   0.360000                  NaN       NaN          NaN
          6   ablation_shared_only         9 -0.061910 111.818391   0.360000                  NaN       NaN          NaN
          6  ablation_shared_spike         9 -0.061917 111.818752   0.360000                  NaN       NaN          NaN
          6    ablation_shared_lfp         9 -0.061581 111.801019   0.360000                  NaN       NaN          NaN
          6 ablation_spike_private         9 -0.061929 111.819385   0.360000                  NaN       NaN          NaN
          6   ablation_lfp_private         9 -0.061593 111.801634   0.360000                  NaN       NaN          NaN
          6  ablation_both_private         9 -0.061600 111.802010   0.360000                  NaN       NaN          NaN
          6 resample_spike_private         9 -0.060607 111.653662   0.360000                  NaN       NaN          NaN
          6   resample_lfp_private         9 -0.062574 111.705653   0.355556                  NaN       NaN          NaN
          6    gauss_spike_private         9 -0.061565 111.800234   0.360000                  NaN       NaN          NaN
          6      gauss_lfp_private         9 -0.061468 111.795086   0.360000                  NaN       NaN          NaN
          1       diffusion_spikes         9 -3.106030 170.824948   0.089259                  0.0 83.497188     0.432870
          1                det_mlp         9 -3.106030 117.507137        NaN                  0.0       NaN     0.432870
          1              gauss_mlp         9 -3.106030 117.277040        NaN                  0.0       NaN     0.432870
          1                   task         9 -3.106030  94.403103        NaN                  0.0       NaN     0.432870
          1                persist         9 -3.106030 163.310251        NaN                  0.0       NaN     0.432870
          1          diffusion_lfp         9 -2.057960 146.864557   0.098148                  0.0 65.771008     0.319444
          1                det_mlp         9 -2.057960 118.156450        NaN                  0.0       NaN     0.319444
          1              gauss_mlp         9 -2.057960 117.716071        NaN                  0.0       NaN     0.319444
          1                   task         9 -2.057960  94.933856        NaN                  0.0       NaN     0.319444
          1                persist         9 -2.057960 163.310251        NaN                  0.0       NaN     0.319444
          1        diffusion_fused         9 -2.732821 161.886337   0.086296                  0.0 74.483341     0.354167
          1                det_mlp         9 -2.732821 112.867271        NaN                  0.0       NaN     0.354167
          1              gauss_mlp         9 -2.732821 117.835949        NaN                  0.0       NaN     0.354167
          1                   task         9 -2.732821  90.864956        NaN                  0.0       NaN     0.354167
          1                persist         9 -2.732821 163.310251        NaN                  0.0       NaN     0.354167
          2             real_fused         9  0.671182  62.194787   0.060000                  NaN       NaN          NaN
          2            spikes_only         9  0.437408  81.389630   0.060000                  NaN       NaN          NaN
          2               lfp_only         9  0.447070  80.687979   0.080000                  NaN       NaN          NaN
          2          diffusion_lfp         9  0.272713  92.439937   0.313333                  NaN       NaN          NaN
          2       diffusion_spikes         9  0.070819 104.291674   0.215556                  NaN       NaN          NaN
          2                det_lfp         9  0.494758  77.128661   0.060000                  NaN       NaN          NaN
          2             det_spikes         9  0.378279  85.559522   0.080000                  NaN       NaN          NaN
          2           shuffled_lfp         9  0.671176  62.196108   0.060000                  NaN       NaN          NaN
          2        shuffled_spikes         9  0.671193  62.193655   0.060000                  NaN       NaN          NaN
          2               mean_lfp         9  0.437408  81.389630   0.060000                  NaN       NaN          NaN
          2            mean_spikes         9  0.447070  80.687979   0.080000                  NaN       NaN          NaN
          3               original         9  0.302293  90.636287   0.360000                  NaN       NaN          NaN
          3             oversample         9  0.378060  85.574701   0.360000                  NaN       NaN          NaN
          3           conventional         9  0.652447  63.969044   0.060000                  NaN       NaN          NaN
          3          diffusion_0.5         9  0.512156  75.781150   0.080000                  NaN       NaN          NaN
          3          diffusion_1.0         9  0.324016  89.214991   0.360000                  NaN       NaN          NaN
          3               weighted         9  0.713654  58.047266   0.040000                  NaN       NaN          NaN

## Hypothesis
LFP is hypothesized to reduce premature movement predictions on long waits.
This file reports a single-fold (or dummy) pilot, not full LTO/LSO/LMO CV.

## Limitations
- LFP bandpower is noncausal at feature build time.
- Private/shared latents are not biologically identifiable.
- Diffusion is a lightweight CNN, frozen LFPFuse encoders.

## Figures
- `/Users/Stefan/Desktop/BrainMap/BehaviorRes/LFPFuseDiffusion/paw_speed/dummy/dummy/seed_0/presentation/lfpfuse_diffusion_summary.pdf`