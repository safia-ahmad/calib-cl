# Addendum 6: Ten additional seeds for the PCam study

**Date committed: see the Git history.**
Commit this file and `scripts/extra_seeds.py` BEFORE any model with seed 6 or higher is trained.

## 1. What has been seen
All results for seeds 1 to 5 have been seen, including the exploratory and post hoc analyses.
In the primary setting, H1 was rejected. H2 had p = 0.037 (Holm-adjusted 0.074) and was
inconclusive. No model with seed 6 or higher has been trained.

## 2. Why
With five seeds the intervals are wide and there are only 126 distinct bootstrap resamples.
This addendum was written after seeing those results. It is therefore NOT part of the
original confirmatory analysis.

## 3. Fixed design
- New seeds: 6, 7, 8, 9, 10, 11, 12, 13, 14, 15. Exactly these ten.
  No seeds are added or dropped after results are seen.
- All four settings (both directions; ResNet-18 and ViT-S/16).
- The same runs as the main study: frozen, fine-tuning and replay, each gradual and no-drift
  twin (the frozen run is gradual only).
- The same settings: window 500, tumour share 0.5, T = 10, stream learning rate 0.001,
  replay buffer 1,000, same source training and temperature fitting.
- A run that crashes is rerun with the same seed. It is never replaced by another seed.

## 4. Code
Current repository code, with the commit hash recorded at run time. It differs from the main-run
commit (5a90284) in features added later, including a separate mixed-precision loss scaler for
every run. Library versions are saved with `pip freeze`. Deterministic GPU kernels are not
enforced, as in the main runs.

## 5. Analysis (`scripts/extra_seeds.py`)
1. **Seeds 1-5:** remain the confirmatory result and are not changed.
2. **Seeds 6-15 alone:** P1 and H1 to H4 with the same thresholds, intervals and Holm
   correction. Reported as a planned replication on new seeds.
3. **Seeds 1-15 pooled:** the same calculations, reported as post hoc.

## 6. Reporting
Sets 2 and 3 are reported in the paper or its supplement whatever they show, including if they
disagree with seeds 1-5.

## 7. Limit
New seeds change the slide split, the training and the streams, but use the same dataset and
the same hospitals. They do not test generalisation to new data.
