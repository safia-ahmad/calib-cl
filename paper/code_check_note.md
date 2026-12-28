# Code-version check for the Addendum 6 results

**Date committed: see the Git history.** Commit this file BEFORE running the check.

## Why
In the Addendum 6 replication, ResNet-18 in the reverse direction (UMCU to RUMC) forgot more
in seeds 6-15 (mean drift-attributable Brier change 0.026) than in seeds 1-5 (0.011), and
miscalibration rose in 9 of 10 new seeds against 3 of 5 original ones. Seeds 6-15 ran on newer
code than seeds 1-5 (main-run commit 5a90284; Addendum 6 commit 9fdb163). This check asks
whether the difference comes from the code or from ordinary seed-to-seed variation.

## What is run
- ResNet-18, reverse direction (pcam_rev), seeds 1-5 only.
- Current code (the commit hash is recorded at run time), the original stream files
  (calib-cl-data/streams), and the same settings as the main study (stream learning rate 0.001).
- A new source model and all five stream runs for each seed, written to NEW folders
  (models_codecheck, stream_runs_codecheck). The original results are not touched.

## How it is read
- This is an exploratory check, not a new hypothesis test, and it is reported whatever it shows.
- GPU determinism was not enforced in any run, so the rerun will not match the original seeds
  exactly. The comparison is the mean drift-attributable Brier change and the miscalibration
  share over the five seeds:
  - close to the original seeds 1-5 (about 0.011): the difference is seed variation, and all
    15 seeds are reported together;
  - close to seeds 6-15 (about 0.026): the code change matters, and seeds 6-15 are reported as
    a separate set run on different code;
  - in between: reported as unresolved.
