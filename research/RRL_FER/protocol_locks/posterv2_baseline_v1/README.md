# POSTER++ Locked Baseline v1

Source project:

`/home/hifza/POSTER_V2`

Seeds:

`42, 43, 44`

This lock is the controlled baseline reference for RRL-FER.

## RAF-DB reference

- Accuracy: 91.710 ± 0.164%
- Macro-F1: 86.641 ± 0.340%
- Balanced accuracy: 85.469 ± 0.083%
- ECE: 0.0524 ± 0.0038

## Protocol notes

- AffectNet-7 and AffectNet-8 use locked validation splits.
- RAF-DB uses the official test split.
- FER2013 uses PrivateTest as the held-out test.
- ExpW-v2 uses the leakage-clean held-out test.
- RAF-DB seed 42 contains valid evaluation metrics, but its training completion marker was missing in the source aggregation audit.
- AffectNet evaluation completion markers were not present, although locked best-checkpoint metric files were available.
