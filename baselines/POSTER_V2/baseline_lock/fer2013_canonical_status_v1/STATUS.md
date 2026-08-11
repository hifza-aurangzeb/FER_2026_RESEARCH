# FER2013 Canonical Reproduction Status

## Status

CANONICAL REPRODUCTION BLOCKED

## Canonical benchmark requirement

- Training: 28,709
- PublicTest: 3,589
- PrivateTest: 3,589
- Total: 35,887

## Available project dataset

Path:

/home/hifza/Datasets/FER_locked/FER2013

Observed counts:

- Train: 39,126
- Val: 3,589
- Test: 3,589
- Total: 46,304

The available dataset is a locked copy of xFER2013.

The training files were renamed to forms such as:

train_10006_angry.png

Their original FER2013 Training identities are unavailable. No canonical
fer2013.csv, icml_face_data.csv, archive, or equivalent split metadata was
found under /home/hifza.

## Decision

1. Do not randomly subsample the 39,126-image training set.
2. Do not report this dataset as the standard FER2013 benchmark.
3. Preserve it as the project-specific xFER2013 protocol.
4. Resume canonical FER2013 experiments only after obtaining an authorized
   35,887-image source with verifiable original splits.
5. No GPU training should be spent on this dataset for standard reproduction.
