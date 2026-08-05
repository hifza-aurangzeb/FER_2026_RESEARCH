# RRL-FER Engineering Requirements Lock v1

Status: LOCKED  
Project root: /home/hifza/RRL_FER  
Conda environment: rrlfer  
Frozen baseline repository: /home/hifza/POSTER_V2

## 1. Repository separation

All novel architecture development must occur under:

/home/hifza/RRL_FER

The POSTER++ repository is a frozen baseline reference and must not be modified.

RRL-FER must not depend on runtime imports from:

/home/hifza/POSTER_V2

Required baseline code is preserved in the immutable vendored snapshot under:

third_party/posterv2_locked

Active model code belongs under:

src/rrlfer

## 2. Environment

The official environment is:

rrlfer

The initial environment is a clone of the validated posterv2 environment.

Core versions:

- Python 3.9.25;
- PyTorch 2.1.2+cu118;
- torchvision 0.16.2+cu118;
- timm 0.6.13;
- NumPy 1.26.4;
- CUDA runtime 11.8.

The environment is represented by:

- environment/environment.yml;
- environment/conda-explicit-lock.txt;
- environment/conda-package-list.txt;
- environment/pip-freeze-lock.txt;
- environment/requirements.txt;
- environment/environment_audit.txt.

Do not upgrade packages without a recorded engineering reason.

## 3. Dependency policy

Every new dependency must satisfy all of the following:

- required for a documented feature;
- compatible with the locked environment;
- added to the environment lock;
- recorded in docs/CHANGELOG.md;
- verified using pip check or equivalent;
- tested before full training.

Do not add large experiment frameworks unless necessary.

Prefer existing PyTorch, torchvision, NumPy, SciPy, pandas, and standard-library
functionality.

## 4. Immutable baseline provenance

The following are read-only:

- third_party/posterv2_locked;
- assets/pretrained/ir50.pth;
- assets/pretrained/mobilefacenet_model_best.pth.tar;
- associated checksum files.

The vendored baseline must never be edited to implement RRL-FER.

If adaptation is required, create a new implementation under src/rrlfer and
document its relationship to the baseline.

## 5. Source structure

The active source structure is:

src/rrlfer/models  
src/rrlfer/training  
src/rrlfer/data  
src/rrlfer/evaluation  
src/rrlfer/utils

Expected initial model files include:

- baseline_poster.py;
- anatomy_or_region_tokens.py;
- reliability_heads.py;
- counterfactual_intervention.py;
- crrf.py;
- rrl_poster.py.

Names may change only with documentation.

## 6. Configuration policy

Experiment settings must not be hidden inside source code.

Use versioned configuration files under:

configs/model  
configs/data  
configs/experiment

Every full run must save a resolved copy of its configuration inside the run
directory.

Configuration must record:

- model variant;
- dataset protocol;
- class count;
- seed;
- optimizer;
- scheduler;
- batch size;
- learning rate;
- loss weights;
- reliability schedule;
- pretrained paths;
- source revision;
- environment identity.

## 7. Dataset paths

Datasets remain outside the RRL-FER repository.

RRL-FER must reference the locked manifest and image paths already established
for:

- AffectNet;
- RAF-DB;
- FER2013 canonical;
- ExpW v2.

Do not duplicate complete datasets into the repository.

Do not silently construct alternate splits.

## 8. Baseline equivalence

Before adding CRRF, the adapted baseline implementation must pass:

- state-dictionary key audit;
- parameter-count audit;
- tensor-shape audit;
- deterministic forward equivalence;
- checkpoint loading audit;
- prediction equivalence on fixed inputs.

Equivalence testing must use evaluation mode and fixed deterministic inputs.

The tolerance must be reported explicitly.

No novel module implementation may begin until this gate passes.

## 9. Test progression

Required progression:

1. static source audit;
2. import and compile test;
3. baseline tensor-contract test;
4. numerical baseline-equivalence test;
5. landmark-output semantic audit;
6. regional-token shape test;
7. flip-permutation test;
8. availability response test;
9. stability response test;
10. counterfactual intervention test;
11. CRRF disabled-equivalence test;
12. two-batch smoke test;
13. tiny overfit test;
14. first full seed;
15. remaining seeds after review.

No full run should be launched directly after code creation.

## 10. Training recipe control

Initial RRL-P comparisons must preserve the validated POSTER++ recipe:

- SAM with Adam base optimizer;
- SAM rho 0.05;
- effective weight decay 0;
- ExponentialLR gamma 0.98;
- maximum 200 epochs;
- early-stopping patience 15;
- cross-entropy classification loss;
- horizontal flipping;
- dataset-matched Random Erasing;
- corrected IR50 loading.

Any change must be isolated as an experiment rather than silently introduced.

## 11. Long-run execution

All full-scale jobs must use tmux.

Each launcher must include:

- explicit project directory;
- conda activation;
- PYTHONPATH;
- PYTHONUNBUFFERED=1;
- explicit CUDA_VISIBLE_DEVICES;
- complete run banner;
- tee logging;
- PIPESTATUS capture;
- exit-code file;
- SUCCESS or FAILED marker;
- overwrite refusal;
- source revision;
- environment identifier;
- seed;
- dataset protocol;
- resolved configuration.

## 12. GPU policy

While the final POSTER++ AffectNet-8 seed 44 run is active:

- GPU 0 remains reserved for that baseline run;
- Phase 0 and CPU-only RRL-FER work may continue;
- any temporary RRL-FER CUDA diagnostic must use GPU 1;
- no competing full RRL-FER training should begin.

After baseline completion, GPU allocation must be explicit for every run.

## 13. Checkpoint policy

A run directory must contain:

- resolved configuration;
- training log;
- validation metrics;
- best-accuracy checkpoint;
- best-Macro-F1 checkpoint where required;
- last checkpoint;
- exit-code file;
- SUCCESS or FAILED marker;
- source revision;
- environment record.

Checkpoint selection must follow the locked dataset protocol.

Held-out test data must never select a checkpoint.

## 14. Metrics and artifacts

Evaluation code must save machine-readable outputs in addition to terminal text.

Required outputs should include:

- metrics JSON;
- per-class CSV;
- confusion matrix data;
- calibration-bin data;
- prediction records where storage permits;
- reliability-factor summaries;
- run metadata.

Do not rely only on screenshots or copied terminal output.

## 15. Numerical safety

Every smoke and training run must check for:

- finite inputs;
- finite logits;
- finite losses;
- finite reliability factors;
- valid reliability range;
- nonzero gradients where expected;
- no gradients through detached targets;
- no accidental gradients in frozen MobileFaceNet;
- valid normalization denominators.

NaN or Inf must fail the run rather than being ignored.

## 16. Counterfactual efficiency

Regional interventions must reuse shared backbone features.

The implementation must not repeat IR50 and MobileFaceNet forward passes once
for every region.

Vectorized intervention is required before full-scale training.

Runtime and memory overhead must be measured against POSTER++.

## 17. Source-control policy

The repository must use Git.

Commit boundaries should correspond to validated stages such as:

- project initialization;
- baseline adaptation;
- baseline equivalence;
- landmark audit;
- regional-token implementation;
- each reliability factor;
- full CRRF;
- training pipeline;
- evaluation pipeline.

Do not combine many unverified architectural changes in one commit.

Do not commit:

- full datasets;
- large checkpoints;
- training logs;
- pretrained binary weights;
- temporary caches.

## 18. Change control

This engineering requirements document is immutable after approval.

Engineering changes must be recorded in:

docs/CHANGELOG.md

Changes to repository separation, environment identity, baseline equivalence,
dataset paths, training recipe, checkpoint selection, or execution policy
require a new version of this lock.
