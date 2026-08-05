#!/usr/bin/env bash
set -euo pipefail

PROJECT="/home/hifza/RRL_FER"
DOCS="$PROJECT/docs"
AUDITS="$PROJECT/audits/phase0"

mkdir -p "$DOCS" "$AUDITS"

if [[ "${CONDA_DEFAULT_ENV:-}" != "rrlfer" ]]; then
    echo "ERROR: Activate the rrlfer environment first."
    echo "Current environment: ${CONDA_DEFAULT_ENV:-UNSET}"
    exit 1
fi

if [[ ! -f "$PROJECT/audits/phase0d_lock.SUCCESS" ]]; then
    echo "ERROR: Phase 0D success marker is missing."
    exit 1
fi

echo "===== RRL-FER PHASE 0E ====="
echo "Date: $(date -Is)"
echo "Project: $PROJECT"
echo "Environment: $CONDA_DEFAULT_ENV"
echo

cat > "$DOCS/RRL_FER_RESEARCH_REQUIREMENTS_LOCK_v1.md" <<'EOF'
# RRL-FER Research Requirements Lock v1

Status: LOCKED  
Project: RRL-FER  
Primary controlled model: RRL-P  
Core mechanism: CRRF  
Controlled baseline: POSTER++ / POSTER V2

## 1. Research objective

Develop and validate a novel facial-expression recognition framework for
ambiguous supervision and unreliable regional facial evidence.

The work must be sufficiently rigorous for a strong CCF-B journal submission,
with experimental and methodological standards suitable for higher-tier review.

The contribution must not rely only on an accuracy increase. It must establish:

- a clearly defined scientific problem;
- a mathematically specified central mechanism;
- controlled comparison with a reproduced strong baseline;
- measurable interpretation of each proposed component;
- robustness and calibration evidence;
- multi-dataset validation;
- complete component ablation.

## 2. Central research hypothesis

A facial-expression prediction is more reliable when the anatomical or
facial regions supporting it:

1. contain usable evidence;
2. remain semantically stable under label-preserving views;
3. have positive counterfactual utility for the prediction.

For sample x and region r:

rho_r(x) = a_r(x) * s_r(x) * u_r(x)

where:

- a_r(x) is regional evidence availability;
- s_r(x) is regional cross-view stability;
- u_r(x) is regional counterfactual usefulness;
- rho_r(x) is final regional reliability.

The multiplicative formulation is primary because failure of any essential
factor should suppress the final regional reliability.

Additive or unconstrained learned combinations are ablations, not the primary
formulation.

## 3. Scientific distinction from attention

Regional reliability must not be presented as ordinary attention.

Attention generally measures where a network prefers to focus.

Regional reliability must instead estimate whether the evidence in a region
should be trusted for the current sample.

A reliable implementation must distinguish cases such as:

- important and available evidence;
- important but occluded evidence;
- stable but non-discriminative evidence;
- useful but unstable evidence;
- weak evidence supporting an overconfident prediction.

Each reliability factor must be linked to a measurable phenomenon and validated
independently where possible.

## 4. Controlled Paper 1 scope

The primary Paper 1 model is RRL-P:

- POSTER++ appearance backbone;
- POSTER++ landmark-informed branch;
- existing multi-scale cross-fusion;
- existing transformer fusion;
- existing classification pathway;
- CRRF added as a controlled regional-reliability mechanism.

A later RRL-D model based on a modern self-supervised visual backbone may be
studied only after RRL-P establishes the validity of CRRF.

RRL-D is not the starting model and must not replace the controlled RRL-P
comparison.

## 5. Verified baseline contract

The reproduced POSTER++ implementation has the following verified runtime
contract:

- total local parameters: 58,316,594;
- frozen MobileFaceNet parameters: 1,007,248;
- corrected IR50 active parameter coverage: 100 percent;
- fused scale 1: B x 28 x 28 x 64;
- fused scale 2: B x 14 x 14 x 128;
- fused scale 3: B x 7 x 7 x 256;
- transformer token input: B x 147 x 768;
- transformer sequence with CLS token: B x 148 x 768;
- final representation: B x 768;
- classifier output: B x number_of_classes.

The current provisional CRRF insertion hypothesis is:

- regional evidence extraction from the B x 14 x 14 x 128 fused map;
- regional projection to the 768-dimensional baseline representation;
- reliability-gated residual fusion before final classification.

This insertion remains provisional until numerical baseline equivalence,
regional-token tests, and landmark-output semantics are verified.

## 6. Landmark terminology restriction

The current MobileFaceNet computes a 136-dimensional output internally, but its
active POSTER++ forward method returns only multi-scale feature maps.

Do not claim that RRL-FER uses explicit 68-point landmark coordinates until a
dedicated audit proves:

- the output represents 68 two-dimensional landmarks;
- coordinate ordering is known;
- coordinate normalization is known;
- coordinates correspond to the aligned image;
- left-right correspondence is correct.

Until this audit passes, use one of the following accurate terms:

- landmark-informed feature maps;
- landmark-guided regional representations;
- learned facial-region slots.

Do not use “anatomical landmark masks” without coordinate verification.

## 7. Initial regional structure

The preferred initial regional structure contains a small fixed number of
interpretable regions, provisionally:

- left eye and eyebrow;
- right eye and eyebrow;
- nose and mid-face;
- mouth;
- left cheek;
- right cheek.

The final construction depends on the landmark semantic audit.

The number of regions must remain small enough for:

- interpretation;
- vectorized intervention;
- reasonable computational overhead;
- complete factor-level analysis.

## 8. Reliability factors

### 8.1 Availability

Availability measures whether usable evidence exists in the region.

Candidate evidence includes:

- valid regional coverage;
- overlap with controlled erasing or occlusion;
- landmark or localization quality when verified;
- truncation;
- regional corruption;
- missing evidence indicators.

Availability must decrease under controlled regional evidence removal.

Feature magnitude alone is insufficient as an availability definition.

### 8.2 Stability

Stability measures whether corresponding regional evidence remains semantically
consistent across label-preserving views.

Candidate measurements include:

- normalized embedding cosine similarity;
- symmetric KL divergence;
- Jensen-Shannon divergence;
- agreement of regional predictions.

Horizontal flipping requires correct left-right regional permutation.

Unavailable regions must not be incorrectly penalized as unstable.

### 8.3 Counterfactual usefulness

Usefulness measures the positive contribution of a region to the model’s
prediction.

It must be estimated through a regional intervention such as:

- suppressing the region;
- replacing the region with a neutral token;
- dropping the regional residual;
- preserving only the region as a diagnostic.

Pure prediction divergence is not sufficient because it measures dependence,
not necessarily positive usefulness.

The primary usefulness target should measure loss of positive predictive
evidence after regional removal.

Counterfactual computation must be vectorized after shared feature extraction
and must not rerun both backbones once per region.

## 9. Fusion requirements

Regional reliability must control fusion monotonically.

A region with lower reliability should not receive greater direct contribution
solely due to the reliability gate.

The baseline pathway must remain present as a residual or identity path.

The novel model must provide a disabled mode satisfying:

RRL-P with CRRF disabled = reproduced POSTER++ within numerical tolerance.

The initial reliability gate must be zero-initialized or otherwise configured
to preserve baseline behavior before reliability learning becomes active.

## 10. Ambiguity and evidence interpretation

The framework may analyze:

- reliable regional disagreement;
- total reliable evidence mass;
- prediction entropy;
- confidence supported by weak evidence;
- conflict among trustworthy regions;
- insufficient regional evidence.

These quantities must initially be described as model-based evidence states.

Do not claim perfect aleatoric versus epistemic decomposition unless each
component is validated against an independent external signal.

## 11. Locked datasets

Use only locked manifest-based protocols.

### AffectNet seven-class

Primary large-scale seven-class benchmark.

### AffectNet eight-class

Separate eight-class benchmark including contempt.

It must not be mixed into the common seven-class cross-dataset track.

### RAF-DB

Use the locked benchmark protocol and unified label mapping.

### FER2013

Use the canonical protocol.

Checkpoint selection must use PublicTest only.

PrivateTest is held out for final evaluation.

### ExpW

Use leakage-clean benchmark protocol v2 only.

Checkpoint selection must use validation data only.

Held-out test data must not influence model selection.

### Label handling

Never rely on ImageFolder alphabetical class indices for locked experiments.

Always use manifest labels and the locked unified taxonomy.

## 12. Evaluation requirements

Every primary result must report:

- top-1 accuracy;
- Macro F1;
- balanced accuracy;
- per-class recall;
- per-class precision where practical;
- confusion matrix;
- expected calibration error;
- negative log-likelihood;
- Brier score;
- three-seed mean;
- sample standard deviation.

Required seeds:

- 42;
- 43;
- 44.

Accuracy alone is insufficient.

## 13. Robustness requirements

The journal evaluation must include controlled evidence degradation such as:

- eye-region occlusion;
- mouth-region occlusion;
- random regional erasing;
- blur;
- brightness or contrast change;
- image corruption;
- landmark or localization degradation where applicable.

Robustness analysis must determine whether reliability factors respond in the
expected direction, not only whether classification accuracy changes.

## 14. Mandatory ablations

At minimum, evaluate:

- POSTER++ baseline;
- regional tokens without reliability;
- availability only;
- stability only;
- usefulness only;
- availability plus stability;
- availability plus usefulness;
- stability plus usefulness;
- complete multiplicative reliability;
- additive reliability combination;
- learned unconstrained reliability combination;
- reliability-gated fusion versus ordinary attention;
- alternative region counts;
- alternative insertion scales;
- EMA target versus non-EMA target where relevant.

Ablations must isolate the central mechanism rather than introducing unrelated
modules.

## 15. Explicit Paper 1 exclusions

Do not introduce the following as Paper 1 contributions:

- Mamba or state-space routing;
- adaptive computation;
- sample-dependent routing;
- knowledge distillation;
- student-teacher compression;
- lightweight architecture claims;
- vision-language pretraining;
- CLIP-based semantic prompting;
- unrelated auxiliary novelty modules;
- DCR or StateRect mechanisms;
- remote-sensing architecture ideas.

EMA teacher predictions are allowed only as stable training targets and are not
a knowledge-distillation contribution.

## 16. Claim discipline

Every final claim must be supported by a corresponding experiment.

Examples:

- “availability-aware” requires controlled evidence-removal validation;
- “stable” requires cross-view stability validation;
- “counterfactual” requires an explicit intervention;
- “calibrated” requires calibration metrics;
- “robust” requires corruption or occlusion tests;
- “interpretable” requires meaningful regional behavior and qualitative cases;
- “generalizable” requires more than one dataset and preferably cross-dataset
  analysis.

A module name alone is not evidence.

## 17. Scientific success gates

### Gate R1

Independent RRL-FER repository reproduces POSTER++ numerically.

### Gate R2

Regional representations are structurally valid and semantically defensible.

### Gate R3

Availability, stability, and usefulness each respond correctly to controlled
diagnostics.

### Gate R4

Complete CRRF improves at least one primary recognition metric without causing
unacceptable degradation in others.

### Gate R5

The mechanism improves calibration or evidence robustness in addition to
accuracy.

### Gate R6

The effect is reproducible across three seeds.

### Gate R7

The contribution generalizes across multiple locked datasets.

### Gate R8

Ablations support the complete factorization and rule out a generic
attention-only explanation.

## 18. Change control

This document is immutable after Phase 0E approval.

A change to any of the following requires a new version:

- central hypothesis;
- reliability factorization;
- primary baseline;
- dataset protocol;
- label taxonomy;
- evaluation contract;
- Paper 1 exclusions;
- scientific success gates.

Changes must never be silently applied to this document.
EOF

cat > "$DOCS/RRL_FER_ENGINEERING_REQUIREMENTS_LOCK_v1.md" <<'EOF'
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
EOF

cat > "$DOCS/RRL_FER_PHASE_PLAN_v1.md" <<'EOF'
# RRL-FER Controlled Development Plan v1

Status: ACTIVE PLAN

## Phase 0: Foundation and locking

- Create separate RRL-FER repository.
- Create separate rrlfer environment.
- Preserve immutable POSTER++ provenance.
- Lock environment.
- Lock research requirements.
- Lock engineering requirements.
- Initialize Git repository.

Exit condition:

All lock artifacts exist, checksums pass, and Git contains the initial project
commit.

## Phase 1: Independent baseline adaptation

- Implement POSTER++ baseline under src/rrlfer.
- Replace hard-coded pretrained paths with configuration.
- Preserve module behavior and state-dictionary compatibility.
- Add baseline tensor-contract tests.
- Establish numerical equivalence with the frozen reference.

Exit condition:

Independent RRL-FER baseline matches frozen POSTER++ within the documented
tolerance.

## Phase 2: Landmark-output semantic audit

- Inspect the MobileFaceNet 136-dimensional output.
- Determine coordinate meaning, ordering, scale, and alignment.
- Visualize predicted points on aligned faces.
- Validate horizontal-flip correspondence.
- Decide between coordinate-derived masks and landmark-informed learned slots.

Exit condition:

Regional representation terminology and construction are scientifically valid.

## Phase 3: Regional representation

- Implement the smallest defensible fixed regional structure.
- Test mask or slot normalization.
- Test tensor shapes.
- Test left-right permutation.
- Confirm baseline-disabled equivalence.

Exit condition:

Regional tokens are stable, interpretable, and do not alter baseline output when
disabled.

## Phase 4: Reliability-factor development

### Phase 4A: Availability

- Implement controlled regional erasing targets.
- Verify monotonic response to evidence removal.
- Check for trivial feature-energy shortcuts.

### Phase 4B: Stability

- Implement student and EMA-teacher views.
- Restore geometric correspondence.
- Validate flip permutation.
- Test response to label-preserving and non-preserving perturbations.

### Phase 4C: Counterfactual usefulness

- Implement vectorized regional intervention.
- Measure positive evidence loss.
- Verify that harmful or irrelevant regions are not labeled useful merely
  because predictions change.

Exit condition:

Each factor passes its own diagnostic tests before composition.

## Phase 5: CRRF composition

- Compose multiplicative reliability.
- Implement normalized reliability-gated fusion.
- Use zero-initialized baseline-preserving residual gate.
- Add structured diagnostic outputs.
- Pass two-batch smoke test.
- Pass tiny overfit test.

Exit condition:

Full CRRF trains stably and disabled mode remains baseline-equivalent.

## Phase 6: Controlled full experiments

Order:

1. RAF-DB seed 42;
2. structural and metric review;
3. RAF-DB seeds 43 and 44;
4. AffectNet-7 seed 42;
5. remaining AffectNet-7 seeds;
6. FER2013 canonical;
7. ExpW v2;
8. AffectNet-8 when justified.

Exit condition:

Primary multi-dataset and three-seed evidence is complete.

## Phase 7: Ablation and robustness

- Factor ablations;
- fusion ablations;
- insertion-scale ablations;
- region-count ablations;
- corruption tests;
- targeted regional occlusion;
- calibration analysis;
- computational overhead;
- qualitative reliability cases.

Exit condition:

The results support the claimed mechanism rather than generic added capacity.

## Phase 8: Journal-readiness review

- Verify every claim against an experiment;
- aggregate three-seed statistics;
- produce tables and figures;
- review failure cases;
- document limitations;
- compare with relevant contemporary FER methods;
- prepare manuscript structure.

Exit condition:

The contribution can be explained in one sentence and defended using controlled
evidence.
EOF

cat > "$DOCS/CHANGELOG.md" <<'EOF'
# RRL-FER Change Log

## 2026-08-05: Project foundation

- Created independent repository at `/home/hifza/RRL_FER`.
- Created independent Conda environment `rrlfer`.
- Cloned the validated POSTER++ software environment.
- Preserved corrected POSTER++ baseline sources as an immutable vendor snapshot.
- Preserved IR50 and MobileFaceNet pretrained weights with checksums.
- Recorded POSTER++ preliminary runtime tensor audit.
- Created research requirements lock v1.
- Created engineering requirements lock v1.
- Created controlled development plan v1.
EOF

cat > "$DOCS/DECISION_REGISTER.md" <<'EOF'
# RRL-FER Decision Register

## D-001: Independent project repository

Decision:

Develop RRL-FER under `/home/hifza/RRL_FER`.

Reason:

Prevent accidental modification of the reproduced POSTER++ baseline and provide
clean provenance.

## D-002: Independent environment

Decision:

Use the Conda environment `rrlfer`.

Reason:

Keep novel architecture dependencies and experiments isolated from the baseline
environment while initially preserving exact compatibility.

## D-003: Controlled primary architecture

Decision:

Begin with RRL-P, preserving POSTER++ and adding CRRF.

Reason:

This gives a controlled test of the regional-reliability hypothesis.

## D-004: Reliability factorization

Decision:

Use availability multiplied by stability multiplied by counterfactual
usefulness as the primary reliability formulation.

Reason:

A serious failure of any essential factor should suppress the regional evidence.

## D-005: No premature anatomical-coordinate claim

Decision:

Do not call MobileFaceNet feature outputs explicit landmark coordinates until
the 136-dimensional output is semantically verified.

Reason:

The current active POSTER++ forward returns feature maps rather than coordinates.

## D-006: GPU reservation

Decision:

Reserve GPU 0 for the final POSTER++ AffectNet-8 seed 44 run until completion.

Reason:

Prevent interference with the final baseline training session.
EOF

echo "===== DOCUMENT HASH GENERATION ====="

sha256sum \
    "$DOCS/RRL_FER_RESEARCH_REQUIREMENTS_LOCK_v1.md" \
    "$DOCS/RRL_FER_ENGINEERING_REQUIREMENTS_LOCK_v1.md" \
    > "$DOCS/LOCKED_REQUIREMENTS_SHA256SUMS"

echo "===== DOCUMENT HASH VERIFICATION ====="

(
    cd "$PROJECT"
    sha256sum --check docs/LOCKED_REQUIREMENTS_SHA256SUMS
)

echo "===== LOCKING REQUIREMENTS DOCUMENTS ====="

chmod a-w \
    "$DOCS/RRL_FER_RESEARCH_REQUIREMENTS_LOCK_v1.md" \
    "$DOCS/RRL_FER_ENGINEERING_REQUIREMENTS_LOCK_v1.md" \
    "$DOCS/LOCKED_REQUIREMENTS_SHA256SUMS"

cat > "$AUDITS/phase0e_summary.txt" <<EOF
RRL-FER Phase 0E completed successfully.

Date: $(date -Is)

Locked documents:
- docs/RRL_FER_RESEARCH_REQUIREMENTS_LOCK_v1.md
- docs/RRL_FER_ENGINEERING_REQUIREMENTS_LOCK_v1.md
- docs/LOCKED_REQUIREMENTS_SHA256SUMS

Active planning documents:
- docs/RRL_FER_PHASE_PLAN_v1.md
- docs/CHANGELOG.md
- docs/DECISION_REGISTER.md
EOF

echo
echo "===== FINAL STATUS ====="
echo "PASS"
echo "Summary: $AUDITS/phase0e_summary.txt"
