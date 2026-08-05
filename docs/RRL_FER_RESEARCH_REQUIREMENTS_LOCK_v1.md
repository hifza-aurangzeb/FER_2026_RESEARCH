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
