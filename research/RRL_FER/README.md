# RRL-FER

Regional Reliability Learning for Ambiguous Facial Expression Recognition.

## Project purpose

RRL-FER is an independent research repository for designing, implementing,
validating, and evaluating regional reliability learning for facial expression
recognition.

The primary controlled model is:

- **RRL-P**: POSTER++ with the proposed CRRF mechanism.

The central reliability formulation is:

\[
\rho_r(x)=a_r(x)\,s_r(x)\,u_r(x)
\]

where:

- \(a_r\) is regional evidence availability;
- \(s_r\) is regional cross-view stability;
- \(u_r\) is regional counterfactual usefulness;
- \(\rho_r\) is final regional reliability.

## Repository separation

Active project:

`/home/hifza/RRL_FER`

Frozen POSTER++ baseline:

`/home/hifza/POSTER_V2`

The baseline repository is not modified by RRL-FER.

Required POSTER++ source files are preserved as an immutable reference under:

`third_party/posterv2_locked`

Active implementations belong under:

`src/rrlfer`

## Official environment

Conda environment:

`rrlfer`

Core versions:

- Python 3.9.25
- PyTorch 2.1.2+cu118
- torchvision 0.16.2+cu118
- timm 0.6.13
- NumPy 1.26.4
- CUDA runtime 11.8

Environment locks are stored under:

`environment/`

## Governing documents

Scientific requirements:

`docs/RRL_FER_RESEARCH_REQUIREMENTS_LOCK_v1.md`

Engineering requirements:

`docs/RRL_FER_ENGINEERING_REQUIREMENTS_LOCK_v1.md`

Controlled development plan:

`docs/RRL_FER_PHASE_PLAN_v1.md`

Decision register:

`docs/DECISION_REGISTER.md`

Change history:

`docs/CHANGELOG.md`

## Development order

1. Foundation and provenance locking
2. Independent POSTER++ baseline adaptation
3. Numerical baseline equivalence
4. MobileFaceNet landmark-output semantic audit
5. Regional representation
6. Availability learning
7. Stability learning
8. Counterfactual usefulness learning
9. Full CRRF composition
10. Controlled multi-seed experiments
11. Ablations, robustness, and calibration
12. Journal-readiness review

No full-scale novel-model training begins before baseline equivalence and
component diagnostics pass.
