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

## D-007: Unified configurable POSTER++ baseline

Decision:

Implement one active POSTER++ baseline supporting both seven and eight output
classes through an explicit `num_classes` argument.

Reason:

The dependency-complete source audit showed that the seven-class and
eight-class implementations differ operationally only in class-count defaults
and explicit class-count forwarding. The remaining differences are an unused
import, path-string formatting, and whitespace.

Condition:

This decision remains subject to exact state-dictionary and numerical
equivalence tests for both class counts.

## D-008: No baseline refactoring before equivalence

Decision:

Preserve the original forward computation and internal module names during
Phase 1B.

Reason:

This minimizes the number of possible explanations for any mismatch between
the frozen POSTER++ reference and the independent RRL-FER baseline.

## D-009: RRL-FER is a scientific architecture project

Decision:

RRL-FER must introduce a genuine computer-vision research contribution rather
than combining existing modules or performing incremental architecture
engineering.

Reason:

The central goal is to advance the modeling and interpretation of regional
evidence reliability in ambiguous facial-expression recognition.

## D-010: Baseline adaptation is not novelty

Decision:

Independent POSTER++ adaptation and equivalence are treated only as
experimental infrastructure.

Reason:

Engineering a controlled baseline is necessary for attribution but is not a
scientific contribution.

## D-011: Hypothesis-first architecture development

Decision:

CRRF must be mathematically and scientifically designed before full
implementation.

Reason:

This prevents architecture search and retrospective justification from
replacing principled research.
