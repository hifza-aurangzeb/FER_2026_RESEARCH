# RRL-FER Research Novelty Charter v1

Status: LOCKED

Project: RRL-FER  
Primary controlled architecture: RRL-P  
Central proposed framework: CRRF  
Research area: Ambiguous facial-expression recognition and regional evidence reliability

## 1. Purpose

RRL-FER is a computer-vision research project.

It is not a module-combination exercise, a feature-engineering exercise, or an
incremental architecture-tuning project.

The final method must introduce a scientifically meaningful mechanism that
advances how facial-expression recognition models represent, evaluate, and use
regional facial evidence.

The reproduced POSTER++ architecture is an experimental control and engineering
foundation. It is not itself part of the claimed novelty.

## 2. Central scientific question

The project investigates:

How should a facial-expression recognition model determine whether evidence
from a particular facial region is trustworthy for the current sample, and how
should that trust alter representation formation, prediction, and ambiguity
interpretation?

This differs from ordinary attention.

Attention estimates where a network prefers to focus.

Regional reliability must estimate whether the evidence in a region should be
trusted for the current sample.

## 3. Required novel computational object

The method must introduce an explicit sample-dependent regional reliability
state.

For region r and sample x:

R_r(x) = {a_r(x), s_r(x), u_r(x), rho_r(x)}

where:

- a_r is regional evidence availability;
- s_r is cross-view semantic stability;
- u_r is counterfactual usefulness;
- rho_r is final regional reliability.

These variables must have:

- distinct semantic definitions;
- distinct learning signals;
- distinct diagnostic behavior;
- measurable relationships to controlled evidence conditions.

They must not be interchangeable names for attention, activation magnitude,
prediction confidence, or classifier probability.

## 4. Required novel architectural contribution

CRRF must be an architectural reasoning mechanism rather than only an
auxiliary loss or post-hoc confidence estimator.

The final operator should perform, at minimum:

1. construction of regional evidence representations;
2. estimation of regional reliability states;
3. controlled regional intervention;
4. reasoning over reliable, unreliable, and conflicting evidence;
5. reliability-conditioned representation formation;
6. production of diagnostic evidence states.

Simple multiplication of existing features by unconstrained scalar gates is
insufficient unless it is part of a broader principled operator whose behavior
and learning mechanism are independently validated.

## 5. Required learning contribution

The regional reliability factors must not be learned only from the expression
class label.

The primary supervision principles are:

Availability:
controlled evidence degradation, occlusion, erasing, truncation, or visibility.

Stability:
semantic agreement across label-preserving views with correct geometric and
left-right correspondence.

Counterfactual usefulness:
change in positive predictive evidence under an explicit regional
intervention.

The project must therefore introduce a principled regional reliability learning
process, not merely an additional classification head.

## 6. Required mathematical contribution

The final mechanism must be mathematically defined before full implementation.

The formulation should support analysis of properties such as:

- boundedness;
- monotonicity;
- failure suppression;
- baseline preservation;
- intervention consistency;
- left-right permutation consistency;
- reliability normalization;
- degeneracy into ordinary attention or confidence.

Formal propositions should be included only when they are valid and useful.

The project must not invent superficial theorem statements that do not explain
or constrain the architecture.

## 7. Primary reliability formulation

The primary starting formulation is:

rho_r(x) = a_r(x) * s_r(x) * u_r(x)

The multiplicative form expresses that serious failure of an essential factor
should suppress the final reliability of that region.

Alternative additive or learned combinations are ablations.

The formulation may be revised only through a new charter version supported by
a written scientific reason.

## 8. Ambiguity contribution

RRL-FER should investigate a distinction between:

### Reliable regional conflict

Multiple trustworthy regions support conflicting expression interpretations.

### Insufficient trustworthy evidence

Most regional evidence is unavailable, unstable, corrupted, or uninformative.

Prediction entropy alone cannot distinguish these states.

The final method should aim to characterize them through quantities such as:

- reliable evidence mass;
- reliable regional disagreement;
- prediction entropy;
- region-conditioned class evidence.

These quantities must initially be described as model-based evidence states.

They must not be labeled as perfect aleatoric or epistemic uncertainty without
independent validation.

## 9. Minimum contribution package

A strong RRL-FER paper should contain the following connected contributions.

### Contribution C1: Regional reliability representation

A new computational representation of trustworthy regional facial evidence.

### Contribution C2: Reliability learning mechanism

A principled learning process using availability, stability, and
counterfactual intervention.

### Contribution C3: Reliability-conditioned reasoning operator

An architectural operator that changes representation formation according to
the estimated trustworthiness of regional evidence.

### Contribution C4: Ambiguity and evidence-state analysis

A method for distinguishing reliable conflict from insufficient evidence.

These contributions must form one coherent method rather than unrelated
modules.

## 10. Falsifiability requirements

Every claimed component must have a test capable of disproving it.

Examples:

- targeted occlusion must reduce availability in the affected region;
- label-preserving views should retain stability after correspondence;
- disruptive changes should reduce stability;
- removing positively supporting evidence should reduce usefulness;
- visually salient corrupted regions should not receive high reliability;
- ordinary attention must not explain the complete observed behavior;
- additional parameter count alone must not explain the gains.

A component that cannot be independently tested must not be presented as a
major contribution.

## 11. Anti-degeneracy requirements

The project must test whether learned reliability degenerates into:

- feature magnitude;
- attention score;
- class confidence;
- prediction entropy;
- spatial visibility only;
- regional classification probability;
- an unconstrained gate;
- additional model capacity.

Correlation and intervention analyses should be used to identify these failure
modes.

## 12. Baseline and capacity controls

The evaluation must include controls for:

- parameter-matched ordinary attention;
- regional tokens without reliability;
- unconstrained regional gating;
- additional MLP capacity;
- additive reliability;
- single-factor reliability;
- random or uniform regional weighting.

An improvement is not sufficient evidence of novelty if a parameter-matched
generic module achieves the same effect.

## 13. Architectural design order

Novel architecture development must follow:

research question  
→ latent variables  
→ mathematical operator  
→ learning signals  
→ theoretical properties  
→ diagnostic tests  
→ implementation  
→ controlled training

The project must not follow:

available modules  
→ module stacking  
→ accuracy search  
→ retrospective research story

## 14. Engineering boundary

Phase 1 baseline adaptation is engineering work required for experimental
control.

It must provide:

- independent source ownership;
- state-dictionary compatibility;
- numerical equivalence;
- reproducible execution.

It must not be presented as a scientific contribution.

Novel research begins only after the independent baseline-equivalence gate
passes and CRRF is formally designed.

## 15. Prohibited novelty claims

The project must not claim novelty from:

- replacing the backbone;
- adding an existing attention block;
- concatenating multi-scale features;
- adding a standard uncertainty head;
- applying standard consistency loss;
- applying standard occlusion augmentation;
- using EMA by itself;
- adding more parameters;
- combining existing FER modules;
- tuning the optimizer or scheduler;
- improving preprocessing;
- changing the dataset split;
- reproducing POSTER++ more accurately.

These elements may support the method but cannot constitute its central
contribution.

## 16. Success criteria

RRL-FER is scientifically successful only when:

1. the central operator is mathematically specified;
2. each reliability factor has independent empirical meaning;
3. the architecture behaves according to its stated principles;
4. gains are not explained by capacity or ordinary attention;
5. robustness and calibration improve alongside recognition where possible;
6. the mechanism generalizes across multiple datasets;
7. multi-seed results are reproducible;
8. ablations support the complete factorization;
9. failure cases and limitations are documented;
10. the contribution can be stated clearly in one defensible sentence.

## 17. Claim standard

The intended contribution is:

A principled regional reliability reasoning framework that learns whether
facial-region evidence is available, stable, and counterfactually useful, and
uses those reliability states to form expression representations and
distinguish trustworthy evidence conflict from insufficient evidence.

This sentence is a research target, not an approved final claim.

It may be used in a publication only when supported by the required
experiments.

## 18. Change control

This charter is immutable after approval.

A change to the following requires a new version:

- central scientific question;
- required computational object;
- reliability factorization;
- architectural contribution standard;
- minimum contribution package;
- anti-degeneracy requirements;
- novelty exclusions;
- scientific success criteria.

No change may be silently applied.
