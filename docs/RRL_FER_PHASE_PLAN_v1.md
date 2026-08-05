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
