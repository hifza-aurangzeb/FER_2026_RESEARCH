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
