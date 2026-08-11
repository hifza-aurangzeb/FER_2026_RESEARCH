# POSTER++ Controlled Baseline Provenance v2

Status: IMMUTABLE AFTER CREATION

Baseline repository:

`/home/hifza/POSTER_V2`

Baseline Git revision:

`18de5591c3fa0b7b22bb9fe2d61e7f813e6e3b08`

RRL-FER repository:

`/home/hifza/RRL_FER`

Created:

`2026-08-05T22:15:43+08:00`

## Relationship to v1

This snapshot is a provenance-corrected successor to:

`third_party/posterv2_locked`

The v1 snapshot remains unchanged.

The v2 snapshot adds:

`models/vit_model_8.py`

This file is required because:

`models/PosterV2_8cls.py`

contains the relative import:

`from .vit_model_8 import VisionTransformer, PatchEmbed`

## Scope

The v2 snapshot contains the dependency-complete controlled source reference
for both:

- POSTER++ seven-class;
- POSTER++ eight-class.

The active RRL-FER implementation must still be developed under:

`src/rrlfer/`

The vendored snapshot is a provenance reference and must not contain novel
architecture modifications.

## Omitted original model file

`models/matrix.py` is not included because no active seven-class or
eight-class POSTER++ model import depends on it.

It may be added only if a later source audit establishes a runtime dependency.
