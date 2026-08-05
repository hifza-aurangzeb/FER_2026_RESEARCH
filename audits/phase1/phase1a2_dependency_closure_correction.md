# Phase 1A.2 Dependency-Closure Audit Correction

The original Phase 1A.2 audit reported PASS incorrectly.

## Cause

The import resolver checked absolute internal roots such as `models` but did
not resolve package-relative imports.

Therefore it failed to classify:

`from .vit_model_8 import VisionTransformer, PatchEmbed`

as a missing dependency.

## Correct interpretation

- `PosterV2_7cls.py` requires `vit_model.py`.
- `PosterV2_8cls.py` requires `vit_model_8.py`.
- The original locked v1 snapshot is complete for the seven-class model.
- The original locked v1 snapshot is incomplete for exact eight-class source
  reproduction.
- `matrix.py` is not currently an active dependency.

The original report and logs are preserved as audit evidence, but its SUCCESS
marker has been replaced by an INVALIDATED marker.
