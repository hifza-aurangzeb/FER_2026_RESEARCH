# Phase 1B POSTER++ Baseline Adaptation Map v1

Status: APPROVED IMPLEMENTATION PLAN

## 1. Objective

Create an independent POSTER++ implementation under `src/rrlfer` that:

- supports both seven-class and eight-class FER;
- does not import runtime code from `/home/hifza/POSTER_V2`;
- uses the RRL-FER pretrained assets;
- preserves POSTER++ computation;
- preserves state-dictionary key compatibility;
- matches the frozen reference numerically.

No CRRF component is introduced during Phase 1B.

## 2. Source basis

The authoritative source reference is:

`third_party/posterv2_locked_v2`

The v2 snapshot is dependency-complete for:

- `PosterV2_7cls.py`;
- `PosterV2_8cls.py`;
- `vit_model.py`;
- `vit_model_8.py`;
- `ir50.py`;
- `mobilefacenet.py`;
- `pretrained_loader.py`.

## 3. Source-audit conclusion

The seven-class and eight-class Vision Transformer sources differ only in:

- the default `num_classes`;
- an unused `Backbone` import.

The POSTER++ wrappers differ only in:

- the selected ViT module;
- the default `num_classes`;
- explicit forwarding of `num_classes`;
- pretrained-path string formatting;
- whitespace.

One configurable active implementation is therefore the preferred Phase 1B
design, subject to numerical-equivalence testing.

## 4. Active source layout

The initial active model package is:

`src/rrlfer/models/posterv2/`

with:

- `__init__.py`;
- `baseline.py`;
- `ir50.py`;
- `mobilefacenet.py`;
- `pretrained_loader.py`;
- `vit.py`.

## 5. Unified baseline design

The active baseline class will retain the original internal module names,
including:

- `face_landback`;
- `VIT`;
- `ir_back`;
- `attn1`, `attn2`, `attn3`;
- `window1`, `window2`, `window3`;
- `conv1`, `conv2`, `conv3`;
- `ffn1`, `ffn2`, `ffn3`;
- `last_face_conv`;
- `embed_q`, `embed_k`, `embed_v`.

The active implementation will accept `num_classes` explicitly.

The same implementation will construct:

- seven-class POSTER++ with `num_classes=7`;
- eight-class POSTER++ with `num_classes=8`.

## 6. Allowed Phase 1B changes

Only the following changes are allowed:

1. convert internal imports to the active RRL-FER package;
2. replace hard-coded pretrained paths with explicit constructor arguments;
3. pass `num_classes` explicitly to the Vision Transformer;
4. add clear errors for missing pretrained files;
5. add factory functions and package exports;
6. add type annotations that do not alter computation;
7. add tests and audit utilities.

## 7. Prohibited Phase 1B changes

Do not:

- rename parameter-bearing modules;
- change tensor operations;
- reorder operations;
- change initialization;
- change normalization;
- change attention;
- change dropout or drop-path behavior;
- change pretrained loading;
- expose new trainable modules;
- add intermediate outputs to the default forward method;
- introduce regional tokens;
- introduce CRRF;
- clean up inactive legacy code when cleanup could affect source equivalence;
- alter the training recipe.

## 8. Pretrained paths

The constructor must receive explicit paths for:

- MobileFaceNet weights;
- IR50 weights.

The official RRL-FER assets are:

- `assets/pretrained/mobilefacenet_model_best.pth.tar`;
- `assets/pretrained/ir50.pth`.

The active implementation must not load directly from:

`/home/hifza/POSTER_V2`

## 9. State-dictionary compatibility gate

For each class count, verify:

- identical state-dictionary key set;
- identical tensor shapes;
- identical parameter count;
- identical frozen parameter set;
- successful reference-to-active state loading;
- no missing keys;
- no unexpected keys.

The seven-class and eight-class classifier tensors are expected to differ in
their first dimension only.

## 10. Numerical-equivalence gate

For both seven and eight classes:

1. reset the same random seed before reference construction;
2. construct the frozen reference;
3. reset the same seed before active construction;
4. construct the active implementation;
5. compare initialized state tensors;
6. load the reference state into the active model;
7. use evaluation mode;
8. use a fixed deterministic input;
9. compare logits;
10. compare selected intermediate outputs using non-mutating hooks.

The audit must report:

- maximum absolute difference;
- mean absolute difference;
- maximum relative difference;
- exact or tolerance-based pass status.

Initial target tolerance:

- state tensors: exact equality where possible;
- logits: absolute tolerance `1e-6`;
- relative tolerance `1e-5`.

Any failure must be diagnosed before proceeding.

## 11. Runtime policy

While AffectNet-8 seed 44 is running:

- GPU 0 remains reserved;
- static and CPU tests may continue;
- CUDA equivalence tests must use physical GPU 1 through
  `CUDA_VISIBLE_DEVICES=1`;
- no RRL-FER training may begin.

## 12. Phase 1B exit condition

Phase 1B is complete only when both seven-class and eight-class active models:

- import independently;
- construct using RRL-FER assets;
- preserve the verified parameter contract;
- load reference state dictionaries without incompatibility;
- match reference predictions within the locked tolerance.

Only then may Phase 2 begin.
