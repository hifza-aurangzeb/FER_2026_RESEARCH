# POSTER++ Controlled Baseline Provenance

Baseline repository:

`/home/hifza/POSTER_V2`

Baseline Git revision:

`18de5591c3fa0b7b22bb9fe2d61e7f813e6e3b08`

RRL-FER repository:

`/home/hifza/RRL_FER`

Imported on:

`2026-08-05T21:53:41+08:00`

## Purpose

These files form an immutable reference snapshot of the corrected and
experimentally validated POSTER++ implementation used as the controlled
foundation for RRL-P.

They are not the active RRL-FER development package.

Active novel architecture code must be implemented under:

`src/rrlfer/`

RRL-FER must not import Python code directly from:

`/home/hifza/POSTER_V2`

## Verified corrections

The imported snapshot preserves:

- corrected IR50 checkpoint loading;
- zero missing active IR50 tensors;
- 100 percent active IR50 parameter coverage;
- released-code-compatible SAM implementation;
- locked manifest-based dataset pipelines;
- controlled evaluation metrics and training references.

## Preliminary runtime contract

The preserved runtime audit established:

- local POSTER++ parameters: 58,316,594;
- MobileFaceNet parameters: 1,007,248, frozen;
- fused scale 1: B x 28 x 28 x 64;
- fused scale 2: B x 14 x 14 x 128;
- fused scale 3: B x 7 x 7 x 256;
- transformer input: B x 147 x 768;
- transformer sequence with CLS: B x 148 x 768;
- final representation: B x 768;
- seven-class output: B x 7.
