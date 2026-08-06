# RRL-P Phase 4S Internal Scale Lock v1

## Protocol

- Dataset: RAF-DB
- Source split: locked training manifest
- Subtrain samples: 10,429
- Internal-validation samples: 1,842
- Split seed: 20260806
- Training seed: 42
- Screen duration: 12 epochs
- Official RAF-DB test used for selection: no

## Results

| Initial scale | Checkpoint scale | Accuracy (%) | Macro-F1 (%) |
| ---: | ---: | ---: | ---: |
| 0.128 | 0.128427 | 89.9566 | 84.8989 |
| 0.064 | 0.064169 | 89.5223 | 82.7892 |
| 0.256 | 0.256981 | 89.3051 | 82.7491 |

## Decision

The selected initial residual scale for subsequent internal-validation
experiments is 0.128.

This is an internal protocol decision. It is not selected from the official
RAF-DB test set and does not constitute a final reported result.

Frozen accompanying parameters:

- usefulness temperature: 0.001
- counterfactual probe scale: 1.0
- availability loss weight: 1.0
- stability loss weight: 1.0
- usefulness loss weight: 1.0

## Interpretation

The scale response is non-monotonic. Both 0.064 and 0.256 reduce Macro-F1 by
more than 2.1 percentage points relative to 0.128. Learned checkpoint scales
remain close to initialization, demonstrating that initialization defines the
effective operating range.
