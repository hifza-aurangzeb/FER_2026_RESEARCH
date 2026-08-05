"""Tests for sample-specific regional correspondence."""

from __future__ import annotations

import unittest

import torch

from rrlfer.models.crrf import (
    FLIP_REGION_PERMUTATION,
    StabilityTargetBuilder,
    apply_region_permutation,
)


class TestBatchedRegionPermutation(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_each_sample_uses_its_own_permutation(self) -> None:
        tensor = torch.arange(
            2 * 6 * 3,
            dtype=torch.float32,
        ).view(2, 6, 3)

        identity = torch.arange(6)
        flip = torch.tensor(
            FLIP_REGION_PERMUTATION,
            dtype=torch.long,
        )

        permutations = torch.stack(
            (identity, flip),
            dim=0,
        )

        output = apply_region_permutation(
            tensor,
            permutations,
        )

        torch.testing.assert_close(
            output[0],
            tensor[0],
            atol=0.0,
            rtol=0.0,
        )

        torch.testing.assert_close(
            output[1],
            tensor[1].index_select(0, flip),
            atol=0.0,
            rtol=0.0,
        )

    def test_stability_alignment_supports_mixed_batch(
        self,
    ) -> None:
        first_tokens = torch.randn(
            2,
            6,
            16,
        )

        first_probabilities = torch.softmax(
            torch.randn(
                2,
                6,
                7,
            ),
            dim=-1,
        )

        identity = torch.arange(6)
        flip = torch.tensor(
            FLIP_REGION_PERMUTATION,
            dtype=torch.long,
        )

        permutations = torch.stack(
            (identity, flip),
            dim=0,
        )

        # Sample 0 remains unchanged. Sample 1 is region-flipped.
        second_tokens = apply_region_permutation(
            first_tokens,
            permutations,
        )

        second_probabilities = apply_region_permutation(
            first_probabilities,
            permutations,
        )

        availability = torch.ones(
            2,
            6,
        )

        output = StabilityTargetBuilder()(
            first_tokens=first_tokens,
            second_tokens=second_tokens,
            first_probabilities=first_probabilities,
            second_probabilities=second_probabilities,
            first_availability=availability,
            second_availability=availability,
            second_view_permutation=permutations,
        )

        torch.testing.assert_close(
            output.target,
            torch.ones_like(output.target),
            atol=1e-6,
            rtol=1e-6,
        )

        torch.testing.assert_close(
            output.weight,
            torch.ones_like(output.weight),
            atol=0.0,
            rtol=0.0,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
