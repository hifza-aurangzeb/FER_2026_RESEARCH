"""Tests for Phase 4 targeted regional diagnostics."""

from __future__ import annotations

import unittest

import torch

from rrlfer.diagnostics import (
    apply_targeted_corruption,
    compute_targeted_reliability_metrics,
)


class TestTargetedCorruption(unittest.TestCase):
    def _hard_masks(self) -> torch.Tensor:
        masks = torch.zeros(
            2,
            6,
            8,
            8,
        )

        masks[0, 0, :4, :4] = 1.0
        masks[1, 1, 4:, 4:] = 1.0

        return masks

    def test_zero_severity_is_identity(
        self,
    ) -> None:
        images = torch.randn(
            2,
            3,
            8,
            8,
        )

        masks = self._hard_masks()

        output = apply_targeted_corruption(
            images,
            masks,
            target_regions=torch.tensor(
                [0, 1]
            ),
            corruption_kind="occlusion",
            severity=0.0,
        )

        torch.testing.assert_close(
            output.corrupted_images,
            images,
            atol=0.0,
            rtol=0.0,
        )

        self.assertEqual(
            float(
                output
                .degradation_field
                .abs()
                .max()
                .item()
            ),
            0.0,
        )

    def test_hard_mask_occlusion_is_local(
        self,
    ) -> None:
        images = torch.ones(
            2,
            3,
            8,
            8,
        )

        masks = self._hard_masks()

        output = apply_targeted_corruption(
            images,
            masks,
            target_regions=torch.tensor(
                [0, 1]
            ),
            corruption_kind="occlusion",
            severity=1.0,
            fill_value=0.0,
        )

        self.assertEqual(
            float(
                output.corrupted_images[
                    0,
                    :,
                    :4,
                    :4,
                ].max().item()
            ),
            0.0,
        )

        self.assertEqual(
            float(
                output.corrupted_images[
                    1,
                    :,
                    4:,
                    4:,
                ].max().item()
            ),
            0.0,
        )

        self.assertEqual(
            float(
                output.corrupted_images[
                    0,
                    :,
                    4:,
                    4:,
                ].min().item()
            ),
            1.0,
        )

    def test_soft_corruption_is_bounded(
        self,
    ) -> None:
        images = torch.ones(
            1,
            3,
            8,
            8,
        )

        masks = torch.zeros(
            1,
            6,
            4,
            4,
        )

        masks[:, 2] = 0.5

        output = apply_targeted_corruption(
            images,
            masks,
            target_regions=2,
            corruption_kind="occlusion",
            severity=0.5,
            fill_value=0.0,
        )

        self.assertGreaterEqual(
            float(
                output.corrupted_images
                .min()
                .item()
            ),
            0.0,
        )

        self.assertLessEqual(
            float(
                output.corrupted_images
                .max()
                .item()
            ),
            1.0,
        )

    def test_noise_is_reproducible(
        self,
    ) -> None:
        images = torch.zeros(
            1,
            3,
            8,
            8,
        )

        masks = torch.ones(
            1,
            6,
            8,
            8,
        )

        generator1 = torch.Generator()
        generator1.manual_seed(2026)

        generator2 = torch.Generator()
        generator2.manual_seed(2026)

        first = apply_targeted_corruption(
            images,
            masks,
            target_regions=0,
            corruption_kind="noise",
            severity=1.0,
            generator=generator1,
        )

        second = apply_targeted_corruption(
            images,
            masks,
            target_regions=0,
            corruption_kind="noise",
            severity=1.0,
            generator=generator2,
        )

        torch.testing.assert_close(
            first.corrupted_images,
            second.corrupted_images,
            atol=0.0,
            rtol=0.0,
        )

    def test_invalid_target_is_rejected(
        self,
    ) -> None:
        images = torch.zeros(
            1,
            3,
            8,
            8,
        )

        masks = torch.ones(
            1,
            6,
            8,
            8,
        )

        with self.assertRaises(
            ValueError
        ):
            apply_targeted_corruption(
                images,
                masks,
                target_regions=6,
                corruption_kind="occlusion",
            )


class TestReliabilityValidity(unittest.TestCase):
    def test_perfect_localization(
        self,
    ) -> None:
        clean = torch.full(
            (4, 6),
            0.8,
        )

        targets = torch.tensor(
            [0, 1, 2, 3]
        )

        corrupted = clean.clone()

        corrupted[
            torch.arange(4),
            targets,
        ] = 0.2

        metrics = (
            compute_targeted_reliability_metrics(
                clean,
                corrupted,
                targets,
            )
        )

        self.assertAlmostEqual(
            metrics[
                "affected_drop_mean"
            ],
            0.6,
            places=6,
        )

        self.assertAlmostEqual(
            metrics[
                "unaffected_absolute_shift_mean"
            ],
            0.0,
            places=6,
        )

        self.assertAlmostEqual(
            metrics[
                "target_top1_accuracy"
            ],
            1.0,
            places=6,
        )

        self.assertAlmostEqual(
            metrics["drop_auroc"],
            1.0,
            places=6,
        )

        self.assertAlmostEqual(
            metrics[
                "relative_drop_auroc"
            ],
            1.0,
            places=6,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
