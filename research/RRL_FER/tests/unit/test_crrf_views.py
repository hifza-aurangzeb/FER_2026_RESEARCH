"""Tests for CRRF paired-view generation."""

from __future__ import annotations

import unittest

import torch
from torch.utils.data._utils.collate import (
    default_collate,
)

from rrlfer.data import (
    CRRFTwoViewTransform,
    CRRFViewPolicy,
)
from rrlfer.models.crrf import (
    FLIP_REGION_PERMUTATION,
)


class TestCRRFTwoViewTransform(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

        self.image = torch.linspace(
            0.0,
            1.0,
            steps=3 * 32 * 32,
        ).reshape(3, 32, 32)

    @staticmethod
    def _no_change_policy(
        flip_probability: float = 0.0,
    ) -> CRRFViewPolicy:
        return CRRFViewPolicy(
            horizontal_flip_probability=(
                flip_probability
            ),
            brightness_jitter=0.0,
            contrast_jitter=0.0,
            saturation_jitter=0.0,
            erase_probability=0.0,
            blur_probability=0.0,
        )

    def test_no_change_policy_preserves_image(self) -> None:
        transform = CRRFTwoViewTransform(
            image_size=(32, 32),
            field_size=(14, 14),
            student_policy=self._no_change_policy(),
            teacher_policy=self._no_change_policy(),
        )

        output = transform(
            self.image,
            generator=torch.Generator().manual_seed(1),
        )

        torch.testing.assert_close(
            output.student.image,
            self.image,
            atol=0.0,
            rtol=0.0,
        )

        torch.testing.assert_close(
            output.teacher.image,
            self.image,
            atol=0.0,
            rtol=0.0,
        )

        self.assertTrue(
            torch.equal(
                output.student.degradation_field,
                torch.zeros(1, 14, 14),
            )
        )

        self.assertTrue(
            torch.equal(
                output.student.valid_support,
                torch.ones(1, 14, 14),
            )
        )

        self.assertTrue(
            torch.equal(
                output.teacher_region_permutation,
                torch.arange(6),
            )
        )

    def test_relative_flip_returns_region_permutation(
        self,
    ) -> None:
        transform = CRRFTwoViewTransform(
            image_size=(32, 32),
            student_policy=self._no_change_policy(
                flip_probability=0.0,
            ),
            teacher_policy=self._no_change_policy(
                flip_probability=1.0,
            ),
        )

        output = transform(
            self.image,
            generator=torch.Generator().manual_seed(2),
        )

        torch.testing.assert_close(
            output.teacher.image,
            torch.flip(
                self.image,
                dims=(-1,),
            ),
            atol=0.0,
            rtol=0.0,
        )

        self.assertTrue(
            torch.equal(
                output.teacher_region_permutation,
                torch.tensor(
                    FLIP_REGION_PERMUTATION
                ),
            )
        )

    def test_forced_erasing_produces_degradation(
        self,
    ) -> None:
        erase_policy = CRRFViewPolicy(
            horizontal_flip_probability=0.0,
            brightness_jitter=0.0,
            contrast_jitter=0.0,
            saturation_jitter=0.0,
            erase_probability=1.0,
            erase_scale=(0.20, 0.20),
            erase_aspect_ratio=(1.0, 1.0),
            erase_severity=1.0,
            blur_probability=0.0,
        )

        transform = CRRFTwoViewTransform(
            image_size=(32, 32),
            field_size=(14, 14),
            student_policy=erase_policy,
            teacher_policy=self._no_change_policy(),
        )

        output = transform(
            self.image,
            generator=torch.Generator().manual_seed(3),
        )

        self.assertGreater(
            float(
                output.student
                .degradation_field
                .sum()
            ),
            0.0,
        )

        self.assertFalse(
            torch.equal(
                output.student.image,
                self.image,
            )
        )

        self.assertGreaterEqual(
            float(
                output.student
                .degradation_field
                .min()
            ),
            0.0,
        )

        self.assertLessEqual(
            float(
                output.student
                .degradation_field
                .max()
            ),
            1.0,
        )

    def test_seeded_transform_is_deterministic(
        self,
    ) -> None:
        transform = CRRFTwoViewTransform(
            image_size=(32, 32),
            field_size=(14, 14),
        )

        first = transform(
            self.image,
            generator=torch.Generator().manual_seed(
                44
            ),
        )

        second = transform(
            self.image,
            generator=torch.Generator().manual_seed(
                44
            ),
        )

        torch.testing.assert_close(
            first.student.image,
            second.student.image,
            atol=0.0,
            rtol=0.0,
        )

        torch.testing.assert_close(
            first.student.degradation_field,
            second.student.degradation_field,
            atol=0.0,
            rtol=0.0,
        )

        torch.testing.assert_close(
            first.teacher.image,
            second.teacher.image,
            atol=0.0,
            rtol=0.0,
        )

        self.assertTrue(
            torch.equal(
                first.teacher_region_permutation,
                second.teacher_region_permutation,
            )
        )

    def test_default_collate_supports_output(
        self,
    ) -> None:
        transform = CRRFTwoViewTransform(
            image_size=(32, 32),
            field_size=(14, 14),
            student_policy=self._no_change_policy(),
            teacher_policy=self._no_change_policy(),
        )

        samples = [
            transform(
                self.image,
                generator=torch.Generator().manual_seed(
                    seed
                ),
            )
            for seed in (1, 2)
        ]

        batch = default_collate(samples)

        self.assertEqual(
            tuple(batch.student.image.shape),
            (2, 3, 32, 32),
        )

        self.assertEqual(
            tuple(
                batch.student.valid_support.shape
            ),
            (2, 1, 14, 14),
        )

        self.assertEqual(
            tuple(
                batch.teacher_region_permutation.shape
            ),
            (2, 6),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
