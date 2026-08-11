"""Tests for the frozen POSTER++ preprocessing factory."""

from __future__ import annotations

import unittest

import torch
from PIL import Image, ImageDraw
from torchvision import transforms

from rrlfer.data import (
    POSTERV2_PREPROCESSING_SPECS,
    build_posterv2_crrf_pair_transform,
    build_posterv2_eval_transform,
    build_posterv2_train_transform,
    get_posterv2_preprocessing_spec,
    validate_posterv2_preprocessing_runtime,
)


def asymmetric_image() -> Image.Image:
    image = Image.new(
        "RGB",
        (47, 35),
        color=(19, 73, 151),
    )

    drawing = ImageDraw.Draw(image)

    drawing.rectangle(
        (2, 3, 14, 21),
        fill=(231, 37, 83),
    )

    drawing.rectangle(
        (29, 8, 44, 31),
        fill=(41, 211, 107),
    )

    drawing.line(
        (0, 34, 46, 0),
        fill=(253, 187, 29),
        width=2,
    )

    return image


class TestPosterV2PreprocessingRegistry(
    unittest.TestCase
):
    def test_runtime_contract(self) -> None:
        validate_posterv2_preprocessing_runtime()

    def test_dataset_specific_erasing_contracts(
        self,
    ) -> None:
        for key in ("affectnet7", "affectnet8"):
            specification = (
                get_posterv2_preprocessing_spec(key)
            )

            self.assertEqual(
                specification.erasing_probability,
                1.0,
            )

            self.assertEqual(
                specification.erasing_scale,
                (0.05, 0.05),
            )

        for key in (
            "rafdb",
            "fer2013",
            "expw_v2",
        ):
            specification = (
                get_posterv2_preprocessing_spec(key)
            )

            self.assertEqual(
                specification.erasing_probability,
                0.5,
            )

            self.assertEqual(
                specification.erasing_scale,
                (0.02, 0.10),
            )

        self.assertEqual(
            set(POSTERV2_PREPROCESSING_SPECS),
            {
                "affectnet7",
                "affectnet8",
                "rafdb",
                "fer2013",
                "expw_v2",
            },
        )

    def test_standard_transform_order(self) -> None:
        transform = build_posterv2_train_transform(
            "rafdb"
        )

        self.assertIsInstance(
            transform,
            transforms.Compose,
        )

        self.assertEqual(
            [
                type(item).__name__
                for item in transform.transforms
            ],
            [
                "Resize",
                "RandomHorizontalFlip",
                "ToTensor",
                "Normalize",
                "RandomErasing",
            ],
        )

        evaluation = build_posterv2_eval_transform(
            "rafdb"
        )

        self.assertEqual(
            [
                type(item).__name__
                for item in evaluation.transforms
            ],
            [
                "Resize",
                "ToTensor",
                "Normalize",
            ],
        )


class TestTrackedPosterV2PairTransform(
    unittest.TestCase
):
    def test_student_matches_torchvision_exactly(
        self,
    ) -> None:
        image = asymmetric_image()

        for protocol_key in (
            "affectnet7",
            "rafdb",
        ):
            reference = (
                build_posterv2_train_transform(
                    protocol_key
                )
            )

            paired = (
                build_posterv2_crrf_pair_transform(
                    protocol_key
                )
            )

            for seed in range(12):
                torch.manual_seed(seed)

                expected = reference(
                    image.copy()
                )

                torch.manual_seed(seed)

                actual = paired(
                    image.copy(),
                    generator=None,
                ).student.image

                torch.testing.assert_close(
                    actual,
                    expected,
                    atol=0.0,
                    rtol=0.0,
                )

    def test_teacher_matches_evaluation_transform(
        self,
    ) -> None:
        image = asymmetric_image()

        for protocol_key in (
            "affectnet7",
            "affectnet8",
            "rafdb",
            "fer2013",
            "expw_v2",
        ):
            expected = (
                build_posterv2_eval_transform(
                    protocol_key
                )(image.copy())
            )

            generator = torch.Generator()
            generator.manual_seed(12345)

            actual = (
                build_posterv2_crrf_pair_transform(
                    protocol_key
                )(
                    image.copy(),
                    generator=generator,
                )
                .teacher
                .image
            )

            torch.testing.assert_close(
                actual,
                expected,
                atol=0.0,
                rtol=0.0,
            )

    def test_erasing_is_tracked_after_normalization(
        self,
    ) -> None:
        image = Image.new(
            "RGB",
            (53, 41),
            color=(17, 89, 203),
        )

        generator = torch.Generator()
        generator.manual_seed(7)

        output = (
            build_posterv2_crrf_pair_transform(
                "affectnet7"
            )(
                image,
                generator=generator,
            )
        )

        student = output.student

        self.assertEqual(
            tuple(student.image.shape),
            (3, 224, 224),
        )

        self.assertEqual(
            tuple(
                student.degradation_field.shape
            ),
            (1, 14, 14),
        )

        self.assertGreater(
            float(
                student
                .degradation_field
                .sum()
                .item()
            ),
            0.0,
        )

        erased_pixels = (
            student.image == 0.0
        ).all(dim=0)

        self.assertTrue(
            bool(erased_pixels.any())
        )

        mean_degradation = float(
            student
            .degradation_field
            .mean()
            .item()
        )

        self.assertGreater(
            mean_degradation,
            0.03,
        )

        self.assertLess(
            mean_degradation,
            0.07,
        )

        torch.testing.assert_close(
            student.valid_support,
            torch.ones_like(
                student.valid_support
            ),
            atol=0.0,
            rtol=0.0,
        )

        torch.testing.assert_close(
            output.teacher.degradation_field,
            torch.zeros_like(
                output
                .teacher
                .degradation_field
            ),
            atol=0.0,
            rtol=0.0,
        )

    def test_local_generator_is_reproducible(
        self,
    ) -> None:
        image = asymmetric_image()

        transform = (
            build_posterv2_crrf_pair_transform(
                "rafdb"
            )
        )

        first_generator = torch.Generator()
        first_generator.manual_seed(2026)

        second_generator = torch.Generator()
        second_generator.manual_seed(2026)

        first = transform(
            image.copy(),
            generator=first_generator,
        )

        second = transform(
            image.copy(),
            generator=second_generator,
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
            first.teacher_region_permutation,
            second.teacher_region_permutation,
            atol=0,
            rtol=0,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
