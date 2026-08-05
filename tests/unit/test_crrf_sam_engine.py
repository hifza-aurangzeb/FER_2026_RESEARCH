"""Tests for the SAM and EMA RRL-FER training engine."""

from __future__ import annotations

import unittest

import torch
from torch.utils.data import default_collate

from rrlfer.data import (
    CRRFTwoViewTransform,
    CRRFViewPolicy,
)
from rrlfer.models.crrf import (
    CRRFLossWeights,
    CRRFTrainingObjective,
)
from rrlfer.models.rrl_poster import RRLPoster
from rrlfer.training import (
    prepare_crrf_batch,
    prepare_ema_teacher,
    run_crrf_sam_step,
)
from tests.unit.test_rrl_poster_integration import (
    FakePoster,
)
from third_party.posterv2_locked_v2.data_preprocessing.sam import (
    SAM,
)


class TestCRRFSAMEngine(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    @staticmethod
    def _model() -> RRLPoster:
        return RRLPoster(
            baseline=FakePoster(
                embed_dim=64,
                num_classes=7,
            ),
            num_classes=7,
            middle_channels=128,
            embed_dim=64,
            num_regions=6,
            reliability_hidden_dim=32,
            initial_residual_scale=1e-3,
        )

    @staticmethod
    def _views():
        student_policy = CRRFViewPolicy(
            horizontal_flip_probability=0.0,
            brightness_jitter=0.0,
            contrast_jitter=0.0,
            saturation_jitter=0.0,
            erase_probability=1.0,
            erase_scale=(0.15, 0.15),
            erase_aspect_ratio=(1.0, 1.0),
            blur_probability=0.0,
        )

        teacher_policy = CRRFViewPolicy(
            horizontal_flip_probability=0.5,
            brightness_jitter=0.0,
            contrast_jitter=0.0,
            saturation_jitter=0.0,
            erase_probability=0.0,
            blur_probability=0.0,
        )

        transform = CRRFTwoViewTransform(
            image_size=(32, 32),
            field_size=(14, 14),
            student_policy=student_policy,
            teacher_policy=teacher_policy,
        )

        image = torch.rand(3, 32, 32)

        samples = [
            transform(
                image,
                generator=torch.Generator().manual_seed(
                    seed
                ),
            )
            for seed in (11, 12)
        ]

        return default_collate(samples)

    def test_complete_sam_and_ema_update(self) -> None:
        device = torch.device("cpu")

        student = self._model().to(device)
        teacher = self._model().to(device)

        prepare_ema_teacher(
            student,
            teacher,
        )

        objective = CRRFTrainingObjective(
            loss_weights=CRRFLossWeights(
                classification=1.0,
                availability=1.0,
                stability=1.0,
                usefulness=1.0,
            )
        ).to(device)

        optimizer = SAM(
            (
                parameter
                for parameter in student.parameters()
                if parameter.requires_grad
            ),
            torch.optim.Adam,
            rho=0.05,
            lr=1e-4,
            weight_decay=0.0,
        )

        batch = prepare_crrf_batch(
            self._views(),
            labels=torch.tensor([1, 4]),
            device=device,
        )

        student_before = (
            student.reasoner
            .token_extractor
            .projection
            .weight
            .detach()
            .clone()
        )

        teacher_before = (
            teacher.reasoner
            .token_extractor
            .projection
            .weight
            .detach()
            .clone()
        )

        result = run_crrf_sam_step(
            student=student,
            teacher=teacher,
            objective=objective,
            optimizer=optimizer,
            batch=batch,
            ema_decay=0.90,
            gradient_clip_norm=None,
        )

        student_after = (
            student.reasoner
            .token_extractor
            .projection
            .weight
            .detach()
        )

        teacher_after = (
            teacher.reasoner
            .token_extractor
            .projection
            .weight
            .detach()
        )

        self.assertGreater(
            float(
                (student_after - student_before)
                .abs()
                .max()
            ),
            0.0,
        )

        self.assertGreater(
            float(
                (teacher_after - teacher_before)
                .abs()
                .max()
            ),
            0.0,
        )

        for value in (
            result.first_pass.total,
            result.second_pass.total,
            result.first_gradient_norm,
            result.second_gradient_norm,
        ):
            self.assertTrue(
                torch.isfinite(
                    torch.tensor(value)
                )
            )

        self.assertEqual(
            result.ema_update.decay,
            0.90,
        )

        self.assertGreater(
            result.ema_update.updated_parameters,
            0,
        )

        self.assertTrue(
            all(
                parameter.grad is None
                for parameter in teacher.parameters()
            )
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
