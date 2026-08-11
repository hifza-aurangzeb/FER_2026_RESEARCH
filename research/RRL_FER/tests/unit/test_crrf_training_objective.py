"""Tests for the complete four-term CRRF training objective."""

from __future__ import annotations

import unittest

import torch

from rrlfer.models.crrf import (
    CRRFLossWeights,
    CRRFTrainingObjective,
    FLIP_REGION_PERMUTATION,
)
from rrlfer.models.rrl_poster import RRLPoster
from tests.unit.test_rrl_poster_integration import FakePoster


class TestCRRFTrainingObjective(unittest.TestCase):
    """Validate the complete CRRF learning objective."""

    def setUp(self) -> None:
        torch.manual_seed(2026)

    @staticmethod
    def _create_model() -> RRLPoster:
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

    def _create_student_teacher_outputs(self):
        student = self._create_model()
        teacher = self._create_model()

        teacher.load_state_dict(
            student.state_dict(),
            strict=True,
        )

        student.train()
        teacher.eval()

        student_image = torch.randn(
            2,
            3,
            32,
            32,
        )

        teacher_image = torch.flip(
            student_image,
            dims=(-1,),
        )

        student_landmarks = (
            0.1
            + 0.8
            * torch.rand(
                2,
                68,
                2,
            )
        )

        teacher_landmarks = student_landmarks.clone()
        teacher_landmarks[..., 0] = (
            1.0 - teacher_landmarks[..., 0]
        )

        student_output = student(
            student_image,
            landmarks=student_landmarks,
            enable_crrf=True,
        )

        with torch.no_grad():
            teacher_output = teacher(
                teacher_image,
                landmarks=teacher_landmarks,
                enable_crrf=True,
            )

        return (
            student,
            student_output,
            teacher_output,
        )

    def test_complete_objective_is_finite(self) -> None:
        (
            _,
            student_output,
            teacher_output,
        ) = self._create_student_teacher_outputs()

        objective = CRRFTrainingObjective(
            num_regions=6,
            loss_weights=CRRFLossWeights(
                classification=1.0,
                availability=0.5,
                stability=0.5,
                usefulness=0.5,
            ),
        )

        support = torch.ones(
            2,
            1,
            14,
            14,
        )

        student_degradation = torch.zeros_like(
            support
        )
        student_degradation[:, :, 4:8, 4:8] = 1.0

        teacher_degradation = torch.flip(
            student_degradation,
            dims=(-1,),
        )

        output = objective(
            student_output=student_output,
            teacher_output=teacher_output,
            labels=torch.tensor([1, 4]),
            student_valid_support=support,
            student_degradation_field=(
                student_degradation
            ),
            teacher_valid_support=support,
            teacher_degradation_field=(
                teacher_degradation
            ),
            teacher_view_permutation=(
                FLIP_REGION_PERMUTATION
            ),
        )

        losses = (
            output.total_loss,
            output.classification_loss,
            output.availability_loss,
            output.stability_loss,
            output.usefulness_loss,
        )

        for loss in losses:
            self.assertEqual(loss.ndim, 0)
            self.assertTrue(
                bool(torch.isfinite(loss))
            )

        self.assertEqual(
            tuple(
                output.counterfactual_probe
                .counterfactual_probabilities.shape
            ),
            (2, 6, 7),
        )

        self.assertEqual(
            tuple(
                output.student_availability_target
                .target.shape
            ),
            (2, 6),
        )

        self.assertEqual(
            tuple(output.stability_target.target.shape),
            (2, 6),
        )

        self.assertEqual(
            tuple(output.usefulness_target.target.shape),
            (2, 6),
        )

    def test_total_loss_matches_weighted_sum(self) -> None:
        (
            _,
            student_output,
            teacher_output,
        ) = self._create_student_teacher_outputs()

        weights = CRRFLossWeights(
            classification=1.0,
            availability=0.2,
            stability=0.3,
            usefulness=0.4,
        )

        objective = CRRFTrainingObjective(
            loss_weights=weights,
        )

        support = torch.ones(
            2,
            1,
            14,
            14,
        )

        degradation = torch.zeros_like(
            support
        )

        output = objective(
            student_output=student_output,
            teacher_output=teacher_output,
            labels=torch.tensor([0, 2]),
            student_valid_support=support,
            student_degradation_field=degradation,
            teacher_valid_support=support,
            teacher_degradation_field=degradation,
        )

        expected_total = (
            weights.classification
            * output.classification_loss
            + weights.availability
            * output.availability_loss
            + weights.stability
            * output.stability_loss
            + weights.usefulness
            * output.usefulness_loss
        )

        torch.testing.assert_close(
            output.total_loss,
            expected_total,
            atol=1e-7,
            rtol=1e-7,
        )

    def test_auxiliary_losses_train_reliability_heads(
        self,
    ) -> None:
        (
            student,
            student_output,
            teacher_output,
        ) = self._create_student_teacher_outputs()

        objective = CRRFTrainingObjective(
            loss_weights=CRRFLossWeights(
                classification=0.0,
                availability=1.0,
                stability=1.0,
                usefulness=1.0,
            ),
        )

        support = torch.ones(
            2,
            1,
            14,
            14,
        )

        degradation = torch.zeros_like(
            support
        )
        degradation[:, :, :, :7] = 0.75

        output = objective(
            student_output=student_output,
            teacher_output=teacher_output,
            labels=torch.tensor([1, 3]),
            student_valid_support=support,
            student_degradation_field=degradation,
            teacher_valid_support=support,
            teacher_degradation_field=degradation,
        )

        output.total_loss.backward()

        gradients = [
            parameter.grad
            for parameter in (
                student.reasoner
                .reliability_heads.parameters()
            )
        ]

        valid_gradients = [
            gradient
            for gradient in gradients
            if gradient is not None
            and bool(torch.isfinite(gradient).all())
            and float(gradient.abs().sum()) > 0.0
        ]

        self.assertGreater(
            len(valid_gradients),
            0,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
