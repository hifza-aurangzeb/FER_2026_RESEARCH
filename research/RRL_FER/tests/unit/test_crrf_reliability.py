"""Tests for grounded CRRF reliability learning."""

from __future__ import annotations

import unittest

import torch

from rrlfer.models.crrf import (
    AvailabilityTargetBuilder,
    CRRFReasoner,
    FLIP_REGION_PERMUTATION,
    RegionalReliabilityHeads,
    StabilityTargetBuilder,
    UsefulnessTargetBuilder,
    apply_region_permutation,
    multiplicative_reliability,
)


class TestReliabilityFactorization(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_multiplicative_factorization(self) -> None:
        availability = torch.rand(3, 6)
        stability = torch.rand(3, 6)
        usefulness = torch.rand(3, 6)

        reliability = multiplicative_reliability(
            availability,
            stability,
            usefulness,
        )

        torch.testing.assert_close(
            reliability,
            availability * stability * usefulness,
            atol=1e-7,
            rtol=1e-6,
        )

    def test_exact_zero_suppression(self) -> None:
        availability = torch.ones(2, 6)
        stability = torch.ones(2, 6)
        usefulness = torch.ones(2, 6)

        availability[:, 1] = 0.0
        stability[:, 3] = 0.0
        usefulness[:, 5] = 0.0

        reliability = multiplicative_reliability(
            availability,
            stability,
            usefulness,
        )

        self.assertTrue(
            torch.equal(
                reliability[:, 1],
                torch.zeros(2),
            )
        )

        self.assertTrue(
            torch.equal(
                reliability[:, 3],
                torch.zeros(2),
            )
        )

        self.assertTrue(
            torch.equal(
                reliability[:, 5],
                torch.zeros(2),
            )
        )

    def test_factor_head_contract(self) -> None:
        heads = RegionalReliabilityHeads(
            regional_feature_dim=128,
            global_embedding_dim=64,
            num_classes=7,
            num_regions=6,
            hidden_dim=32,
        )

        output = heads(
            regional_features=torch.randn(
                2,
                6,
                128,
            ),
            global_embedding=torch.randn(
                2,
                64,
            ),
            region_probabilities=torch.softmax(
                torch.randn(
                    2,
                    6,
                    7,
                ),
                dim=-1,
            ),
        )

        for tensor in (
            output.availability,
            output.stability,
            output.usefulness,
            output.reliability,
        ):
            self.assertEqual(
                tuple(tensor.shape),
                (2, 6),
            )
            self.assertGreaterEqual(
                float(tensor.min()),
                0.0,
            )
            self.assertLessEqual(
                float(tensor.max()),
                1.0,
            )

        torch.testing.assert_close(
            output.reliability,
            (
                output.availability
                * output.stability
                * output.usefulness
            ),
            atol=1e-7,
            rtol=1e-6,
        )


class TestAvailabilityTargets(unittest.TestCase):
    def test_targeted_degradation_is_localized(self) -> None:
        masks = torch.zeros(
            1,
            6,
            2,
            6,
        )

        for region in range(6):
            masks[:, region, :, region] = 1.0

        valid_support = torch.ones(
            1,
            1,
            2,
            6,
        )

        degradation = torch.zeros(
            1,
            1,
            2,
            6,
        )

        degradation[:, :, :, 3] = 1.0

        builder = AvailabilityTargetBuilder()

        output = builder(
            masks,
            valid_support,
            degradation,
        )

        expected = torch.ones(1, 6)
        expected[:, 3] = 0.0

        torch.testing.assert_close(
            output.target,
            expected,
            atol=0.0,
            rtol=0.0,
        )


class TestStabilityTargets(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_identical_views_have_unit_stability(self) -> None:
        tokens = torch.randn(
            2,
            6,
            32,
        )

        probabilities = torch.softmax(
            torch.randn(
                2,
                6,
                7,
            ),
            dim=-1,
        )

        availability = torch.ones(2, 6)

        builder = StabilityTargetBuilder()

        output = builder(
            first_tokens=tokens,
            second_tokens=tokens.clone(),
            first_probabilities=probabilities,
            second_probabilities=probabilities.clone(),
            first_availability=availability,
            second_availability=availability.clone(),
        )

        torch.testing.assert_close(
            output.target,
            torch.ones_like(output.target),
            atol=1e-6,
            rtol=1e-6,
        )

    def test_flip_alignment_restores_correspondence(
        self,
    ) -> None:
        tokens = torch.randn(
            1,
            6,
            16,
        )

        probabilities = torch.softmax(
            torch.randn(
                1,
                6,
                7,
            ),
            dim=-1,
        )

        flipped_tokens = apply_region_permutation(
            tokens,
            FLIP_REGION_PERMUTATION,
        )

        flipped_probabilities = apply_region_permutation(
            probabilities,
            FLIP_REGION_PERMUTATION,
        )

        availability = torch.ones(1, 6)

        builder = StabilityTargetBuilder()

        output = builder(
            first_tokens=tokens,
            second_tokens=flipped_tokens,
            first_probabilities=probabilities,
            second_probabilities=flipped_probabilities,
            first_availability=availability,
            second_availability=availability,
            second_view_permutation=(
                FLIP_REGION_PERMUTATION
            ),
        )

        torch.testing.assert_close(
            output.target,
            torch.ones_like(output.target),
            atol=1e-6,
            rtol=1e-6,
        )

    def test_semantic_disagreement_reduces_stability(
        self,
    ) -> None:
        tokens = torch.randn(
            1,
            6,
            16,
        )

        first_probabilities = torch.full(
            (1, 6, 3),
            0.05,
        )

        first_probabilities[:, :, 0] = 0.90

        second_probabilities = (
            first_probabilities.clone()
        )

        second_probabilities[:, 0] = torch.tensor(
            [0.05, 0.90, 0.05]
        )

        availability = torch.ones(1, 6)

        output = StabilityTargetBuilder()(
            first_tokens=tokens,
            second_tokens=tokens.clone(),
            first_probabilities=first_probabilities,
            second_probabilities=second_probabilities,
            first_availability=availability,
            second_availability=availability,
        )

        self.assertLess(
            float(output.target[0, 0]),
            float(output.target[0, 1]),
        )


class TestUsefulnessTargets(unittest.TestCase):
    def test_only_positive_evidence_drop_is_rewarded(
        self,
    ) -> None:
        full_probabilities = torch.tensor(
            [[0.80, 0.20]]
        )

        counterfactual_probabilities = torch.tensor(
            [
                [
                    [0.50, 0.50],
                    [0.90, 0.10],
                    [0.80, 0.20],
                ]
            ]
        )

        output = UsefulnessTargetBuilder(
            usefulness_temperature=0.10,
        )(
            full_probabilities=full_probabilities,
            counterfactual_probabilities=(
                counterfactual_probabilities
            ),
            availability=torch.ones(1, 3),
            stability=torch.ones(1, 3),
        )

        self.assertGreater(
            float(output.target[0, 0]),
            0.0,
        )

        self.assertEqual(
            float(output.target[0, 1]),
            0.0,
        )

        self.assertEqual(
            float(output.target[0, 2]),
            0.0,
        )

        torch.testing.assert_close(
            output.weight,
            torch.full((1, 3), 0.80),
            atol=1e-7,
            rtol=1e-7,
        )


class TestCRRFReasoner(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_reasoner_contract_for_seven_classes(
        self,
    ) -> None:
        model = CRRFReasoner(
            in_channels=128,
            embed_dim=64,
            num_classes=7,
            reliability_hidden_dim=32,
        )

        output = model(
            fused_feature_map=torch.randn(
                2,
                128,
                14,
                14,
            ),
            landmarks=(
                0.1
                + 0.8
                * torch.rand(
                    2,
                    68,
                    2,
                )
            ),
            global_embedding=torch.randn(
                2,
                64,
            ),
            classifier_weight=torch.randn(
                7,
                64,
            ),
            classifier_bias=torch.randn(7),
        )

        self.assertEqual(
            tuple(output.region_probabilities.shape),
            (2, 6, 7),
        )

        self.assertEqual(
            tuple(output.effective_reliability.shape),
            (2, 6),
        )

        self.assertEqual(
            tuple(output.regional_evidence.shape),
            (2, 64),
        )

    def test_zero_override_removes_regional_evidence(
        self,
    ) -> None:
        model = CRRFReasoner(
            in_channels=128,
            embed_dim=64,
            num_classes=8,
            reliability_hidden_dim=32,
        )

        output = model(
            fused_feature_map=torch.randn(
                2,
                128,
                14,
                14,
            ),
            landmarks=(
                0.1
                + 0.8
                * torch.rand(
                    2,
                    68,
                    2,
                )
            ),
            global_embedding=torch.randn(
                2,
                64,
            ),
            classifier_weight=torch.randn(
                8,
                64,
            ),
            classifier_bias=torch.randn(8),
            reliability_override=torch.zeros(
                2,
                6,
            ),
        )

        torch.testing.assert_close(
            output.regional_evidence,
            torch.zeros_like(
                output.regional_evidence
            ),
            atol=0.0,
            rtol=0.0,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
