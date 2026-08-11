"""Synthetic unit tests for the initial CRRF computational core."""

from __future__ import annotations

import unittest

import torch

from rrlfer.models.crrf import (
    CRRFCore,
    FLIP_REGION_PERMUTATION,
    LandmarkConditionedRegionField,
    RegionalTokenExtractor,
    ReliabilityConstrainedDiffusion,
    apply_region_permutation,
    pairwise_jensen_shannon,
)


class TestRegionField(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_soft_partition_matches_face_support(self) -> None:
        batch_size = 2
        height = 14
        width = 14

        landmarks = (
            0.1
            + 0.8
            * torch.rand(
                batch_size,
                68,
                2,
                dtype=torch.float64,
            )
        )

        support = torch.ones(
            batch_size,
            1,
            height,
            width,
            dtype=torch.float64,
        )

        field = LandmarkConditionedRegionField().double()

        output = field(
            landmarks,
            spatial_size=(height, width),
            face_support=support,
        )

        self.assertEqual(
            tuple(output.masks.shape),
            (batch_size, 6, height, width),
        )

        self.assertEqual(
            tuple(output.coverage.shape),
            (batch_size, 6),
        )

        torch.testing.assert_close(
            output.masks.sum(dim=1, keepdim=True),
            support,
            atol=1e-8,
            rtol=1e-8,
        )

        self.assertTrue(torch.isfinite(output.masks).all())
        self.assertGreaterEqual(
            float(output.masks.min()),
            0.0,
        )
        self.assertLessEqual(
            float(output.masks.max()),
            1.0,
        )

    def test_region_field_is_differentiable(self) -> None:
        landmarks = (
            0.1
            + 0.8
            * torch.rand(
                1,
                68,
                2,
                dtype=torch.float64,
            )
        )
        landmarks.requires_grad_(True)

        field = LandmarkConditionedRegionField().double()
        output = field(landmarks, spatial_size=(14, 14))

        region_weights = torch.arange(
            1,
            7,
            dtype=torch.float64,
        ).view(1, 6, 1, 1)

        objective = (
            output.masks * region_weights
        ).sum()

        objective.backward()

        self.assertIsNotNone(landmarks.grad)
        self.assertTrue(torch.isfinite(landmarks.grad).all())
        self.assertGreater(
            float(landmarks.grad.abs().sum()),
            0.0,
        )

    def test_flip_permutation_is_an_involution(self) -> None:
        tensor = torch.arange(
            1 * 6 * 3,
            dtype=torch.float32,
        ).view(1, 6, 3)

        once = apply_region_permutation(
            tensor,
            FLIP_REGION_PERMUTATION,
        )
        twice = apply_region_permutation(
            once,
            FLIP_REGION_PERMUTATION,
        )

        torch.testing.assert_close(
            twice,
            tensor,
            atol=0.0,
            rtol=0.0,
        )


class TestRegionalTokens(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_token_shapes_and_finiteness(self) -> None:
        feature_map = torch.randn(
            2,
            128,
            14,
            14,
        )

        landmarks = (
            0.1
            + 0.8
            * torch.rand(
                2,
                68,
                2,
            )
        )

        field = LandmarkConditionedRegionField()
        field_output = field(
            landmarks,
            spatial_size=(14, 14),
        )

        extractor = RegionalTokenExtractor(
            in_channels=128,
            embed_dim=768,
            num_regions=6,
        )

        output = extractor(
            feature_map,
            field_output.masks,
        )

        self.assertEqual(
            tuple(output.regional_features.shape),
            (2, 6, 128),
        )

        self.assertEqual(
            tuple(output.regional_tokens.shape),
            (2, 6, 768),
        )

        self.assertEqual(
            tuple(output.mask_mass.shape),
            (2, 6),
        )

        self.assertTrue(
            torch.isfinite(output.regional_tokens).all()
        )

        self.assertTrue(
            torch.all(output.mask_mass > 0)
        )


class TestEvidenceDiffusion(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def _inputs(self, dtype=torch.float64):
        tokens = torch.randn(
            2,
            6,
            16,
            dtype=dtype,
        )

        reliability = torch.rand(
            2,
            6,
            dtype=dtype,
        )

        probabilities = torch.softmax(
            torch.randn(
                2,
                6,
                7,
                dtype=dtype,
            ),
            dim=-1,
        )

        return tokens, reliability, probabilities

    def test_zero_diffusion_is_identity(self) -> None:
        tokens, reliability, probabilities = (
            self._inputs()
        )

        diffusion = (
            ReliabilityConstrainedDiffusion(
                diffusion_strength=0.0,
            ).double()
        )

        output = diffusion(
            tokens,
            reliability,
            probabilities,
        )

        torch.testing.assert_close(
            output.refined_tokens,
            tokens,
            atol=1e-10,
            rtol=1e-10,
        )

    def test_diffusion_is_region_permutation_equivariant(
        self,
    ) -> None:
        tokens, reliability, probabilities = (
            self._inputs()
        )

        diffusion = (
            ReliabilityConstrainedDiffusion(
                diffusion_strength=0.7,
                agreement_temperature=0.3,
            ).double()
        )

        original = diffusion(
            tokens,
            reliability,
            probabilities,
        )

        permutation = FLIP_REGION_PERMUTATION

        permuted = diffusion(
            apply_region_permutation(
                tokens,
                permutation,
            ),
            apply_region_permutation(
                reliability,
                permutation,
            ),
            apply_region_permutation(
                probabilities,
                permutation,
            ),
        )

        expected = apply_region_permutation(
            original.refined_tokens,
            permutation,
        )

        torch.testing.assert_close(
            permuted.refined_tokens,
            expected,
            atol=1e-9,
            rtol=1e-9,
        )

    def test_zero_reliability_isolates_region(self) -> None:
        tokens, reliability, probabilities = (
            self._inputs()
        )

        reliability[:, 0] = 0.0

        diffusion = (
            ReliabilityConstrainedDiffusion(
                diffusion_strength=1.0,
            ).double()
        )

        output = diffusion(
            tokens,
            reliability,
            probabilities,
        )

        torch.testing.assert_close(
            output.adjacency[:, 0],
            torch.zeros_like(output.adjacency[:, 0]),
            atol=1e-12,
            rtol=1e-12,
        )

        torch.testing.assert_close(
            output.adjacency[:, :, 0],
            torch.zeros_like(output.adjacency[:, :, 0]),
            atol=1e-12,
            rtol=1e-12,
        )

        torch.testing.assert_close(
            output.refined_tokens[:, 0],
            tokens[:, 0],
            atol=1e-10,
            rtol=1e-10,
        )

    def test_pairwise_js_is_symmetric_and_bounded(
        self,
    ) -> None:
        _, _, probabilities = self._inputs()

        divergence = pairwise_jensen_shannon(
            probabilities,
        )

        torch.testing.assert_close(
            divergence,
            divergence.transpose(1, 2),
            atol=1e-10,
            rtol=1e-10,
        )

        diagonal = torch.diagonal(
            divergence,
            dim1=1,
            dim2=2,
        )

        torch.testing.assert_close(
            diagonal,
            torch.zeros_like(diagonal),
            atol=1e-10,
            rtol=1e-10,
        )

        self.assertGreaterEqual(
            float(divergence.min()),
            0.0,
        )
        self.assertLessEqual(
            float(divergence.max()),
            1.0 + 1e-8,
        )

    def test_gradient_reaches_regional_tokens(self) -> None:
        tokens, reliability, probabilities = (
            self._inputs()
        )
        tokens.requires_grad_(True)

        diffusion = (
            ReliabilityConstrainedDiffusion(
                diffusion_strength=0.5,
            ).double()
        )

        output = diffusion(
            tokens,
            reliability,
            probabilities,
        )

        objective = output.refined_tokens.square().mean()
        objective.backward()

        self.assertIsNotNone(tokens.grad)
        self.assertTrue(torch.isfinite(tokens.grad).all())
        self.assertGreater(
            float(tokens.grad.abs().sum()),
            0.0,
        )


class TestCRRFCore(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_zero_reliability_produces_zero_evidence(
        self,
    ) -> None:
        model = CRRFCore(
            in_channels=128,
            embed_dim=64,
            num_regions=6,
            diffusion_strength=0.5,
        )

        feature_map = torch.randn(
            2,
            128,
            14,
            14,
        )

        landmarks = (
            0.1
            + 0.8
            * torch.rand(
                2,
                68,
                2,
            )
        )

        reliability = torch.zeros(2, 6)
        classifier_weight = torch.randn(7, 64)
        classifier_bias = torch.randn(7)

        output = model(
            fused_feature_map=feature_map,
            landmarks=landmarks,
            reliability=reliability,
            classifier_weight=classifier_weight,
            classifier_bias=classifier_bias,
        )

        torch.testing.assert_close(
            output.regional_evidence,
            torch.zeros_like(output.regional_evidence),
            atol=0.0,
            rtol=0.0,
        )

        torch.testing.assert_close(
            output.reliable_mass,
            torch.zeros_like(output.reliable_mass),
            atol=0.0,
            rtol=0.0,
        )

    def test_core_output_contract(self) -> None:
        model = CRRFCore(
            in_channels=128,
            embed_dim=64,
            num_regions=6,
            diffusion_strength=0.5,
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
            reliability=torch.rand(2, 6),
            classifier_weight=torch.randn(7, 64),
            classifier_bias=torch.randn(7),
        )

        self.assertEqual(
            tuple(output.region_field.masks.shape),
            (2, 6, 14, 14),
        )
        self.assertEqual(
            tuple(
                output.regional_tokens.regional_tokens.shape
            ),
            (2, 6, 64),
        )
        self.assertEqual(
            tuple(output.region_logits.shape),
            (2, 6, 7),
        )
        self.assertEqual(
            tuple(output.region_probabilities.shape),
            (2, 6, 7),
        )
        self.assertEqual(
            tuple(
                output.diffusion.refined_tokens.shape
            ),
            (2, 6, 64),
        )
        self.assertEqual(
            tuple(output.regional_evidence.shape),
            (2, 64),
        )
        self.assertEqual(
            tuple(output.reliable_mass.shape),
            (2, 1),
        )

        self.assertTrue(
            torch.isfinite(output.regional_evidence).all()
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
