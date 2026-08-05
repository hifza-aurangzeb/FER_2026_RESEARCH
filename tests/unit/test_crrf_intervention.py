"""Tests for CRRF counterfactual intervention and diagnostics."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from rrlfer.models.crrf import (
    CounterfactualRegionalProbe,
    FLIP_REGION_PERMUTATION,
    ReliabilityDiagnostics,
    ResidualReliabilityFusion,
    apply_region_permutation,
)


class TestCounterfactualProbe(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def _inputs(self, dtype=torch.float64):
        batch_size = 2
        region_count = 6
        embed_dim = 16
        num_classes = 7

        regional_tokens = torch.randn(
            batch_size,
            region_count,
            embed_dim,
            dtype=dtype,
        )

        region_probabilities = torch.softmax(
            torch.randn(
                batch_size,
                region_count,
                num_classes,
                dtype=dtype,
            ),
            dim=-1,
        )

        global_embedding = torch.randn(
            batch_size,
            embed_dim,
            dtype=dtype,
        )

        classifier_weight = torch.randn(
            num_classes,
            embed_dim,
            dtype=dtype,
        )

        classifier_bias = torch.randn(
            num_classes,
            dtype=dtype,
        )

        return (
            regional_tokens,
            region_probabilities,
            global_embedding,
            classifier_weight,
            classifier_bias,
        )

    def test_output_contract(self) -> None:
        inputs = self._inputs()

        probe = CounterfactualRegionalProbe(
            num_regions=6,
            diffusion_strength=0.5,
            agreement_temperature=0.25,
        ).double()

        output = probe(*inputs)

        self.assertEqual(
            tuple(output.full_probabilities.shape),
            (2, 7),
        )

        self.assertEqual(
            tuple(
                output.counterfactual_probabilities.shape
            ),
            (2, 6, 7),
        )

        self.assertEqual(
            tuple(output.intervention_reliability.shape),
            (2, 6, 6),
        )

        torch.testing.assert_close(
            output.full_probabilities.sum(dim=-1),
            torch.ones(2, dtype=torch.float64),
            atol=1e-10,
            rtol=1e-10,
        )

        torch.testing.assert_close(
            output.counterfactual_probabilities.sum(
                dim=-1
            ),
            torch.ones(2, 6, dtype=torch.float64),
            atol=1e-10,
            rtol=1e-10,
        )

    def test_each_intervention_removes_one_region(
        self,
    ) -> None:
        probe = CounterfactualRegionalProbe().double()
        output = probe(*self._inputs())

        diagonal = torch.diagonal(
            output.intervention_reliability,
            dim1=1,
            dim2=2,
        )

        torch.testing.assert_close(
            diagonal,
            torch.zeros_like(diagonal),
            atol=0.0,
            rtol=0.0,
        )

        self.assertTrue(
            torch.all(
                output.intervention_reliability.sum(dim=-1)
                == 5
            )
        )

    def test_vectorized_probe_matches_explicit_loop(
        self,
    ) -> None:
        (
            tokens,
            probabilities,
            global_embedding,
            classifier_weight,
            classifier_bias,
        ) = self._inputs()

        probe = CounterfactualRegionalProbe(
            diffusion_strength=0.7,
            agreement_temperature=0.3,
            probe_scale=1.0,
        ).double()

        vectorized = probe(
            tokens,
            probabilities,
            global_embedding,
            classifier_weight,
            classifier_bias,
        )

        loop_logits = []

        for removed_region in range(6):
            reliability = torch.ones(
                2,
                6,
                dtype=torch.float64,
            )
            reliability[:, removed_region] = 0.0

            intervened_tokens = tokens.clone()
            intervened_tokens[:, removed_region] = 0.0

            diffusion = probe.diffusion(
                regional_tokens=intervened_tokens,
                reliability=reliability,
                region_probabilities=probabilities,
                detach_graph_inputs=True,
            )

            regional_evidence = (
                reliability.unsqueeze(-1)
                * diffusion.refined_tokens
            ).mean(dim=1)

            embedding = (
                global_embedding
                + probe.probe_scale * regional_evidence
            )

            logits = F.linear(
                embedding,
                classifier_weight,
                classifier_bias,
            )

            loop_logits.append(logits)

        loop_logits = torch.stack(
            loop_logits,
            dim=1,
        )

        torch.testing.assert_close(
            vectorized.counterfactual_logits,
            loop_logits,
            atol=1e-9,
            rtol=1e-9,
        )


class TestResidualFusion(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_disabled_mode_is_exact_identity(self) -> None:
        baseline = torch.randn(3, 32)
        regional = torch.randn(3, 32)

        fusion = ResidualReliabilityFusion(
            initial_scale=1e-3,
            enabled=True,
        )

        output = fusion(
            baseline,
            regional,
            enabled=False,
        )

        self.assertTrue(
            torch.equal(
                output.fused_embedding,
                baseline,
            )
        )

        self.assertEqual(
            float(output.residual_scale),
            0.0,
        )

    def test_zero_regional_evidence_is_identity(
        self,
    ) -> None:
        baseline = torch.randn(3, 32)
        regional = torch.zeros_like(baseline)

        fusion = ResidualReliabilityFusion(
            initial_scale=1e-3,
        )

        output = fusion(
            baseline,
            regional,
        )

        torch.testing.assert_close(
            output.fused_embedding,
            baseline,
            atol=0.0,
            rtol=0.0,
        )

    def test_scale_is_nonnegative_and_trainable(
        self,
    ) -> None:
        baseline = torch.randn(
            3,
            32,
            requires_grad=True,
        )
        regional = torch.randn(
            3,
            32,
            requires_grad=True,
        )

        fusion = ResidualReliabilityFusion(
            initial_scale=0.05,
        )

        output = fusion(
            baseline,
            regional,
        )

        self.assertGreaterEqual(
            float(output.residual_scale.detach()),
            0.0,
        )

        output.fused_embedding.square().mean().backward()

        self.assertIsNotNone(fusion.raw_scale.grad)
        self.assertIsNotNone(regional.grad)
        self.assertTrue(
            torch.isfinite(fusion.raw_scale.grad)
        )


class TestReliabilityDiagnostics(unittest.TestCase):
    def test_consensus_has_negligible_conflict(self) -> None:
        reliability = torch.ones(1, 6)

        distribution = torch.tensor(
            [0.90, 0.05, 0.05]
        )

        regional = distribution.view(
            1,
            1,
            3,
        ).expand(1, 6, 3)

        prediction = distribution.view(1, 3)

        output = ReliabilityDiagnostics()(
            reliability,
            regional,
            prediction,
        )

        self.assertLess(
            float(output.regional_disagreement[0]),
            1e-6,
        )

        self.assertLess(
            float(output.reliable_conflict[0]),
            1e-6,
        )

    def test_reliable_disagreement_increases_conflict(
        self,
    ) -> None:
        reliability = torch.ones(1, 6)

        regional = torch.tensor(
            [
                [
                    [0.98, 0.01, 0.01],
                    [0.98, 0.01, 0.01],
                    [0.01, 0.98, 0.01],
                    [0.01, 0.98, 0.01],
                    [0.01, 0.01, 0.98],
                    [0.01, 0.01, 0.98],
                ]
            ]
        )

        prediction = torch.full(
            (1, 3),
            1.0 / 3.0,
        )

        output = ReliabilityDiagnostics()(
            reliability,
            regional,
            prediction,
        )

        self.assertGreater(
            float(output.reliable_conflict[0]),
            0.25,
        )

    def test_low_reliability_and_entropy_increase_insufficiency(
        self,
    ) -> None:
        regional = torch.full(
            (1, 6, 4),
            0.25,
        )

        prediction = torch.full(
            (1, 4),
            0.25,
        )

        low_reliability = torch.full(
            (1, 6),
            0.05,
        )

        high_reliability = torch.full(
            (1, 6),
            0.95,
        )

        diagnostics = ReliabilityDiagnostics()

        low_output = diagnostics(
            low_reliability,
            regional,
            prediction,
        )

        high_output = diagnostics(
            high_reliability,
            regional,
            prediction,
        )

        self.assertGreater(
            float(low_output.insufficient_evidence[0]),
            float(high_output.insufficient_evidence[0]),
        )

    def test_diagnostics_are_region_permutation_invariant(
        self,
    ) -> None:
        torch.manual_seed(2026)

        reliability = torch.rand(2, 6)

        regional = torch.softmax(
            torch.randn(2, 6, 7),
            dim=-1,
        )

        prediction = torch.softmax(
            torch.randn(2, 7),
            dim=-1,
        )

        diagnostics = ReliabilityDiagnostics()

        original = diagnostics(
            reliability,
            regional,
            prediction,
        )

        permuted = diagnostics(
            apply_region_permutation(
                reliability,
                FLIP_REGION_PERMUTATION,
            ),
            apply_region_permutation(
                regional,
                FLIP_REGION_PERMUTATION,
            ),
            prediction,
        )

        torch.testing.assert_close(
            original.reliable_mass,
            permuted.reliable_mass,
            atol=1e-7,
            rtol=1e-7,
        )

        torch.testing.assert_close(
            original.regional_disagreement,
            permuted.regional_disagreement,
            atol=1e-7,
            rtol=1e-7,
        )

        torch.testing.assert_close(
            original.reliable_conflict,
            permuted.reliable_conflict,
            atol=1e-7,
            rtol=1e-7,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
