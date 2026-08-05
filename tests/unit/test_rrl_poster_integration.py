"""Integration tests for the POSTER++ bridge and RRL-P wrapper."""

from __future__ import annotations

import unittest

import torch
from torch import Tensor, nn

from rrlfer.models.poster_feature_bridge import (
    PosterFeatureBridge,
)
from rrlfer.models.rrl_poster import RRLPoster


class FakeHead(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(
            embed_dim,
            num_classes,
        )

    def forward(self, tensor: Tensor) -> Tensor:
        return self.linear(tensor)


class FakeVIT(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.se_block = nn.Identity()
        self.head = FakeHead(
            embed_dim,
            num_classes,
        )


class FakeFaceLandback(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.output_layer = nn.Linear(
            4,
            136,
        )


class FakePoster(nn.Module):
    """Small model exposing the real POSTER++ module contract."""

    def __init__(
        self,
        embed_dim: int = 64,
        num_classes: int = 7,
    ) -> None:
        super().__init__()

        self.embed_dim = embed_dim
        self.face_landback = FakeFaceLandback()
        self.ffn2 = nn.Identity()
        self.VIT = FakeVIT(
            embed_dim,
            num_classes,
        )

        self.global_projection = nn.Linear(
            3,
            embed_dim,
        )

    def forward(self, image: Tensor) -> Tensor:
        batch_size = image.shape[0]

        image_summary = image.mean(
            dim=(-2, -1),
        )

        landmark_input = torch.cat(
            (
                image_summary,
                image_summary.mean(
                    dim=1,
                    keepdim=True,
                ),
            ),
            dim=1,
        )

        # The tensor is computed but not returned, matching the
        # MobileFaceNet behavior in POSTER++.
        _ = self.face_landback.output_layer(
            landmark_input
        )

        middle = image.mean(
            dim=1,
            keepdim=True,
        )

        middle = torch.nn.functional.interpolate(
            middle,
            size=(14, 14),
            mode="bilinear",
            align_corners=False,
        )

        middle = middle.expand(
            batch_size,
            128,
            14,
            14,
        )

        middle = middle.permute(
            0,
            2,
            3,
            1,
        ).contiguous()

        _ = self.ffn2(middle)

        global_embedding = self.global_projection(
            image_summary
        )

        global_embedding = self.VIT.se_block(
            global_embedding
        )

        return self.VIT.head(
            global_embedding
        )


class TestPosterFeatureBridge(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_single_pass_capture_contract(self) -> None:
        baseline = FakePoster(
            embed_dim=64,
            num_classes=7,
        )

        bridge = PosterFeatureBridge(
            baseline,
            middle_channels=128,
            global_dim=64,
            landmark_dim=136,
        )

        output = bridge(
            torch.randn(2, 3, 32, 32)
        )

        self.assertEqual(
            tuple(output.baseline_logits.shape),
            (2, 7),
        )

        self.assertEqual(
            tuple(output.middle_fused_map.shape),
            (2, 128, 14, 14),
        )

        self.assertEqual(
            tuple(output.global_embedding.shape),
            (2, 64),
        )

        self.assertEqual(
            tuple(output.raw_landmark_output.shape),
            (2, 136),
        )

        self.assertEqual(
            tuple(output.classifier_weight.shape),
            (7, 64),
        )


class TestRRLPosterIntegration(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def _model(self) -> RRLPoster:
        baseline = FakePoster(
            embed_dim=64,
            num_classes=7,
        )

        model = RRLPoster(
            baseline=baseline,
            num_classes=7,
            middle_channels=128,
            embed_dim=64,
            num_regions=6,
            reliability_hidden_dim=32,
            initial_residual_scale=1e-3,
        )

        model.eval()
        return model

    def test_disabled_mode_returns_exact_baseline_logits(
        self,
    ) -> None:
        model = self._model()
        image = torch.randn(2, 3, 32, 32)

        with torch.no_grad():
            direct = model.bridge.baseline(image)

            wrapped = model(
                image,
                enable_crrf=False,
            )

        self.assertTrue(
            torch.equal(
                wrapped.logits,
                direct,
            )
        )

        self.assertFalse(
            wrapped.crrf_enabled
        )

    def test_zero_reliability_active_path_is_identity(
        self,
    ) -> None:
        model = self._model()

        image = torch.randn(2, 3, 32, 32)

        landmarks = (
            0.1
            + 0.8
            * torch.rand(2, 68, 2)
        )

        with torch.no_grad():
            output = model(
                image,
                landmarks=landmarks,
                enable_crrf=True,
                reliability_override=torch.zeros(
                    2,
                    6,
                ),
            )

        self.assertTrue(
            torch.equal(
                output.logits,
                output.baseline_logits,
            )
        )

        self.assertTrue(
            torch.equal(
                output.fusion.fused_embedding,
                output.baseline_features.global_embedding,
            )
        )

    def test_active_output_contract(self) -> None:
        model = self._model()

        output = model(
            torch.randn(2, 3, 32, 32),
            landmarks=(
                0.1
                + 0.8
                * torch.rand(2, 68, 2)
            ),
            enable_crrf=True,
        )

        self.assertEqual(
            tuple(output.logits.shape),
            (2, 7),
        )

        self.assertEqual(
            tuple(
                output.crrf.effective_reliability.shape
            ),
            (2, 6),
        )

        self.assertEqual(
            tuple(
                output.diagnostics.reliable_conflict.shape
            ),
            (2,),
        )

        self.assertEqual(
            tuple(
                output.diagnostics.insufficient_evidence.shape
            ),
            (2,),
        )

    def test_classification_gradient_does_not_train_reliability_heads(
        self,
    ) -> None:
        model = self._model()
        model.train()

        output = model(
            torch.randn(2, 3, 32, 32),
            landmarks=(
                0.1
                + 0.8
                * torch.rand(2, 68, 2)
            ),
            enable_crrf=True,
            detach_reliability_for_fusion=True,
        )

        output.logits.square().mean().backward()

        reliability_gradients = [
            parameter.grad
            for parameter in (
                model.reasoner.reliability_heads.parameters()
            )
        ]

        self.assertTrue(
            all(
                gradient is None
                for gradient in reliability_gradients
            )
        )

        projection_gradients = [
            parameter.grad
            for parameter in (
                model.reasoner.token_extractor.projection.parameters()
            )
        ]

        self.assertTrue(
            any(
                gradient is not None
                and bool(torch.isfinite(gradient).all())
                and float(gradient.abs().sum()) > 0.0
                for gradient in projection_gradients
            )
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
