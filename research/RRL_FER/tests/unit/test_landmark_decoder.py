"""Tests for verified MobileFaceNet landmark decoding."""

from __future__ import annotations

import unittest

import torch

from rrlfer.models.landmark_decoder import (
    MobileFaceNetLandmarkDecoder,
)
from rrlfer.models.rrl_poster import RRLPoster
from tests.unit.test_rrl_poster_integration import (
    FakePoster,
)


class TestMobileFaceNetLandmarkDecoder(unittest.TestCase):
    def test_interleaved_xy_order(self) -> None:
        raw = torch.arange(
            136,
            dtype=torch.float32,
        ).view(1, 136)

        decoder = MobileFaceNetLandmarkDecoder(
            clamp_to_unit_range=False,
        )

        output = decoder(raw)

        self.assertEqual(
            tuple(output.coordinates.shape),
            (1, 68, 2),
        )

        torch.testing.assert_close(
            output.coordinates[0, 0],
            torch.tensor([0.0, 1.0]),
            atol=0.0,
            rtol=0.0,
        )

        torch.testing.assert_close(
            output.coordinates[0, 67],
            torch.tensor([134.0, 135.0]),
            atol=0.0,
            rtol=0.0,
        )

        self.assertEqual(
            output.layout,
            "interleaved_xy",
        )

    def test_unit_range_clamping_is_reported(self) -> None:
        raw = torch.full(
            (1, 136),
            0.5,
        )

        raw[0, 0] = -0.10
        raw[0, 1] = 1.10

        decoder = MobileFaceNetLandmarkDecoder(
            clamp_to_unit_range=True,
        )

        output = decoder(raw)

        self.assertEqual(
            float(output.coordinates.min()),
            0.0,
        )

        self.assertEqual(
            float(output.coordinates.max()),
            1.0,
        )

        self.assertGreater(
            float(output.out_of_range_fraction[0]),
            0.0,
        )


class TestRRLPosterAutomaticLandmarks(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    @staticmethod
    def _model() -> RRLPoster:
        model = RRLPoster(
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

        model.eval()
        return model

    def test_active_path_uses_automatic_landmarks(
        self,
    ) -> None:
        model = self._model()

        with torch.no_grad():
            output = model(
                torch.randn(2, 3, 32, 32),
                enable_crrf=True,
            )

        self.assertEqual(
            output.landmark_source,
            "mobilefacenet_interleaved_xy",
        )

        self.assertEqual(
            tuple(output.landmarks_used.shape),
            (2, 68, 2),
        )

        self.assertGreaterEqual(
            float(output.landmarks_used.min()),
            0.0,
        )

        self.assertLessEqual(
            float(output.landmarks_used.max()),
            1.0,
        )

    def test_automatic_and_explicit_decoded_landmarks_match(
        self,
    ) -> None:
        model = self._model()
        image = torch.randn(2, 3, 32, 32)

        with torch.no_grad():
            bundle = model.bridge(image)

            decoded = model.landmark_decoder(
                bundle.raw_landmark_output
            ).coordinates

            automatic = model(
                image,
                enable_crrf=True,
            )

            explicit = model(
                image,
                landmarks=decoded,
                enable_crrf=True,
            )

        torch.testing.assert_close(
            automatic.logits,
            explicit.logits,
            atol=0.0,
            rtol=0.0,
        )

        torch.testing.assert_close(
            automatic.crrf.region_field.masks,
            explicit.crrf.region_field.masks,
            atol=0.0,
            rtol=0.0,
        )

        self.assertEqual(
            automatic.landmark_source,
            "mobilefacenet_interleaved_xy",
        )

        self.assertEqual(
            explicit.landmark_source,
            "external",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
