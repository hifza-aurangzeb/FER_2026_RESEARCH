"""Verified decoder for the POSTER++ MobileFaceNet 136-D output.

The Phase 2H numerical and visual audit confirmed the layout:

    [x1, y1, x2, y2, ..., x68, y68]

with conventional 68-point facial landmark ordering.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class LandmarkDecodeOutput:
    """Decoded MobileFaceNet landmark output."""

    coordinates: Tensor
    unclamped_coordinates: Tensor
    out_of_range_fraction: Tensor
    layout: str


class MobileFaceNetLandmarkDecoder(nn.Module):
    """Decode an interleaved 136-vector into 68 normalized xy points."""

    def __init__(
        self,
        *,
        num_landmarks: int = 68,
        clamp_to_unit_range: bool = True,
    ) -> None:
        super().__init__()

        if num_landmarks <= 0:
            raise ValueError(
                "num_landmarks must be positive."
            )

        self.num_landmarks = int(num_landmarks)
        self.output_dimension = 2 * self.num_landmarks
        self.clamp_to_unit_range = bool(
            clamp_to_unit_range
        )

    def forward(
        self,
        raw_output: Tensor,
    ) -> LandmarkDecodeOutput:
        """Decode ``[B, 136]`` into ``[B, 68, 2]``."""

        if raw_output.ndim != 2:
            raise ValueError(
                "MobileFaceNet output must have shape [B, 136], "
                f"but received {tuple(raw_output.shape)}."
            )

        if raw_output.shape[1] != self.output_dimension:
            raise ValueError(
                f"Expected {self.output_dimension} output values, "
                f"but received {raw_output.shape[1]}."
            )

        if not bool(torch.isfinite(raw_output).all()):
            raise ValueError(
                "MobileFaceNet landmark output contains NaN or Inf."
            )

        unclamped_coordinates = raw_output.reshape(
            raw_output.shape[0],
            self.num_landmarks,
            2,
        )

        out_of_range = (
            (unclamped_coordinates < 0.0)
            | (unclamped_coordinates > 1.0)
        )

        out_of_range_fraction = (
            out_of_range.float().mean(dim=(1, 2))
        )

        if self.clamp_to_unit_range:
            coordinates = unclamped_coordinates.clamp(
                0.0,
                1.0,
            )
        else:
            coordinates = unclamped_coordinates

        return LandmarkDecodeOutput(
            coordinates=coordinates,
            unclamped_coordinates=unclamped_coordinates,
            out_of_range_fraction=out_of_range_fraction,
            layout="interleaved_xy",
        )
