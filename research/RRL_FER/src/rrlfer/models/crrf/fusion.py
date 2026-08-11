"""Baseline-preserving residual fusion for CRRF."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import math
import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class ResidualFusionOutput:
    """Output of reliability-conditioned residual fusion."""

    fused_embedding: Tensor
    residual_scale: Tensor
    enabled: bool


def _inverse_softplus(value: float) -> float:
    if value <= 0:
        raise ValueError(
            "Softplus initialization must be positive."
        )

    return math.log(math.expm1(value))


class ResidualReliabilityFusion(nn.Module):
    """Fuse CRRF evidence into the baseline global representation.

    Disabled mode is an exact identity path:

        output = baseline_embedding

    Enabled mode is:

        output = baseline_embedding
                 + gamma * multiplier * regional_evidence

    where gamma is constrained to be non-negative.
    """

    def __init__(
        self,
        initial_scale: float = 0.064,
        enabled: bool = True,
    ) -> None:
        super().__init__()

        if initial_scale <= 0:
            raise ValueError(
                "initial_scale must be positive."
            )

        self.enabled = bool(enabled)

        self.raw_scale = nn.Parameter(
            torch.tensor(
                _inverse_softplus(float(initial_scale)),
                dtype=torch.float32,
            )
        )

    @property
    def scale(self) -> Tensor:
        return F.softplus(self.raw_scale)

    def forward(
        self,
        baseline_embedding: Tensor,
        regional_evidence: Tensor,
        *,
        enabled: Optional[bool] = None,
        multiplier: float = 1.0,
    ) -> ResidualFusionOutput:
        if baseline_embedding.shape != regional_evidence.shape:
            raise ValueError(
                "Baseline and regional embeddings must have "
                "identical shapes."
            )

        if multiplier < 0:
            raise ValueError(
                "Fusion multiplier must be non-negative."
            )

        active = self.enabled if enabled is None else bool(enabled)

        if not active:
            zero_scale = torch.zeros(
                (),
                device=baseline_embedding.device,
                dtype=baseline_embedding.dtype,
            )

            return ResidualFusionOutput(
                fused_embedding=baseline_embedding,
                residual_scale=zero_scale,
                enabled=False,
            )

        effective_scale = self.scale.to(
            device=baseline_embedding.device,
            dtype=baseline_embedding.dtype,
        ) * float(multiplier)

        fused_embedding = (
            baseline_embedding
            + effective_scale * regional_evidence
        )

        return ResidualFusionOutput(
            fused_embedding=fused_embedding,
            residual_scale=effective_scale,
            enabled=True,
        )
