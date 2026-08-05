"""Diagnostic evidence states for CRRF.

These quantities are model-based evidence diagnostics. They are not labeled
as aleatoric or epistemic uncertainty without independent validation.
"""

from __future__ import annotations

from dataclasses import dataclass

import math
import torch
from torch import Tensor, nn

from .reliability_targets import aligned_jensen_shannon


@dataclass
class ReliabilityDiagnosticsOutput:
    """Regional reliability and ambiguity diagnostics."""

    reliable_mass: Tensor
    regional_consensus: Tensor
    regional_disagreement: Tensor
    prediction_entropy: Tensor
    normalized_prediction_entropy: Tensor
    reliable_conflict: Tensor
    insufficient_evidence: Tensor


def normalized_entropy(
    probabilities: Tensor,
    eps: float = 1e-8,
) -> Tensor:
    """Compute entropy normalized to [0, 1]."""

    if probabilities.ndim < 2:
        raise ValueError(
            "Probabilities must have a class dimension."
        )

    num_classes = probabilities.shape[-1]

    if num_classes <= 1:
        raise ValueError(
            "At least two classes are required."
        )

    probabilities = probabilities.clamp_min(eps)
    probabilities = (
        probabilities
        / probabilities.sum(
            dim=-1,
            keepdim=True,
        ).clamp_min(eps)
    )

    entropy = -(
        probabilities * probabilities.log()
    ).sum(dim=-1)

    return (
        entropy / math.log(float(num_classes))
    ).clamp(0.0, 1.0)


class ReliabilityDiagnostics(nn.Module):
    """Compute reliable conflict and insufficient-evidence scores."""

    def __init__(
        self,
        eps: float = 1e-8,
        detach_inputs: bool = True,
    ) -> None:
        super().__init__()

        self.eps = float(eps)
        self.detach_inputs = bool(detach_inputs)

    def forward(
        self,
        reliability: Tensor,
        region_probabilities: Tensor,
        prediction_probabilities: Tensor,
    ) -> ReliabilityDiagnosticsOutput:
        if reliability.ndim != 2:
            raise ValueError(
                "Reliability must have shape [B, R]."
            )

        if region_probabilities.ndim != 3:
            raise ValueError(
                "Region probabilities must have shape [B, R, K]."
            )

        if prediction_probabilities.ndim != 2:
            raise ValueError(
                "Prediction probabilities must have shape [B, K]."
            )

        batch_size, region_count = reliability.shape
        probability_batch, probability_regions, num_classes = (
            region_probabilities.shape
        )

        if (
            probability_batch != batch_size
            or probability_regions != region_count
        ):
            raise ValueError(
                "Reliability and regional probabilities are incompatible."
            )

        if tuple(prediction_probabilities.shape) != (
            batch_size,
            num_classes,
        ):
            raise ValueError(
                "Prediction and regional class dimensions differ."
            )

        rho = reliability
        regional_q = region_probabilities
        prediction_q = prediction_probabilities

        if self.detach_inputs:
            rho = rho.detach()
            regional_q = regional_q.detach()
            prediction_q = prediction_q.detach()

        rho = rho.clamp(0.0, 1.0)

        regional_q = regional_q.clamp_min(self.eps)
        regional_q = (
            regional_q
            / regional_q.sum(
                dim=-1,
                keepdim=True,
            ).clamp_min(self.eps)
        )

        total_reliability = rho.sum(
            dim=1,
            keepdim=True,
        )

        weighted_distribution = (
            rho.unsqueeze(-1) * regional_q
        ).sum(dim=1)

        uniform_distribution = torch.full_like(
            weighted_distribution,
            1.0 / float(num_classes),
        )

        has_reliable_evidence = (
            total_reliability > self.eps
        )

        regional_consensus = torch.where(
            has_reliable_evidence,
            weighted_distribution
            / total_reliability.clamp_min(self.eps),
            uniform_distribution,
        )

        consensus_per_region = (
            regional_consensus.unsqueeze(1)
            .expand(
                batch_size,
                region_count,
                num_classes,
            )
        )

        region_to_consensus_js = aligned_jensen_shannon(
            regional_q,
            consensus_per_region,
            eps=self.eps,
        )

        disagreement_numerator = (
            rho * region_to_consensus_js
        ).sum(dim=1)

        regional_disagreement = (
            disagreement_numerator
            / total_reliability.squeeze(1).clamp_min(
                self.eps
            )
        )

        regional_disagreement = torch.where(
            total_reliability.squeeze(1) > self.eps,
            regional_disagreement,
            torch.zeros_like(regional_disagreement),
        )

        reliable_mass = rho.mean(dim=1)

        prediction_q = prediction_q.clamp_min(self.eps)
        prediction_q = (
            prediction_q
            / prediction_q.sum(
                dim=-1,
                keepdim=True,
            ).clamp_min(self.eps)
        )

        prediction_entropy = -(
            prediction_q * prediction_q.log()
        ).sum(dim=-1)

        normalized_prediction_entropy = normalized_entropy(
            prediction_q,
            eps=self.eps,
        )

        reliable_conflict = (
            reliable_mass
            * regional_disagreement
        )

        insufficient_evidence = (
            (1.0 - reliable_mass)
            * normalized_prediction_entropy
        )

        return ReliabilityDiagnosticsOutput(
            reliable_mass=reliable_mass,
            regional_consensus=regional_consensus,
            regional_disagreement=regional_disagreement,
            prediction_entropy=prediction_entropy,
            normalized_prediction_entropy=(
                normalized_prediction_entropy
            ),
            reliable_conflict=reliable_conflict,
            insufficient_evidence=insufficient_evidence,
        )
