"""Reliability-constrained regional evidence diffusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import math
import torch
from torch import Tensor, nn


@dataclass
class EvidenceDiffusionOutput:
    """Outputs of the reliability-conditioned diffusion operator."""

    refined_tokens: Tensor
    adjacency: Tensor
    laplacian: Tensor
    pairwise_js: Tensor
    system_matrix: Tensor


def normalize_probabilities(
    probabilities: Tensor,
    eps: float,
) -> Tensor:
    """Clamp and renormalize a probability tensor."""
    probabilities = probabilities.clamp_min(eps)
    return probabilities / probabilities.sum(
        dim=-1,
        keepdim=True,
    ).clamp_min(eps)


def pairwise_jensen_shannon(
    probabilities: Tensor,
    eps: float = 1e-8,
    normalize_to_unit_interval: bool = True,
) -> Tensor:
    """Compute pairwise Jensen-Shannon divergence across regions.

    Args:
        probabilities:
            Tensor [B, R, K].
        eps:
            Numerical floor.
        normalize_to_unit_interval:
            Divide by log(2), giving a theoretical range [0, 1].

    Returns:
        Pairwise divergence tensor [B, R, R].
    """
    if probabilities.ndim != 3:
        raise ValueError(
            "Probabilities must have shape [B, R, K], "
            f"but received {tuple(probabilities.shape)}."
        )

    probabilities = normalize_probabilities(
        probabilities,
        eps=eps,
    )

    first = probabilities.unsqueeze(2)
    second = probabilities.unsqueeze(1)
    mixture = 0.5 * (first + second)

    first_kl = (
        first * (first.log() - mixture.log())
    ).sum(dim=-1)

    second_kl = (
        second * (second.log() - mixture.log())
    ).sum(dim=-1)

    divergence = 0.5 * (first_kl + second_kl)

    if normalize_to_unit_interval:
        divergence = divergence / math.log(2.0)

    return divergence.clamp_min(0.0)


class ReliabilityConstrainedDiffusion(nn.Module):
    """Closed-form graph diffusion over regional evidence.

    For regional tokens V and reliability-conditioned graph Laplacian L:

        H = (I + lambda * L)^(-1) V

    The graph edge between two regions is strong only when:

    1. both regions are reliable;
    2. their classifier-aligned evidence distributions agree.
    """

    def __init__(
        self,
        diffusion_strength: float = 0.5,
        agreement_temperature: float = 0.25,
        eps: float = 1e-8,
        detach_graph_inputs: bool = True,
    ) -> None:
        super().__init__()

        if diffusion_strength < 0:
            raise ValueError(
                "diffusion_strength must be non-negative."
            )

        if agreement_temperature <= 0:
            raise ValueError(
                "agreement_temperature must be positive."
            )

        self.diffusion_strength = float(diffusion_strength)
        self.agreement_temperature = float(
            agreement_temperature
        )
        self.eps = float(eps)
        self.detach_graph_inputs = bool(detach_graph_inputs)

    def forward(
        self,
        regional_tokens: Tensor,
        reliability: Tensor,
        region_probabilities: Tensor,
        *,
        detach_graph_inputs: Optional[bool] = None,
    ) -> EvidenceDiffusionOutput:
        """Diffuse compatible reliable regional evidence.

        Args:
            regional_tokens:
                Tensor [B, R, E].
            reliability:
                Tensor [B, R], values expected in [0, 1].
            region_probabilities:
                Tensor [B, R, K].
            detach_graph_inputs:
                Optional per-call override of semantic-gradient isolation.

        Returns:
            EvidenceDiffusionOutput.
        """
        if regional_tokens.ndim != 3:
            raise ValueError(
                "Regional tokens must have shape [B, R, E], "
                f"but received {tuple(regional_tokens.shape)}."
            )

        if reliability.ndim != 2:
            raise ValueError(
                "Reliability must have shape [B, R], "
                f"but received {tuple(reliability.shape)}."
            )

        if region_probabilities.ndim != 3:
            raise ValueError(
                "Region probabilities must have shape [B, R, K], "
                f"but received "
                f"{tuple(region_probabilities.shape)}."
            )

        batch_size, region_count, _ = regional_tokens.shape

        if tuple(reliability.shape) != (
            batch_size,
            region_count,
        ):
            raise ValueError(
                "Regional-token and reliability shapes are "
                "incompatible."
            )

        if region_probabilities.shape[:2] != (
            batch_size,
            region_count,
        ):
            raise ValueError(
                "Regional-token and probability shapes are "
                "incompatible."
            )

        isolate = (
            self.detach_graph_inputs
            if detach_graph_inputs is None
            else bool(detach_graph_inputs)
        )

        graph_reliability = reliability
        graph_probabilities = region_probabilities

        if isolate:
            graph_reliability = graph_reliability.detach()
            graph_probabilities = graph_probabilities.detach()

        graph_reliability = graph_reliability.clamp(
            0.0,
            1.0,
        )

        pairwise_js = pairwise_jensen_shannon(
            graph_probabilities,
            eps=self.eps,
            normalize_to_unit_interval=True,
        )

        pairwise_reliability = torch.sqrt(
            (
                graph_reliability.unsqueeze(2)
                * graph_reliability.unsqueeze(1)
            ).clamp_min(0.0)
        )

        agreement = torch.exp(
            -pairwise_js / self.agreement_temperature
        )

        adjacency = pairwise_reliability * agreement

        identity = torch.eye(
            region_count,
            device=regional_tokens.device,
            dtype=regional_tokens.dtype,
        ).unsqueeze(0)

        adjacency = adjacency.to(
            dtype=regional_tokens.dtype,
            device=regional_tokens.device,
        )

        # Remove self-edges exactly.
        adjacency = adjacency * (1.0 - identity)

        # Protect symmetry from very small floating-point asymmetries.
        adjacency = 0.5 * (
            adjacency + adjacency.transpose(1, 2)
        )

        degree = adjacency.sum(dim=-1)
        laplacian = torch.diag_embed(degree) - adjacency

        system_matrix = (
            identity
            + self.diffusion_strength * laplacian
        )

        refined_tokens = torch.linalg.solve(
            system_matrix,
            regional_tokens,
        )

        return EvidenceDiffusionOutput(
            refined_tokens=refined_tokens,
            adjacency=adjacency,
            laplacian=laplacian,
            pairwise_js=pairwise_js.to(
                dtype=regional_tokens.dtype,
                device=regional_tokens.device,
            ),
            system_matrix=system_matrix,
        )
