"""Vectorized regional counterfactual intervention for CRRF.

All regional interventions reuse the same extracted regional evidence. The
backbone and POSTER++ feature-fusion stages are not rerun.

For intervention r:

    v_r <- 0
    rho_r <- 0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .evidence_diffusion import (
    EvidenceDiffusionOutput,
    ReliabilityConstrainedDiffusion,
)


@dataclass
class CounterfactualProbeOutput:
    """Outputs of full-evidence and leave-one-region-out probes."""

    full_logits: Tensor
    full_probabilities: Tensor
    full_embedding: Tensor
    full_regional_evidence: Tensor
    full_diffusion: EvidenceDiffusionOutput

    counterfactual_logits: Tensor
    counterfactual_probabilities: Tensor
    counterfactual_embeddings: Tensor
    counterfactual_regional_evidence: Tensor
    intervention_reliability: Tensor


class CounterfactualRegionalProbe(nn.Module):
    """Evaluate all six regional interventions in one vectorized pass.

    The full probe uses reliability equal to one for all regions. Each
    counterfactual instance removes exactly one region.

    The probe scale is independent of the learnable residual-fusion scale.
    This prevents usefulness supervision from collapsing when the residual
    fusion begins near the baseline identity.
    """

    def __init__(
        self,
        num_regions: int = 6,
        diffusion_strength: float = 0.5,
        agreement_temperature: float = 0.25,
        probe_scale: float = 1.0,
        eps: float = 1e-8,
        detach_inputs: bool = True,
    ) -> None:
        super().__init__()

        if num_regions <= 0:
            raise ValueError("num_regions must be positive.")

        if probe_scale < 0:
            raise ValueError("probe_scale must be non-negative.")

        self.num_regions = int(num_regions)
        self.probe_scale = float(probe_scale)
        self.eps = float(eps)
        self.detach_inputs = bool(detach_inputs)

        self.diffusion = ReliabilityConstrainedDiffusion(
            diffusion_strength=diffusion_strength,
            agreement_temperature=agreement_temperature,
            eps=eps,
            detach_graph_inputs=True,
        )

    def forward(
        self,
        regional_tokens: Tensor,
        region_probabilities: Tensor,
        global_embedding: Tensor,
        classifier_weight: Tensor,
        classifier_bias: Optional[Tensor] = None,
    ) -> CounterfactualProbeOutput:
        """Run full and leave-one-region-out predictions.

        Args:
            regional_tokens:
                Regional evidence tokens [B, R, E].
            region_probabilities:
                Regional class distributions [B, R, K].
            global_embedding:
                Baseline global embedding [B, E].
            classifier_weight:
                Existing classifier weight [K, E].
            classifier_bias:
                Existing classifier bias [K].

        Returns:
            CounterfactualProbeOutput.
        """

        if regional_tokens.ndim != 3:
            raise ValueError(
                "regional_tokens must have shape [B, R, E]."
            )

        if region_probabilities.ndim != 3:
            raise ValueError(
                "region_probabilities must have shape [B, R, K]."
            )

        if global_embedding.ndim != 2:
            raise ValueError(
                "global_embedding must have shape [B, E]."
            )

        if classifier_weight.ndim != 2:
            raise ValueError(
                "classifier_weight must have shape [K, E]."
            )

        batch_size, region_count, embed_dim = regional_tokens.shape
        probability_batch, probability_regions, num_classes = (
            region_probabilities.shape
        )

        if region_count != self.num_regions:
            raise ValueError(
                f"Expected {self.num_regions} regions, "
                f"but received {region_count}."
            )

        if (
            probability_batch != batch_size
            or probability_regions != region_count
        ):
            raise ValueError(
                "Token and regional-probability dimensions differ."
            )

        if tuple(global_embedding.shape) != (
            batch_size,
            embed_dim,
        ):
            raise ValueError(
                "Global embedding shape is incompatible with tokens."
            )

        if tuple(classifier_weight.shape) != (
            num_classes,
            embed_dim,
        ):
            raise ValueError(
                "Classifier shape is incompatible with probe tensors."
            )

        if (
            classifier_bias is not None
            and tuple(classifier_bias.shape) != (num_classes,)
        ):
            raise ValueError("Unexpected classifier-bias shape.")

        tokens = regional_tokens
        probabilities = region_probabilities
        global_state = global_embedding
        weight = classifier_weight
        bias = classifier_bias

        if self.detach_inputs:
            tokens = tokens.detach()
            probabilities = probabilities.detach()
            global_state = global_state.detach()
            weight = weight.detach()

            if bias is not None:
                bias = bias.detach()

        full_reliability = torch.ones(
            batch_size,
            region_count,
            device=tokens.device,
            dtype=tokens.dtype,
        )

        full_diffusion = self.diffusion(
            regional_tokens=tokens,
            reliability=full_reliability,
            region_probabilities=probabilities,
            detach_graph_inputs=True,
        )

        full_regional_evidence = (
            full_reliability.unsqueeze(-1)
            * full_diffusion.refined_tokens
        ).mean(dim=1)

        full_embedding = (
            global_state
            + self.probe_scale * full_regional_evidence
        )

        full_logits = F.linear(
            full_embedding,
            weight,
            bias,
        )

        full_probabilities = torch.softmax(
            full_logits,
            dim=-1,
        )

        # [R_intervention, R_region]
        keep_matrix = (
            1.0
            - torch.eye(
                region_count,
                device=tokens.device,
                dtype=tokens.dtype,
            )
        )

        intervention_reliability = (
            keep_matrix.unsqueeze(0)
            .expand(batch_size, -1, -1)
            .contiguous()
        )

        # [B, R_intervention, R_region, E]
        intervention_tokens = (
            tokens.unsqueeze(1)
            .expand(
                batch_size,
                region_count,
                region_count,
                embed_dim,
            )
            * intervention_reliability.unsqueeze(-1)
        )

        intervention_probabilities = (
            probabilities.unsqueeze(1)
            .expand(
                batch_size,
                region_count,
                region_count,
                num_classes,
            )
        )

        flattened_tokens = intervention_tokens.reshape(
            batch_size * region_count,
            region_count,
            embed_dim,
        )

        flattened_reliability = intervention_reliability.reshape(
            batch_size * region_count,
            region_count,
        )

        flattened_probabilities = (
            intervention_probabilities.reshape(
                batch_size * region_count,
                region_count,
                num_classes,
            )
        )

        counterfactual_diffusion = self.diffusion(
            regional_tokens=flattened_tokens,
            reliability=flattened_reliability,
            region_probabilities=flattened_probabilities,
            detach_graph_inputs=True,
        )

        flattened_evidence = (
            flattened_reliability.unsqueeze(-1)
            * counterfactual_diffusion.refined_tokens
        ).mean(dim=1)

        counterfactual_regional_evidence = (
            flattened_evidence.reshape(
                batch_size,
                region_count,
                embed_dim,
            )
        )

        counterfactual_embeddings = (
            global_state.unsqueeze(1)
            + self.probe_scale
            * counterfactual_regional_evidence
        )

        counterfactual_logits = F.linear(
            counterfactual_embeddings,
            weight,
            bias,
        )

        counterfactual_probabilities = torch.softmax(
            counterfactual_logits,
            dim=-1,
        )

        return CounterfactualProbeOutput(
            full_logits=full_logits,
            full_probabilities=full_probabilities,
            full_embedding=full_embedding,
            full_regional_evidence=full_regional_evidence,
            full_diffusion=full_diffusion,
            counterfactual_logits=counterfactual_logits,
            counterfactual_probabilities=(
                counterfactual_probabilities
            ),
            counterfactual_embeddings=counterfactual_embeddings,
            counterfactual_regional_evidence=(
                counterfactual_regional_evidence
            ),
            intervention_reliability=(
                intervention_reliability
            ),
        )
