"""Core Counterfactual Regional Reliability Field operator.

This module implements the structural CRRF core while receiving reliability
values externally. Availability, stability, and usefulness predictors will be
added in the next coding checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .evidence_diffusion import (
    EvidenceDiffusionOutput,
    ReliabilityConstrainedDiffusion,
)
from .region_field import (
    LandmarkConditionedRegionField,
    RegionFieldOutput,
    RegionalTokenExtractor,
    RegionalTokenOutput,
)


@dataclass
class CRRFCoreOutput:
    """Structured outputs of the CRRF computational core."""

    region_field: RegionFieldOutput
    regional_tokens: RegionalTokenOutput
    region_logits: Tensor
    region_probabilities: Tensor
    reliability: Tensor
    diffusion: EvidenceDiffusionOutput
    regional_evidence: Tensor
    reliable_mass: Tensor


class CRRFCore(nn.Module):
    """Regional field, regional evidence, and graph diffusion.

    This stage deliberately does not own a new regional classifier. Instead,
    regional tokens are projected through the existing global classifier
    geometry supplied to forward().
    """

    def __init__(
        self,
        in_channels: int = 128,
        embed_dim: int = 768,
        num_regions: int = 6,
        diffusion_strength: float = 0.5,
        agreement_temperature: float = 0.25,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        self.num_regions = int(num_regions)
        self.embed_dim = int(embed_dim)
        self.eps = float(eps)

        if self.num_regions != 6:
            raise ValueError(
                "CRRF-v1 is currently locked to six regions."
            )

        self.region_field = LandmarkConditionedRegionField(
            eps=eps,
        )

        self.token_extractor = RegionalTokenExtractor(
            in_channels=in_channels,
            embed_dim=embed_dim,
            num_regions=num_regions,
            eps=eps,
        )

        self.diffusion = ReliabilityConstrainedDiffusion(
            diffusion_strength=diffusion_strength,
            agreement_temperature=agreement_temperature,
            eps=eps,
            detach_graph_inputs=True,
        )

    def forward(
        self,
        fused_feature_map: Tensor,
        landmarks: Tensor,
        reliability: Tensor,
        classifier_weight: Tensor,
        classifier_bias: Optional[Tensor] = None,
        face_support: Optional[Tensor] = None,
    ) -> CRRFCoreOutput:
        """Run the current CRRF core.

        Args:
            fused_feature_map:
                POSTER++ F2 feature map [B, 128, 14, 14].
            landmarks:
                Normalized landmark coordinates [B, 68, 2].
            reliability:
                External regional reliability [B, 6].
            classifier_weight:
                Existing classifier weight [K, 768].
            classifier_bias:
                Existing classifier bias [K].
            face_support:
                Optional [B, 1, 14, 14] support field.

        Returns:
            CRRFCoreOutput.
        """
        if fused_feature_map.ndim != 4:
            raise ValueError(
                "Fused feature map must have shape [B, C, H, W]."
            )

        batch_size, _, height, width = fused_feature_map.shape

        if tuple(reliability.shape) != (
            batch_size,
            self.num_regions,
        ):
            raise ValueError(
                "Reliability must have shape "
                f"[B, {self.num_regions}], but received "
                f"{tuple(reliability.shape)}."
            )

        if classifier_weight.ndim != 2:
            raise ValueError(
                "Classifier weight must have shape [K, E]."
            )

        if classifier_weight.shape[1] != self.embed_dim:
            raise ValueError(
                f"Classifier embedding dimension must be "
                f"{self.embed_dim}, but received "
                f"{classifier_weight.shape[1]}."
            )

        field_output = self.region_field(
            landmarks=landmarks,
            spatial_size=(height, width),
            face_support=face_support,
        )

        token_output = self.token_extractor(
            feature_map=fused_feature_map,
            region_masks=field_output.masks,
        )

        region_logits = F.linear(
            token_output.regional_tokens,
            classifier_weight,
            classifier_bias,
        )

        region_probabilities = torch.softmax(
            region_logits,
            dim=-1,
        )

        reliability = reliability.clamp(0.0, 1.0)

        diffusion_output = self.diffusion(
            regional_tokens=token_output.regional_tokens,
            reliability=reliability,
            region_probabilities=region_probabilities,
        )

        # Fixed 1/R scaling preserves information about low total reliability.
        regional_evidence = (
            reliability.unsqueeze(-1)
            * diffusion_output.refined_tokens
        ).mean(dim=1)

        reliable_mass = reliability.mean(
            dim=1,
            keepdim=True,
        )

        return CRRFCoreOutput(
            region_field=field_output,
            regional_tokens=token_output,
            region_logits=region_logits,
            region_probabilities=region_probabilities,
            reliability=reliability,
            diffusion=diffusion_output,
            regional_evidence=regional_evidence,
            reliable_mass=reliable_mass,
        )
