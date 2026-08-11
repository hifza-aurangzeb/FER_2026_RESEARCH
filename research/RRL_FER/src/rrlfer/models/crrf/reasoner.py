"""End-to-end CRRF regional reliability reasoning block."""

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
from .region_field import (
    LandmarkConditionedRegionField,
    RegionFieldOutput,
    RegionalTokenExtractor,
    RegionalTokenOutput,
)
from .reliability_heads import (
    RegionalReliabilityHeads,
    ReliabilityHeadOutput,
)


@dataclass
class CRRFReasonerOutput:
    region_field: RegionFieldOutput
    regional_tokens: RegionalTokenOutput
    region_logits: Tensor
    region_probabilities: Tensor
    reliability_factors: ReliabilityHeadOutput
    effective_reliability: Tensor
    fusion_reliability: Tensor
    diffusion: EvidenceDiffusionOutput
    regional_evidence: Tensor
    reliable_mass: Tensor


class CRRFReasoner(nn.Module):
    """Construct, evaluate, and diffuse regional expression evidence."""

    def __init__(
        self,
        in_channels: int = 128,
        embed_dim: int = 768,
        num_classes: int = 7,
        num_regions: int = 6,
        reliability_hidden_dim: int = 256,
        diffusion_strength: float = 0.5,
        agreement_temperature: float = 0.25,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        if num_regions != 6:
            raise ValueError(
                "CRRF-v1 is locked to six facial regions."
            )

        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.num_classes = int(num_classes)
        self.num_regions = int(num_regions)
        self.eps = float(eps)

        self.region_field = LandmarkConditionedRegionField(
            eps=eps,
        )

        self.token_extractor = RegionalTokenExtractor(
            in_channels=in_channels,
            embed_dim=embed_dim,
            num_regions=num_regions,
            eps=eps,
        )

        self.reliability_heads = RegionalReliabilityHeads(
            regional_feature_dim=in_channels,
            global_embedding_dim=embed_dim,
            num_classes=num_classes,
            num_regions=num_regions,
            hidden_dim=reliability_hidden_dim,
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
        global_embedding: Tensor,
        classifier_weight: Tensor,
        classifier_bias: Optional[Tensor] = None,
        face_support: Optional[Tensor] = None,
        reliability_override: Optional[Tensor] = None,
        detach_graph_inputs: bool = True,
        detach_reliability_for_fusion: bool = True,
    ) -> CRRFReasonerOutput:
        if fused_feature_map.ndim != 4:
            raise ValueError(
                "Fused feature map must have shape [B, C, H, W]."
            )

        batch_size, _, height, width = fused_feature_map.shape

        if tuple(global_embedding.shape) != (
            batch_size,
            self.embed_dim,
        ):
            raise ValueError(
                "Unexpected global embedding shape: "
                f"{tuple(global_embedding.shape)}."
            )

        if tuple(classifier_weight.shape) != (
            self.num_classes,
            self.embed_dim,
        ):
            raise ValueError(
                "Unexpected classifier weight shape: "
                f"{tuple(classifier_weight.shape)}."
            )

        if (
            classifier_bias is not None
            and tuple(classifier_bias.shape)
            != (self.num_classes,)
        ):
            raise ValueError(
                "Unexpected classifier bias shape."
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

        reliability_factors = self.reliability_heads(
            regional_features=(
                token_output.regional_features
            ),
            global_embedding=global_embedding,
            region_probabilities=region_probabilities,
        )

        effective_reliability = (
            reliability_factors.reliability
        )

        if reliability_override is not None:
            expected_shape = (
                batch_size,
                self.num_regions,
            )

            if tuple(reliability_override.shape) != expected_shape:
                raise ValueError(
                    "Reliability override must have shape "
                    f"{expected_shape}, but received "
                    f"{tuple(reliability_override.shape)}."
                )

            effective_reliability = (
                reliability_override.to(
                    device=fused_feature_map.device,
                    dtype=fused_feature_map.dtype,
                ).clamp(0.0, 1.0)
            )

        fusion_reliability = (
            effective_reliability.detach()
            if detach_reliability_for_fusion
            else effective_reliability
        )

        diffusion_output = self.diffusion(
            regional_tokens=token_output.regional_tokens,
            reliability=fusion_reliability,
            region_probabilities=region_probabilities,
            detach_graph_inputs=detach_graph_inputs,
        )

        regional_evidence = (
            fusion_reliability.unsqueeze(-1)
            * diffusion_output.refined_tokens
        ).mean(dim=1)

        reliable_mass = effective_reliability.mean(
            dim=1,
            keepdim=True,
        )

        return CRRFReasonerOutput(
            region_field=field_output,
            regional_tokens=token_output,
            region_logits=region_logits,
            region_probabilities=region_probabilities,
            reliability_factors=reliability_factors,
            effective_reliability=effective_reliability,
            fusion_reliability=fusion_reliability,
            diffusion=diffusion_output,
            regional_evidence=regional_evidence,
            reliable_mass=reliable_mass,
        )
