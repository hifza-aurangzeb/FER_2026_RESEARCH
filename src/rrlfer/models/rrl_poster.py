"""RRL-P: POSTER++ with Counterfactual Regional Reliability Field."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn

from .crrf import (
    CRRFReasoner,
    CRRFReasonerOutput,
    ReliabilityDiagnostics,
    ReliabilityDiagnosticsOutput,
    ResidualFusionOutput,
    ResidualReliabilityFusion,
)
from .crrf.regional_rectifier import (
    RegionalDecisionRectifier,
    RegionalDecisionRectifierOutput,
)
from .hccdc import (
    HCCDC,
    HCCDCOutput,
)
from .landmark_decoder import (
    MobileFaceNetLandmarkDecoder,
)
from .poster_feature_bridge import (
    PosterFeatureBridge,
    PosterFeatureBundle,
)


@dataclass
class RRLPosterOutput:
    """Structured output of the integrated RRL-P architecture."""

    logits: Tensor
    probabilities: Tensor
    baseline_logits: Tensor
    baseline_features: PosterFeatureBundle
    crrf: Optional[CRRFReasonerOutput]
    fusion: Optional[ResidualFusionOutput]
    diagnostics: Optional[ReliabilityDiagnosticsOutput]
    landmarks_used: Optional[Tensor]
    landmark_source: str
    crrf_enabled: bool
    rectifier: Optional[
        RegionalDecisionRectifierOutput
    ] = None
    hccdc: Optional[
        HCCDCOutput
    ] = None


class RRLPoster(nn.Module):
    """POSTER++ with reliability-conditioned regional reasoning.

    The verified MobileFaceNet interleaved 136-dimensional output is
    decoded automatically as 68 normalized xy landmarks. Explicit normalized
    landmarks may still be supplied for controlled experiments.

    Disabled CRRF mode returns the original POSTER++ logits directly.
    """

    def __init__(
        self,
        baseline: nn.Module,
        *,
        num_classes: int,
        middle_channels: int = 128,
        embed_dim: int = 768,
        num_regions: int = 6,
        reliability_hidden_dim: int = 256,
        diffusion_strength: float = 0.5,
        agreement_temperature: float = 0.25,
        initial_residual_scale: float = 0.128,
        crrf_enabled: bool = True,
        classification_fusion_enabled: bool = True,
        decision_rectifier_enabled: bool = False,
        hccdc_enabled: bool = False,
    ) -> None:
        super().__init__()

        self.num_classes = int(num_classes)
        self.middle_channels = int(middle_channels)
        self.embed_dim = int(embed_dim)
        self.num_regions = int(num_regions)
        self.crrf_enabled = bool(crrf_enabled)
        self.classification_fusion_enabled = bool(
            classification_fusion_enabled
        )
        self.decision_rectifier_enabled = bool(
            decision_rectifier_enabled
        )

        self.hccdc_enabled = bool(
            hccdc_enabled
        )

        # H-CCDC replaces the retired classification decision mechanisms.
        # Mixing them would create an undeclared architecture.
        if (
            self.hccdc_enabled
            and self.classification_fusion_enabled
        ):
            raise ValueError(
                "H-CCDC requires classification_fusion_enabled=False."
            )

        if (
            self.hccdc_enabled
            and self.decision_rectifier_enabled
        ):
            raise ValueError(
                "H-CCDC and the legacy decision rectifier are mutually "
                "exclusive."
            )

        self.landmark_decoder = (
            MobileFaceNetLandmarkDecoder(
                num_landmarks=68,
                clamp_to_unit_range=True,
            )
        )

        self.bridge = PosterFeatureBridge(
            baseline=baseline,
            middle_channels=middle_channels,
            global_dim=embed_dim,
            landmark_dim=136,
        )

        classifier = self.bridge.classifier_linear

        if classifier.out_features != self.num_classes:
            raise ValueError(
                "POSTER++ classifier class count differs from "
                f"RRL-P configuration: {classifier.out_features} "
                f"versus {self.num_classes}."
            )

        self.reasoner = CRRFReasoner(
            in_channels=middle_channels,
            embed_dim=embed_dim,
            num_classes=num_classes,
            num_regions=num_regions,
            reliability_hidden_dim=(
                reliability_hidden_dim
            ),
            diffusion_strength=diffusion_strength,
            agreement_temperature=(
                agreement_temperature
            ),
        )

        if self.hccdc_enabled:
            self.hccdc = HCCDC(
                embed_dim=embed_dim,
                internal_dim=256,
                num_classes=num_classes,
                num_regions=num_regions,
                descriptor_dim=4,
            )
        else:
            self.hccdc = None

        self.fusion = ResidualReliabilityFusion(
            initial_scale=initial_residual_scale,
            enabled=True,
        )

        if self.decision_rectifier_enabled:
            self.rectifier = RegionalDecisionRectifier(
                embed_dim=embed_dim,
                num_classes=num_classes,
                num_regions=num_regions,
                compatibility_hidden_dim=16,
                initial_mass_temperature=0.05,
                initial_class_scale=0.5,
                maximum_class_scale=2.0,
            )

            self.rectifier.initialize_regional_classifier(
                weight=classifier.weight,
                bias=classifier.bias,
            )
        else:
            self.rectifier = None

        self.diagnostics = ReliabilityDiagnostics(
            detach_inputs=True,
        )

    def _validate_normalized_landmarks(
        self,
        landmarks: Tensor,
        *,
        batch_size: int,
    ) -> None:
        expected_shape = (
            batch_size,
            68,
            2,
        )

        if tuple(landmarks.shape) != expected_shape:
            raise ValueError(
                "Active CRRF requires normalized landmarks with "
                f"shape {expected_shape}, but received "
                f"{tuple(landmarks.shape)}."
            )

        if not bool(torch.isfinite(landmarks).all()):
            raise ValueError(
                "Landmarks contain NaN or Inf values."
            )

        minimum = float(landmarks.detach().min())
        maximum = float(landmarks.detach().max())

        if minimum < 0.0 or maximum > 1.0:
            raise ValueError(
                "Landmarks must be normalized to [0, 1]. "
                f"Observed range [{minimum:.6f}, {maximum:.6f}]."
            )

    def forward(
        self,
        image: Tensor,
        *,
        landmarks: Optional[Tensor] = None,
        face_support: Optional[Tensor] = None,
        enable_crrf: Optional[bool] = None,
        enable_classification_fusion: Optional[bool] = None,
        enable_decision_rectifier: Optional[bool] = None,
        enable_hccdc: Optional[bool] = None,
        reliability_override: Optional[Tensor] = None,
        fusion_multiplier: float = 1.0,
        detach_reliability_for_fusion: bool = True,
    ) -> RRLPosterOutput:
        """Run baseline or reliability-conditioned RRL-P inference."""

        baseline_features = self.bridge(image)

        active = (
            self.crrf_enabled
            if enable_crrf is None
            else bool(enable_crrf)
        )

        fusion_active = (
            self.classification_fusion_enabled
            if enable_classification_fusion is None
            else bool(enable_classification_fusion)
        )

        rectifier_active = (
            self.decision_rectifier_enabled
            if enable_decision_rectifier is None
            else bool(enable_decision_rectifier)
        )

        hccdc_active = (
            self.hccdc_enabled
            if enable_hccdc is None
            else bool(enable_hccdc)
        )

        if hccdc_active and self.hccdc is None:
            raise RuntimeError(
                "H-CCDC requested but this model was constructed "
                "without H-CCDC."
            )

        if hccdc_active and not active:
            raise RuntimeError(
                "H-CCDC requires active CRRF regional evidence."
            )

        if hccdc_active and fusion_active:
            raise RuntimeError(
                "H-CCDC cannot be combined with late residual "
                "classification fusion."
            )

        if hccdc_active and rectifier_active:
            raise RuntimeError(
                "H-CCDC cannot be combined with the legacy "
                "decision rectifier."
            )

        if rectifier_active and self.rectifier is None:
            raise RuntimeError(
                "Decision rectifier requested but this model "
                "was constructed without it."
            )

        if not active:
            baseline_probabilities = torch.softmax(
                baseline_features.baseline_logits,
                dim=-1,
            )

            return RRLPosterOutput(
                logits=baseline_features.baseline_logits,
                probabilities=baseline_probabilities,
                baseline_logits=(
                    baseline_features.baseline_logits
                ),
                baseline_features=baseline_features,
                crrf=None,
                fusion=None,
                diagnostics=None,
                landmarks_used=None,
                landmark_source="none",
                crrf_enabled=False,
            )

        if landmarks is None:
            decoded_landmarks = self.landmark_decoder(
                baseline_features.raw_landmark_output
            )
            landmarks = decoded_landmarks.coordinates
            landmark_source = "mobilefacenet_interleaved_xy"
        else:
            landmark_source = "external"

        self._validate_normalized_landmarks(
            landmarks,
            batch_size=image.shape[0],
        )

        crrf_output = self.reasoner(
            fused_feature_map=(
                baseline_features.middle_fused_map
            ),
            landmarks=landmarks,
            global_embedding=(
                baseline_features.global_embedding
            ),
            classifier_weight=(
                baseline_features.classifier_weight
            ),
            classifier_bias=(
                baseline_features.classifier_bias
            ),
            face_support=face_support,
            reliability_override=reliability_override,
            detach_graph_inputs=True,
            detach_reliability_for_fusion=(
                detach_reliability_for_fusion
            ),
        )

        fusion_output = self.fusion(
            baseline_embedding=(
                baseline_features.global_embedding
            ),
            regional_evidence=(
                crrf_output.regional_evidence
            ),
            enabled=fusion_active,
            multiplier=fusion_multiplier,
        )

        rectifier_output = None
        hccdc_output = None

        if hccdc_active:
            factors = (
                crrf_output
                .reliability_factors
            )

            hccdc_output = self.hccdc(
                global_embedding=(
                    baseline_features
                    .global_embedding
                ),
                refined_tokens=(
                    crrf_output
                    .diffusion
                    .refined_tokens
                ),
                availability=(
                    factors.availability
                ),
                stability=(
                    factors.stability
                ),
                usefulness=(
                    factors.usefulness
                ),
                reliability=(
                    crrf_output
                    .effective_reliability
                ),
                classifier_weight=(
                    baseline_features
                    .classifier_weight
                ),
                classifier_bias=(
                    baseline_features
                    .classifier_bias
                ),
            )

            logits = (
                hccdc_output.logits
            )

        elif rectifier_active:
            rectifier_output = self.rectifier(
                global_logits=(
                    baseline_features.baseline_logits
                ),
                refined_tokens=(
                    crrf_output.diffusion.refined_tokens
                ),
                reliability=(
                    crrf_output.effective_reliability
                ),
                availability=(
                    crrf_output
                    .reliability_factors
                    .availability
                ),
                stability=(
                    crrf_output
                    .reliability_factors
                    .stability
                ),
                usefulness=(
                    crrf_output
                    .reliability_factors
                    .usefulness
                ),
                enabled=True,
                detach_reliability=(
                    detach_reliability_for_fusion
                ),
            )

            logits = rectifier_output.logits
        else:
            # Exact CRRF-v1 classification pathway.
            logits = self.bridge.classifier_head(
                fusion_output.fused_embedding
            )

        probabilities = torch.softmax(
            logits,
            dim=-1,
        )

        diagnostics_output = self.diagnostics(
            reliability=(
                crrf_output.effective_reliability
            ),
            region_probabilities=(
                crrf_output.region_probabilities
            ),
            prediction_probabilities=probabilities,
        )

        return RRLPosterOutput(
            logits=logits,
            probabilities=probabilities,
            baseline_logits=(
                baseline_features.baseline_logits
            ),
            baseline_features=baseline_features,
            crrf=crrf_output,
            fusion=fusion_output,
            diagnostics=diagnostics_output,
            landmarks_used=landmarks,
            landmark_source=landmark_source,
            crrf_enabled=True,
            rectifier=rectifier_output,
            hccdc=hccdc_output,
        )
