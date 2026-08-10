"""Training objective for Counterfactual Regional Reliability Learning.

The objective connects:

- supervised expression classification;
- grounded regional availability;
- cross-view semantic stability;
- positive counterfactual usefulness.

Teacher-derived targets are detached from gradient computation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, TYPE_CHECKING, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .counterfactual_probe import (
    CounterfactualProbeOutput,
    CounterfactualRegionalProbe,
)
from .reliability_targets import (
    AvailabilityTargetBuilder,
    AvailabilityTargetOutput,
    StabilityTargetBuilder,
    StabilityTargetOutput,
    UsefulnessTargetBuilder,
    UsefulnessTargetOutput,
)

from .regional_rectifier import (
    reliability_weighted_regional_cross_entropy,
)

if TYPE_CHECKING:
    from ..rrl_poster import RRLPosterOutput


HCCDC_LAMBDA_SUFF = 1.0
HCCDC_LAMBDA_DELTA = 0.01

HCCDC_MODES = {
    "off",
    "c1",
    "c2",
}


@dataclass(frozen=True)
class CRRFLossWeights:
    """Weights for the four primary CRRF objectives."""

    classification: float = 1.0
    rectifier: float = 1.0
    regional: float = 0.5
    availability: float = 1.0
    stability: float = 1.0
    usefulness: float = 1.0

    def __post_init__(self) -> None:
        values = {
            "classification": self.classification,
            "rectifier": self.rectifier,
            "regional": self.regional,
            "availability": self.availability,
            "stability": self.stability,
            "usefulness": self.usefulness,
        }

        for name, value in values.items():
            if value < 0:
                raise ValueError(
                    f"{name} loss weight must be non-negative."
                )


@dataclass
class CRRFTrainingLossOutput:
    """Complete output of the CRRF training objective."""

    total_loss: Tensor
    classification_loss: Tensor
    rectifier_classification_loss: Tensor
    regional_classification_loss: Tensor

    hccdc_sufficiency_loss: Tensor
    hccdc_dynamic_penalty: Tensor

    availability_loss: Tensor
    stability_loss: Tensor
    usefulness_loss: Tensor

    student_availability_target: AvailabilityTargetOutput
    teacher_availability_target: AvailabilityTargetOutput
    stability_target: StabilityTargetOutput
    usefulness_target: UsefulnessTargetOutput
    counterfactual_probe: CounterfactualProbeOutput


def weighted_smooth_l1_loss(
    prediction: Tensor,
    target: Tensor,
    weight: Tensor,
    *,
    beta: float = 1.0,
    eps: float = 1e-8,
) -> Tensor:
    """Compute weighted Smooth L1 with a stable zero-weight result."""

    if prediction.shape != target.shape:
        raise ValueError(
            "Prediction and target shapes differ: "
            f"{tuple(prediction.shape)} versus "
            f"{tuple(target.shape)}."
        )

    if prediction.shape != weight.shape:
        raise ValueError(
            "Prediction and weight shapes differ: "
            f"{tuple(prediction.shape)} versus "
            f"{tuple(weight.shape)}."
        )

    elementwise = F.smooth_l1_loss(
        prediction,
        target,
        reduction="none",
        beta=beta,
    )

    bounded_weight = weight.clamp_min(0.0)

    numerator = (
        elementwise * bounded_weight
    ).sum()

    denominator = bounded_weight.sum().clamp_min(eps)

    return numerator / denominator


class CRRFTrainingObjective(nn.Module):
    """Compute the grounded RRL-FER training objective.

    The method expects active student and EMA-teacher RRL-P outputs. The
    teacher output should normally be created under ``torch.no_grad()``.
    Target builders and the counterfactual probe additionally detach their
    source tensors internally.
    """

    def __init__(
        self,
        *,
        num_regions: int = 6,
        diffusion_strength: float = 0.5,
        agreement_temperature: float = 0.25,
        counterfactual_probe_scale: float = 1.0,
        stability_embedding_temperature: float = 1.0,
        stability_probability_temperature: float = 1.0,
        usefulness_temperature: float = 0.001,
        smooth_l1_beta: float = 1.0,
        loss_weights: Optional[CRRFLossWeights] = None,
        hccdc_mode: str = "off",
        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        if num_regions != 6:
            raise ValueError(
                "CRRF-v1 training is locked to six regions."
            )

        if smooth_l1_beta <= 0:
            raise ValueError(
                "smooth_l1_beta must be positive."
            )

        normalized_hccdc_mode = str(
            hccdc_mode
        ).strip().lower()

        if (
            normalized_hccdc_mode
            not in HCCDC_MODES
        ):
            raise ValueError(
                "hccdc_mode must be one of "
                "{'off', 'c1', 'c2'}."
            )

        self.hccdc_mode = (
            normalized_hccdc_mode
        )

        self.num_regions = int(num_regions)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.loss_weights = (
            CRRFLossWeights()
            if loss_weights is None
            else loss_weights
        )
        self.eps = float(eps)

        self.availability_target_builder = (
            AvailabilityTargetBuilder(
                eps=eps,
                detach_targets=True,
            )
        )

        self.stability_target_builder = (
            StabilityTargetBuilder(
                embedding_temperature=(
                    stability_embedding_temperature
                ),
                probability_temperature=(
                    stability_probability_temperature
                ),
                eps=eps,
                detach_targets=True,
            )
        )

        self.counterfactual_probe = (
            CounterfactualRegionalProbe(
                num_regions=num_regions,
                diffusion_strength=diffusion_strength,
                agreement_temperature=(
                    agreement_temperature
                ),
                probe_scale=counterfactual_probe_scale,
                eps=eps,
                detach_inputs=True,
            )
        )

        self.usefulness_target_builder = (
            UsefulnessTargetBuilder(
                usefulness_temperature=(
                    usefulness_temperature
                ),
                detach_targets=True,
            )
        )

    @staticmethod
    def _require_active_output(
        output: "RRLPosterOutput",
        name: str,
    ) -> None:
        if output.crrf is None:
            raise ValueError(
                f"{name} output does not contain active CRRF results."
            )

        if not output.crrf_enabled:
            raise ValueError(
                f"{name} output was produced with CRRF disabled."
            )

    def forward(
        self,
        *,
        student_output: "RRLPosterOutput",
        teacher_output: "RRLPosterOutput",
        labels: Tensor,
        student_valid_support: Tensor,
        student_degradation_field: Tensor,
        teacher_valid_support: Tensor,
        teacher_degradation_field: Tensor,
        teacher_view_permutation: Optional[
            Union[Sequence[int], Tensor]
        ] = None,
    ) -> CRRFTrainingLossOutput:
        """Compute classification and grounded reliability losses."""

        self._require_active_output(
            student_output,
            "Student",
        )

        self._require_active_output(
            teacher_output,
            "Teacher",
        )

        batch_size = student_output.logits.shape[0]

        if labels.ndim != 1:
            raise ValueError(
                "Labels must have shape [B]."
            )

        if labels.shape[0] != batch_size:
            raise ValueError(
                "Label and student batch sizes differ."
            )

        if teacher_output.logits.shape[0] != batch_size:
            raise ValueError(
                "Student and teacher batch sizes differ."
            )

        student_crrf = student_output.crrf
        teacher_crrf = teacher_output.crrf

        # --------------------------------------------------------------
        # RRL-P v2.2 dual-classification objective.
        #
        # The original POSTER++ global classifier keeps its own clean CE.
        # The rectifier is trained separately from detached global and
        # regional evidence.  Therefore L_rect / L_reg cannot sacrifice
        # the global representation to improve the correction branch.
        # --------------------------------------------------------------
        if self.hccdc_mode == "off":
            classification_loss = (
                F.cross_entropy(
                    student_output
                    .baseline_logits,
                    labels.long(),
                )
            )

            hccdc_sufficiency_loss = (
                classification_loss
                .new_zeros(())
            )

            hccdc_dynamic_penalty = (
                classification_loss
                .new_zeros(())
            )

        else:
            if (
                student_output.hccdc
                is None
            ):
                raise ValueError(
                    "H-CCDC objective mode requires "
                    "student_output.hccdc."
                )

            if (
                student_output.rectifier
                is not None
            ):
                raise ValueError(
                    "H-CCDC objective cannot be combined "
                    "with the legacy decision rectifier."
                )

            classification_loss = (
                F.cross_entropy(
                    student_output.logits,
                    labels.long(),
                )
            )

            hccdc_dynamic_penalty = (
                student_output
                .hccdc
                .dynamic_weight_penalty
            )

            if self.hccdc_mode == "c2":
                hccdc_sufficiency_loss = (
                    F.cross_entropy(
                        student_output
                        .hccdc
                        .regional_sufficiency_logits,
                        labels.long(),
                    )
                )
            else:
                hccdc_sufficiency_loss = (
                    classification_loss
                    .new_zeros(())
                )

        if student_output.rectifier is None:
            rectifier_classification_loss = (
                classification_loss.new_zeros(())
            )

            regional_classification_loss = (
                classification_loss.new_zeros(())
            )

        else:
            rectifier_classification_loss = (
                F.cross_entropy(
                    student_output
                    .rectifier
                    .logits,
                    labels.long(),
                )
            )

            regional_classification_loss = (
                reliability_weighted_regional_cross_entropy(
                    regional_logits=(
                        student_output
                        .rectifier
                        .regional_logits
                    ),
                    labels=labels.long(),
                    reliability=(
                        student_crrf
                        .effective_reliability
                    ),
                    detach_reliability=True,
                    eps=self.eps,
                )
            )

        student_availability_target = (
            self.availability_target_builder(
                region_masks=(
                    student_crrf.region_field.masks
                ),
                valid_support=student_valid_support,
                degradation_field=(
                    student_degradation_field
                ),
            )
        )

        teacher_availability_target = (
            self.availability_target_builder(
                region_masks=(
                    teacher_crrf.region_field.masks
                ),
                valid_support=teacher_valid_support,
                degradation_field=(
                    teacher_degradation_field
                ),
            )
        )

        availability_loss = F.binary_cross_entropy(
            student_crrf.reliability_factors.availability,
            student_availability_target.target,
        )

        stability_target = (
            self.stability_target_builder(
                first_tokens=(
                    student_crrf
                    .regional_tokens
                    .regional_tokens
                ),
                second_tokens=(
                    teacher_crrf
                    .regional_tokens
                    .regional_tokens
                ),
                first_probabilities=(
                    student_crrf.region_probabilities
                ),
                second_probabilities=(
                    teacher_crrf.region_probabilities
                ),
                first_availability=(
                    student_availability_target.target
                ),
                second_availability=(
                    teacher_availability_target.target
                ),
                second_view_permutation=(
                    teacher_view_permutation
                ),
            )
        )

        stability_loss = weighted_smooth_l1_loss(
            prediction=(
                student_crrf
                .reliability_factors
                .stability
            ),
            target=stability_target.target,
            weight=stability_target.weight,
            beta=self.smooth_l1_beta,
            eps=self.eps,
        )

        counterfactual_probe = self.counterfactual_probe(
            regional_tokens=(
                teacher_crrf
                .regional_tokens
                .regional_tokens
            ),
            region_probabilities=(
                teacher_crrf.region_probabilities
            ),
            global_embedding=(
                teacher_output
                .baseline_features
                .global_embedding
            ),
            classifier_weight=(
                teacher_output
                .baseline_features
                .classifier_weight
            ),
            classifier_bias=(
                teacher_output
                .baseline_features
                .classifier_bias
            ),
        )

        usefulness_target = (
            self.usefulness_target_builder(
                full_probabilities=(
                    counterfactual_probe
                    .full_probabilities
                ),
                counterfactual_probabilities=(
                    counterfactual_probe
                    .counterfactual_probabilities
                ),
                availability=(
                    student_availability_target.target
                ),
                stability=stability_target.target,
            )
        )

        usefulness_loss = weighted_smooth_l1_loss(
            prediction=(
                student_crrf
                .reliability_factors
                .usefulness
            ),
            target=usefulness_target.target,
            weight=usefulness_target.weight,
            beta=self.smooth_l1_beta,
            eps=self.eps,
        )

        weights = self.loss_weights

        # --------------------------------------------------------------
        # Protected CORE objective.
        #
        # Legacy mode remains the original CRRF-v2.3/v2.4 SAM objective.
        #
        # H-CCDC C1/C2 preserve the grounded CRRF factor supervision while
        # replacing global classification CE with CE on the dynamic class
        # scores. Frozen Stage-II penalties are then added exactly:
        #
        #   C1: + 0.01 L_delta
        #   C2: + 0.01 L_delta + 1.00 L_suff
        #
        # Rectifier/regional losses remain excluded from CORE SAM.
        # --------------------------------------------------------------

        total_loss = (
            self.loss_weights.classification
            * classification_loss
            + self.loss_weights.availability
            * availability_loss
            + self.loss_weights.stability
            * stability_loss
            + self.loss_weights.usefulness
            * usefulness_loss
        )

        if self.hccdc_mode in {
            "c1",
            "c2",
        }:
            total_loss = (
                total_loss
                + HCCDC_LAMBDA_DELTA
                * hccdc_dynamic_penalty
            )

        if self.hccdc_mode == "c2":
            total_loss = (
                total_loss
                + HCCDC_LAMBDA_SUFF
                * hccdc_sufficiency_loss
            )

        return CRRFTrainingLossOutput(
            total_loss=total_loss,
            classification_loss=classification_loss,
            rectifier_classification_loss=(
                rectifier_classification_loss
            ),
            regional_classification_loss=(
                regional_classification_loss
            ),
            hccdc_sufficiency_loss=(
                hccdc_sufficiency_loss
            ),
            hccdc_dynamic_penalty=(
                hccdc_dynamic_penalty
            ),
            availability_loss=availability_loss,
            stability_loss=stability_loss,
            usefulness_loss=usefulness_loss,
            student_availability_target=(
                student_availability_target
            ),
            teacher_availability_target=(
                teacher_availability_target
            ),
            stability_target=stability_target,
            usefulness_target=usefulness_target,
            counterfactual_probe=counterfactual_probe,
        )
