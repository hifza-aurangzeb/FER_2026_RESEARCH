"""Grounded supervision targets for regional reliability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import math
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .evidence_diffusion import normalize_probabilities
from .region_field import apply_region_permutation


@dataclass
class AvailabilityTargetOutput:
    target: Tensor
    visible_coverage: Tensor
    regional_degradation: Tensor


@dataclass
class StabilityTargetOutput:
    target: Tensor
    weight: Tensor
    embedding_dissimilarity: Tensor
    probability_js: Tensor
    aligned_second_tokens: Tensor
    aligned_second_probabilities: Tensor


@dataclass
class UsefulnessTargetOutput:
    target: Tensor
    weight: Tensor
    positive_evidence_drop: Tensor
    teacher_class: Tensor
    teacher_confidence: Tensor


def _prepare_spatial_field(
    field: Tensor,
    *,
    batch_size: int,
    height: int,
    width: int,
    name: str,
) -> Tensor:
    if field.ndim == 3:
        field = field.unsqueeze(1)

    expected = (
        batch_size,
        1,
        height,
        width,
    )

    if tuple(field.shape) != expected:
        raise ValueError(
            f"{name} must have shape {expected}, "
            f"but received {tuple(field.shape)}."
        )

    return field


class AvailabilityTargetBuilder(nn.Module):
    """Build regional availability targets from known image degradation."""

    def __init__(
        self,
        eps: float = 1e-8,
        detach_targets: bool = True,
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.detach_targets = bool(detach_targets)

    def forward(
        self,
        region_masks: Tensor,
        valid_support: Tensor,
        degradation_field: Tensor,
    ) -> AvailabilityTargetOutput:
        if region_masks.ndim != 4:
            raise ValueError(
                "Region masks must have shape [B, R, H, W]."
            )

        batch_size, _, height, width = region_masks.shape

        valid_support = _prepare_spatial_field(
            valid_support,
            batch_size=batch_size,
            height=height,
            width=width,
            name="valid_support",
        )

        degradation_field = _prepare_spatial_field(
            degradation_field,
            batch_size=batch_size,
            height=height,
            width=width,
            name="degradation_field",
        )

        valid_support = valid_support.to(
            device=region_masks.device,
            dtype=region_masks.dtype,
        ).clamp(0.0, 1.0)

        degradation_field = degradation_field.to(
            device=region_masks.device,
            dtype=region_masks.dtype,
        ).clamp(0.0, 1.0)

        mask_mass = region_masks.sum(
            dim=(-2, -1),
        ).clamp_min(self.eps)

        visible_coverage = (
            region_masks * valid_support
        ).sum(
            dim=(-2, -1)
        ) / mask_mass

        regional_degradation = (
            region_masks * degradation_field
        ).sum(
            dim=(-2, -1)
        ) / mask_mass

        target = (
            visible_coverage
            * (1.0 - regional_degradation)
        ).clamp(0.0, 1.0)

        if self.detach_targets:
            target = target.detach()
            visible_coverage = visible_coverage.detach()
            regional_degradation = (
                regional_degradation.detach()
            )

        return AvailabilityTargetOutput(
            target=target,
            visible_coverage=visible_coverage,
            regional_degradation=regional_degradation,
        )


def aligned_jensen_shannon(
    first: Tensor,
    second: Tensor,
    eps: float = 1e-8,
) -> Tensor:
    """JS divergence between aligned distributions [B, R, K]."""

    if first.shape != second.shape:
        raise ValueError(
            "Aligned probability shapes differ: "
            f"{tuple(first.shape)} versus "
            f"{tuple(second.shape)}."
        )

    first = normalize_probabilities(first, eps)
    second = normalize_probabilities(second, eps)

    mixture = 0.5 * (first + second)

    first_kl = (
        first * (first.log() - mixture.log())
    ).sum(dim=-1)

    second_kl = (
        second * (second.log() - mixture.log())
    ).sum(dim=-1)

    divergence = 0.5 * (first_kl + second_kl)

    return (
        divergence / math.log(2.0)
    ).clamp(0.0, 1.0)


class StabilityTargetBuilder(nn.Module):
    """Build cross-view regional semantic-stability targets."""

    def __init__(
        self,
        embedding_temperature: float = 1.0,
        probability_temperature: float = 1.0,
        eps: float = 1e-8,
        detach_targets: bool = True,
    ) -> None:
        super().__init__()

        if embedding_temperature < 0:
            raise ValueError(
                "embedding_temperature must be non-negative."
            )

        if probability_temperature < 0:
            raise ValueError(
                "probability_temperature must be non-negative."
            )

        self.embedding_temperature = float(
            embedding_temperature
        )
        self.probability_temperature = float(
            probability_temperature
        )
        self.eps = float(eps)
        self.detach_targets = bool(detach_targets)

    def forward(
        self,
        first_tokens: Tensor,
        second_tokens: Tensor,
        first_probabilities: Tensor,
        second_probabilities: Tensor,
        first_availability: Tensor,
        second_availability: Tensor,
        second_view_permutation: Optional[
            Union[Sequence[int], Tensor]
        ] = None,
    ) -> StabilityTargetOutput:
        if first_tokens.shape != second_tokens.shape:
            raise ValueError(
                "Cross-view token shapes differ."
            )

        if (
            first_probabilities.shape
            != second_probabilities.shape
        ):
            raise ValueError(
                "Cross-view probability shapes differ."
            )

        if (
            first_availability.shape
            != second_availability.shape
        ):
            raise ValueError(
                "Cross-view availability shapes differ."
            )

        if first_tokens.shape[:2] != (
            first_availability.shape
        ):
            raise ValueError(
                "Token and availability dimensions differ."
            )

        aligned_tokens = second_tokens
        aligned_probabilities = second_probabilities
        aligned_availability = second_availability

        if second_view_permutation is not None:
            aligned_tokens = apply_region_permutation(
                aligned_tokens,
                second_view_permutation,
            )

            aligned_probabilities = (
                apply_region_permutation(
                    aligned_probabilities,
                    second_view_permutation,
                )
            )

            aligned_availability = (
                apply_region_permutation(
                    aligned_availability,
                    second_view_permutation,
                )
            )

        if self.detach_targets:
            first_tokens = first_tokens.detach()
            aligned_tokens = aligned_tokens.detach()
            first_probabilities = (
                first_probabilities.detach()
            )
            aligned_probabilities = (
                aligned_probabilities.detach()
            )
            first_availability = (
                first_availability.detach()
            )
            aligned_availability = (
                aligned_availability.detach()
            )

        cosine_similarity = F.cosine_similarity(
            first_tokens,
            aligned_tokens,
            dim=-1,
            eps=self.eps,
        )

        embedding_dissimilarity = (
            1.0 - cosine_similarity
        ).clamp(0.0, 2.0)

        probability_js = aligned_jensen_shannon(
            first_probabilities,
            aligned_probabilities,
            eps=self.eps,
        )

        target = torch.exp(
            -self.embedding_temperature
            * embedding_dissimilarity
            -self.probability_temperature
            * probability_js
        ).clamp(0.0, 1.0)

        weight = (
            first_availability
            * aligned_availability
        ).clamp(0.0, 1.0)

        return StabilityTargetOutput(
            target=target,
            weight=weight,
            embedding_dissimilarity=(
                embedding_dissimilarity
            ),
            probability_js=probability_js,
            aligned_second_tokens=aligned_tokens,
            aligned_second_probabilities=(
                aligned_probabilities
            ),
        )


class UsefulnessTargetBuilder(nn.Module):
    """Build positive counterfactual usefulness targets."""

    def __init__(
        self,
        usefulness_temperature: float = 0.001,
        detach_targets: bool = True,
    ) -> None:
        super().__init__()

        if usefulness_temperature <= 0:
            raise ValueError(
                "usefulness_temperature must be positive."
            )

        self.usefulness_temperature = float(
            usefulness_temperature
        )
        self.detach_targets = bool(detach_targets)

    def forward(
        self,
        full_probabilities: Tensor,
        counterfactual_probabilities: Tensor,
        availability: Optional[Tensor] = None,
        stability: Optional[Tensor] = None,
    ) -> UsefulnessTargetOutput:
        if full_probabilities.ndim != 2:
            raise ValueError(
                "Full probabilities must have shape [B, K]."
            )

        if counterfactual_probabilities.ndim != 3:
            raise ValueError(
                "Counterfactual probabilities must have "
                "shape [B, R, K]."
            )

        batch_size, num_classes = (
            full_probabilities.shape
        )

        if (
            counterfactual_probabilities.shape[0]
            != batch_size
            or counterfactual_probabilities.shape[2]
            != num_classes
        ):
            raise ValueError(
                "Full and counterfactual probability "
                "dimensions are incompatible."
            )

        region_count = counterfactual_probabilities.shape[1]

        if availability is None:
            availability = torch.ones(
                batch_size,
                region_count,
                device=full_probabilities.device,
                dtype=full_probabilities.dtype,
            )

        if stability is None:
            stability = torch.ones_like(availability)

        expected_factor_shape = (
            batch_size,
            region_count,
        )

        if tuple(availability.shape) != expected_factor_shape:
            raise ValueError(
                "Unexpected availability shape."
            )

        if tuple(stability.shape) != expected_factor_shape:
            raise ValueError(
                "Unexpected stability shape."
            )

        if self.detach_targets:
            full_probabilities = (
                full_probabilities.detach()
            )
            counterfactual_probabilities = (
                counterfactual_probabilities.detach()
            )
            availability = availability.detach()
            stability = stability.detach()

        teacher_confidence, teacher_class = (
            full_probabilities.max(dim=-1)
        )

        full_selected = full_probabilities.gather(
            dim=1,
            index=teacher_class.unsqueeze(1),
        ).squeeze(1)

        class_index = teacher_class.view(
            batch_size,
            1,
            1,
        ).expand(
            batch_size,
            region_count,
            1,
        )

        counterfactual_selected = (
            counterfactual_probabilities.gather(
                dim=2,
                index=class_index,
            ).squeeze(-1)
        )

        positive_evidence_drop = torch.relu(
            full_selected.unsqueeze(1)
            - counterfactual_selected
        )

        target = (
            1.0
            - torch.exp(
                -positive_evidence_drop
                / self.usefulness_temperature
            )
        ).clamp(0.0, 1.0)

        weight = (
            teacher_confidence.unsqueeze(1)
            * availability
            * stability
        ).clamp(0.0, 1.0)

        return UsefulnessTargetOutput(
            target=target,
            weight=weight,
            positive_evidence_drop=(
                positive_evidence_drop
            ),
            teacher_class=teacher_class,
            teacher_confidence=teacher_confidence,
        )
