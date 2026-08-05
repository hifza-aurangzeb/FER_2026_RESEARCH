"""Grounded regional reliability predictors.

The three factors have separate predictors because they represent distinct
scientific quantities:

    availability:
        whether usable regional evidence is present;

    stability:
        whether regional semantics are stable across compatible views;

    usefulness:
        whether the region contributes positive counterfactual evidence.

The final reliability is their multiplicative conjunction.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class ReliabilityHeadOutput:
    """Predicted regional reliability factors."""

    availability: Tensor
    stability: Tensor
    usefulness: Tensor
    reliability: Tensor
    shared_context: Tensor


def multiplicative_reliability(
    availability: Tensor,
    stability: Tensor,
    usefulness: Tensor,
    eps: float = 1e-8,
) -> Tensor:
    """Compute numerically stable multiplicative reliability.

    Exact zero suppression is retained:

        any factor == 0  =>  reliability == 0
    """

    if availability.shape != stability.shape:
        raise ValueError(
            "Availability and stability shapes differ: "
            f"{tuple(availability.shape)} versus "
            f"{tuple(stability.shape)}."
        )

    if availability.shape != usefulness.shape:
        raise ValueError(
            "Availability and usefulness shapes differ: "
            f"{tuple(availability.shape)} versus "
            f"{tuple(usefulness.shape)}."
        )

    factors = torch.stack(
        (
            availability,
            stability,
            usefulness,
        ),
        dim=-1,
    )

    if not bool(torch.isfinite(factors).all()):
        raise ValueError(
            "Reliability factors contain NaN or Inf values."
        )

    zero_mask = (factors <= 0.0).any(dim=-1)

    bounded = factors.clamp(
        min=eps,
        max=1.0,
    )

    log_reliability = bounded.log().sum(dim=-1)
    reliability = log_reliability.exp()

    reliability = torch.where(
        zero_mask,
        torch.zeros_like(reliability),
        reliability,
    )

    return reliability.clamp(0.0, 1.0)


class _BinaryReliabilityHead(nn.Module):
    """Small shared regional predictor producing one bounded factor."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, context: Tensor) -> Tensor:
        return torch.sigmoid(
            self.network(context).squeeze(-1)
        )


class RegionalReliabilityHeads(nn.Module):
    """Predict availability, stability, and usefulness per region.

    All regions share the same feature encoders and factor heads. A learned
    anatomical identity embedding informs the predictors which facial region
    is being evaluated without creating six independent classifiers.
    """

    def __init__(
        self,
        regional_feature_dim: int = 128,
        global_embedding_dim: int = 768,
        num_classes: int = 7,
        num_regions: int = 6,
        hidden_dim: int = 256,
        dropout: float = 0.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        if regional_feature_dim <= 0:
            raise ValueError(
                "regional_feature_dim must be positive."
            )

        if global_embedding_dim <= 0:
            raise ValueError(
                "global_embedding_dim must be positive."
            )

        if num_classes <= 1:
            raise ValueError(
                "num_classes must be greater than one."
            )

        if num_regions <= 0:
            raise ValueError(
                "num_regions must be positive."
            )

        if hidden_dim <= 0:
            raise ValueError(
                "hidden_dim must be positive."
            )

        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError(
                "dropout must lie in [0, 1)."
            )

        self.regional_feature_dim = int(
            regional_feature_dim
        )
        self.global_embedding_dim = int(
            global_embedding_dim
        )
        self.num_classes = int(num_classes)
        self.num_regions = int(num_regions)
        self.hidden_dim = int(hidden_dim)
        self.eps = float(eps)

        self.regional_encoder = nn.Sequential(
            nn.LayerNorm(self.regional_feature_dim),
            nn.Linear(
                self.regional_feature_dim,
                self.hidden_dim,
            ),
            nn.GELU(),
        )

        self.global_encoder = nn.Sequential(
            nn.LayerNorm(self.global_embedding_dim),
            nn.Linear(
                self.global_embedding_dim,
                self.hidden_dim,
            ),
            nn.GELU(),
        )

        self.probability_encoder = nn.Sequential(
            nn.LayerNorm(self.num_classes),
            nn.Linear(
                self.num_classes,
                self.hidden_dim,
            ),
            nn.GELU(),
        )

        self.region_embedding = nn.Parameter(
            torch.empty(
                1,
                self.num_regions,
                self.hidden_dim,
            )
        )

        self.context_normalization = nn.LayerNorm(
            self.hidden_dim
        )

        self.availability_head = _BinaryReliabilityHead(
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            dropout=dropout,
        )

        self.stability_head = _BinaryReliabilityHead(
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            dropout=dropout,
        )

        self.usefulness_head = _BinaryReliabilityHead(
            input_dim=2 * self.hidden_dim,
            hidden_dim=self.hidden_dim,
            dropout=dropout,
        )

        nn.init.trunc_normal_(
            self.region_embedding,
            std=0.02,
        )

    def forward(
        self,
        regional_features: Tensor,
        global_embedding: Tensor,
        region_probabilities: Tensor,
    ) -> ReliabilityHeadOutput:
        """Predict the three reliability factors.

        Args:
            regional_features:
                Regional pooled features [B, R, 128].
            global_embedding:
                Baseline global representation [B, 768].
            region_probabilities:
                Classifier-aligned regional distributions [B, R, K].
        """

        if regional_features.ndim != 3:
            raise ValueError(
                "Regional features must have shape [B, R, C], "
                f"but received {tuple(regional_features.shape)}."
            )

        if global_embedding.ndim != 2:
            raise ValueError(
                "Global embedding must have shape [B, E], "
                f"but received {tuple(global_embedding.shape)}."
            )

        if region_probabilities.ndim != 3:
            raise ValueError(
                "Region probabilities must have shape [B, R, K], "
                f"but received "
                f"{tuple(region_probabilities.shape)}."
            )

        batch_size, region_count, feature_dim = (
            regional_features.shape
        )

        if feature_dim != self.regional_feature_dim:
            raise ValueError(
                f"Expected regional feature dimension "
                f"{self.regional_feature_dim}, "
                f"but received {feature_dim}."
            )

        if region_count != self.num_regions:
            raise ValueError(
                f"Expected {self.num_regions} regions, "
                f"but received {region_count}."
            )

        if tuple(global_embedding.shape) != (
            batch_size,
            self.global_embedding_dim,
        ):
            raise ValueError(
                "Unexpected global embedding shape: "
                f"{tuple(global_embedding.shape)}."
            )

        if tuple(region_probabilities.shape) != (
            batch_size,
            self.num_regions,
            self.num_classes,
        ):
            raise ValueError(
                "Unexpected regional probability shape: "
                f"{tuple(region_probabilities.shape)}."
            )

        regional_context = self.regional_encoder(
            regional_features
        )

        global_context = self.global_encoder(
            global_embedding
        ).unsqueeze(1)

        shared_context = (
            regional_context
            + global_context
            + self.region_embedding
        )

        shared_context = self.context_normalization(
            shared_context
        )

        probability_context = self.probability_encoder(
            region_probabilities
        )

        availability = self.availability_head(
            shared_context
        )

        stability = self.stability_head(
            shared_context
        )

        usefulness_context = torch.cat(
            (
                shared_context,
                probability_context,
            ),
            dim=-1,
        )

        usefulness = self.usefulness_head(
            usefulness_context
        )

        reliability = multiplicative_reliability(
            availability=availability,
            stability=stability,
            usefulness=usefulness,
            eps=self.eps,
        )

        return ReliabilityHeadOutput(
            availability=availability,
            stability=stability,
            usefulness=usefulness,
            reliability=reliability,
            shared_context=shared_context,
        )
