"""Metrics for targeted regional reliability diagnostics."""

from __future__ import annotations

from typing import Any, Dict

import torch
from torch import Tensor

from sklearn.metrics import (
    roc_auc_score,
)


def compute_targeted_reliability_metrics(
    clean_reliability: Tensor,
    corrupted_reliability: Tensor,
    target_regions: Tensor,
    *,
    epsilon: float = 1e-8,
) -> Dict[str, Any]:
    """Evaluate whether reliability drops in the targeted region.

    Parameters
    ----------
    clean_reliability:
        Reliability tensor [B, R] for clean images.
    corrupted_reliability:
        Reliability tensor [B, R] after targeted intervention.
    target_regions:
        Integer tensor [B] identifying the corrupted region.
    """

    if clean_reliability.ndim != 2:
        raise ValueError(
            "clean_reliability must have shape [B, R]."
        )

    if (
        corrupted_reliability.shape
        != clean_reliability.shape
    ):
        raise ValueError(
            "Clean and corrupted reliability shapes differ."
        )

    batch_size, num_regions = (
        clean_reliability.shape
    )

    targets = torch.as_tensor(
        target_regions,
        dtype=torch.long,
        device=clean_reliability.device,
    )

    if targets.shape != (batch_size,):
        raise ValueError(
            "target_regions must have shape [B]."
        )

    if bool((targets < 0).any()):
        raise ValueError(
            "Negative target-region index."
        )

    if bool((targets >= num_regions).any()):
        raise ValueError(
            "Out-of-range target-region index."
        )

    clean = (
        clean_reliability
        .detach()
        .float()
    )

    corrupted = (
        corrupted_reliability
        .detach()
        .float()
    )

    signed_drop = (
        clean - corrupted
    )

    absolute_shift = (
        clean - corrupted
    ).abs()

    relative_drop = (
        signed_drop
        / clean.clamp_min(epsilon)
    )

    batch_indices = torch.arange(
        batch_size,
        device=clean.device,
    )

    affected_drop = signed_drop[
        batch_indices,
        targets,
    ]

    affected_relative_drop = (
        relative_drop[
            batch_indices,
            targets,
        ]
    )

    affected_absolute_shift = (
        absolute_shift[
            batch_indices,
            targets,
        ]
    )

    affected_mask = torch.zeros(
        batch_size,
        num_regions,
        dtype=torch.bool,
        device=clean.device,
    )

    affected_mask[
        batch_indices,
        targets,
    ] = True

    unaffected_mask = ~affected_mask

    unaffected_drop = signed_drop[
        unaffected_mask
    ]

    unaffected_absolute_shift = (
        absolute_shift[
            unaffected_mask
        ]
    )

    target_top1_accuracy = float(
        signed_drop.argmax(dim=1)
        .eq(targets)
        .float()
        .mean()
        .item()
    )

    labels = (
        affected_mask
        .reshape(-1)
        .cpu()
        .numpy()
        .astype(int)
    )

    drop_scores = (
        signed_drop
        .reshape(-1)
        .cpu()
        .numpy()
    )

    relative_scores = (
        relative_drop
        .reshape(-1)
        .cpu()
        .numpy()
    )

    drop_auroc = float(
        roc_auc_score(
            labels,
            drop_scores,
        )
    )

    relative_drop_auroc = float(
        roc_auc_score(
            labels,
            relative_scores,
        )
    )

    affected_drop_mean = float(
        affected_drop.mean().item()
    )

    unaffected_abs_shift_mean = float(
        unaffected_absolute_shift
        .mean()
        .item()
    )

    specificity_gap = float(
        affected_drop_mean
        - unaffected_abs_shift_mean
    )

    specificity_ratio = float(
        affected_drop_mean
        / (
            unaffected_abs_shift_mean
            + epsilon
        )
    )

    return {
        "batch_size": batch_size,
        "num_regions": num_regions,
        "affected_drop_mean": (
            affected_drop_mean
        ),
        "affected_drop_std": float(
            affected_drop.std(
                unbiased=False
            ).item()
        ),
        "affected_relative_drop_mean": float(
            affected_relative_drop
            .mean()
            .item()
        ),
        "affected_absolute_shift_mean": float(
            affected_absolute_shift
            .mean()
            .item()
        ),
        "unaffected_signed_drop_mean": float(
            unaffected_drop
            .mean()
            .item()
        ),
        "unaffected_absolute_shift_mean": (
            unaffected_abs_shift_mean
        ),
        "specificity_gap": specificity_gap,
        "specificity_ratio": (
            specificity_ratio
        ),
        "target_top1_accuracy": (
            target_top1_accuracy
        ),
        "drop_auroc": drop_auroc,
        "relative_drop_auroc": (
            relative_drop_auroc
        ),
        "per_region_clean_mean": [
            float(value)
            for value in clean.mean(
                dim=0
            ).cpu().tolist()
        ],
        "per_region_corrupted_mean": [
            float(value)
            for value in corrupted.mean(
                dim=0
            ).cpu().tolist()
        ],
        "per_region_drop_mean": [
            float(value)
            for value in signed_drop.mean(
                dim=0
            ).cpu().tolist()
        ],
    }
