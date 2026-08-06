"""Targeted regional corruptions for CRRF diagnostics.

The functions in this module operate on normalized image tensors and
landmark-conditioned regional masks. They are evaluation interventions,
not primary training augmentations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
from torch import Tensor
import torch.nn.functional as F


@dataclass(frozen=True)
class TargetedCorruptionOutput:
    """Output of one targeted regional intervention."""

    corrupted_images: Tensor
    degradation_field: Tensor
    selected_region_mask: Tensor
    target_regions: Tensor
    corruption_kind: str
    severity: Tensor


def _validate_inputs(
    images: Tensor,
    region_masks: Tensor,
) -> None:
    if images.ndim != 4:
        raise ValueError(
            "images must have shape [B, C, H, W]."
        )

    if region_masks.ndim != 4:
        raise ValueError(
            "region_masks must have shape [B, R, h, w]."
        )

    if images.shape[0] != region_masks.shape[0]:
        raise ValueError(
            "Image and mask batch sizes differ."
        )

    if region_masks.shape[1] < 2:
        raise ValueError(
            "At least two regions are required."
        )

    if not images.is_floating_point():
        raise TypeError(
            "images must be floating-point tensors."
        )

    if not region_masks.is_floating_point():
        raise TypeError(
            "region_masks must be floating-point tensors."
        )


def _normalize_targets(
    target_regions: Union[
        int,
        Sequence[int],
        Tensor,
    ],
    *,
    batch_size: int,
    num_regions: int,
    device: torch.device,
) -> Tensor:
    if isinstance(target_regions, int):
        targets = torch.full(
            (batch_size,),
            int(target_regions),
            dtype=torch.long,
            device=device,
        )
    else:
        targets = torch.as_tensor(
            target_regions,
            dtype=torch.long,
            device=device,
        )

        if targets.ndim == 0:
            targets = targets.repeat(
                batch_size
            )

    if targets.shape != (batch_size,):
        raise ValueError(
            "target_regions must be an integer or have shape [B]."
        )

    if bool((targets < 0).any()):
        raise ValueError(
            "target_regions contains a negative index."
        )

    if bool((targets >= num_regions).any()):
        raise ValueError(
            "target_regions contains an out-of-range index."
        )

    return targets


def _normalize_severity(
    severity: Union[float, Tensor],
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    value = torch.as_tensor(
        severity,
        dtype=dtype,
        device=device,
    )

    if value.ndim == 0:
        value = value.repeat(
            batch_size
        )

    if value.shape != (batch_size,):
        raise ValueError(
            "severity must be scalar or have shape [B]."
        )

    if bool((value < 0.0).any()):
        raise ValueError(
            "severity may not be negative."
        )

    if bool((value > 1.0).any()):
        raise ValueError(
            "severity may not exceed one."
        )

    return value


def _resize_region_masks(
    region_masks: Tensor,
    *,
    output_size: tuple[int, int],
) -> Tensor:
    resized = F.interpolate(
        region_masks,
        size=output_size,
        mode="bilinear",
        align_corners=False,
    )

    return resized.clamp(
        min=0.0,
        max=1.0,
    )


def _prepare_fill(
    fill_value: Union[
        float,
        Sequence[float],
        Tensor,
    ],
    *,
    images: Tensor,
) -> Tensor:
    fill = torch.as_tensor(
        fill_value,
        dtype=images.dtype,
        device=images.device,
    )

    if fill.numel() == 1:
        return fill.reshape(
            1,
            1,
            1,
            1,
        )

    if fill.numel() == images.shape[1]:
        return fill.reshape(
            1,
            images.shape[1],
            1,
            1,
        )

    raise ValueError(
        "fill_value must be scalar or contain one value per channel."
    )


def apply_targeted_corruption(
    images: Tensor,
    region_masks: Tensor,
    target_regions: Union[
        int,
        Sequence[int],
        Tensor,
    ],
    *,
    corruption_kind: str,
    severity: Union[float, Tensor] = 1.0,
    fill_value: Union[
        float,
        Sequence[float],
        Tensor,
    ] = 0.0,
    noise_std: float = 1.0,
    blur_kernel_size: int = 11,
    generator: Optional[
        torch.Generator
    ] = None,
) -> TargetedCorruptionOutput:
    """Apply corruption only inside selected anatomical regions.

    Parameters
    ----------
    images:
        Normalized input tensor with shape [B, C, H, W].
    region_masks:
        Soft regional field with shape [B, R, h, w].
    target_regions:
        One target region per sample or one shared region index.
    corruption_kind:
        One of ``occlusion``, ``noise`` or ``blur``.
    severity:
        Scalar or [B] tensor in [0, 1].
    """

    _validate_inputs(
        images,
        region_masks,
    )

    batch_size = images.shape[0]
    num_regions = region_masks.shape[1]

    targets = _normalize_targets(
        target_regions,
        batch_size=batch_size,
        num_regions=num_regions,
        device=images.device,
    )

    severity_tensor = _normalize_severity(
        severity,
        batch_size=batch_size,
        device=images.device,
        dtype=images.dtype,
    )

    resized_masks = _resize_region_masks(
        region_masks.to(
            device=images.device,
            dtype=images.dtype,
        ),
        output_size=(
            images.shape[-2],
            images.shape[-1],
        ),
    )

    batch_indices = torch.arange(
        batch_size,
        device=images.device,
    )

    selected_mask = resized_masks[
        batch_indices,
        targets,
    ].unsqueeze(1)

    degradation_field = (
        selected_mask
        * severity_tensor.reshape(
            batch_size,
            1,
            1,
            1,
        )
    ).clamp(
        min=0.0,
        max=1.0,
    )

    normalized_kind = (
        corruption_kind
        .strip()
        .lower()
    )

    if normalized_kind == "occlusion":
        candidate = _prepare_fill(
            fill_value,
            images=images,
        ).expand_as(images)

    elif normalized_kind == "noise":
        if noise_std < 0.0:
            raise ValueError(
                "noise_std may not be negative."
            )

        noise = torch.randn(
            images.shape,
            dtype=images.dtype,
            device=images.device,
            generator=generator,
        )

        candidate = (
            images
            + float(noise_std) * noise
        )

    elif normalized_kind == "blur":
        if blur_kernel_size <= 0:
            raise ValueError(
                "blur_kernel_size must be positive."
            )

        if blur_kernel_size % 2 == 0:
            raise ValueError(
                "blur_kernel_size must be odd."
            )

        padding = (
            blur_kernel_size // 2
        )

        candidate = F.avg_pool2d(
            images,
            kernel_size=blur_kernel_size,
            stride=1,
            padding=padding,
            count_include_pad=False,
        )

    else:
        raise ValueError(
            "corruption_kind must be one of: "
            "occlusion, noise, blur."
        )

    corrupted = (
        images
        * (1.0 - degradation_field)
        + candidate
        * degradation_field
    )

    return TargetedCorruptionOutput(
        corrupted_images=corrupted,
        degradation_field=(
            degradation_field
        ),
        selected_region_mask=(
            selected_mask
        ),
        target_regions=targets,
        corruption_kind=normalized_kind,
        severity=severity_tensor,
    )
