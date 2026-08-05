"""Two-view augmentation and degradation tracking for CRRF.

The transform produces:

- a student image;
- an EMA-teacher image;
- valid-support fields;
- controlled regional-degradation fields;
- exact relative left-right region correspondence.

All geometric correspondence currently reduces to horizontal-flip
permutation. Crop and affine support tracking can be added later without
changing the output contract.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor
from torchvision.transforms import functional as TF

from rrlfer.models.crrf.region_field import (
    FLIP_REGION_PERMUTATION,
)


ImageInput = Union[Image.Image, Tensor]


class CRRFView(NamedTuple):
    """One augmented CRRF view."""

    image: Tensor
    valid_support: Tensor
    degradation_field: Tensor
    horizontal_flip: Tensor


class CRRFTwoViewOutput(NamedTuple):
    """Paired student and teacher views."""

    student: CRRFView
    teacher: CRRFView
    teacher_region_permutation: Tensor


@dataclass(frozen=True)
class CRRFViewPolicy:
    """Augmentation policy for one view."""

    horizontal_flip_probability: float = 0.5

    brightness_jitter: float = 0.15
    contrast_jitter: float = 0.15
    saturation_jitter: float = 0.10

    erase_probability: float = 0.0
    erase_scale: Tuple[float, float] = (0.04, 0.20)
    erase_aspect_ratio: Tuple[float, float] = (0.5, 2.0)
    erase_severity: float = 1.0

    blur_probability: float = 0.0
    blur_scale: Tuple[float, float] = (0.05, 0.25)
    blur_aspect_ratio: Tuple[float, float] = (0.5, 2.0)
    blur_severity: float = 0.5
    blur_sigma: Tuple[float, float] = (0.8, 2.0)

    def __post_init__(self) -> None:
        probability_names = (
            "horizontal_flip_probability",
            "erase_probability",
            "blur_probability",
        )

        for name in probability_names:
            value = float(getattr(self, name))

            if value < 0.0 or value > 1.0:
                raise ValueError(
                    f"{name} must lie in [0, 1]."
                )

        jitter_names = (
            "brightness_jitter",
            "contrast_jitter",
            "saturation_jitter",
        )

        for name in jitter_names:
            if float(getattr(self, name)) < 0.0:
                raise ValueError(
                    f"{name} must be non-negative."
                )

        for name in (
            "erase_severity",
            "blur_severity",
        ):
            value = float(getattr(self, name))

            if value < 0.0 or value > 1.0:
                raise ValueError(
                    f"{name} must lie in [0, 1]."
                )


def _random_uniform(
    minimum: float,
    maximum: float,
    generator: Optional[torch.Generator],
) -> float:
    if maximum < minimum:
        raise ValueError(
            f"Invalid range [{minimum}, {maximum}]."
        )

    sample = torch.rand(
        (),
        generator=generator,
    ).item()

    return float(
        minimum + (maximum - minimum) * sample
    )


def _random_event(
    probability: float,
    generator: Optional[torch.Generator],
) -> bool:
    return bool(
        torch.rand(
            (),
            generator=generator,
        ).item()
        < probability
    )


def _to_float_tensor(image: ImageInput) -> Tensor:
    """Convert an input image to float CHW in [0, 1]."""

    if isinstance(image, Image.Image):
        tensor = TF.pil_to_tensor(
            image.convert("RGB")
        ).float().div(255.0)

    elif isinstance(image, Tensor):
        if image.ndim != 3:
            raise ValueError(
                "Tensor image must have shape [C, H, W]."
            )

        if image.shape[0] not in (1, 3):
            raise ValueError(
                "Tensor image must contain one or three channels."
            )

        if image.dtype == torch.uint8:
            tensor = image.float().div(255.0)
        else:
            tensor = image.float().clone()

            minimum = float(tensor.min())
            maximum = float(tensor.max())

            if minimum < 0.0 or maximum > 1.0:
                raise ValueError(
                    "Floating-point image tensors must already lie "
                    f"in [0, 1]. Observed [{minimum}, {maximum}]."
                )
    else:
        raise TypeError(
            "Image must be a PIL image or torch tensor."
        )

    if tensor.shape[0] == 1:
        tensor = tensor.expand(
            3,
            tensor.shape[1],
            tensor.shape[2],
        ).clone()

    return tensor


def _sample_rectangle(
    height: int,
    width: int,
    scale: Sequence[float],
    aspect_ratio: Sequence[float],
    generator: Optional[torch.Generator],
) -> Tuple[int, int, int, int]:
    """Sample a valid rectangular region."""

    minimum_scale, maximum_scale = map(float, scale)
    minimum_ratio, maximum_ratio = map(
        float,
        aspect_ratio,
    )

    if not (
        0.0 < minimum_scale <= maximum_scale <= 1.0
    ):
        raise ValueError(
            "Rectangle scale must satisfy "
            "0 < minimum <= maximum <= 1."
        )

    if not (
        0.0 < minimum_ratio <= maximum_ratio
    ):
        raise ValueError(
            "Aspect-ratio limits must be positive."
        )

    image_area = float(height * width)

    for _ in range(20):
        target_area = image_area * _random_uniform(
            minimum_scale,
            maximum_scale,
            generator,
        )

        log_ratio = _random_uniform(
            math.log(minimum_ratio),
            math.log(maximum_ratio),
            generator,
        )

        ratio = math.exp(log_ratio)

        rectangle_height = int(
            round(math.sqrt(target_area / ratio))
        )

        rectangle_width = int(
            round(math.sqrt(target_area * ratio))
        )

        if (
            rectangle_height <= 0
            or rectangle_width <= 0
            or rectangle_height > height
            or rectangle_width > width
        ):
            continue

        top_limit = height - rectangle_height
        left_limit = width - rectangle_width

        top = int(
            torch.randint(
                0,
                top_limit + 1,
                (),
                generator=generator,
            ).item()
        )

        left = int(
            torch.randint(
                0,
                left_limit + 1,
                (),
                generator=generator,
            ).item()
        )

        return (
            top,
            left,
            rectangle_height,
            rectangle_width,
        )

    fallback_height = max(
        1,
        int(round(height * math.sqrt(minimum_scale))),
    )

    fallback_width = max(
        1,
        int(round(width * math.sqrt(minimum_scale))),
    )

    top = max(0, (height - fallback_height) // 2)
    left = max(0, (width - fallback_width) // 2)

    return (
        top,
        left,
        min(fallback_height, height),
        min(fallback_width, width),
    )


def _apply_photometric_jitter(
    image: Tensor,
    policy: CRRFViewPolicy,
    generator: Optional[torch.Generator],
) -> Tensor:
    """Apply label-preserving global photometric perturbation."""

    brightness = _random_uniform(
        max(0.0, 1.0 - policy.brightness_jitter),
        1.0 + policy.brightness_jitter,
        generator,
    )

    contrast = _random_uniform(
        max(0.0, 1.0 - policy.contrast_jitter),
        1.0 + policy.contrast_jitter,
        generator,
    )

    saturation = _random_uniform(
        max(0.0, 1.0 - policy.saturation_jitter),
        1.0 + policy.saturation_jitter,
        generator,
    )

    image = TF.adjust_brightness(
        image,
        brightness,
    )

    image = TF.adjust_contrast(
        image,
        contrast,
    )

    image = TF.adjust_saturation(
        image,
        saturation,
    )

    return image.clamp(0.0, 1.0)


def _apply_erasing(
    image: Tensor,
    degradation: Tensor,
    policy: CRRFViewPolicy,
    generator: Optional[torch.Generator],
) -> Tuple[Tensor, Tensor]:
    if not _random_event(
        policy.erase_probability,
        generator,
    ):
        return image, degradation

    _, height, width = image.shape

    top, left, rectangle_height, rectangle_width = (
        _sample_rectangle(
            height,
            width,
            policy.erase_scale,
            policy.erase_aspect_ratio,
            generator,
        )
    )

    image = image.clone()
    degradation = degradation.clone()

    fill = image.mean(
        dim=(-2, -1),
        keepdim=True,
    )

    image[
        :,
        top : top + rectangle_height,
        left : left + rectangle_width,
    ] = fill

    degradation[
        :,
        top : top + rectangle_height,
        left : left + rectangle_width,
    ] = torch.maximum(
        degradation[
            :,
            top : top + rectangle_height,
            left : left + rectangle_width,
        ],
        torch.full_like(
            degradation[
                :,
                top : top + rectangle_height,
                left : left + rectangle_width,
            ],
            float(policy.erase_severity),
        ),
    )

    return image, degradation


def _apply_local_blur(
    image: Tensor,
    degradation: Tensor,
    policy: CRRFViewPolicy,
    generator: Optional[torch.Generator],
) -> Tuple[Tensor, Tensor]:
    if not _random_event(
        policy.blur_probability,
        generator,
    ):
        return image, degradation

    _, height, width = image.shape

    top, left, rectangle_height, rectangle_width = (
        _sample_rectangle(
            height,
            width,
            policy.blur_scale,
            policy.blur_aspect_ratio,
            generator,
        )
    )

    sigma = _random_uniform(
        float(policy.blur_sigma[0]),
        float(policy.blur_sigma[1]),
        generator,
    )

    minimum_dimension = min(height, width)

    kernel_size = max(
        3,
        int(round(minimum_dimension * 0.10)),
    )

    if kernel_size % 2 == 0:
        kernel_size += 1

    maximum_kernel = (
        minimum_dimension
        if minimum_dimension % 2 == 1
        else minimum_dimension - 1
    )

    kernel_size = min(
        kernel_size,
        maximum_kernel,
    )

    kernel_size = max(
        kernel_size,
        3,
    )

    blurred = TF.gaussian_blur(
        image,
        kernel_size=[kernel_size, kernel_size],
        sigma=[sigma, sigma],
    )

    region_mask = torch.zeros_like(
        degradation
    )

    region_mask[
        :,
        top : top + rectangle_height,
        left : left + rectangle_width,
    ] = 1.0

    image = (
        image * (1.0 - region_mask)
        + blurred * region_mask
    )

    degradation = torch.maximum(
        degradation,
        region_mask * float(policy.blur_severity),
    )

    return image, degradation


def _resize_field(
    field: Tensor,
    field_size: Tuple[int, int],
) -> Tensor:
    return F.interpolate(
        field.unsqueeze(0),
        size=field_size,
        mode="area",
    ).squeeze(0)


class CRRFTwoViewTransform:
    """Generate paired CRRF views and their supervision fields."""

    def __init__(
        self,
        *,
        image_size: Tuple[int, int] = (224, 224),
        field_size: Tuple[int, int] = (14, 14),
        student_policy: Optional[
            CRRFViewPolicy
        ] = None,
        teacher_policy: Optional[
            CRRFViewPolicy
        ] = None,
        normalization_mean: Optional[
            Sequence[float]
        ] = None,
        normalization_std: Optional[
            Sequence[float]
        ] = None,
    ) -> None:
        self.image_size = tuple(
            int(value)
            for value in image_size
        )

        self.field_size = tuple(
            int(value)
            for value in field_size
        )

        self.student_policy = (
            CRRFViewPolicy(
                erase_probability=0.50,
                blur_probability=0.25,
            )
            if student_policy is None
            else student_policy
        )

        self.teacher_policy = (
            CRRFViewPolicy(
                erase_probability=0.10,
                blur_probability=0.10,
                brightness_jitter=0.08,
                contrast_jitter=0.08,
                saturation_jitter=0.05,
            )
            if teacher_policy is None
            else teacher_policy
        )

        if (
            normalization_mean is None
            and normalization_std is None
        ):
            self.normalization_mean = None
            self.normalization_std = None

        elif (
            normalization_mean is None
            or normalization_std is None
        ):
            raise ValueError(
                "Normalization mean and standard deviation "
                "must be supplied together."
            )

        else:
            if (
                len(normalization_mean) != 3
                or len(normalization_std) != 3
            ):
                raise ValueError(
                    "Normalization requires three mean and "
                    "three standard-deviation values."
                )

            self.normalization_mean = tuple(
                float(value)
                for value in normalization_mean
            )

            self.normalization_std = tuple(
                float(value)
                for value in normalization_std
            )

    def _normalize(self, image: Tensor) -> Tensor:
        if self.normalization_mean is None:
            return image

        return TF.normalize(
            image,
            mean=self.normalization_mean,
            std=self.normalization_std,
        )

    def _make_view(
        self,
        base_image: Tensor,
        policy: CRRFViewPolicy,
        generator: Optional[torch.Generator],
    ) -> CRRFView:
        image = base_image.clone()

        image = TF.resize(
            image,
            size=list(self.image_size),
            interpolation=TF.InterpolationMode.BILINEAR,
            antialias=True,
        )

        _, height, width = image.shape

        valid_support = torch.ones(
            1,
            height,
            width,
            dtype=image.dtype,
            device=image.device,
        )

        degradation = torch.zeros_like(
            valid_support
        )

        horizontal_flip = _random_event(
            policy.horizontal_flip_probability,
            generator,
        )

        if horizontal_flip:
            image = torch.flip(
                image,
                dims=(-1,),
            )

            valid_support = torch.flip(
                valid_support,
                dims=(-1,),
            )

            degradation = torch.flip(
                degradation,
                dims=(-1,),
            )

        image = _apply_photometric_jitter(
            image,
            policy,
            generator,
        )

        image, degradation = _apply_erasing(
            image,
            degradation,
            policy,
            generator,
        )

        image, degradation = _apply_local_blur(
            image,
            degradation,
            policy,
            generator,
        )

        valid_support = _resize_field(
            valid_support,
            self.field_size,
        ).clamp(0.0, 1.0)

        degradation = _resize_field(
            degradation,
            self.field_size,
        ).clamp(0.0, 1.0)

        image = self._normalize(image)

        return CRRFView(
            image=image,
            valid_support=valid_support,
            degradation_field=degradation,
            horizontal_flip=torch.tensor(
                horizontal_flip,
                dtype=torch.bool,
            ),
        )

    def __call__(
        self,
        image: ImageInput,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> CRRFTwoViewOutput:
        base_image = _to_float_tensor(image)

        student = self._make_view(
            base_image,
            self.student_policy,
            generator,
        )

        teacher = self._make_view(
            base_image,
            self.teacher_policy,
            generator,
        )

        relative_flip = bool(
            student.horizontal_flip.item()
            != teacher.horizontal_flip.item()
        )

        if relative_flip:
            permutation = torch.tensor(
                FLIP_REGION_PERMUTATION,
                dtype=torch.long,
            )
        else:
            permutation = torch.arange(
                6,
                dtype=torch.long,
            )

        return CRRFTwoViewOutput(
            student=student,
            teacher=teacher,
            teacher_region_permutation=permutation,
        )
