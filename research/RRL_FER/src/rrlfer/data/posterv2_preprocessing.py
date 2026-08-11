"""Versioned POSTER++ preprocessing contracts for RRL-FER.

The primary RRL-P student view exactly follows the frozen POSTER++
training transform:

RGB input
-> Resize((224, 224))
-> RandomHorizontalFlip(p=0.5)
-> ToTensor()
-> ImageNet Normalize
-> dataset-specific RandomErasing in normalized space

The EMA-teacher view follows the frozen evaluation transform:

RGB input
-> Resize((224, 224))
-> ToTensor()
-> ImageNet Normalize

The student Random Erasing rectangle is also converted into the exact
CRRF degradation field at the regional field resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor
import torch.nn.functional as F
import torchvision
from torchvision import transforms
from torchvision.transforms import functional as TF

from .crrf_views import (
    CRRFView,
    CRRFTwoViewOutput,
)


PREPROCESSING_VERSION = "posterv2_locked_preprocessing_v1"

EXPECTED_TORCHVISION_PREFIX = "0.16.2"

IMAGENET_MEAN: Tuple[float, float, float] = (
    0.485,
    0.456,
    0.406,
)

IMAGENET_STD: Tuple[float, float, float] = (
    0.229,
    0.224,
    0.225,
)

IDENTITY_REGION_PERMUTATION: Tuple[int, ...] = (
    0,
    1,
    2,
    3,
    4,
    5,
)

FLIP_REGION_PERMUTATION: Tuple[int, ...] = (
    1,
    0,
    2,
    3,
    5,
    4,
)


@dataclass(frozen=True)
class PosterV2PreprocessingSpec:
    """Frozen preprocessing parameters for one protocol."""

    protocol_key: str
    preprocessing_version: str
    image_size: Tuple[int, int]
    horizontal_flip_probability: float
    normalization_mean: Tuple[float, float, float]
    normalization_std: Tuple[float, float, float]
    erasing_probability: float
    erasing_scale: Tuple[float, float]
    erasing_ratio: Tuple[float, float]
    erasing_value: float
    erasing_inplace: bool


def _specification(
    protocol_key: str,
    *,
    erasing_probability: float,
    erasing_scale: Tuple[float, float],
) -> PosterV2PreprocessingSpec:
    return PosterV2PreprocessingSpec(
        protocol_key=protocol_key,
        preprocessing_version=PREPROCESSING_VERSION,
        image_size=(224, 224),
        horizontal_flip_probability=0.5,
        normalization_mean=IMAGENET_MEAN,
        normalization_std=IMAGENET_STD,
        erasing_probability=erasing_probability,
        erasing_scale=erasing_scale,
        erasing_ratio=(0.3, 3.3),
        erasing_value=0.0,
        erasing_inplace=False,
    )


POSTERV2_PREPROCESSING_SPECS: Dict[
    str,
    PosterV2PreprocessingSpec,
] = {
    "affectnet7": _specification(
        "affectnet7",
        erasing_probability=1.0,
        erasing_scale=(0.05, 0.05),
    ),
    "affectnet8": _specification(
        "affectnet8",
        erasing_probability=1.0,
        erasing_scale=(0.05, 0.05),
    ),
    "rafdb": _specification(
        "rafdb",
        erasing_probability=0.5,
        erasing_scale=(0.02, 0.10),
    ),
    "fer2013": _specification(
        "fer2013",
        erasing_probability=0.5,
        erasing_scale=(0.02, 0.10),
    ),
    "expw_v2": _specification(
        "expw_v2",
        erasing_probability=0.5,
        erasing_scale=(0.02, 0.10),
    ),
}

_PROTOCOL_ALIASES = {
    "affectnet_7": "affectnet7",
    "affectnet-7": "affectnet7",
    "affectnet_8": "affectnet8",
    "affectnet-8": "affectnet8",
    "raf-db": "rafdb",
    "raf_db": "rafdb",
    "expw": "expw_v2",
}


def validate_posterv2_preprocessing_runtime() -> None:
    """Fail loudly if torchvision defaults no longer match the lock."""

    if not torchvision.__version__.startswith(
        EXPECTED_TORCHVISION_PREFIX
    ):
        raise RuntimeError(
            "The frozen POSTER++ preprocessing contract was audited "
            f"under torchvision {EXPECTED_TORCHVISION_PREFIX}, but "
            f"the active version is {torchvision.__version__}."
        )

    resize = transforms.Resize((224, 224))

    interpolation_name = (
        resize.interpolation.name
        if hasattr(resize.interpolation, "name")
        else str(resize.interpolation)
    )

    if interpolation_name != "BILINEAR":
        raise RuntimeError(
            "Unexpected Resize interpolation default: "
            f"{interpolation_name}."
        )

    if getattr(resize, "antialias", None) != "warn":
        raise RuntimeError(
            "Unexpected torchvision 0.16.2 Resize antialias "
            f"default: {getattr(resize, 'antialias', None)!r}."
        )


def get_posterv2_preprocessing_spec(
    protocol_key: str,
) -> PosterV2PreprocessingSpec:
    """Resolve one locked dataset-specific preprocessing contract."""

    normalized = protocol_key.strip().lower()
    normalized = _PROTOCOL_ALIASES.get(
        normalized,
        normalized,
    )

    if normalized not in POSTERV2_PREPROCESSING_SPECS:
        available = ", ".join(
            sorted(POSTERV2_PREPROCESSING_SPECS)
        )

        raise KeyError(
            f"Unknown POSTER++ preprocessing protocol "
            f"{protocol_key!r}. Available: {available}"
        )

    return POSTERV2_PREPROCESSING_SPECS[normalized]


def build_posterv2_train_transform(
    protocol_key: str,
) -> transforms.Compose:
    """Build the exact frozen POSTER++ training transform."""

    validate_posterv2_preprocessing_runtime()

    specification = get_posterv2_preprocessing_spec(
        protocol_key
    )

    return transforms.Compose(
        [
            transforms.Resize(
                specification.image_size
            ),
            transforms.RandomHorizontalFlip(
                p=(
                    specification
                    .horizontal_flip_probability
                )
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=specification.normalization_mean,
                std=specification.normalization_std,
            ),
            transforms.RandomErasing(
                p=specification.erasing_probability,
                scale=specification.erasing_scale,
                ratio=specification.erasing_ratio,
                value=specification.erasing_value,
                inplace=specification.erasing_inplace,
            ),
        ]
    )


def build_posterv2_eval_transform(
    protocol_key: str,
) -> transforms.Compose:
    """Build the exact frozen POSTER++ evaluation transform."""

    validate_posterv2_preprocessing_runtime()

    specification = get_posterv2_preprocessing_spec(
        protocol_key
    )

    return transforms.Compose(
        [
            transforms.Resize(
                specification.image_size
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=specification.normalization_mean,
                std=specification.normalization_std,
            ),
        ]
    )


def _random_scalar(
    *,
    generator: Optional[torch.Generator],
) -> float:
    return float(
        torch.rand(
            1,
            generator=generator,
        ).item()
    )


def _sample_random_erasing_rectangle(
    image: Tensor,
    *,
    scale: Tuple[float, float],
    ratio: Tuple[float, float],
    generator: Optional[torch.Generator],
) -> Optional[Tuple[int, int, int, int]]:
    """Mirror torchvision 0.16.2 RandomErasing.get_params."""

    if image.ndim != 3:
        raise ValueError(
            "Tracked Random Erasing expects a CHW tensor, "
            f"but received {tuple(image.shape)}."
        )

    image_height = int(image.shape[-2])
    image_width = int(image.shape[-1])
    area = image_height * image_width

    log_ratio = torch.log(
        torch.tensor(
            ratio,
            dtype=torch.float32,
        )
    )

    for _ in range(10):
        erase_area = area * float(
            torch.empty(1).uniform_(
                scale[0],
                scale[1],
                generator=generator,
            ).item()
        )

        aspect_ratio = float(
            torch.exp(
                torch.empty(1).uniform_(
                    float(log_ratio[0]),
                    float(log_ratio[1]),
                    generator=generator,
                )
            ).item()
        )

        erase_height = int(
            round(
                math.sqrt(
                    erase_area * aspect_ratio
                )
            )
        )

        erase_width = int(
            round(
                math.sqrt(
                    erase_area / aspect_ratio
                )
            )
        )

        if (
            erase_height < image_height
            and erase_width < image_width
        ):
            top = int(
                torch.randint(
                    0,
                    image_height - erase_height + 1,
                    size=(1,),
                    generator=generator,
                ).item()
            )

            left = int(
                torch.randint(
                    0,
                    image_width - erase_width + 1,
                    size=(1,),
                    generator=generator,
                ).item()
            )

            return (
                top,
                left,
                erase_height,
                erase_width,
            )

    # This matches torchvision's failed-attempt behavior:
    # return the original image unchanged.
    return None


class PosterV2CRRFPairTransform:
    """Baseline-matched student plus clean EMA-teacher view."""

    def __init__(
        self,
        protocol_key: str,
        *,
        field_size: Tuple[int, int] = (14, 14),
    ) -> None:
        validate_posterv2_preprocessing_runtime()

        if (
            len(field_size) != 2
            or field_size[0] <= 0
            or field_size[1] <= 0
        ):
            raise ValueError(
                "field_size must contain two positive values."
            )

        self.specification = (
            get_posterv2_preprocessing_spec(
                protocol_key
            )
        )

        self.field_size = (
            int(field_size[0]),
            int(field_size[1]),
        )

        # Resize is intentionally instantiated without explicit
        # interpolation or antialias arguments to mirror the frozen
        # torchvision 0.16.2 source contract.
        self.resize = transforms.Resize(
            self.specification.image_size
        )

        self.to_tensor = transforms.ToTensor()

        self.normalize = transforms.Normalize(
            mean=(
                self.specification
                .normalization_mean
            ),
            std=(
                self.specification
                .normalization_std
            ),
        )

    def _student_view(
        self,
        image,
        *,
        generator: Optional[torch.Generator],
    ) -> CRRFView:
        resized = self.resize(image)

        horizontal_flip = (
            _random_scalar(generator=generator)
            < self.specification
            .horizontal_flip_probability
        )

        if horizontal_flip:
            resized = TF.hflip(resized)

        tensor = self.to_tensor(resized)
        tensor = self.normalize(tensor)

        image_height = int(tensor.shape[-2])
        image_width = int(tensor.shape[-1])

        high_resolution_degradation = torch.zeros(
            1,
            image_height,
            image_width,
            dtype=tensor.dtype,
            device=tensor.device,
        )

        apply_erasing = (
            _random_scalar(generator=generator)
            < self.specification
            .erasing_probability
        )

        if apply_erasing:
            rectangle = (
                _sample_random_erasing_rectangle(
                    tensor,
                    scale=(
                        self.specification
                        .erasing_scale
                    ),
                    ratio=(
                        self.specification
                        .erasing_ratio
                    ),
                    generator=generator,
                )
            )

            if rectangle is not None:
                (
                    top,
                    left,
                    erase_height,
                    erase_width,
                ) = rectangle

                tensor = TF.erase(
                    tensor,
                    top,
                    left,
                    erase_height,
                    erase_width,
                    self.specification.erasing_value,
                    inplace=(
                        self.specification
                        .erasing_inplace
                    ),
                )

                high_resolution_degradation[
                    :,
                    top : top + erase_height,
                    left : left + erase_width,
                ] = 1.0

        degradation_field = F.interpolate(
            high_resolution_degradation.unsqueeze(0),
            size=self.field_size,
            mode="area",
        ).squeeze(0)

        valid_support = torch.ones(
            1,
            self.field_size[0],
            self.field_size[1],
            dtype=tensor.dtype,
            device=tensor.device,
        )

        return CRRFView(
            image=tensor,
            valid_support=valid_support,
            degradation_field=degradation_field,
            horizontal_flip=horizontal_flip,
        )

    def _teacher_view(self, image) -> CRRFView:
        # Exact frozen evaluation transform: no flip and no erasing.
        tensor = self.to_tensor(
            self.resize(image)
        )

        tensor = self.normalize(tensor)

        valid_support = torch.ones(
            1,
            self.field_size[0],
            self.field_size[1],
            dtype=tensor.dtype,
            device=tensor.device,
        )

        degradation_field = torch.zeros_like(
            valid_support
        )

        return CRRFView(
            image=tensor,
            valid_support=valid_support,
            degradation_field=degradation_field,
            horizontal_flip=False,
        )

    def __call__(
        self,
        image,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> CRRFTwoViewOutput:
        student = self._student_view(
            image,
            generator=generator,
        )

        teacher = self._teacher_view(image)

        relative_flip = (
            bool(student.horizontal_flip)
            != bool(teacher.horizontal_flip)
        )

        permutation = (
            FLIP_REGION_PERMUTATION
            if relative_flip
            else IDENTITY_REGION_PERMUTATION
        )

        return CRRFTwoViewOutput(
            student=student,
            teacher=teacher,
            teacher_region_permutation=torch.tensor(
                permutation,
                dtype=torch.long,
            ),
        )


def build_posterv2_crrf_pair_transform(
    protocol_key: str,
    *,
    field_size: Tuple[int, int] = (14, 14),
) -> PosterV2CRRFPairTransform:
    """Build the primary baseline-matched CRRF paired transform."""

    return PosterV2CRRFPairTransform(
        protocol_key,
        field_size=field_size,
    )
