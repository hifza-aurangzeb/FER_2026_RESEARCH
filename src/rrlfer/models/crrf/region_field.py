"""Differentiable facial-region field and regional token extraction.

The default 68-point landmark groups are provisional until the semantic order
of the POSTER++ MobileFaceNet 136-dimensional output is independently verified.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn


REGION_NAMES: Tuple[str, ...] = (
    "left_upper",
    "right_upper",
    "mid_face",
    "mouth",
    "left_lower",
    "right_lower",
)


PROVISIONAL_68_REGION_GROUPS: Mapping[str, Tuple[int, ...]] = OrderedDict(
    [
        (
            "left_upper",
            tuple(range(22, 27)) + tuple(range(42, 48)),
        ),
        (
            "right_upper",
            tuple(range(17, 22)) + tuple(range(36, 42)),
        ),
        (
            "mid_face",
            tuple(range(27, 36)),
        ),
        (
            "mouth",
            tuple(range(48, 68)),
        ),
        (
            "left_lower",
            tuple(range(8, 17)) + (54, 55, 56, 57),
        ),
        (
            "right_lower",
            tuple(range(0, 9)) + (48, 58, 59),
        ),
    ]
)


FLIP_REGION_PERMUTATION: Tuple[int, ...] = (
    1,
    0,
    2,
    3,
    5,
    4,
)


@dataclass
class RegionFieldOutput:
    """Outputs of the landmark-conditioned regional field."""

    masks: Tensor
    raw_masks: Tensor
    coverage: Tensor
    region_names: Tuple[str, ...]


@dataclass
class RegionalTokenOutput:
    """Outputs of masked regional pooling and token projection."""

    regional_features: Tensor
    regional_tokens: Tensor
    mask_mass: Tensor


def apply_region_permutation(
    tensor: Tensor,
    permutation: Union[Sequence[int], Tensor] = (
        FLIP_REGION_PERMUTATION
    ),
) -> Tensor:
    """Permute the region dimension at tensor index 1.

    ``permutation`` may be:

    - one shared permutation with shape ``[R]``;
    - one permutation per sample with shape ``[B, R]``.
    """

    if tensor.ndim < 2:
        raise ValueError(
            "Expected a tensor with a region dimension at index 1, "
            f"but received shape {tuple(tensor.shape)}."
        )

    batch_size = tensor.shape[0]
    region_count = tensor.shape[1]

    index = torch.as_tensor(
        permutation,
        dtype=torch.long,
        device=tensor.device,
    )

    if index.ndim == 1:
        if index.shape[0] != region_count:
            raise ValueError(
                "Region count and permutation length differ: "
                f"{region_count} versus {index.shape[0]}."
            )

        expected = torch.arange(
            region_count,
            device=tensor.device,
        )

        if not torch.equal(
            torch.sort(index).values,
            expected,
        ):
            raise ValueError(
                "Shared region permutation is not a valid "
                f"permutation of [0, {region_count - 1}]."
            )

        return tensor.index_select(1, index)

    if index.ndim == 2:
        expected_shape = (
            batch_size,
            region_count,
        )

        if tuple(index.shape) != expected_shape:
            raise ValueError(
                "Batched permutation must have shape "
                f"{expected_shape}, but received "
                f"{tuple(index.shape)}."
            )

        expected = torch.arange(
            region_count,
            device=tensor.device,
        ).view(1, region_count).expand(
            batch_size,
            region_count,
        )

        sorted_rows = torch.sort(
            index,
            dim=1,
        ).values

        if not torch.equal(
            sorted_rows,
            expected,
        ):
            raise ValueError(
                "At least one batched region permutation is invalid."
            )

        gather_shape = [
            batch_size,
            region_count,
        ] + [1] * (tensor.ndim - 2)

        expanded_shape = list(tensor.shape)

        gather_index = index.view(
            *gather_shape
        ).expand(
            *expanded_shape
        )

        return torch.gather(
            tensor,
            dim=1,
            index=gather_index,
        )

    raise ValueError(
        "Region permutation must have shape [R] or [B, R], "
        f"but received {tuple(index.shape)}."
    )


class LandmarkConditionedRegionField(nn.Module):
    """Construct a differentiable soft anatomical partition.

    Landmarks must have shape ``[B, L, 2]`` and use normalized ``(x, y)``
    coordinates in the range ``[0, 1]``.

    Output masks have shape ``[B, R, H, W]``.
    """

    def __init__(
        self,
        region_landmark_groups: Optional[
            Mapping[str, Sequence[int]]
        ] = None,
        sigma: Sequence[float] = (
            0.105,
            0.105,
            0.120,
            0.115,
            0.145,
            0.145,
        ),
        num_landmarks: int = 68,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        groups = (
            PROVISIONAL_68_REGION_GROUPS
            if region_landmark_groups is None
            else region_landmark_groups
        )

        if len(groups) != len(REGION_NAMES):
            raise ValueError(
                f"Expected {len(REGION_NAMES)} regions, "
                f"but received {len(groups)}."
            )

        group_names = tuple(groups.keys())

        if group_names != REGION_NAMES:
            raise ValueError(
                "Region names and ordering must be exactly "
                f"{REGION_NAMES}, but received {group_names}."
            )

        if len(sigma) != len(REGION_NAMES):
            raise ValueError(
                f"Expected {len(REGION_NAMES)} sigma values, "
                f"but received {len(sigma)}."
            )

        self.region_names = REGION_NAMES
        self.num_regions = len(REGION_NAMES)
        self.num_landmarks = int(num_landmarks)
        self.eps = float(eps)

        parsed_groups = []

        for region_name, indices in groups.items():
            parsed_indices = tuple(int(index) for index in indices)

            if not parsed_indices:
                raise ValueError(
                    f"Region {region_name!r} has no landmark indices."
                )

            for index in parsed_indices:
                if index < 0 or index >= self.num_landmarks:
                    raise ValueError(
                        f"Landmark index {index} in region "
                        f"{region_name!r} is outside "
                        f"[0, {self.num_landmarks - 1}]."
                    )

            parsed_groups.append(parsed_indices)

        self.region_landmark_groups = tuple(parsed_groups)

        sigma_tensor = torch.as_tensor(
            sigma,
            dtype=torch.float32,
        )

        if bool(torch.any(sigma_tensor <= 0)):
            raise ValueError(
                "All Gaussian bandwidth values must be positive."
            )

        self.register_buffer(
            "sigma",
            sigma_tensor,
            persistent=True,
        )

    @staticmethod
    def _coordinate_grid(
        height: int,
        width: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Return an ``[H, W, 2]`` normalized xy-coordinate grid."""

        y_coordinates = torch.linspace(
            0.0,
            1.0,
            steps=height,
            device=device,
            dtype=dtype,
        )

        x_coordinates = torch.linspace(
            0.0,
            1.0,
            steps=width,
            device=device,
            dtype=dtype,
        )

        grid_y, grid_x = torch.meshgrid(
            y_coordinates,
            x_coordinates,
            indexing="ij",
        )

        return torch.stack(
            (grid_x, grid_y),
            dim=-1,
        )

    def forward(
        self,
        landmarks: Tensor,
        spatial_size: Tuple[int, int],
        face_support: Optional[Tensor] = None,
    ) -> RegionFieldOutput:
        """Create soft region masks for the requested feature-map size."""

        if landmarks.ndim != 3:
            raise ValueError(
                "Landmarks must have shape [B, L, 2], "
                f"but received {tuple(landmarks.shape)}."
            )

        batch_size, landmark_count, coordinate_count = landmarks.shape

        if landmark_count != self.num_landmarks:
            raise ValueError(
                f"Expected {self.num_landmarks} landmarks, "
                f"but received {landmark_count}."
            )

        if coordinate_count != 2:
            raise ValueError(
                "The final landmark dimension must contain x and y, "
                f"but received {coordinate_count} coordinates."
            )

        if not bool(torch.isfinite(landmarks).all()):
            raise ValueError(
                "Landmarks contain NaN or infinite values."
            )

        height = int(spatial_size[0])
        width = int(spatial_size[1])

        if height <= 0 or width <= 0:
            raise ValueError(
                f"Invalid spatial size {(height, width)}."
            )

        grid = self._coordinate_grid(
            height,
            width,
            device=landmarks.device,
            dtype=landmarks.dtype,
        )

        sigma = self.sigma.to(
            device=landmarks.device,
            dtype=landmarks.dtype,
        )

        raw_region_masks = []

        for region_index, landmark_indices in enumerate(
            self.region_landmark_groups
        ):
            index_tensor = torch.as_tensor(
                landmark_indices,
                dtype=torch.long,
                device=landmarks.device,
            )

            region_landmarks = landmarks.index_select(
                1,
                index_tensor,
            )

            offsets = (
                grid.view(1, 1, height, width, 2)
                - region_landmarks[:, :, None, None, :]
            )

            squared_distance = offsets.square().sum(dim=-1)

            variance = sigma[region_index].square()

            gaussian_support = torch.exp(
                -squared_distance / (2.0 * variance)
            )

            raw_region_mask = gaussian_support.sum(dim=1)
            raw_region_masks.append(raw_region_mask)

        raw_masks = torch.stack(
            raw_region_masks,
            dim=1,
        )

        denominator = raw_masks.sum(
            dim=1,
            keepdim=True,
        ).clamp_min(self.eps)

        partition = raw_masks / denominator

        if face_support is None:
            support = torch.ones(
                batch_size,
                1,
                height,
                width,
                device=landmarks.device,
                dtype=landmarks.dtype,
            )
        else:
            if face_support.ndim == 3:
                face_support = face_support.unsqueeze(1)

            expected_shape = (
                batch_size,
                1,
                height,
                width,
            )

            if tuple(face_support.shape) != expected_shape:
                raise ValueError(
                    "Face support must have shape "
                    f"{expected_shape}, but received "
                    f"{tuple(face_support.shape)}."
                )

            support = face_support.to(
                device=landmarks.device,
                dtype=landmarks.dtype,
            ).clamp(0.0, 1.0)

        masks = partition * support

        coverage = masks.mean(
            dim=(-2, -1),
        )

        return RegionFieldOutput(
            masks=masks,
            raw_masks=raw_masks,
            coverage=coverage,
            region_names=self.region_names,
        )


class RegionalTokenExtractor(nn.Module):
    """Pool regional evidence and project it into classifier space."""

    def __init__(
        self,
        in_channels: int = 128,
        embed_dim: int = 768,
        num_regions: int = 6,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        if in_channels <= 0:
            raise ValueError(
                "in_channels must be positive."
            )

        if embed_dim <= 0:
            raise ValueError(
                "embed_dim must be positive."
            )

        if num_regions <= 0:
            raise ValueError(
                "num_regions must be positive."
            )

        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.num_regions = int(num_regions)
        self.eps = float(eps)

        self.projection = nn.Linear(
            self.in_channels,
            self.embed_dim,
        )

        self.region_embedding = nn.Parameter(
            torch.empty(
                1,
                self.num_regions,
                self.embed_dim,
            )
        )

        self.normalization = nn.LayerNorm(
            self.embed_dim
        )

        nn.init.trunc_normal_(
            self.region_embedding,
            std=0.02,
        )

    def forward(
        self,
        feature_map: Tensor,
        region_masks: Tensor,
    ) -> RegionalTokenOutput:
        """Extract one evidence token for each facial region."""

        if feature_map.ndim != 4:
            raise ValueError(
                "Feature map must have shape [B, C, H, W], "
                f"but received {tuple(feature_map.shape)}."
            )

        if region_masks.ndim != 4:
            raise ValueError(
                "Region masks must have shape [B, R, H, W], "
                f"but received {tuple(region_masks.shape)}."
            )

        batch_size, channels, height, width = feature_map.shape

        (
            mask_batch_size,
            region_count,
            mask_height,
            mask_width,
        ) = region_masks.shape

        if channels != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} feature channels, "
                f"but received {channels}."
            )

        if batch_size != mask_batch_size:
            raise ValueError(
                "Feature and mask batch sizes differ: "
                f"{batch_size} versus {mask_batch_size}."
            )

        if region_count != self.num_regions:
            raise ValueError(
                f"Expected {self.num_regions} regions, "
                f"but received {region_count}."
            )

        if (height, width) != (mask_height, mask_width):
            raise ValueError(
                "Feature and mask spatial sizes differ: "
                f"{(height, width)} versus "
                f"{(mask_height, mask_width)}."
            )

        masks = region_masks.to(
            device=feature_map.device,
            dtype=feature_map.dtype,
        )

        mask_mass = masks.sum(
            dim=(-2, -1),
        ).clamp_min(self.eps)

        regional_features = torch.einsum(
            "brhw,bchw->brc",
            masks,
            feature_map,
        )

        regional_features = (
            regional_features
            / mask_mass.unsqueeze(-1)
        )

        regional_tokens = self.projection(
            regional_features
        )

        regional_tokens = (
            regional_tokens
            + self.region_embedding
        )

        regional_tokens = self.normalization(
            regional_tokens
        )

        return RegionalTokenOutput(
            regional_features=regional_features,
            regional_tokens=regional_tokens,
            mask_mass=mask_mass,
        )
