"""Unified Phase 4B-F mechanistic diagnostics for RRL-P."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch import Tensor
import torch.nn.functional as F
from scipy.stats import spearmanr

from rrlfer.data.loader_factory import (
    build_locked_dataloaders,
)
from rrlfer.diagnostics import (
    apply_targeted_corruption,
    compute_targeted_reliability_metrics,
)
from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)
from rrlfer.training.recipes import (
    get_frozen_training_recipe,
)


REGION_NAMES = (
    "left_upper",
    "right_upper",
    "mid_face",
    "mouth",
    "left_lower",
    "right_lower",
)

FLIP_PERMUTATION = torch.tensor(
    [1, 0, 2, 3, 5, 4],
    dtype=torch.long,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="rafdb",
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--severities",
        nargs="+",
        type=float,
        default=[0.35, 0.65, 1.0],
    )

    parser.add_argument(
        "--corruptions",
        nargs="+",
        default=[
            "occlusion",
            "blur",
            "noise",
        ],
    )

    parser.add_argument(
        "--noise-std",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--blur-kernel-size",
        type=int,
        default=11,
    )

    parser.add_argument(
        "--usefulness-temperature",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--profile-warmup",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--profile-iterations",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--diagnostic-stage",
        choices=(
            "smoke",
            "pilot",
            "final",
        ),
        default="smoke",
    )

    return parser.parse_args()


def iter_tensors(
    value: Any,
    *,
    path: str = "",
    seen: Optional[set[int]] = None,
) -> Iterable[Tuple[str, Tensor]]:
    if seen is None:
        seen = set()

    if torch.is_tensor(value):
        yield path or "<root>", value
        return

    identifier = id(value)

    if identifier in seen:
        return

    seen.add(identifier)

    if isinstance(value, Mapping):
        for key, child in value.items():
            child_path = (
                str(key)
                if not path
                else f"{path}.{key}"
            )

            yield from iter_tensors(
                child,
                path=child_path,
                seen=seen,
            )

        return

    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            child_path = (
                f"[{index}]"
                if not path
                else f"{path}[{index}]"
            )

            yield from iter_tensors(
                child,
                path=child_path,
                seen=seen,
            )

        return

    if is_dataclass(value):
        for field in fields(value):
            child_path = (
                field.name
                if not path
                else f"{path}.{field.name}"
            )

            yield from iter_tensors(
                getattr(value, field.name),
                path=child_path,
                seen=seen,
            )

        return

    if hasattr(value, "__dict__"):
        for key, child in vars(value).items():
            child_path = (
                str(key)
                if not path
                else f"{path}.{key}"
            )

            yield from iter_tensors(
                child,
                path=child_path,
                seen=seen,
            )


def is_state_dict(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and bool(value)
        and all(
            isinstance(key, str)
            for key in value
        )
        and all(
            torch.is_tensor(item)
            for item in value.values()
        )
    )


def find_state_dicts(
    value: Any,
    *,
    path: str = "<root>",
    depth: int = 0,
) -> List[Tuple[str, Mapping[str, Tensor]]]:
    results: List[
        Tuple[str, Mapping[str, Tensor]]
    ] = []

    if is_state_dict(value):
        results.append(
            (
                path,
                value,
            )
        )

        return results

    if depth >= 4:
        return results

    if not isinstance(value, Mapping):
        return results

    for key, child in value.items():
        child_path = (
            str(key)
            if path == "<root>"
            else f"{path}.{key}"
        )

        results.extend(
            find_state_dicts(
                child,
                path=child_path,
                depth=depth + 1,
            )
        )

    return results


def state_variants(
    state: Mapping[str, Tensor],
) -> Iterable[
    Tuple[str, Dict[str, Tensor]]
]:
    raw = dict(state)

    yield "raw", raw

    for prefix in (
        "module.",
        "model.",
        "student.",
        "student_model.",
    ):
        if raw and all(
            key.startswith(prefix)
            for key in raw
        ):
            yield (
                f"strip:{prefix}",
                {
                    key[len(prefix):]: value
                    for key, value
                    in raw.items()
                },
            )


def load_checkpoint_strict(
    model: torch.nn.Module,
    checkpoint_path: Path,
) -> Dict[str, Any]:
    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    expected_keys = set(
        model.state_dict().keys()
    )

    matches = []

    for path, state in find_state_dicts(
        payload
    ):
        for variant_name, variant in (
            state_variants(state)
        ):
            if (
                set(variant.keys())
                == expected_keys
            ):
                penalty = 0
                lowered = path.lower()

                if (
                    "teacher" in lowered
                    or "ema" in lowered
                ):
                    penalty += 100

                if (
                    "model" in lowered
                    or "student" in lowered
                ):
                    penalty -= 10

                matches.append(
                    (
                        penalty,
                        path,
                        variant_name,
                        variant,
                    )
                )

    if not matches:
        raise RuntimeError(
            "No strict student-model state "
            "match was found in checkpoint."
        )

    matches.sort(
        key=lambda item: (
            item[0],
            item[1],
            item[2],
        )
    )

    (
        _,
        selected_path,
        selected_variant,
        selected_state,
    ) = matches[0]

    model.load_state_dict(
        selected_state,
        strict=True,
    )

    return {
        "checkpoint": str(
            checkpoint_path
        ),
        "state_path": selected_path,
        "state_variant": (
            selected_variant
        ),
        "top_level_keys": (
            sorted(payload.keys())
            if isinstance(
                payload,
                Mapping,
            )
            else []
        ),
    }


def safe_spearman(
    first: Tensor,
    second: Tensor,
) -> Dict[str, Optional[float]]:
    x = (
        first.detach()
        .float()
        .reshape(-1)
        .cpu()
    )

    y = (
        second.detach()
        .float()
        .reshape(-1)
        .cpu()
    )

    valid = (
        torch.isfinite(x)
        & torch.isfinite(y)
    )

    x = x[valid]
    y = y[valid]

    if x.numel() < 3:
        return {
            "count": int(
                x.numel()
            ),
            "rho": None,
            "p_value": None,
        }

    if (
        float(
            x.std(
                unbiased=False
            ).item()
        )
        == 0.0
    ):
        return {
            "count": int(
                x.numel()
            ),
            "rho": None,
            "p_value": None,
        }

    if (
        float(
            y.std(
                unbiased=False
            ).item()
        )
        == 0.0
    ):
        return {
            "count": int(
                x.numel()
            ),
            "rho": None,
            "p_value": None,
        }

    result = spearmanr(
        x.numpy(),
        y.numpy(),
    )

    rho = float(
        result.statistic
    )

    p_value = float(
        result.pvalue
    )

    return {
        "count": int(
            x.numel()
        ),
        "rho": (
            rho
            if math.isfinite(rho)
            else None
        ),
        "p_value": (
            p_value
            if math.isfinite(
                p_value
            )
            else None
        ),
    }


def js_divergence(
    first: Tensor,
    second: Tensor,
) -> Tensor:
    epsilon = 1e-8

    p = first.clamp_min(
        epsilon
    )

    q = second.clamp_min(
        epsilon
    )

    midpoint = 0.5 * (
        p + q
    )

    return (
        0.5
        * (
            p
            * (
                p.log()
                - midpoint.log()
            )
        ).sum(dim=-1)
        + 0.5
        * (
            q
            * (
                q.log()
                - midpoint.log()
            )
        ).sum(dim=-1)
    )


def tensor_statistics(
    value: Tensor,
) -> Dict[str, float]:
    tensor = (
        value.detach()
        .float()
    )

    return {
        "minimum": float(
            tensor.min().item()
        ),
        "maximum": float(
            tensor.max().item()
        ),
        "mean": float(
            tensor.mean().item()
        ),
        "std": float(
            tensor.std(
                unbiased=False
            ).item()
        ),
    }


def factor_map(
    output: Any,
) -> Dict[str, Tensor]:
    factors = (
        output
        .crrf
        .reliability_factors
    )

    return {
        "availability": (
            factors.availability
        ),
        "stability": (
            factors.stability
        ),
        "usefulness": (
            factors.usefulness
        ),
        "reliability": (
            factors.reliability
        ),
    }


def find_normalized_landmark_tensor(
    hook_payload: Any,
    *,
    batch_size: int,
) -> Tuple[
    Optional[str],
    Optional[Tensor],
]:
    """Find the exact normalized landmarks used by RegionField.

    The MobileFaceNet branch may expose a raw [B, 136] tensor.
    That tensor must not be passed directly to RRL-P because
    RegionField requires the decoded and normalized [B, 68, 2]
    coordinates produced by the native model pathway.

    This function searches the captured RegionField inputs and
    accepts only the exact normalized runtime contract.
    """

    if hook_payload is None:
        return None, None

    candidates = []

    for tensor_path, tensor in iter_tensors(
        hook_payload
    ):
        if tuple(tensor.shape) != (
            batch_size,
            68,
            2,
        ):
            continue

        lowered = tensor_path.lower()

        priority = (
            0
            if "landmark" in lowered
            else 1
        )

        candidates.append(
            (
                priority,
                tensor_path,
                tensor,
            )
        )

    if not candidates:
        return None, None

    candidates.sort(
        key=lambda item: (
            item[0],
            item[1],
        )
    )

    _, selected_path, selected = (
        candidates[0]
    )

    return (
        selected_path,
        selected.detach().clone(),
    )


def count_parameters(
    module: torch.nn.Module,
) -> int:
    seen = set()
    total = 0

    for parameter in (
        module.parameters()
    ):
        identifier = id(
            parameter
        )

        if identifier in seen:
            continue

        seen.add(identifier)
        total += parameter.numel()

    return total


def profile_model(
    model: torch.nn.Module,
    images: Tensor,
    support: Tensor,
    landmarks: Optional[Tensor],
    *,
    enable_crrf: bool,
    warmup: int,
    iterations: int,
) -> Dict[str, float]:
    kwargs: Dict[str, Any] = {
        "face_support": support,
        "enable_crrf": enable_crrf,
        "detach_reliability_for_fusion": True,
    }

    if landmarks is not None:
        kwargs[
            "landmarks"
        ] = landmarks

    for _ in range(warmup):
        with torch.inference_mode():
            model(
                images,
                **kwargs,
            )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = torch.cuda.Event(
        enable_timing=True
    )

    end = torch.cuda.Event(
        enable_timing=True
    )

    start.record()

    for _ in range(
        iterations
    ):
        with torch.inference_mode():
            model(
                images,
                **kwargs,
            )

    end.record()
    torch.cuda.synchronize()

    elapsed = float(
        start.elapsed_time(end)
    )

    return {
        "iterations": iterations,
        "batch_size": int(
            images.shape[0]
        ),
        "batch_latency_ms": (
            elapsed / iterations
        ),
        "sample_latency_ms": (
            elapsed
            / iterations
            / images.shape[0]
        ),
        "peak_memory_bytes": int(
            torch.cuda
            .max_memory_allocated()
        ),
    }


def main() -> None:
    args = parse_arguments()

    scientific_status = {
        "smoke": (
            "SMOKE_ONLY_NOT_FOR_CLAIMS"
        ),
        "pilot": (
            "CONTROLLED_PILOT_NOT_FINAL"
        ),
        "final": (
            "FINAL_DIAGNOSTIC"
        ),
    }[args.diagnostic_stage]

    guardrails = {
        "smoke": [
            (
                "The supplied checkpoint is an "
                "engineering diagnostic checkpoint."
            ),
            (
                "Scientific AUROC and correlation "
                "thresholds are not enforced."
            ),
        ],
        "pilot": [
            (
                "This is a controlled single-seed pilot."
            ),
            (
                "Results guide architecture decisions but "
                "are not final publication claims."
            ),
            (
                "Final claims require seeds 42, 43 and 44."
            ),
        ],
        "final": [
            (
                "Final interpretation requires aggregation "
                "across all locked seeds and datasets."
            ),
        ],
    }[args.diagnostic_stage]

    torch.manual_seed(
        args.seed
    )

    torch.cuda.manual_seed_all(
        args.seed
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        args.device
    )

    recipe = (
        get_frozen_training_recipe(
            args.dataset
        )
    )

    loaders = (
        build_locked_dataloaders(
            recipe=recipe,
            seed=args.seed,
            batch_size=(
                args.batch_size
            ),
            workers=args.workers,
            pin_memory=True,
        )
    )

    model, metadata = (
        build_locked_rrl_poster(
            num_classes=(
                recipe.num_classes
            ),
            device=device,
            crrf_enabled=True,
        )
    )

    checkpoint_metadata = (
        load_checkpoint_strict(
            model,
            args.checkpoint,
        )
    )

    model.eval()

    structural = {
        "finite": True,
        "geometry_lock_available": False,
        "geometry_lock_path": None,
        "geometry_logit_error": None,
        "geometry_mask_error": None,
        "geometry_reliability_error": None,
        "factor_bounds_violation": 0.0,
        "multiplicative_error": 0.0,
        "probability_sum_error": 0.0,
        "mask_partition_error": 0.0,
        "adjacency_symmetry_error": 0.0,
        "adjacency_diagonal_error": 0.0,
        "laplacian_row_sum_error": 0.0,
        "system_min_eigenvalue": float(
            "inf"
        ),
        "diffusion_residual": 0.0,
        "disabled_identity_error": 0.0,
        "zero_reliability_identity_error": 0.0,
        "zero_fusion_identity_error": 0.0,
    }

    clean_factor_values = (
        defaultdict(list)
    )

    anti_values = (
        defaultdict(list)
    )

    stability_prediction = []
    stability_target = []
    stability_cosine = []
    stability_js = []

    usefulness_prediction = []
    usefulness_drop = []
    usefulness_target = []

    corruption_store = defaultdict(
        lambda: {
            "clean": [],
            "corrupted": [],
            "targets": [],
        }
    )

    profile_batch = None
    processed_samples = 0
    processed_batches = 0

    for batch_index, batch in enumerate(
        loaders.evaluation_loader
    ):
        if (
            batch_index
            >= args.max_batches
        ):
            break

        print(
            f"[BATCH {batch_index + 1}/"
            f"{args.max_batches}] start",
            flush=True,
        )

        images = (
            batch
            .views
            .teacher
            .image
            .to(
                device,
                non_blocking=True,
            )
        )

        support = (
            batch
            .views
            .teacher
            .valid_support
            .to(
                device,
                non_blocking=True,
            )
        )

        captured = {}

        def region_field_pre_hook(
            module,
            inputs,
            kwargs,
        ):
            del module

            captured[
                "region_field_inputs"
            ] = {
                "args": inputs,
                "kwargs": kwargs,
            }

        handle = (
            model
            .reasoner
            .region_field
            .register_forward_pre_hook(
                region_field_pre_hook,
                with_kwargs=True,
            )
        )

        try:
            with torch.inference_mode():
                automatic = model(
                    images,
                    face_support=support,
                    enable_crrf=True,
                    detach_reliability_for_fusion=True,
                )
        finally:
            handle.remove()

        (
            landmark_path,
            landmarks,
        ) = find_normalized_landmark_tensor(
            captured.get(
                "region_field_inputs"
            ),
            batch_size=(
                images.shape[0]
            ),
        )

        if landmarks is None:
            raise RuntimeError(
                "The automatic RRL-P forward completed, but "
                "the RegionField pre-hook did not expose the "
                "required normalized landmark tensor with "
                "shape [B, 68, 2]."
            )

        print(
            f"[BATCH {batch_index + 1}] "
            f"geometry={landmark_path} "
            f"shape={tuple(landmarks.shape)}",
            flush=True,
        )

        locked_landmarks = None
        clean = automatic

        if landmarks is not None:
            with torch.inference_mode():
                explicit = model(
                    images,
                    landmarks=landmarks,
                    face_support=support,
                    enable_crrf=True,
                    detach_reliability_for_fusion=True,
                )

            geometry_logit_error = float(
                (
                    automatic.logits
                    - explicit.logits
                )
                .abs()
                .max()
                .item()
            )

            geometry_mask_error = float(
                (
                    automatic
                    .crrf
                    .region_field
                    .masks
                    - explicit
                    .crrf
                    .region_field
                    .masks
                )
                .abs()
                .max()
                .item()
            )

            geometry_reliability_error = float(
                (
                    automatic
                    .crrf
                    .effective_reliability
                    - explicit
                    .crrf
                    .effective_reliability
                )
                .abs()
                .max()
                .item()
            )

            if batch_index == 0:
                structural[
                    "geometry_lock_path"
                ] = landmark_path

                structural[
                    "geometry_logit_error"
                ] = (
                    geometry_logit_error
                )

                structural[
                    "geometry_mask_error"
                ] = (
                    geometry_mask_error
                )

                structural[
                    "geometry_reliability_error"
                ] = (
                    geometry_reliability_error
                )

            if max(
                geometry_logit_error,
                geometry_mask_error,
                geometry_reliability_error,
            ) <= 1e-5:
                structural[
                    "geometry_lock_available"
                ] = True

                locked_landmarks = (
                    landmarks
                )

                clean = explicit

        if profile_batch is None:
            profile_batch = (
                images[
                    : min(
                        4,
                        images.shape[0],
                    )
                ],
                support[
                    : min(
                        4,
                        support.shape[0],
                    )
                ],
                (
                    locked_landmarks[
                        : min(
                            4,
                            locked_landmarks
                            .shape[0],
                        )
                    ]
                    if locked_landmarks
                    is not None
                    else None
                ),
            )

        for _, tensor in iter_tensors(
            clean
        ):
            if (
                tensor
                .is_floating_point()
                and not bool(
                    torch
                    .isfinite(tensor)
                    .all()
                    .item()
                )
            ):
                structural[
                    "finite"
                ] = False

        factors = factor_map(
            clean
        )

        availability = (
            factors[
                "availability"
            ]
        )

        stability = (
            factors[
                "stability"
            ]
        )

        usefulness = (
            factors[
                "usefulness"
            ]
        )

        reliability = (
            factors[
                "reliability"
            ]
        )

        for name, value in (
            factors.items()
        ):
            clean_factor_values[
                name
            ].append(
                value
                .detach()
                .cpu()
            )

            violation = torch.maximum(
                (-value)
                .clamp_min(0.0)
                .max(),
                (
                    value - 1.0
                )
                .clamp_min(0.0)
                .max(),
            )

            structural[
                "factor_bounds_violation"
            ] = max(
                structural[
                    "factor_bounds_violation"
                ],
                float(
                    violation.item()
                ),
            )

        structural[
            "multiplicative_error"
        ] = max(
            structural[
                "multiplicative_error"
            ],
            float(
                (
                    reliability
                    - availability
                    * stability
                    * usefulness
                )
                .abs()
                .max()
                .item()
            ),
        )

        structural[
            "probability_sum_error"
        ] = max(
            structural[
                "probability_sum_error"
            ],
            float(
                (
                    clean
                    .probabilities
                    .sum(dim=1)
                    - 1.0
                )
                .abs()
                .max()
                .item()
            ),
        )

        masks = (
            clean
            .crrf
            .region_field
            .masks
        )

        mask_sum = masks.sum(
            dim=1
        )

        valid_mask = (
            mask_sum > 1e-6
        )

        mask_error = float(
            (
                mask_sum[
                    valid_mask
                ]
                - 1.0
            )
            .abs()
            .max()
            .item()
        )

        structural[
            "mask_partition_error"
        ] = max(
            structural[
                "mask_partition_error"
            ],
            mask_error,
        )

        diffusion = (
            clean
            .crrf
            .diffusion
        )

        adjacency = (
            diffusion.adjacency
        )

        laplacian = (
            diffusion.laplacian
        )

        system = (
            diffusion.system_matrix
        )

        refined = (
            diffusion.refined_tokens
        )

        original = (
            clean
            .crrf
            .regional_tokens
            .regional_tokens
        )

        structural[
            "adjacency_symmetry_error"
        ] = max(
            structural[
                "adjacency_symmetry_error"
            ],
            float(
                (
                    adjacency
                    - adjacency
                    .transpose(
                        -1,
                        -2,
                    )
                )
                .abs()
                .max()
                .item()
            ),
        )

        structural[
            "adjacency_diagonal_error"
        ] = max(
            structural[
                "adjacency_diagonal_error"
            ],
            float(
                adjacency
                .diagonal(
                    dim1=-2,
                    dim2=-1,
                )
                .abs()
                .max()
                .item()
            ),
        )

        structural[
            "laplacian_row_sum_error"
        ] = max(
            structural[
                "laplacian_row_sum_error"
            ],
            float(
                laplacian
                .sum(dim=-1)
                .abs()
                .max()
                .item()
            ),
        )

        structural[
            "system_min_eigenvalue"
        ] = min(
            structural[
                "system_min_eigenvalue"
            ],
            float(
                torch
                .linalg
                .eigvalsh(
                    system.float()
                )
                .min()
                .item()
            ),
        )

        residual = (
            torch.matmul(
                system.float(),
                refined.float(),
            )
            - original.float()
        )

        relative_residual = (
            residual.norm()
            / original
            .float()
            .norm()
            .clamp_min(1e-8)
        )

        structural[
            "diffusion_residual"
        ] = max(
            structural[
                "diffusion_residual"
            ],
            float(
                relative_residual
                .item()
            ),
        )

        common_kwargs = {
            "face_support": support,
            "detach_reliability_for_fusion": True,
        }

        if (
            locked_landmarks
            is not None
        ):
            common_kwargs[
                "landmarks"
            ] = locked_landmarks

        with torch.inference_mode():
            disabled = model(
                images,
                enable_crrf=False,
                **common_kwargs,
            )

            zero_reliability = model(
                images,
                enable_crrf=True,
                reliability_override=(
                    torch.zeros_like(
                        reliability
                    )
                ),
                **common_kwargs,
            )

            zero_fusion = model(
                images,
                enable_crrf=True,
                fusion_multiplier=0.0,
                **common_kwargs,
            )

        baseline_logits = (
            clean.baseline_logits
        )

        structural[
            "disabled_identity_error"
        ] = max(
            structural[
                "disabled_identity_error"
            ],
            float(
                (
                    disabled.logits
                    - baseline_logits
                )
                .abs()
                .max()
                .item()
            ),
        )

        structural[
            "zero_reliability_identity_error"
        ] = max(
            structural[
                "zero_reliability_identity_error"
            ],
            float(
                (
                    zero_reliability
                    .logits
                    - baseline_logits
                )
                .abs()
                .max()
                .item()
            ),
        )

        structural[
            "zero_fusion_identity_error"
        ] = max(
            structural[
                "zero_fusion_identity_error"
            ],
            float(
                (
                    zero_fusion.logits
                    - baseline_logits
                )
                .abs()
                .max()
                .item()
            ),
        )

        regional_probabilities = (
            clean
            .crrf
            .region_probabilities
        )

        regional_entropy = -(
            regional_probabilities
            .clamp_min(1e-8)
            * regional_probabilities
            .clamp_min(1e-8)
            .log()
        ).sum(dim=-1)

        anti_values[
            "reliability"
        ].append(
            reliability
            .detach()
            .cpu()
        )

        anti_values[
            "feature_norm"
        ].append(
            clean
            .crrf
            .regional_tokens
            .regional_features
            .norm(dim=-1)
            .detach()
            .cpu()
        )

        anti_values[
            "regional_confidence"
        ].append(
            regional_probabilities
            .max(dim=-1)
            .values
            .detach()
            .cpu()
        )

        anti_values[
            "regional_entropy"
        ].append(
            regional_entropy
            .detach()
            .cpu()
        )

        anti_values[
            "mask_coverage"
        ].append(
            clean
            .crrf
            .region_field
            .coverage
            .detach()
            .cpu()
        )

        flipped_images = torch.flip(
            images,
            dims=(-1,),
        )

        flipped_support = torch.flip(
            support,
            dims=(-1,),
        )

        with torch.inference_mode():
            flipped = model(
                flipped_images,
                face_support=(
                    flipped_support
                ),
                enable_crrf=True,
                detach_reliability_for_fusion=True,
            )

        permutation = (
            FLIP_PERMUTATION
            .to(device)
        )

        aligned_tokens = (
            flipped
            .crrf
            .regional_tokens
            .regional_tokens[
                :,
                permutation,
            ]
        )

        aligned_probabilities = (
            flipped
            .crrf
            .region_probabilities[
                :,
                permutation,
            ]
        )

        cosine_discrepancy = (
            1.0
            - F.cosine_similarity(
                clean
                .crrf
                .regional_tokens
                .regional_tokens,
                aligned_tokens,
                dim=-1,
            )
        )

        normalized_js = (
            js_divergence(
                regional_probabilities,
                aligned_probabilities,
            )
            / math.log(2.0)
        )

        empirical_stability = (
            torch.exp(
                -cosine_discrepancy
                - normalized_js
            )
        )

        stability_prediction.append(
            stability
            .detach()
            .cpu()
        )

        stability_target.append(
            empirical_stability
            .detach()
            .cpu()
        )

        stability_cosine.append(
            cosine_discrepancy
            .detach()
            .cpu()
        )

        stability_js.append(
            normalized_js
            .detach()
            .cpu()
        )

        predicted_class = (
            clean
            .probabilities
            .argmax(dim=1)
        )

        sample_indices = torch.arange(
            images.shape[0],
            device=device,
        )

        full_probability = (
            clean.probabilities[
                sample_indices,
                predicted_class,
            ]
        )

        region_drops = []

        for region_index in range(
            len(REGION_NAMES)
        ):
            override = (
                clean
                .crrf
                .effective_reliability
                .detach()
                .clone()
            )

            override[
                :,
                region_index,
            ] = 0.0

            with torch.inference_mode():
                removed = model(
                    images,
                    enable_crrf=True,
                    reliability_override=(
                        override
                    ),
                    **common_kwargs,
                )

            removed_probability = (
                removed.probabilities[
                    sample_indices,
                    predicted_class,
                ]
            )

            region_drops.append(
                (
                    full_probability
                    - removed_probability
                )
                .clamp_min(0.0)
            )

        drop_tensor = torch.stack(
            region_drops,
            dim=1,
        )

        usefulness_supervision = (
            1.0
            - torch.exp(
                -drop_tensor
                / args
                .usefulness_temperature
            )
        )

        usefulness_prediction.append(
            usefulness
            .detach()
            .cpu()
        )

        usefulness_drop.append(
            drop_tensor
            .detach()
            .cpu()
        )

        usefulness_target.append(
            usefulness_supervision
            .detach()
            .cpu()
        )

        for corruption_kind in (
            args.corruptions
        ):
            print(
                f"[BATCH {batch_index + 1}] "
                f"corruption={corruption_kind}",
                flush=True,
            )

            for severity in (
                args.severities
            ):
                for region_index in range(
                    len(REGION_NAMES)
                ):
                    generator = (
                        torch.Generator(
                            device=device
                        )
                    )

                    generator.manual_seed(
                        args.seed
                        + batch_index
                        * 100000
                        + region_index
                        * 1000
                        + int(
                            severity
                            * 100
                        )
                        + sum(
                            ord(character)
                            for character
                            in corruption_kind
                        )
                    )

                    corruption = (
                        apply_targeted_corruption(
                            images,
                            masks,
                            target_regions=(
                                region_index
                            ),
                            corruption_kind=(
                                corruption_kind
                            ),
                            severity=severity,
                            fill_value=0.0,
                            noise_std=(
                                args.noise_std
                            ),
                            blur_kernel_size=(
                                args
                                .blur_kernel_size
                            ),
                            generator=generator,
                        )
                    )

                    corrupted_kwargs = {
                        "face_support": (
                            support
                        ),
                        "enable_crrf": True,
                        "detach_reliability_for_fusion": True,
                    }

                    if (
                        locked_landmarks
                        is not None
                    ):
                        corrupted_kwargs[
                            "landmarks"
                        ] = (
                            locked_landmarks
                        )

                    with torch.inference_mode():
                        corrupted = model(
                            corruption
                            .corrupted_images,
                            **corrupted_kwargs,
                        )

                    corrupted_factors = (
                        factor_map(
                            corrupted
                        )
                    )

                    target_tensor = (
                        torch.full(
                            (
                                images
                                .shape[0],
                            ),
                            region_index,
                            dtype=torch.long,
                        )
                    )

                    for factor_name in (
                        factors
                    ):
                        key = (
                            corruption_kind,
                            float(severity),
                            factor_name,
                        )

                        corruption_store[
                            key
                        ]["clean"].append(
                            factors[
                                factor_name
                            ]
                            .detach()
                            .cpu()
                        )

                        corruption_store[
                            key
                        ]["corrupted"].append(
                            corrupted_factors[
                                factor_name
                            ]
                            .detach()
                            .cpu()
                        )

                        corruption_store[
                            key
                        ]["targets"].append(
                            target_tensor
                        )

        processed_batches += 1
        processed_samples += int(
            images.shape[0]
        )

    if processed_batches == 0:
        raise RuntimeError(
            "No batches were processed."
        )

    localization_rows = []

    for key in sorted(
        corruption_store
    ):
        (
            corruption_kind,
            severity,
            factor_name,
        ) = key

        stored = (
            corruption_store[key]
        )

        metrics = (
            compute_targeted_reliability_metrics(
                torch.cat(
                    stored["clean"],
                    dim=0,
                ),
                torch.cat(
                    stored["corrupted"],
                    dim=0,
                ),
                torch.cat(
                    stored["targets"],
                    dim=0,
                ),
            )
        )

        localization_rows.append(
            {
                "corruption": (
                    corruption_kind
                ),
                "severity": severity,
                "factor": factor_name,
                **metrics,
            }
        )

    severity_monotonicity = []

    for corruption_kind in (
        args.corruptions
    ):
        for factor_name in (
            "availability",
            "stability",
            "usefulness",
            "reliability",
        ):
            ordered_rows = sorted(
                [
                    row
                    for row in (
                        localization_rows
                    )
                    if (
                        row[
                            "corruption"
                        ]
                        == corruption_kind
                        and row[
                            "factor"
                        ]
                        == factor_name
                    )
                ],
                key=lambda row: (
                    row["severity"]
                ),
            )

            severity_tensor = (
                torch.tensor(
                    [
                        row["severity"]
                        for row
                        in ordered_rows
                    ]
                )
            )

            drop_tensor = (
                torch.tensor(
                    [
                        row[
                            "affected_drop_mean"
                        ]
                        for row
                        in ordered_rows
                    ]
                )
            )

            severity_monotonicity.append(
                {
                    "corruption": (
                        corruption_kind
                    ),
                    "factor": (
                        factor_name
                    ),
                    "spearman": (
                        safe_spearman(
                            severity_tensor,
                            drop_tensor,
                        )
                    ),
                    "severities": (
                        severity_tensor
                        .tolist()
                    ),
                    "affected_drops": (
                        drop_tensor
                        .tolist()
                    ),
                }
            )

    factor_distributions = {
        name: tensor_statistics(
            torch.cat(
                values,
                dim=0,
            )
        )
        for name, values
        in clean_factor_values.items()
    }

    stability_prediction_tensor = (
        torch.cat(
            stability_prediction,
            dim=0,
        )
    )

    stability_target_tensor = (
        torch.cat(
            stability_target,
            dim=0,
        )
    )

    stability_report = {
        "predicted_vs_target": (
            safe_spearman(
                stability_prediction_tensor,
                stability_target_tensor,
            )
        ),
        "predicted_vs_cosine_discrepancy": (
            safe_spearman(
                stability_prediction_tensor,
                torch.cat(
                    stability_cosine,
                    dim=0,
                ),
            )
        ),
        "predicted_vs_js": (
            safe_spearman(
                stability_prediction_tensor,
                torch.cat(
                    stability_js,
                    dim=0,
                ),
            )
        ),
        "mean_absolute_error": float(
            (
                stability_prediction_tensor
                - stability_target_tensor
            )
            .abs()
            .mean()
            .item()
        ),
    }

    usefulness_prediction_tensor = (
        torch.cat(
            usefulness_prediction,
            dim=0,
        )
    )

    usefulness_drop_tensor = (
        torch.cat(
            usefulness_drop,
            dim=0,
        )
    )

    usefulness_target_tensor = (
        torch.cat(
            usefulness_target,
            dim=0,
        )
    )

    usefulness_report = {
        "predicted_vs_raw_drop": (
            safe_spearman(
                usefulness_prediction_tensor,
                usefulness_drop_tensor,
            )
        ),
        "predicted_vs_target": (
            safe_spearman(
                usefulness_prediction_tensor,
                usefulness_target_tensor,
            )
        ),
        "positive_drop_fraction": float(
            (
                usefulness_drop_tensor
                > 0
            )
            .float()
            .mean()
            .item()
        ),
        "mean_absolute_error": float(
            (
                usefulness_prediction_tensor
                - usefulness_target_tensor
            )
            .abs()
            .mean()
            .item()
        ),
    }

    anti_tensors = {
        name: torch.cat(
            values,
            dim=0,
        )
        for name, values
        in anti_values.items()
    }

    anti_degeneracy = {
        "reliability_vs_feature_norm": (
            safe_spearman(
                anti_tensors[
                    "reliability"
                ],
                anti_tensors[
                    "feature_norm"
                ],
            )
        ),
        "reliability_vs_regional_confidence": (
            safe_spearman(
                anti_tensors[
                    "reliability"
                ],
                anti_tensors[
                    "regional_confidence"
                ],
            )
        ),
        "reliability_vs_regional_entropy": (
            safe_spearman(
                anti_tensors[
                    "reliability"
                ],
                anti_tensors[
                    "regional_entropy"
                ],
            )
        ),
        "reliability_vs_mask_coverage": (
            safe_spearman(
                anti_tensors[
                    "reliability"
                ],
                anti_tensors[
                    "mask_coverage"
                ],
            )
        ),
    }

    print(
        "[PHASE 4] Mechanistic forwards complete; "
        "starting efficiency profiling.",
        flush=True,
    )

    if profile_batch is None:
        raise RuntimeError(
            "Profiling batch missing."
        )

    (
        profile_images,
        profile_support,
        profile_landmarks,
    ) = profile_batch

    baseline_profile = (
        profile_model(
            model,
            profile_images,
            profile_support,
            profile_landmarks,
            enable_crrf=False,
            warmup=(
                args.profile_warmup
            ),
            iterations=(
                args
                .profile_iterations
            ),
        )
    )

    crrf_profile = profile_model(
        model,
        profile_images,
        profile_support,
        profile_landmarks,
        enable_crrf=True,
        warmup=(
            args.profile_warmup
        ),
        iterations=(
            args.profile_iterations
        ),
    )

    reasoner_parameters = (
        count_parameters(
            model.reasoner
        )
    )

    fusion_parameters = (
        count_parameters(
            model.fusion
        )
    )

    total_parameters = (
        count_parameters(model)
    )

    additional_parameters = (
        reasoner_parameters
        + fusion_parameters
    )

    baseline_parameter_estimate = (
        total_parameters
        - additional_parameters
    )

    efficiency = {
        "total_parameters": (
            total_parameters
        ),
        "additional_parameters": (
            additional_parameters
        ),
        "estimated_parameter_overhead_percent": (
            100.0
            * additional_parameters
            / max(
                baseline_parameter_estimate,
                1,
            )
        ),
        "baseline": (
            baseline_profile
        ),
        "crrf": crrf_profile,
        "latency_overhead_percent": (
            100.0
            * (
                crrf_profile[
                    "batch_latency_ms"
                ]
                / baseline_profile[
                    "batch_latency_ms"
                ]
                - 1.0
            )
        ),
        "peak_memory_overhead_percent": (
            100.0
            * (
                crrf_profile[
                    "peak_memory_bytes"
                ]
                / max(
                    baseline_profile[
                        "peak_memory_bytes"
                    ],
                    1,
                )
                - 1.0
            )
        ),
    }

    checks = {
        "finite": bool(
            structural["finite"]
        ),
        "geometry_lock_available": bool(
            structural[
                "geometry_lock_available"
            ]
        ),
        "factor_bounds": (
            structural[
                "factor_bounds_violation"
            ]
            <= 1e-7
        ),
        "multiplicative_reliability": (
            structural[
                "multiplicative_error"
            ]
            <= 1e-6
        ),
        "probability_normalization": (
            structural[
                "probability_sum_error"
            ]
            <= 1e-5
        ),
        "mask_partition": (
            structural[
                "mask_partition_error"
            ]
            <= 1e-4
        ),
        "adjacency_symmetry": (
            structural[
                "adjacency_symmetry_error"
            ]
            <= 1e-6
        ),
        "adjacency_zero_diagonal": (
            structural[
                "adjacency_diagonal_error"
            ]
            <= 1e-7
        ),
        "laplacian_row_sum": (
            structural[
                "laplacian_row_sum_error"
            ]
            <= 1e-5
        ),
        "positive_definite_system": (
            structural[
                "system_min_eigenvalue"
            ]
            >= 0.99
        ),
        "diffusion_solution": (
            structural[
                "diffusion_residual"
            ]
            <= 1e-5
        ),
        "disabled_identity": (
            structural[
                "disabled_identity_error"
            ]
            <= 1e-5
        ),
        "zero_reliability_identity": (
            structural[
                "zero_reliability_identity_error"
            ]
            <= 1e-5
        ),
        "zero_fusion_identity": (
            structural[
                "zero_fusion_identity_error"
            ]
            <= 1e-5
        ),
    }

    engineering_status = (
        "PASS"
        if all(
            checks.values()
        )
        else "FAIL"
    )

    report = {
        "engineering_status": (
            engineering_status
        ),
        "scientific_status": (
            scientific_status
        ),
        "phase": (
            "Phase 4B-F unified"
        ),
        "dataset": args.dataset,
        "seed": args.seed,
        "sample_count": (
            processed_samples
        ),
        "batch_count": (
            processed_batches
        ),
        "regions": list(
            REGION_NAMES
        ),
        "checkpoint": (
            checkpoint_metadata
        ),
        "model_metadata": {
            "num_classes": getattr(
                metadata,
                "num_classes",
                recipe.num_classes,
            ),
            "lock_version": getattr(
                metadata,
                "lock_version",
                None,
            ),
            "model_module": getattr(
                metadata,
                "model_module",
                None,
            ),
        },
        "structural_values": (
            structural
        ),
        "structural_checks": (
            checks
        ),
        "factor_distributions": (
            factor_distributions
        ),
        "targeted_localization": (
            localization_rows
        ),
        "severity_monotonicity": (
            severity_monotonicity
        ),
        "stability_validation": (
            stability_report
        ),
        "usefulness_validation": (
            usefulness_report
        ),
        "anti_degeneracy": (
            anti_degeneracy
        ),
        "efficiency": efficiency,
        "guardrails": guardrails,
    }

    json_path = (
        args.output_dir
        / "phase4_unified_diagnostics.json"
    )

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    csv_path = (
        args.output_dir
        / "phase4_targeted_localization.csv"
    )

    columns = [
        "corruption",
        "severity",
        "factor",
        "affected_drop_mean",
        "affected_relative_drop_mean",
        "unaffected_absolute_shift_mean",
        "specificity_gap",
        "specificity_ratio",
        "target_top1_accuracy",
        "drop_auroc",
        "relative_drop_auroc",
    ]

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
        )

        writer.writeheader()

        for row in (
            localization_rows
        ):
            writer.writerow(
                {
                    key: row[key]
                    for key in columns
                }
            )

    summary_path = (
        args.output_dir
        / "phase4_unified_summary.txt"
    )

    lines = [
        (
            "===== PHASE 4B-F "
            "UNIFIED MECHANISTIC SMOKE ====="
        ),
        "",
        (
            "Engineering status: "
            f"{engineering_status}"
        ),
        (
            "Scientific status: "
            f"{scientific_status}"
        ),
        (
            f"Samples: "
            f"{processed_samples}"
        ),
        "",
        "===== STRUCTURAL CHECKS =====",
    ]

    for name, passed in (
        checks.items()
    ):
        lines.append(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    lines.extend(
        [
            "",
            "===== STABILITY =====",
            (
                "Predicted-target Spearman: "
                f"{stability_report['predicted_vs_target']['rho']}"
            ),
            (
                "MAE: "
                f"{stability_report['mean_absolute_error']:.6f}"
            ),
            "",
            "===== USEFULNESS =====",
            (
                "Predicted-target Spearman: "
                f"{usefulness_report['predicted_vs_target']['rho']}"
            ),
            (
                "Positive-drop fraction: "
                f"{usefulness_report['positive_drop_fraction']:.6f}"
            ),
            "",
            "===== EFFICIENCY =====",
            (
                "Parameter overhead: "
                f"{efficiency['estimated_parameter_overhead_percent']:.3f}%"
            ),
            (
                "Latency overhead: "
                f"{efficiency['latency_overhead_percent']:.3f}%"
            ),
            (
                "Peak-memory overhead: "
                f"{efficiency['peak_memory_overhead_percent']:.3f}%"
            ),
            "",
            (
                "FINAL STATUS: "
                f"{engineering_status}"
            ),
            (
                "SCIENTIFIC STATUS: "
                f"{scientific_status}"
            ),
            f"JSON: {json_path}",
            f"CSV: {csv_path}",
        ]
    )

    rendered = (
        "\n".join(lines)
        + "\n"
    )

    summary_path.write_text(
        rendered,
        encoding="utf-8",
    )

    print(
        rendered,
        end="",
    )

    if engineering_status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
