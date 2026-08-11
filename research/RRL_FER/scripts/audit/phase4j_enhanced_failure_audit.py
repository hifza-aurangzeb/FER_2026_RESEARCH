from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor
import torch.nn.functional as F
from sklearn.metrics import f1_score
from scipy.stats import spearmanr

from rrlfer.data.loader_factory import (
    build_locked_dataloaders,
)
from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)
from rrlfer.training.recipes import (
    get_frozen_training_recipe,
)


REGIONS = (
    "left_upper",
    "right_upper",
    "mid_face",
    "mouth",
    "left_lower",
    "right_lower",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--best-checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--last-checkpoint",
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
        "--train-samples",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--eval-samples",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--cf-batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=128,
    )

    return parser.parse_args()


def resolve_loader(
    bundle: Any,
    *names: str,
):
    for name in names:
        value = getattr(
            bundle,
            name,
            None,
        )

        if value is not None:
            return value

    available = [
        name
        for name in dir(bundle)
        if "loader" in name.lower()
    ]

    raise AttributeError(
        "Loader not found. "
        f"Available loader attributes: {available}"
    )


def resolve_batch(
    batch: Any,
):
    teacher = batch.views.teacher

    labels = getattr(
        teacher,
        "label",
        None,
    )

    if labels is None:
        labels = getattr(
            batch,
            "label",
            None,
        )

    if labels is None:
        labels = getattr(
            batch,
            "labels",
            None,
        )

    if labels is None:
        raise AttributeError(
            "Could not resolve labels."
        )

    return (
        teacher.image,
        teacher.valid_support,
        labels,
    )


def build_model(
    checkpoint: Path,
    state_key: str,
    device: torch.device,
):
    model, _ = build_locked_rrl_poster(
        num_classes=7,
        device=device,
        crrf_enabled=True,
    )

    payload = torch.load(
        checkpoint,
        map_location="cpu",
    )

    state = payload.get(
        state_key
    )

    if not isinstance(
        state,
        Mapping,
    ):
        raise KeyError(
            f"Missing {state_key} in {checkpoint}"
        )

    model.load_state_dict(
        state,
        strict=True,
    )

    model.eval()

    return model, payload


def forward_with_locked_geometry(
    model: torch.nn.Module,
    images: Tensor,
    support: Tensor,
):
    captured = {}

    def pre_hook(
        module,
        inputs,
        kwargs,
    ):
        del module
        del inputs

        captured["landmarks"] = (
            kwargs.get(
                "landmarks"
            )
        )

    handle = (
        model
        .reasoner
        .region_field
        .register_forward_pre_hook(
            pre_hook,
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

    landmarks = captured.get(
        "landmarks"
    )

    if (
        not torch.is_tensor(
            landmarks
        )
        or tuple(
            landmarks.shape[1:]
        )
        != (68, 2)
    ):
        shape = (
            None
            if landmarks is None
            else tuple(
                landmarks.shape
            )
        )

        raise RuntimeError(
            "Invalid normalized landmark capture: "
            f"{shape}"
        )

    with torch.inference_mode():
        explicit = model(
            images,
            landmarks=landmarks,
            face_support=support,
            enable_crrf=True,
            detach_reliability_for_fusion=True,
        )

    geometry_error = float(
        (
            automatic.logits
            - explicit.logits
        )
        .abs()
        .max()
        .item()
    )

    if geometry_error > 1e-5:
        raise RuntimeError(
            "Geometry lock mismatch: "
            f"{geometry_error}"
        )

    return (
        explicit,
        landmarks.detach(),
    )


def run_model(
    model: torch.nn.Module,
    images: Tensor,
    support: Tensor,
    landmarks: Tensor,
    *,
    enabled: bool = True,
    override: Tensor | None = None,
):
    with torch.inference_mode():
        return model(
            images,
            landmarks=landmarks,
            face_support=support,
            enable_crrf=enabled,
            reliability_override=override,
            detach_reliability_for_fusion=True,
        )


def factor_map(
    output: Any,
):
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


def classification_metrics(
    logits: Tensor,
    labels: Tensor,
    baseline_logits: Tensor,
):
    probabilities = logits.softmax(
        dim=1
    )

    predictions = probabilities.argmax(
        dim=1
    )

    baseline_predictions = (
        baseline_logits.argmax(
            dim=1
        )
    )

    return {
        "accuracy": float(
            predictions
            .eq(labels)
            .float()
            .mean()
            .item()
        ),
        "macro_f1": float(
            f1_score(
                labels.numpy(),
                predictions.numpy(),
                average="macro",
                zero_division=0,
            )
        ),
        "nll": float(
            F.cross_entropy(
                logits,
                labels,
            ).item()
        ),
        "mean_confidence": float(
            probabilities
            .max(dim=1)
            .values
            .mean()
            .item()
        ),
        "mean_abs_logit_delta": float(
            (
                logits
                - baseline_logits
            )
            .abs()
            .mean()
            .item()
        ),
        "prediction_change_rate": float(
            predictions
            .ne(
                baseline_predictions
            )
            .float()
            .mean()
            .item()
        ),
    }


def branch_mode_audit(
    model: torch.nn.Module,
    data_loader,
    device: torch.device,
    sample_limit: int,
):
    logits_store = defaultdict(
        list
    )

    label_store = []

    processed = 0

    for batch in data_loader:
        (
            images,
            support,
            labels,
        ) = resolve_batch(
            batch
        )

        if sample_limit > 0:
            remaining = (
                sample_limit
                - processed
            )

            if remaining <= 0:
                break

            images = images[
                :remaining
            ]

            support = support[
                :remaining
            ]

            labels = labels[
                :remaining
            ]

        images = images.to(
            device
        )

        support = support.to(
            device
        )

        labels = (
            labels
            .long()
            .cpu()
        )

        learned, landmarks = (
            forward_with_locked_geometry(
                model,
                images,
                support,
            )
        )

        factors = factor_map(
            learned
        )

        reliability = (
            factors[
                "reliability"
            ]
            .detach()
        )

        outputs = {
            "disabled": run_model(
                model,
                images,
                support,
                landmarks,
                enabled=False,
            ),
            "learned": learned,
            "ones": run_model(
                model,
                images,
                support,
                landmarks,
                override=(
                    torch.ones_like(
                        reliability
                    )
                ),
            ),
            "availability_x_stability": (
                run_model(
                    model,
                    images,
                    support,
                    landmarks,
                    override=(
                        factors[
                            "availability"
                        ]
                        * factors[
                            "stability"
                        ]
                    ).detach(),
                )
            ),
            "usefulness_only": run_model(
                model,
                images,
                support,
                landmarks,
                override=(
                    factors[
                        "usefulness"
                    ]
                    .detach()
                ),
            ),
            "uniform_learned_mass": (
                run_model(
                    model,
                    images,
                    support,
                    landmarks,
                    override=(
                        reliability
                        .mean(
                            dim=1,
                            keepdim=True,
                        )
                        .expand_as(
                            reliability
                        )
                    ),
                )
            ),
        }

        for mode, output in (
            outputs.items()
        ):
            logits_store[
                mode
            ].append(
                output.logits
                .detach()
                .cpu()
            )

        label_store.append(
            labels
        )

        processed += int(
            labels.numel()
        )

    labels = torch.cat(
        label_store,
        dim=0,
    )

    baseline_logits = torch.cat(
        logits_store[
            "disabled"
        ],
        dim=0,
    )

    rows = []

    for mode in sorted(
        logits_store
    ):
        logits = torch.cat(
            logits_store[
                mode
            ],
            dim=0,
        )

        rows.append(
            {
                "mode": mode,
                "sample_count": int(
                    labels.numel()
                ),
                **classification_metrics(
                    logits,
                    labels,
                    baseline_logits,
                ),
            }
        )

    return rows


def classification_margin(
    logits: Tensor,
    chosen_class: Tensor,
):
    selected = logits.gather(
        1,
        chosen_class[
            :,
            None,
        ],
    ).squeeze(1)

    competitors = logits.clone()

    competitors.scatter_(
        1,
        chosen_class[
            :,
            None,
        ],
        float("-inf"),
    )

    return (
        selected
        - competitors
        .max(dim=1)
        .values
    )


def distribution_stats(
    values: Tensor,
):
    values = (
        values
        .float()
        .reshape(-1)
        .cpu()
    )

    quantiles = torch.quantile(
        values,
        torch.tensor(
            [
                0.0,
                0.01,
                0.05,
                0.25,
                0.50,
                0.75,
                0.95,
                0.99,
                1.0,
            ]
        ),
    )

    return {
        "count": int(
            values.numel()
        ),
        "mean": float(
            values.mean().item()
        ),
        "std": float(
            values.std(
                unbiased=False
            ).item()
        ),
        "minimum": float(
            quantiles[0].item()
        ),
        "q01": float(
            quantiles[1].item()
        ),
        "q05": float(
            quantiles[2].item()
        ),
        "q25": float(
            quantiles[3].item()
        ),
        "median": float(
            quantiles[4].item()
        ),
        "q75": float(
            quantiles[5].item()
        ),
        "q95": float(
            quantiles[6].item()
        ),
        "q99": float(
            quantiles[7].item()
        ),
        "maximum": float(
            quantiles[8].item()
        ),
        "positive_fraction": float(
            (
                values > 0
            )
            .float()
            .mean()
            .item()
        ),
        "negative_fraction": float(
            (
                values < 0
            )
            .float()
            .mean()
            .item()
        ),
        "near_zero_fraction_1e4": float(
            (
                values.abs()
                <= 1e-4
            )
            .float()
            .mean()
            .item()
        ),
        "near_zero_fraction_1e3": float(
            (
                values.abs()
                <= 1e-3
            )
            .float()
            .mean()
            .item()
        ),
    }


def safe_spearman(
    first: Tensor,
    second: Tensor,
):
    first_array = (
        first
        .float()
        .reshape(-1)
        .cpu()
        .numpy()
    )

    second_array = (
        second
        .float()
        .reshape(-1)
        .cpu()
        .numpy()
    )

    if (
        len(first_array) < 3
        or first_array.std() == 0
        or second_array.std() == 0
    ):
        return None

    result = spearmanr(
        first_array,
        second_array,
    ).statistic

    if result != result:
        return None

    return float(
        result
    )


def find_usefulness_temperature(
    payload: Mapping,
):
    matches = []

    def recurse(
        value,
        prefix="",
    ):
        if not isinstance(
            value,
            Mapping,
        ):
            return

        for key, child in (
            value.items()
        ):
            path = (
                f"{prefix}.{key}"
                if prefix
                else str(key)
            )

            if torch.is_tensor(
                child
            ):
                continue

            if isinstance(
                child,
                (
                    int,
                    float,
                    str,
                    bool,
                ),
            ) or child is None:
                lowered = (
                    path.lower()
                )

                if (
                    "usefulness"
                    in lowered
                    and (
                        "temperature"
                        in lowered
                        or "tau"
                        in lowered
                    )
                ):
                    matches.append(
                        (
                            path,
                            child,
                        )
                    )

            else:
                recurse(
                    child,
                    path,
                )

    recurse(
        payload
    )

    for _, value in matches:
        try:
            return (
                float(value),
                matches,
            )
        except (
            TypeError,
            ValueError,
        ):
            pass

    return (
        0.05,
        matches,
    )


def counterfactual_audit(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    data_loader,
    device: torch.device,
    sample_limit: int,
    payload: Mapping,
):
    prediction_store = defaultdict(
        list
    )

    drop_store = defaultdict(
        list
    )

    label_store = []

    processed = 0

    for batch in data_loader:
        (
            images,
            support,
            labels,
        ) = resolve_batch(
            batch
        )

        remaining = (
            sample_limit
            - processed
        )

        if remaining <= 0:
            break

        images = images[
            :remaining
        ]

        support = support[
            :remaining
        ]

        labels = labels[
            :remaining
        ]

        images = images.to(
            device
        )

        support = support.to(
            device
        )

        labels = (
            labels
            .long()
            .cpu()
        )

        student_output, landmarks = (
            forward_with_locked_geometry(
                student,
                images,
                support,
            )
        )

        for name, value in (
            factor_map(
                student_output
            ).items()
        ):
            prediction_store[
                name
            ].append(
                value
                .detach()
                .cpu()
            )

        all_one = torch.ones(
            images.shape[0],
            len(REGIONS),
            device=device,
        )

        full = run_model(
            teacher,
            images,
            support,
            landmarks,
            override=all_one,
        )

        chosen_class = (
            full.logits.argmax(
                dim=1
            )
        )

        full_probability = (
            full.probabilities
            .gather(
                1,
                chosen_class[
                    :,
                    None,
                ],
            )
            .squeeze(1)
        )

        full_logit = (
            full.logits
            .gather(
                1,
                chosen_class[
                    :,
                    None,
                ],
            )
            .squeeze(1)
        )

        full_margin = (
            classification_margin(
                full.logits,
                chosen_class,
            )
        )

        probability_drops = []
        logit_drops = []
        margin_drops = []

        for region_index in range(
            len(REGIONS)
        ):
            override = all_one.clone()

            override[
                :,
                region_index,
            ] = 0.0

            removed = run_model(
                teacher,
                images,
                support,
                landmarks,
                override=override,
            )

            removed_probability = (
                removed.probabilities
                .gather(
                    1,
                    chosen_class[
                        :,
                        None,
                    ],
                )
                .squeeze(1)
            )

            removed_logit = (
                removed.logits
                .gather(
                    1,
                    chosen_class[
                        :,
                        None,
                    ],
                )
                .squeeze(1)
            )

            removed_margin = (
                classification_margin(
                    removed.logits,
                    chosen_class,
                )
            )

            probability_drops.append(
                full_probability
                - removed_probability
            )

            logit_drops.append(
                full_logit
                - removed_logit
            )

            margin_drops.append(
                full_margin
                - removed_margin
            )

        drop_store[
            "probability"
        ].append(
            torch.stack(
                probability_drops,
                dim=1,
            ).cpu()
        )

        drop_store[
            "logit"
        ].append(
            torch.stack(
                logit_drops,
                dim=1,
            ).cpu()
        )

        drop_store[
            "margin"
        ].append(
            torch.stack(
                margin_drops,
                dim=1,
            ).cpu()
        )

        label_store.append(
            labels
        )

        processed += int(
            labels.numel()
        )

    predictions = {
        name: torch.cat(
            values,
            dim=0,
        )
        for name, values
        in prediction_store.items()
    }

    drops = {
        name: torch.cat(
            values,
            dim=0,
        )
        for name, values
        in drop_store.items()
    }

    labels = torch.cat(
        label_store,
        dim=0,
    )

    (
        usefulness_temperature,
        temperature_hits,
    ) = find_usefulness_temperature(
        payload
    )

    current_target = (
        1.0
        - torch.exp(
            -drops[
                "probability"
            ]
            .clamp_min(0.0)
            / usefulness_temperature
        )
    )

    candidate_rows = []

    temperature_grids = {
        "probability": (
            0.005,
            0.01,
            0.02,
            0.05,
            0.1,
        ),
        "logit": (
            0.05,
            0.1,
            0.25,
            0.5,
            1.0,
        ),
        "margin": (
            0.05,
            0.1,
            0.25,
            0.5,
            1.0,
        ),
    }

    for metric_name, grid in (
        temperature_grids.items()
    ):
        positive = (
            drops[
                metric_name
            ]
            .clamp_min(0.0)
        )

        for temperature in grid:
            target = (
                1.0
                - torch.exp(
                    -positive
                    / temperature
                )
            )

            candidate_rows.append(
                {
                    "metric": (
                        metric_name
                    ),
                    "temperature": (
                        temperature
                    ),
                    "mean": float(
                        target.mean().item()
                    ),
                    "std": float(
                        target.std(
                            unbiased=False
                        ).item()
                    ),
                    "positive_fraction": float(
                        (
                            target > 0
                        )
                        .float()
                        .mean()
                        .item()
                    ),
                    "above_0_05_fraction": float(
                        (
                            target > 0.05
                        )
                        .float()
                        .mean()
                        .item()
                    ),
                    "above_0_10_fraction": float(
                        (
                            target > 0.10
                        )
                        .float()
                        .mean()
                        .item()
                    ),
                    "spearman_with_predicted_usefulness": (
                        safe_spearman(
                            predictions[
                                "usefulness"
                            ],
                            target,
                        )
                    ),
                }
            )

    per_region_rows = []

    for region_index, region_name in enumerate(
        REGIONS
    ):
        row = {
            "region": region_name,
            "predicted_usefulness_mean": float(
                predictions[
                    "usefulness"
                ][
                    :,
                    region_index,
                ]
                .mean()
                .item()
            ),
            "predicted_reliability_mean": float(
                predictions[
                    "reliability"
                ][
                    :,
                    region_index,
                ]
                .mean()
                .item()
            ),
        }

        for metric_name, values in (
            drops.items()
        ):
            region_values = values[
                :,
                region_index,
            ]

            row[
                f"{metric_name}_mean"
            ] = float(
                region_values
                .mean()
                .item()
            )

            row[
                f"{metric_name}_positive_fraction"
            ] = float(
                (
                    region_values > 0
                )
                .float()
                .mean()
                .item()
            )

            row[
                f"{metric_name}_q95"
            ] = float(
                torch.quantile(
                    region_values,
                    0.95,
                ).item()
            )

        per_region_rows.append(
            row
        )

    per_class = {}

    for class_index in sorted(
        labels.unique().tolist()
    ):
        class_mask = labels.eq(
            int(class_index)
        )

        per_class[
            str(class_index)
        ] = {
            metric_name: {
                "mean": float(
                    values[
                        class_mask
                    ]
                    .mean()
                    .item()
                ),
                "positive_fraction": float(
                    (
                        values[
                            class_mask
                        ]
                        > 0
                    )
                    .float()
                    .mean()
                    .item()
                ),
            }
            for metric_name, values
            in drops.items()
        }

    return {
        "sample_count": int(
            labels.numel()
        ),
        "temperature_used": (
            usefulness_temperature
        ),
        "temperature_config_hits": (
            temperature_hits
        ),
        "predicted_usefulness": (
            distribution_stats(
                predictions[
                    "usefulness"
                ]
            )
        ),
        "predicted_reliability": (
            distribution_stats(
                predictions[
                    "reliability"
                ]
            )
        ),
        "current_target": (
            distribution_stats(
                current_target
            )
        ),
        "raw_drops": {
            name: distribution_stats(
                values
            )
            for name, values
            in drops.items()
        },
        "correlations": {
            "usefulness_vs_current_target": (
                safe_spearman(
                    predictions[
                        "usefulness"
                    ],
                    current_target,
                )
            ),
            "usefulness_vs_positive_probability": (
                safe_spearman(
                    predictions[
                        "usefulness"
                    ],
                    drops[
                        "probability"
                    ].clamp_min(
                        0.0
                    ),
                )
            ),
            "usefulness_vs_positive_logit": (
                safe_spearman(
                    predictions[
                        "usefulness"
                    ],
                    drops[
                        "logit"
                    ].clamp_min(
                        0.0
                    ),
                )
            ),
            "usefulness_vs_positive_margin": (
                safe_spearman(
                    predictions[
                        "usefulness"
                    ],
                    drops[
                        "margin"
                    ].clamp_min(
                        0.0
                    ),
                )
            ),
            "reliability_vs_positive_margin": (
                safe_spearman(
                    predictions[
                        "reliability"
                    ],
                    drops[
                        "margin"
                    ].clamp_min(
                        0.0
                    ),
                )
            ),
        },
        "candidate_targets": (
            candidate_rows
        ),
        "per_region": (
            per_region_rows
        ),
        "per_class": (
            per_class
        ),
    }


def write_csv(
    path: Path,
    rows,
):
    if not rows:
        return

    columns = sorted(
        {
            key
            for row in rows
            for key in row
        }
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
        )

        writer.writeheader()
        writer.writerows(
            rows
        )


def diagnose(
    branch_rows,
    counterfactual,
):
    modes = {
        row["mode"]: row
        for row in branch_rows
    }

    branch_capable = (
        modes[
            "ones"
        ][
            "prediction_change_rate"
        ]
        >= 0.01
        or modes[
            "ones"
        ][
            "mean_abs_logit_delta"
        ]
        >= 0.01
    )

    probability_fraction = (
        counterfactual[
            "raw_drops"
        ][
            "probability"
        ][
            "positive_fraction"
        ]
    )

    logit_fraction = (
        counterfactual[
            "raw_drops"
        ][
            "logit"
        ][
            "positive_fraction"
        ]
    )

    margin_fraction = (
        counterfactual[
            "raw_drops"
        ][
            "margin"
        ][
            "positive_fraction"
        ]
    )

    probability_sparse = (
        probability_fraction
        < 0.15
    )

    alternative_denser = (
        max(
            logit_fraction,
            margin_fraction,
        )
        >= probability_fraction
        + 0.10
    )

    usefulness_correlation = (
        counterfactual[
            "correlations"
        ][
            "usefulness_vs_current_target"
        ]
    )

    usefulness_failed = (
        usefulness_correlation
        is None
        or usefulness_correlation
        < 0.15
    )

    if not branch_capable:
        scenario = (
            "SCENARIO_3_"
            "FUSION_PATH_TOO_WEAK"
        )

    elif (
        probability_sparse
        and alternative_denser
    ):
        scenario = (
            "SCENARIO_2A_"
            "SOFTMAX_TARGET_TOO_SPARSE"
        )

    elif probability_sparse:
        scenario = (
            "SCENARIO_2B_"
            "COUNTERFACTUAL_EFFECTS_SPARSE"
        )

    elif usefulness_failed:
        scenario = (
            "SCENARIO_2C_"
            "HEAD_OR_WEIGHTING_MISMATCH"
        )

    else:
        scenario = (
            "NO_SINGLE_FAILURE_DOMINATES"
        )

    return {
        "scenario": scenario,
        "branch_capable": (
            branch_capable
        ),
        "probability_target_sparse": (
            probability_sparse
        ),
        "logit_or_margin_denser": (
            alternative_denser
        ),
        "usefulness_semantics_failed": (
            usefulness_failed
        ),
    }


def audit_checkpoint(
    name: str,
    checkpoint: Path,
    output_dir: Path,
    device: torch.device,
    evaluation_loader,
    training_loader,
    evaluation_limit: int,
    training_limit: int,
):
    print(
        f"===== {name}: branch modes =====",
        flush=True,
    )

    student, payload = build_model(
        checkpoint,
        "student_state",
        device,
    )

    branch_rows = branch_mode_audit(
        student,
        evaluation_loader,
        device,
        evaluation_limit,
    )

    print(
        f"===== {name}: counterfactual values =====",
        flush=True,
    )

    teacher, _ = build_model(
        checkpoint,
        "teacher_state",
        device,
    )

    counterfactual = (
        counterfactual_audit(
            student,
            teacher,
            training_loader,
            device,
            training_limit,
            payload,
        )
    )

    result = {
        "checkpoint": str(
            checkpoint
        ),
        "epoch": payload.get(
            "epoch"
        ),
        "branch_modes": (
            branch_rows
        ),
        "counterfactual": (
            counterfactual
        ),
    }

    result["diagnosis"] = diagnose(
        branch_rows,
        counterfactual,
    )

    write_csv(
        output_dir
        / f"{name}_branch_modes.csv",
        branch_rows,
    )

    write_csv(
        output_dir
        / f"{name}_candidate_targets.csv",
        counterfactual[
            "candidate_targets"
        ],
    )

    write_csv(
        output_dir
        / f"{name}_per_region.csv",
        counterfactual[
            "per_region"
        ],
    )

    del student
    del teacher

    torch.cuda.empty_cache()

    return result


def main() -> None:
    args = parse_arguments()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.manual_seed(
        args.seed
    )

    torch.cuda.manual_seed_all(
        args.seed
    )

    device = torch.device(
        args.device
    )

    recipe = (
        get_frozen_training_recipe(
            "rafdb"
        )
    )

    evaluation_bundle = (
        build_locked_dataloaders(
            recipe=recipe,
            seed=args.seed,
            batch_size=(
                args
                .eval_batch_size
            ),
            workers=0,
            pin_memory=True,
        )
    )

    training_bundle = (
        build_locked_dataloaders(
            recipe=recipe,
            seed=args.seed,
            batch_size=(
                args
                .cf_batch_size
            ),
            workers=0,
            pin_memory=True,
        )
    )

    evaluation_loader = resolve_loader(
        evaluation_bundle,
        "evaluation_loader",
        "test_loader",
        "validation_loader",
        "val_loader",
    )

    training_loader = resolve_loader(
        training_bundle,
        "training_loader",
        "train_loader",
    )

    reports = {}

    for name, checkpoint in (
        (
            "best",
            args.best_checkpoint,
        ),
        (
            "last",
            args.last_checkpoint,
        ),
    ):
        reports[name] = (
            audit_checkpoint(
                name,
                checkpoint,
                args.output_dir,
                device,
                evaluation_loader,
                training_loader,
                args.eval_samples,
                args.train_samples,
            )
        )

    report = {
        "status": "PASS",
        "phase": (
            "Phase 4J enhanced "
            "failure-localization audit"
        ),
        "scientific_status": (
            "DIAGNOSTIC_ONLY_"
            "NO_FIX_APPLIED"
        ),
        "checkpoints": reports,
    }

    json_path = (
        args.output_dir
        / "phase4j_report.json"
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

    lines = [
        (
            "===== PHASE 4J ENHANCED "
            "FAILURE AUDIT ====="
        ),
        "",
    ]

    for name in (
        "best",
        "last",
    ):
        result = reports[
            name
        ]

        modes = {
            row["mode"]: row
            for row in result[
                "branch_modes"
            ]
        }

        counterfactual = (
            result[
                "counterfactual"
            ]
        )

        lines.extend(
            [
                (
                    f"===== "
                    f"{name.upper()} ====="
                ),
                (
                    f"Epoch: "
                    f"{result['epoch']}"
                ),
                (
                    "Diagnosis: "
                    f"{result['diagnosis']['scenario']}"
                ),
                (
                    "Ones vs disabled "
                    "prediction-change: "
                    f"{modes['ones']['prediction_change_rate']:.6f}"
                ),
                (
                    "Ones vs disabled "
                    "mean |logit delta|: "
                    f"{modes['ones']['mean_abs_logit_delta']:.6f}"
                ),
                (
                    "Learned vs disabled "
                    "accuracy delta: "
                    f"{modes['learned']['accuracy'] - modes['disabled']['accuracy']:.6f}"
                ),
                (
                    "Availability×stability vs "
                    "disabled accuracy delta: "
                    f"{modes['availability_x_stability']['accuracy'] - modes['disabled']['accuracy']:.6f}"
                ),
                (
                    "Probability positive fraction: "
                    f"{counterfactual['raw_drops']['probability']['positive_fraction']:.6f}"
                ),
                (
                    "Logit positive fraction: "
                    f"{counterfactual['raw_drops']['logit']['positive_fraction']:.6f}"
                ),
                (
                    "Margin positive fraction: "
                    f"{counterfactual['raw_drops']['margin']['positive_fraction']:.6f}"
                ),
                (
                    "Usefulness vs current "
                    "target Spearman: "
                    f"{counterfactual['correlations']['usefulness_vs_current_target']}"
                ),
                (
                    "Usefulness vs positive "
                    "margin Spearman: "
                    f"{counterfactual['correlations']['usefulness_vs_positive_margin']}"
                ),
                "",
            ]
        )

    lines.extend(
        [
            (
                "NEXT: inspect source contract "
                "and measured values before "
                "changing training."
            ),
            f"JSON: {json_path}",
            "FINAL STATUS: PASS",
        ]
    )

    summary_path = (
        args.output_dir
        / "phase4j_summary.txt"
    )

    summary_path.write_text(
        "\n".join(lines)
        + "\n",
        encoding="utf-8",
    )

    print(
        "\n".join(lines)
    )


if __name__ == "__main__":
    main()
