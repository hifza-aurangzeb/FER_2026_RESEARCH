from __future__ import annotations

import argparse
import csv
import inspect
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor, nn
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
import rrlfer.models.crrf.training_objective as objective_module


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
        "--probe-samples",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--probe-batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--multipliers",
        nargs="+",
        type=float,
        default=[
            1.0,
            4.0,
            16.0,
            64.0,
            256.0,
            1024.0,
        ],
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
        f"Unable to resolve loader. Available: {available}"
    )


def load_model(
    checkpoint_path: Path,
    state_key: str,
    device: torch.device,
):
    payload = torch.load(
        checkpoint_path,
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
            f"{state_key} missing from {checkpoint_path}"
        )

    model, metadata = build_locked_rrl_poster(
        num_classes=7,
        device=device,
        crrf_enabled=True,
    )

    model.load_state_dict(
        state,
        strict=True,
    )

    model.eval()

    return model, payload, metadata


def normalized_landmarks_forward(
    model: nn.Module,
    images: Tensor,
    support: Tensor,
):
    captured = {}

    def pre_hook(
        module,
        args,
        kwargs,
    ):
        del module
        del args

        captured["landmarks"] = (
            kwargs.get(
                "landmarks"
            )
        )

    handle = (
        model.reasoner.region_field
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
        raise RuntimeError(
            "Normalized [B,68,2] landmarks "
            "were not captured."
        )

    return (
        automatic,
        landmarks.detach(),
    )


def model_forward(
    model: nn.Module,
    images: Tensor,
    support: Tensor,
    landmarks: Tensor,
    *,
    enabled: bool,
    override: Tensor | None = None,
    multiplier: float = 1.0,
):
    with torch.inference_mode():
        return model(
            images,
            landmarks=landmarks,
            face_support=support,
            enable_crrf=enabled,
            reliability_override=override,
            fusion_multiplier=multiplier,
            detach_reliability_for_fusion=True,
        )


def safe_spearman(
    first: Tensor,
    second: Tensor,
):
    first_array = (
        first.detach()
        .float()
        .reshape(-1)
        .cpu()
        .numpy()
    )

    second_array = (
        second.detach()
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

    value = spearmanr(
        first_array,
        second_array,
    ).statistic

    if value != value:
        return None

    return float(value)


def tensor_stats(
    tensor: Tensor,
):
    values = (
        tensor.detach()
        .float()
        .reshape(-1)
        .cpu()
    )

    quantile_levels = torch.tensor(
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
    )

    quantiles = torch.quantile(
        values,
        quantile_levels,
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
        "above_0_01_fraction": float(
            (
                values > 0.01
            )
            .float()
            .mean()
            .item()
        ),
        "above_0_05_fraction": float(
            (
                values > 0.05
            )
            .float()
            .mean()
            .item()
        ),
    }


def object_scalar_snapshot(
    obj: Any,
):
    snapshot = {}

    for name in dir(obj):
        if name.startswith("_"):
            continue

        try:
            value = getattr(
                obj,
                name,
            )
        except Exception:
            continue

        if isinstance(
            value,
            bool,
        ):
            snapshot[name] = value

        elif isinstance(
            value,
            (
                int,
                float,
                str,
            ),
        ):
            snapshot[name] = value

        elif (
            torch.is_tensor(
                value
            )
            and value.numel() == 1
        ):
            snapshot[name] = float(
                value.detach()
                .cpu()
                .item()
            )

    return snapshot


def find_training_objective():
    candidates = []

    for name, candidate in vars(
        objective_module
    ).items():
        if (
            not inspect.isclass(
                candidate
            )
            or not issubclass(
                candidate,
                nn.Module,
            )
            or candidate.__module__
            != objective_module.__name__
        ):
            continue

        try:
            instance = candidate()
        except Exception:
            continue

        if (
            hasattr(
                instance,
                "counterfactual_probe",
            )
            and hasattr(
                instance,
                "usefulness_target_builder",
            )
        ):
            candidates.append(
                (
                    name,
                    instance,
                )
            )

    if len(candidates) != 1:
        names = [
            name
            for name, _ in candidates
        ]

        raise RuntimeError(
            "Could not uniquely construct the "
            f"training objective: {names}"
        )

    return candidates[0]


def resolve_training_views(
    batch: Any,
):
    views = batch.views

    student = getattr(
        views,
        "student",
        None,
    )

    teacher = getattr(
        views,
        "teacher",
        None,
    )

    permutation = getattr(
        views,
        "teacher_region_permutation",
        None,
    )

    if (
        student is None
        or teacher is None
        or permutation is None
    ):
        raise AttributeError(
            "Paired CRRF training views could not be resolved."
        )

    return (
        student,
        teacher,
        permutation,
    )


def actual_training_probe_audit(
    checkpoint_path: Path,
    data_loader,
    device: torch.device,
    sample_limit: int,
):
    student_model, payload, _ = load_model(
        checkpoint_path,
        "student_state",
        device,
    )

    teacher_model, _, _ = load_model(
        checkpoint_path,
        "teacher_state",
        device,
    )

    (
        objective_name,
        objective,
    ) = find_training_objective()

    objective = objective.to(
        device
    )

    objective.eval()

    predictions = []
    targets = []
    positive_drops = []
    weights = []

    processed = 0

    for batch in data_loader:
        (
            student_view,
            teacher_view,
            permutation,
        ) = resolve_training_views(
            batch
        )

        remaining = (
            sample_limit
            - processed
        )

        if remaining <= 0:
            break

        student_image = (
            student_view.image[
                :remaining
            ]
            .to(device)
        )

        teacher_image = (
            teacher_view.image[
                :remaining
            ]
            .to(device)
        )

        student_support = (
            student_view.valid_support[
                :remaining
            ]
            .to(device)
        )

        teacher_support = (
            teacher_view.valid_support[
                :remaining
            ]
            .to(device)
        )

        student_degradation = (
            student_view.degradation_field[
                :remaining
            ]
            .to(device)
        )

        teacher_degradation = (
            teacher_view.degradation_field[
                :remaining
            ]
            .to(device)
        )

        permutation = (
            permutation[
                :remaining
            ]
            .to(device)
        )

        labels = getattr(
            student_view,
            "label",
            None,
        )

        if labels is None:
            labels = getattr(
                teacher_view,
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
            labels = getattr(
                batch,
                "target",
                None,
            )

        if labels is None:
            labels = getattr(
                batch,
                "targets",
                None,
            )

        if labels is None:
            raise AttributeError(
                "Phase 4K could not resolve class labels "
                "from the paired RAF-DB training batch."
            )

        labels = (
            labels[
                :remaining
            ]
            .long()
            .to(device)
        )

        with torch.inference_mode():
            student_output = student_model(
                student_image,
                face_support=student_support,
                enable_crrf=True,
                detach_reliability_for_fusion=True,
            )

            teacher_output = teacher_model(
                teacher_image,
                face_support=teacher_support,
                enable_crrf=True,
                detach_reliability_for_fusion=True,
            )

            objective_candidates = {
                "student_output": student_output,
                "teacher_output": teacher_output,
                "labels": labels,
                "student_valid_support": (
                    student_support
                ),
                "teacher_valid_support": (
                    teacher_support
                ),
                "student_degradation_field": (
                    student_degradation
                ),
                "teacher_degradation_field": (
                    teacher_degradation
                ),
                "teacher_view_permutation": (
                    permutation
                ),
                # Compatibility alias for a possible
                # future naming change.
                "teacher_region_permutation": (
                    permutation
                ),
            }

            objective_signature = (
                inspect.signature(
                    objective.forward
                )
            )

            objective_parameters = (
                objective_signature.parameters
            )

            objective_kwargs = {
                name: value
                for name, value
                in objective_candidates.items()
                if name
                in objective_parameters
            }

            missing_required = [
                name
                for name, parameter
                in objective_parameters.items()
                if (
                    name != "self"
                    and parameter.default
                    is inspect.Parameter.empty
                    and parameter.kind
                    in (
                        inspect.Parameter
                        .POSITIONAL_OR_KEYWORD,
                        inspect.Parameter
                        .KEYWORD_ONLY,
                    )
                    and name
                    not in objective_kwargs
                )
            ]

            if missing_required:
                raise RuntimeError(
                    "Phase 4K does not provide all "
                    "required CRRF objective inputs. "
                    f"Signature={objective_signature}; "
                    f"missing={missing_required}; "
                    f"provided={sorted(objective_kwargs)}"
                )

            loss_output = objective(
                **objective_kwargs
            )

        predictions.append(
            student_output
            .crrf
            .reliability_factors
            .usefulness
            .detach()
            .cpu()
        )

        targets.append(
            loss_output
            .usefulness_target
            .target
            .detach()
            .cpu()
        )

        positive_drops.append(
            loss_output
            .usefulness_target
            .positive_evidence_drop
            .detach()
            .cpu()
        )

        weights.append(
            loss_output
            .usefulness_target
            .weight
            .detach()
            .cpu()
        )

        processed += int(
            student_image.shape[0]
        )

    predictions_tensor = torch.cat(
        predictions,
        dim=0,
    )

    targets_tensor = torch.cat(
        targets,
        dim=0,
    )

    drops_tensor = torch.cat(
        positive_drops,
        dim=0,
    )

    weights_tensor = torch.cat(
        weights,
        dim=0,
    )

    report = {
        "objective_class": objective_name,
        "objective_signature": str(
            inspect.signature(
                type(objective)
            )
        ),
        "probe_class": type(
            objective.counterfactual_probe
        ).__name__,
        "probe_scalars": object_scalar_snapshot(
            objective.counterfactual_probe
        ),
        "target_builder_scalars": object_scalar_snapshot(
            objective.usefulness_target_builder
        ),
        "sample_count": int(
            predictions_tensor.shape[0]
        ),
        "predicted_usefulness": tensor_stats(
            predictions_tensor
        ),
        "actual_target": tensor_stats(
            targets_tensor
        ),
        "actual_positive_drop": tensor_stats(
            drops_tensor
        ),
        "actual_weight": tensor_stats(
            weights_tensor
        ),
        "predicted_target_spearman": (
            safe_spearman(
                predictions_tensor,
                targets_tensor,
            )
        ),
        "predicted_drop_spearman": (
            safe_spearman(
                predictions_tensor,
                drops_tensor,
            )
        ),
    }

    del student_model
    del teacher_model
    del objective

    torch.cuda.empty_cache()

    return report


def output_embeddings(
    output: Any,
):
    global_embedding = (
        output
        .baseline_features
        .global_embedding
    )

    fused_embedding = (
        output
        .fusion
        .fused_embedding
    )

    residual = (
        fused_embedding
        - global_embedding
    )

    return (
        global_embedding,
        fused_embedding,
        residual,
    )


def scale_response_audit(
    checkpoint_path: Path,
    data_loader,
    device: torch.device,
    multipliers,
):
    model, payload, _ = load_model(
        checkpoint_path,
        "student_state",
        device,
    )

    modes = [
        "learned",
        "ones",
    ]

    storage = {
        mode: {
            float(multiplier): {
                "logits": [],
                "global_norm": [],
                "residual_norm": [],
                "regional_evidence_norm": [],
            }
            for multiplier in multipliers
        }
        for mode in modes
    }

    baseline_logits_store = []
    labels_store = []

    for batch_index, batch in enumerate(
        data_loader
    ):
        teacher_view = batch.views.teacher

        images = (
            teacher_view.image
            .to(device)
        )

        support = (
            teacher_view.valid_support
            .to(device)
        )

        labels = getattr(
            teacher_view,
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
                "Evaluation labels not found."
            )

        labels = labels.long().cpu()

        (
            automatic,
            landmarks,
        ) = normalized_landmarks_forward(
            model,
            images,
            support,
        )

        baseline = model_forward(
            model,
            images,
            support,
            landmarks,
            enabled=False,
        )

        baseline_logits_store.append(
            baseline.logits
            .detach()
            .cpu()
        )

        labels_store.append(
            labels
        )

        learned_reliability = (
            automatic
            .crrf
            .reliability_factors
            .reliability
            .detach()
        )

        overrides = {
            "learned": learned_reliability,
            "ones": torch.ones_like(
                learned_reliability
            ),
        }

        for mode in modes:
            for multiplier in multipliers:
                output = model_forward(
                    model,
                    images,
                    support,
                    landmarks,
                    enabled=True,
                    override=overrides[
                        mode
                    ],
                    multiplier=float(
                        multiplier
                    ),
                )

                (
                    global_embedding,
                    _,
                    residual,
                ) = output_embeddings(
                    output
                )

                regional_evidence = (
                    output
                    .crrf
                    .regional_evidence
                )

                item = storage[
                    mode
                ][
                    float(multiplier)
                ]

                item["logits"].append(
                    output.logits
                    .detach()
                    .cpu()
                )

                item[
                    "global_norm"
                ].append(
                    global_embedding
                    .norm(dim=1)
                    .detach()
                    .cpu()
                )

                item[
                    "residual_norm"
                ].append(
                    residual
                    .norm(dim=1)
                    .detach()
                    .cpu()
                )

                item[
                    "regional_evidence_norm"
                ].append(
                    regional_evidence
                    .norm(dim=1)
                    .detach()
                    .cpu()
                )

        print(
            f"[SCALE] batch={batch_index + 1}",
            flush=True,
        )

    labels = torch.cat(
        labels_store,
        dim=0,
    )

    baseline_logits = torch.cat(
        baseline_logits_store,
        dim=0,
    )

    baseline_predictions = (
        baseline_logits.argmax(
            dim=1
        )
    )

    rows = []

    for mode in modes:
        for multiplier in multipliers:
            values = storage[
                mode
            ][
                float(multiplier)
            ]

            logits = torch.cat(
                values["logits"],
                dim=0,
            )

            predictions = logits.argmax(
                dim=1
            )

            probabilities = logits.softmax(
                dim=1
            )

            global_norm = torch.cat(
                values[
                    "global_norm"
                ],
                dim=0,
            )

            residual_norm = torch.cat(
                values[
                    "residual_norm"
                ],
                dim=0,
            )

            regional_norm = torch.cat(
                values[
                    "regional_evidence_norm"
                ],
                dim=0,
            )

            rows.append(
                {
                    "mode": mode,
                    "multiplier": float(
                        multiplier
                    ),
                    "sample_count": int(
                        labels.numel()
                    ),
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
                    "mean_global_norm": float(
                        global_norm.mean().item()
                    ),
                    "mean_residual_norm": float(
                        residual_norm.mean().item()
                    ),
                    "mean_regional_evidence_norm": float(
                        regional_norm.mean().item()
                    ),
                    "residual_global_ratio": float(
                        (
                            residual_norm
                            / global_norm.clamp_min(
                                1e-12
                            )
                        )
                        .mean()
                        .item()
                    ),
                }
            )

    fusion_snapshot = {
        "class": type(
            model.fusion
        ).__name__,
        "signature": str(
            inspect.signature(
                type(model.fusion)
            )
        ),
        "scalar_attributes": object_scalar_snapshot(
            model.fusion
        ),
        "parameters": {
            name: {
                "shape": list(
                    parameter.shape
                ),
                "minimum": float(
                    parameter.detach()
                    .min()
                    .cpu()
                    .item()
                ),
                "maximum": float(
                    parameter.detach()
                    .max()
                    .cpu()
                    .item()
                ),
                "mean": float(
                    parameter.detach()
                    .float()
                    .mean()
                    .cpu()
                    .item()
                ),
            }
            for name, parameter in (
                model.fusion
                .named_parameters()
            )
        },
        "buffers": {
            name: {
                "shape": list(
                    buffer.shape
                ),
                "minimum": float(
                    buffer.detach()
                    .min()
                    .cpu()
                    .item()
                ),
                "maximum": float(
                    buffer.detach()
                    .max()
                    .cpu()
                    .item()
                ),
                "mean": float(
                    buffer.detach()
                    .float()
                    .mean()
                    .cpu()
                    .item()
                ),
            }
            for name, buffer in (
                model.fusion
                .named_buffers()
            )
        },
    }

    del model

    torch.cuda.empty_cache()

    return (
        rows,
        fusion_snapshot,
        payload,
    )


def choose_operating_multiplier(
    rows,
):
    ones_rows = sorted(
        (
            row
            for row in rows
            if row["mode"]
            == "ones"
        ),
        key=lambda row: row[
            "multiplier"
        ],
    )

    preferred = [
        row
        for row in ones_rows
        if (
            0.02
            <= row[
                "mean_abs_logit_delta"
            ]
            <= 0.20
            and row[
                "prediction_change_rate"
            ]
            <= 0.15
        )
    ]

    if preferred:
        selected = preferred[0]

        return {
            "status": (
                "MEASURED_INTERVAL_FOUND"
            ),
            "recommended_multiplier": (
                selected[
                    "multiplier"
                ]
            ),
            "reason": (
                "Smallest forced-one multiplier "
                "with measurable logit influence "
                "and limited prediction disruption."
            ),
        }

    maximum = max(
        ones_rows,
        key=lambda row: row[
            "multiplier"
        ],
    )

    return {
        "status": (
            "NO_INTERVAL_IN_TESTED_RANGE"
        ),
        "recommended_multiplier": None,
        "largest_tested_multiplier": (
            maximum[
                "multiplier"
            ]
        ),
        "largest_logit_delta": (
            maximum[
                "mean_abs_logit_delta"
            ]
        ),
    }


def write_csv(
    path: Path,
    rows,
):
    if not rows:
        return

    columns = list(
        rows[0].keys()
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

    recipe = get_frozen_training_recipe(
        "rafdb"
    )

    evaluation_bundle = (
        build_locked_dataloaders(
            recipe=recipe,
            seed=args.seed,
            batch_size=(
                args.eval_batch_size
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
                args.probe_batch_size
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

    print(
        "===== ACTUAL TRAINING PROBE: BEST =====",
        flush=True,
    )

    best_probe = actual_training_probe_audit(
        args.best_checkpoint,
        training_loader,
        device,
        args.probe_samples,
    )

    print(
        "===== ACTUAL TRAINING PROBE: LAST =====",
        flush=True,
    )

    last_probe = actual_training_probe_audit(
        args.last_checkpoint,
        training_loader,
        device,
        args.probe_samples,
    )

    print(
        "===== ACTIVE FUSION SCALE SWEEP =====",
        flush=True,
    )

    (
        scale_rows,
        fusion_snapshot,
        checkpoint_payload,
    ) = scale_response_audit(
        args.best_checkpoint,
        evaluation_loader,
        device,
        args.multipliers,
    )

    recommendation = (
        choose_operating_multiplier(
            scale_rows
        )
    )

    report = {
        "status": "PASS",
        "scientific_status": (
            "DIAGNOSTIC_ONLY_NO_FIX_APPLIED"
        ),
        "best_training_probe": (
            best_probe
        ),
        "last_training_probe": (
            last_probe
        ),
        "fusion_snapshot": (
            fusion_snapshot
        ),
        "scale_response": (
            scale_rows
        ),
        "recommendation": (
            recommendation
        ),
        "checkpoint_epoch": (
            checkpoint_payload.get(
                "epoch"
            )
        ),
    }

    json_path = (
        args.output_dir
        / "phase4k_report.json"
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
        / "phase4k_scale_response.csv"
    )

    write_csv(
        csv_path,
        scale_rows,
    )

    summary_lines = [
        (
            "===== PHASE 4K SCALE AND "
            "TRUE-PROBE AUDIT ====="
        ),
        "",
        "===== BEST ACTUAL TRAINING PROBE =====",
        (
            "Probe class: "
            f"{best_probe['probe_class']}"
        ),
        (
            "Probe scalars: "
            f"{best_probe['probe_scalars']}"
        ),
        (
            "Target-builder scalars: "
            f"{best_probe['target_builder_scalars']}"
        ),
        (
            "Positive-drop mean: "
            f"{best_probe['actual_positive_drop']['mean']:.10f}"
        ),
        (
            "Positive-drop positive fraction: "
            f"{best_probe['actual_positive_drop']['positive_fraction']:.6f}"
        ),
        (
            "Target mean: "
            f"{best_probe['actual_target']['mean']:.10f}"
        ),
        (
            "Target std: "
            f"{best_probe['actual_target']['std']:.10f}"
        ),
        (
            "Predicted-target Spearman: "
            f"{best_probe['predicted_target_spearman']}"
        ),
        "",
        "===== LAST ACTUAL TRAINING PROBE =====",
        (
            "Positive-drop mean: "
            f"{last_probe['actual_positive_drop']['mean']:.10f}"
        ),
        (
            "Target mean: "
            f"{last_probe['actual_target']['mean']:.10f}"
        ),
        (
            "Target std: "
            f"{last_probe['actual_target']['std']:.10f}"
        ),
        (
            "Predicted-target Spearman: "
            f"{last_probe['predicted_target_spearman']}"
        ),
        "",
        "===== FUSION =====",
        (
            "Fusion class: "
            f"{fusion_snapshot['class']}"
        ),
        (
            "Fusion scalar attributes: "
            f"{fusion_snapshot['scalar_attributes']}"
        ),
        (
            "Fusion parameters: "
            f"{fusion_snapshot['parameters']}"
        ),
        "",
        "===== RECOMMENDATION =====",
        json.dumps(
            recommendation,
            sort_keys=True,
        ),
        "",
        f"JSON: {json_path}",
        f"CSV: {csv_path}",
        "FINAL STATUS: PASS",
    ]

    summary_path = (
        args.output_dir
        / "phase4k_summary.txt"
    )

    summary_path.write_text(
        "\n".join(
            summary_lines
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "\n".join(
            summary_lines
        )
    )


if __name__ == "__main__":
    main()
