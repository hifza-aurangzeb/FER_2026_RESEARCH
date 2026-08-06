"""End-to-end RRL-P training, validation, checkpointing and resume."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn

from rrlfer.data.loader_factory import (
    LockedDataLoaderBundle,
    build_locked_dataloaders,
    set_locked_dataset_epoch,
)
from rrlfer.data.posterv2_preprocessing import (
    PREPROCESSING_VERSION,
)
from rrlfer.models.crrf import (
    CRRFLossWeights,
    CRRFTrainingObjective,
)
from rrlfer.models.model_factory import (
    PosterV2BuildMetadata,
    build_locked_rrl_poster,
)
from rrlfer.training.ema import (
    prepare_ema_teacher,
)
from rrlfer.training.metrics import (
    ClassificationMetricAccumulator,
    ReliabilityMetricAccumulator,
)
from rrlfer.training.recipes import (
    FrozenTrainingRecipe,
    get_frozen_training_recipe,
)
from rrlfer.training.sam_engine import (
    prepare_crrf_batch,
    run_crrf_sam_step,
)
from third_party.posterv2_locked_v2.data_preprocessing.sam import (
    SAM,
)


CHECKPOINT_FORMAT_VERSION = 1


@dataclass
class RRLExperimentConfig:
    dataset: str
    output_dir: Path
    seed: int
    device: str

    epochs: int
    patience: int
    batch_size: int
    workers: int

    learning_rate: float
    weight_decay: float
    sam_rho: float
    scheduler_gamma: float
    ema_decay: float

    lambda_availability: float
    lambda_stability: float
    lambda_usefulness: float
    initial_residual_scale: float = 0.128
    classification_fusion_enabled: bool = True

    max_train_batches: Optional[int] = None
    max_evaluation_batches: Optional[int] = None
    log_interval: int = 50

    resume: Optional[Path] = None
    evaluation_split_override: Optional[str] = None

    train_indices: Optional[
        Tuple[int, ...]
    ] = None

    evaluation_indices: Optional[
        Tuple[int, ...]
    ] = None

    deterministic: bool = True

    def validate(self) -> None:
        if self.epochs <= 0:
            raise ValueError(
                "epochs must be positive."
            )

        if self.patience <= 0:
            raise ValueError(
                "patience must be positive."
            )

        if self.batch_size <= 0:
            raise ValueError(
                "batch_size must be positive."
            )

        if self.workers < 0:
            raise ValueError(
                "workers may not be negative."
            )

        if self.learning_rate <= 0.0:
            raise ValueError(
                "learning_rate must be positive."
            )

        if self.weight_decay < 0.0:
            raise ValueError(
                "weight_decay may not be negative."
            )

        if self.sam_rho <= 0.0:
            raise ValueError(
                "sam_rho must be positive."
            )

        if not 0.0 < self.scheduler_gamma <= 1.0:
            raise ValueError(
                "scheduler_gamma must lie in (0, 1]."
            )

        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError(
                "ema_decay must lie in [0, 1)."
            )

        for name, value in (
            (
                "lambda_availability",
                self.lambda_availability,
            ),
            (
                "lambda_stability",
                self.lambda_stability,
            ),
            (
                "lambda_usefulness",
                self.lambda_usefulness,
            ),
        ):
            if value < 0.0:
                raise ValueError(
                    f"{name} may not be negative."
                )


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)

    if isinstance(value, tuple):
        return [
            _jsonable(item)
            for item in value
        ]

    if isinstance(value, list):
        return [
            _jsonable(item)
            for item in value
        ]

    if isinstance(value, dict):
        return {
            str(key): _jsonable(item)
            for key, item in value.items()
        }

    return value


def config_to_dict(
    config: RRLExperimentConfig,
) -> Dict[str, Any]:
    return _jsonable(
        asdict(config)
    )


def seed_everything(
    seed: int,
    *,
    deterministic: bool,
) -> None:
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = (
        not deterministic
    )

    torch.backends.cudnn.deterministic = (
        deterministic
    )

    if hasattr(
        torch.backends.cuda.matmul,
        "allow_tf32",
    ):
        torch.backends.cuda.matmul.allow_tf32 = (
            False
        )

    torch.backends.cudnn.allow_tf32 = False


def _force_landmark_eval(
    model: nn.Module,
) -> None:
    landmark = (
        model.bridge
        .baseline
        .face_landback
    )

    landmark.eval()

    for parameter in landmark.parameters():
        parameter.requires_grad_(False)


def _move_optimizer_state(
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(
                    device=device
                )


def _atomic_torch_save(
    value: Dict[str, Any],
    path: Path,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(
        value,
        temporary,
    )

    temporary.replace(path)


def _append_json_line(
    path: Path,
    value: Dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "a",
        encoding="utf-8",
    ) as handle:
        handle.write(
            json.dumps(
                _jsonable(value),
                sort_keys=True,
            )
            + "\n"
        )


def _loss_record(
    loss_output: Any,
) -> Dict[str, float]:
    return {
        "total": float(
            loss_output.total
        ),
        "classification": float(
            loss_output.classification
        ),
        "availability": float(
            loss_output.availability
        ),
        "stability": float(
            loss_output.stability
        ),
        "usefulness": float(
            loss_output.usefulness
        ),
    }


def _empty_loss_totals() -> Dict[str, float]:
    return {
        "total": 0.0,
        "classification": 0.0,
        "availability": 0.0,
        "stability": 0.0,
        "usefulness": 0.0,
    }


def _add_weighted_losses(
    totals: Dict[str, float],
    values: Dict[str, float],
    batch_size: int,
) -> None:
    for key in totals:
        totals[key] += (
            values[key] * batch_size
        )


def _average_losses(
    totals: Dict[str, float],
    sample_count: int,
) -> Dict[str, float]:
    return {
        key: (
            value / sample_count
        )
        for key, value in totals.items()
    }


def _scalar_model_parameters(
    model: nn.Module,
) -> Dict[str, float]:
    output = {}

    for name, parameter in model.named_parameters():
        if parameter.numel() != 1:
            continue

        lowered = name.lower()

        if (
            "gamma" not in lowered
            and "residual_scale" not in lowered
        ):
            continue

        output[name] = float(
            parameter.detach()
            .cpu()
            .item()
        )

    return output


def create_objective(
    *,
    num_classes: int,
    config: RRLExperimentConfig,
    device: torch.device,
) -> CRRFTrainingObjective:
    objective = CRRFTrainingObjective(
        num_regions=6,
        diffusion_strength=0.50,
        agreement_temperature=0.25,
        counterfactual_probe_scale=1.0,
        stability_embedding_temperature=1.0,
        stability_probability_temperature=1.0,
        usefulness_temperature=0.001,
        smooth_l1_beta=1.0,
        loss_weights=CRRFLossWeights(
            classification=1.0,
            availability=(
                config.lambda_availability
            ),
            stability=(
                config.lambda_stability
            ),
            usefulness=(
                config.lambda_usefulness
            ),
        ),
    )

    return objective.to(device)


def create_optimizer(
    *,
    student: nn.Module,
    config: RRLExperimentConfig,
) -> SAM:
    return SAM(
        (
            parameter
            for parameter in student.parameters()
            if parameter.requires_grad
        ),
        torch.optim.Adam,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        rho=config.sam_rho,
        adaptive=False,
    )


def build_checkpoint(
    *,
    student: nn.Module,
    teacher: nn.Module,
    objective: nn.Module,
    optimizer: SAM,
    scheduler: torch.optim.lr_scheduler.ExponentialLR,
    epoch: int,
    best_accuracy: float,
    best_macro_f1: float,
    epochs_without_improvement: int,
    config: RRLExperimentConfig,
    recipe: FrozenTrainingRecipe,
    metadata: PosterV2BuildMetadata,
    history: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "format_version": (
            CHECKPOINT_FORMAT_VERSION
        ),
        "architecture": "RRL-P",
        "epoch": int(epoch),
        "student_state": (
            student.state_dict()
        ),
        "teacher_state": (
            teacher.state_dict()
        ),
        "objective_state": (
            objective.state_dict()
        ),
        "optimizer_state": (
            optimizer.state_dict()
        ),
        "scheduler_state": (
            scheduler.state_dict()
        ),
        "best_accuracy": float(
            best_accuracy
        ),
        "best_macro_f1": float(
            best_macro_f1
        ),
        "epochs_without_improvement": int(
            epochs_without_improvement
        ),
        "config": config_to_dict(
            config
        ),
        "recipe": _jsonable(
            asdict(recipe)
        ),
        "model_metadata": _jsonable(
            asdict(metadata)
        ),
        "preprocessing_version": (
            PREPROCESSING_VERSION
        ),
        "history": history,
    }


def load_training_checkpoint(
    *,
    path: Path,
    student: nn.Module,
    teacher: nn.Module,
    objective: nn.Module,
    optimizer: SAM,
    scheduler: torch.optim.lr_scheduler.ExponentialLR,
    device: torch.device,
    expected_dataset: str,
) -> Dict[str, Any]:
    checkpoint = torch.load(
        path,
        map_location=device,
    )

    if int(
        checkpoint.get(
            "format_version",
            -1,
        )
    ) != CHECKPOINT_FORMAT_VERSION:
        raise RuntimeError(
            "Unsupported checkpoint format."
        )

    checkpoint_dataset = str(
        checkpoint["config"]["dataset"]
    )

    if (
        checkpoint_dataset
        != expected_dataset
    ):
        raise RuntimeError(
            "Checkpoint dataset mismatch: "
            f"{checkpoint_dataset} versus "
            f"{expected_dataset}."
        )

    student.load_state_dict(
        checkpoint["student_state"],
        strict=True,
    )

    teacher.load_state_dict(
        checkpoint["teacher_state"],
        strict=True,
    )

    objective.load_state_dict(
        checkpoint["objective_state"],
        strict=True,
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state"]
    )

    _move_optimizer_state(
        optimizer,
        device,
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state"]
    )

    teacher.eval()

    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    _force_landmark_eval(student)
    _force_landmark_eval(teacher)

    return checkpoint


def train_one_epoch(
    *,
    student: nn.Module,
    teacher: nn.Module,
    objective: nn.Module,
    optimizer: SAM,
    loader,
    device: torch.device,
    epoch: int,
    ema_decay: float,
    max_batches: Optional[int],
    log_interval: int,
) -> Dict[str, Any]:
    student.train()
    teacher.eval()

    _force_landmark_eval(student)
    _force_landmark_eval(teacher)

    first_totals = _empty_loss_totals()
    second_totals = _empty_loss_totals()

    first_gradient_total = 0.0
    second_gradient_total = 0.0

    sample_count = 0
    batch_count = 0

    started = time.time()

    for batch_index, collated in enumerate(
        loader,
        start=1,
    ):
        if (
            max_batches is not None
            and batch_index > max_batches
        ):
            break

        batch = prepare_crrf_batch(
            collated.views,
            collated.label,
            device,
        )

        result = run_crrf_sam_step(
            student=student,
            teacher=teacher,
            objective=objective,
            optimizer=optimizer,
            batch=batch,
            ema_decay=ema_decay,
            gradient_clip_norm=None,
        )

        batch_size = int(
            batch.labels.shape[0]
        )

        first_values = _loss_record(
            result.first_pass
        )

        second_values = _loss_record(
            result.second_pass
        )

        _add_weighted_losses(
            first_totals,
            first_values,
            batch_size,
        )

        _add_weighted_losses(
            second_totals,
            second_values,
            batch_size,
        )

        first_gradient_total += float(
            result.first_gradient_norm
        )

        second_gradient_total += float(
            result.second_gradient_norm
        )

        sample_count += batch_size
        batch_count += 1

        if (
            batch_index == 1
            or batch_index % log_interval == 0
        ):
            print(
                f"[TRAIN] epoch={epoch:03d} "
                f"batch={batch_index:05d} "
                f"loss1={first_values['total']:.6f} "
                f"loss2={second_values['total']:.6f} "
                f"grad1={float(result.first_gradient_norm):.4f} "
                f"grad2={float(result.second_gradient_norm):.4f}",
                flush=True,
            )

    if sample_count == 0:
        raise RuntimeError(
            "Training epoch processed no samples."
        )

    elapsed = time.time() - started

    return {
        "sample_count": sample_count,
        "batch_count": batch_count,
        "seconds": elapsed,
        "samples_per_second": (
            sample_count / elapsed
        ),
        "first_pass": _average_losses(
            first_totals,
            sample_count,
        ),
        "second_pass": _average_losses(
            second_totals,
            sample_count,
        ),
        "mean_first_gradient_norm": (
            first_gradient_total
            / batch_count
        ),
        "mean_second_gradient_norm": (
            second_gradient_total
            / batch_count
        ),
    }


@torch.inference_mode()
def evaluate_student(
    *,
    student: nn.Module,
    loader,
    device: torch.device,
    num_classes: int,
    max_batches: Optional[int] = None,
) -> Dict[str, Any]:
    student.eval()
    _force_landmark_eval(student)

    classification = (
        ClassificationMetricAccumulator(
            num_classes=num_classes,
            calibration_bins=15,
        )
    )

    reliability = (
        ReliabilityMetricAccumulator()
    )

    batch_count = 0
    started = time.time()

    for batch_index, collated in enumerate(
        loader,
        start=1,
    ):
        if (
            max_batches is not None
            and batch_index > max_batches
        ):
            break

        images = (
            collated.views
            .teacher
            .image
            .to(
                device=device,
                non_blocking=True,
            )
        )

        support = (
            collated.views
            .teacher
            .valid_support
            .to(
                device=device,
                non_blocking=True,
            )
        )

        labels = collated.label.to(
            device=device,
            non_blocking=True,
        )

        output = student(
            images,
            face_support=support,
            enable_crrf=True,
            detach_reliability_for_fusion=True,
        )

        classification.update(
            output.logits,
            labels,
        )

        if output.crrf is not None:
            reliability.update(
                output.crrf,
                batch_size=int(
                    labels.shape[0]
                ),
            )

        batch_count += 1

    elapsed = time.time() - started

    metrics = classification.compute()

    return {
        "classification": metrics,
        "reliability": (
            reliability.compute()
        ),
        "scalar_model_parameters": (
            _scalar_model_parameters(
                student
            )
        ),
        "batch_count": batch_count,
        "seconds": elapsed,
        "samples_per_second": (
            metrics["sample_count"]
            / elapsed
        ),
    }


def run_training(
    config: RRLExperimentConfig,
) -> Dict[str, Any]:
    config.validate()

    recipe = get_frozen_training_recipe(
        config.dataset
    )

    normalized_dataset = (
        recipe.protocol_key
    )

    if config.dataset != normalized_dataset:
        config.dataset = normalized_dataset

    output_dir = Path(
        config.output_dir
    )

    checkpoint_dir = (
        output_dir / "checkpoints"
    )

    epoch_dir = (
        output_dir / "epochs"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    epoch_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    resolved_config_path = (
        output_dir
        / "resolved_config.json"
    )

    resolved_config_path.write_text(
        json.dumps(
            config_to_dict(config),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    seed_everything(
        config.seed,
        deterministic=config.deterministic,
    )

    device = torch.device(
        config.device
    )

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA was requested but is unavailable."
        )

    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(
            device
        )

    print(
        "===== RRL-P TRAINING =====",
        flush=True,
    )
    print(
        f"Dataset: {recipe.protocol_key}",
        flush=True,
    )
    print(
        f"Device: {device}",
        flush=True,
    )
    print(
        f"Seed: {config.seed}",
        flush=True,
    )
    print(
        f"Output: {output_dir}",
        flush=True,
    )
    print(
        f"CUDA_VISIBLE_DEVICES: "
        f"{os.environ.get('CUDA_VISIBLE_DEVICES', 'UNSET')}",
        flush=True,
    )

    loaders: LockedDataLoaderBundle = (
        build_locked_dataloaders(
            recipe=recipe,
            seed=config.seed,
            batch_size=config.batch_size,
            workers=config.workers,
            train_indices=(
                config.train_indices
            ),
            evaluation_split=(
                config
                .evaluation_split_override
            ),
            evaluation_indices=(
                config.evaluation_indices
            ),
            pin_memory=(
                device.type == "cuda"
            ),
        )
    )

    student, metadata = (
        build_locked_rrl_poster(
            num_classes=recipe.num_classes,
            device=device,
            crrf_enabled=True,
            initial_residual_scale=config.initial_residual_scale,
            classification_fusion_enabled=(
                config.classification_fusion_enabled
            ),
        )
    )

    teacher, teacher_metadata = (
        build_locked_rrl_poster(
            num_classes=recipe.num_classes,
            device=device,
            crrf_enabled=True,
            initial_residual_scale=config.initial_residual_scale,
            classification_fusion_enabled=(
                config.classification_fusion_enabled
            ),
        )
    )

    if metadata != teacher_metadata:
        raise AssertionError(
            "Student and teacher build metadata differ."
        )

    prepare_ema_teacher(
        student,
        teacher,
    )

    objective = create_objective(
        num_classes=recipe.num_classes,
        config=config,
        device=device,
    )

    optimizer = create_optimizer(
        student=student,
        config=config,
    )

    scheduler = (
        torch.optim.lr_scheduler
        .ExponentialLR(
            optimizer.base_optimizer,
            gamma=config.scheduler_gamma,
        )
    )

    start_epoch = 0
    best_accuracy = -1.0
    best_macro_f1 = -1.0
    epochs_without_improvement = 0
    history: List[Dict[str, Any]] = []

    if config.resume is not None:
        checkpoint = load_training_checkpoint(
            path=Path(config.resume),
            student=student,
            teacher=teacher,
            objective=objective,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            expected_dataset=(
                recipe.protocol_key
            ),
        )

        start_epoch = int(
            checkpoint["epoch"]
        ) + 1

        best_accuracy = float(
            checkpoint.get(
                "best_accuracy",
                -1.0,
            )
        )

        best_macro_f1 = float(
            checkpoint.get(
                "best_macro_f1",
                -1.0,
            )
        )

        epochs_without_improvement = int(
            checkpoint.get(
                "epochs_without_improvement",
                0,
            )
        )

        history = list(
            checkpoint.get(
                "history",
                [],
            )
        )

        print(
            f"[RESUME] epoch={start_epoch}",
            flush=True,
        )

    history_path = (
        output_dir / "history.jsonl"
    )

    final_epoch = start_epoch - 1
    stopped_early = False

    for epoch in range(
        start_epoch,
        config.epochs,
    ):
        final_epoch = epoch

        set_locked_dataset_epoch(
            loaders.train_dataset,
            epoch,
        )

        learning_rate_before = float(
            optimizer
            .base_optimizer
            .param_groups[0]["lr"]
        )

        print(
            "",
            flush=True,
        )
        print(
            "=" * 88,
            flush=True,
        )
        print(
            f"EPOCH {epoch + 1}/{config.epochs} "
            f"lr={learning_rate_before:.10g}",
            flush=True,
        )
        print(
            "=" * 88,
            flush=True,
        )

        training_report = train_one_epoch(
            student=student,
            teacher=teacher,
            objective=objective,
            optimizer=optimizer,
            loader=loaders.train_loader,
            device=device,
            epoch=epoch + 1,
            ema_decay=config.ema_decay,
            max_batches=(
                config.max_train_batches
            ),
            log_interval=(
                config.log_interval
            ),
        )

        evaluation_report = evaluate_student(
            student=student,
            loader=(
                loaders.evaluation_loader
            ),
            device=device,
            num_classes=(
                recipe.num_classes
            ),
            max_batches=(
                config
                .max_evaluation_batches
            ),
        )

        classification = (
            evaluation_report[
                "classification"
            ]
        )

        current_accuracy = float(
            classification["accuracy"]
        )

        current_macro_f1 = float(
            classification["macro_f1"]
        )

        scheduler.step()

        learning_rate_after = float(
            optimizer
            .base_optimizer
            .param_groups[0]["lr"]
        )

        improved_accuracy = (
            current_accuracy
            > best_accuracy
        )

        improved_macro_f1 = (
            current_macro_f1
            > best_macro_f1
        )

        if improved_accuracy:
            best_accuracy = (
                current_accuracy
            )

        if improved_macro_f1:
            best_macro_f1 = (
                current_macro_f1
            )

        if (
            improved_accuracy
            or improved_macro_f1
        ):
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        epoch_report = {
            "epoch": epoch,
            "epoch_number": epoch + 1,
            "learning_rate_before": (
                learning_rate_before
            ),
            "learning_rate_after": (
                learning_rate_after
            ),
            "training": training_report,
            "evaluation_split": (
                loaders.evaluation_split
            ),
            "evaluation": (
                evaluation_report
            ),
            "best_accuracy": best_accuracy,
            "best_macro_f1": (
                best_macro_f1
            ),
            "improved_accuracy": (
                improved_accuracy
            ),
            "improved_macro_f1": (
                improved_macro_f1
            ),
            "epochs_without_improvement": (
                epochs_without_improvement
            ),
        }

        history.append(epoch_report)

        epoch_report_path = (
            epoch_dir
            / f"epoch_{epoch + 1:03d}.json"
        )

        epoch_report_path.write_text(
            json.dumps(
                _jsonable(epoch_report),
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        _append_json_line(
            history_path,
            epoch_report,
        )

        checkpoint_state = build_checkpoint(
            student=student,
            teacher=teacher,
            objective=objective,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_accuracy=best_accuracy,
            best_macro_f1=best_macro_f1,
            epochs_without_improvement=(
                epochs_without_improvement
            ),
            config=config,
            recipe=recipe,
            metadata=metadata,
            history=history,
        )

        _atomic_torch_save(
            checkpoint_state,
            checkpoint_dir
            / "last_checkpoint.pth",
        )

        if improved_accuracy:
            _atomic_torch_save(
                checkpoint_state,
                checkpoint_dir
                / "best_accuracy.pth",
            )

        if improved_macro_f1:
            _atomic_torch_save(
                checkpoint_state,
                checkpoint_dir
                / "best_macro_f1.pth",
            )

        print(
            "[EVAL] "
            f"accuracy={current_accuracy:.6f} "
            f"macro_f1={current_macro_f1:.6f} "
            f"weighted_f1="
            f"{classification['weighted_f1']:.6f} "
            f"nll={classification['nll']:.6f}",
            flush=True,
        )

        print(
            "[BEST] "
            f"accuracy={best_accuracy:.6f} "
            f"macro_f1={best_macro_f1:.6f} "
            f"no_improvement="
            f"{epochs_without_improvement}/"
            f"{config.patience}",
            flush=True,
        )

        if (
            epochs_without_improvement
            >= config.patience
        ):
            stopped_early = True

            print(
                "[STOP] Early stopping activated.",
                flush=True,
            )

            break

    peak_gpu_memory = None

    if device.type == "cuda":
        torch.cuda.synchronize(device)

        peak_gpu_memory = int(
            torch.cuda.max_memory_allocated(
                device
            )
        )

    summary = {
        "status": "PASS",
        "architecture": "RRL-P",
        "dataset": recipe.protocol_key,
        "seed": config.seed,
        "evaluation_split": (
            loaders.evaluation_split
        ),
        "start_epoch": start_epoch,
        "final_epoch": final_epoch,
        "completed_epoch_count": len(history),
        "completed_epoch_count_this_invocation": (
            final_epoch - start_epoch + 1
            if final_epoch >= start_epoch
            else 0
        ),
        "resume_noop": bool(
            start_epoch >= config.epochs
        ),
        "stopped_early": stopped_early,
        "best_accuracy": best_accuracy,
        "best_macro_f1": best_macro_f1,
        "last_checkpoint": str(
            checkpoint_dir
            / "last_checkpoint.pth"
        ),
        "best_accuracy_checkpoint": str(
            checkpoint_dir
            / "best_accuracy.pth"
        ),
        "best_macro_f1_checkpoint": str(
            checkpoint_dir
            / "best_macro_f1.pth"
        ),
        "preprocessing_version": (
            PREPROCESSING_VERSION
        ),
        "model_metadata": _jsonable(
            asdict(metadata)
        ),
        "config": config_to_dict(
            config
        ),
        "recipe": _jsonable(
            asdict(recipe)
        ),
        "peak_gpu_memory_bytes": (
            peak_gpu_memory
        ),
    }

    summary_path = (
        output_dir / "training_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "",
        flush=True,
    )
    print(
        "=" * 88,
        flush=True,
    )
    print(
        "FINAL STATUS: PASS",
        flush=True,
    )
    print(
        f"Best accuracy: {best_accuracy:.6f}",
        flush=True,
    )
    print(
        f"Best macro-F1: {best_macro_f1:.6f}",
        flush=True,
    )
    print(
        f"Summary: {summary_path}",
        flush=True,
    )

    return summary
