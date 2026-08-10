"""End-to-end RRL-P training, validation, checkpointing and resume."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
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


CHECKPOINT_FORMAT_VERSION = 3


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
    lambda_regional: float = 0.5
    initial_residual_scale: float = 0.128
    classification_fusion_enabled: bool = True
    decision_rectifier_enabled: bool = False

    # Frozen Stage-II mode:
    #   off = legacy RRL-P
    #   c1  = H-CCDC dynamic classifier
    #   c2  = H-CCDC dynamic classifier + regional sufficiency
    hccdc_mode: str = "off"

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
        self.hccdc_mode = str(
            self.hccdc_mode
        ).strip().lower()

        if self.hccdc_mode not in {
            "off",
            "c1",
            "c2",
        }:
            raise ValueError(
                "hccdc_mode must be one of "
                "{'off','c1','c2'}."
            )

        if self.hccdc_mode != "off":
            if self.classification_fusion_enabled:
                raise ValueError(
                    "H-CCDC requires "
                    "classification_fusion_enabled=False."
                )

            if self.decision_rectifier_enabled:
                raise ValueError(
                    "H-CCDC cannot use the legacy "
                    "decision rectifier."
                )

        if self.lambda_regional < 0.0:
            raise ValueError(
                "lambda_regional must be non-negative."
            )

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


def _architecture_name(
    config: RRLExperimentConfig,
) -> str:
    if config.hccdc_mode == "c1":
        return "RRL-P-HCCDC-C1"

    if config.hccdc_mode == "c2":
        return "RRL-P-HCCDC-C2"

    # Preserve historical checkpoint naming when Stage-II is off.
    return "RRL-P-v2.4"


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
        "hccdc_sufficiency": float(
            loss_output.hccdc_sufficiency
        ),
        "hccdc_dynamic_penalty": float(
            loss_output.hccdc_dynamic_penalty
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
        "hccdc_sufficiency": 0.0,
        "hccdc_dynamic_penalty": 0.0,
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
        hccdc_mode=config.hccdc_mode,
        loss_weights=CRRFLossWeights(
            classification=1.0,
            regional=config.lambda_regional,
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



def _partition_trainable_parameters(
    student: nn.Module,
):
    core = []
    decision = []

    for name, parameter in (
        student.named_parameters()
    ):
        if not parameter.requires_grad:
            continue

        if name.startswith(
            "rectifier."
        ):
            decision.append(
                (name, parameter)
            )
        else:
            core.append(
                (name, parameter)
            )

    return core, decision


def create_optimizer(
    *,
    student: nn.Module,
    config: RRLExperimentConfig,
) -> SAM:
    """Create CORE-ONLY SAM."""

    core, _ = (
        _partition_trainable_parameters(
            student
        )
    )

    if not core:
        raise RuntimeError(
            "No trainable core parameters found."
        )

    return SAM(
        [
            parameter
            for _, parameter in core
        ],
        torch.optim.Adam,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        rho=config.sam_rho,
        adaptive=False,
    )


def create_decision_optimizer(
    *,
    student: nn.Module,
    config: RRLExperimentConfig,
) -> Optional[
    torch.optim.Optimizer
]:
    """Create rectifier-only Adam."""

    _, decision = (
        _partition_trainable_parameters(
            student
        )
    )

    if not decision:
        if (
            config
            .decision_rectifier_enabled
        ):
            raise RuntimeError(
                "Decision rectifier enabled but no "
                "trainable rectifier parameters exist."
            )

        return None

    return torch.optim.Adam(
        [
            parameter
            for _, parameter in decision
        ],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def _optimizer_parameter_ids(
    optimizer,
):
    if optimizer is None:
        return set()

    return {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }


def assert_optimizer_partition(
    *,
    student: nn.Module,
    optimizer: SAM,
    decision_optimizer: Optional[
        torch.optim.Optimizer
    ],
    require_decision: bool,
) -> Dict[str, int]:

    core, decision = (
        _partition_trainable_parameters(
            student
        )
    )

    expected_core = {
        id(parameter)
        for _, parameter in core
    }

    expected_decision = {
        id(parameter)
        for _, parameter in decision
    }

    actual_core = (
        _optimizer_parameter_ids(
            optimizer
        )
    )

    actual_decision = (
        _optimizer_parameter_ids(
            decision_optimizer
        )
    )

    overlap = (
        actual_core
        & actual_decision
    )

    if overlap:
        raise RuntimeError(
            "V2.4 optimizer ownership overlap detected."
        )

    if actual_core != expected_core:
        raise RuntimeError(
            "V2.4 SAM ownership mismatch."
        )

    if actual_decision != expected_decision:
        raise RuntimeError(
            "V2.4 decision Adam ownership mismatch."
        )

    if (
        require_decision
        and not actual_decision
    ):
        raise RuntimeError(
            "V2.4 decision optimizer is unexpectedly empty."
        )

    return {
        "core_parameter_tensors": (
            len(actual_core)
        ),
        "decision_parameter_tensors": (
            len(actual_decision)
        ),
        "overlap_parameter_tensors": (
            len(overlap)
        ),
    }





def update_rectifier_outcome_prior_from_training(
    *,
    student: nn.Module,
    teacher: nn.Module,
    decision_report: Dict[str, Any],
) -> Dict[str, Any]:
    """Update B/N/H prior from training-stream outcomes only."""

    student_rectifier = getattr(
        student,
        "rectifier",
        None,
    )

    teacher_rectifier = getattr(
        teacher,
        "rectifier",
        None,
    )

    if student_rectifier is None:
        raise RuntimeError(
            "Student rectifier is required for prior update."
        )

    if teacher_rectifier is None:
        raise RuntimeError(
            "Teacher rectifier is required for prior update."
        )

    counts = torch.tensor(
        [
            float(
                decision_report[
                    "beneficial_proposals"
                ]
            ),
            float(
                decision_report[
                    "neutral_proposals"
                ]
            ),
            float(
                decision_report[
                    "harmful_proposals"
                ]
            ),
        ],
        device=(
            student_rectifier
            .outcome_prior
            .device
        ),
        dtype=(
            student_rectifier
            .outcome_prior
            .dtype
        ),
    )

    if float(
        counts.sum().item()
    ) <= 0.0:
        raise RuntimeError(
            "Training outcome counts have zero total mass."
        )

    prior = (
        student_rectifier
        .set_outcome_prior_from_counts(
            counts
        )
    )

    teacher_rectifier.set_outcome_prior(
        prior
    )

    return {
        "counts": {
            "beneficial": int(
                counts[0].item()
            ),
            "neutral": int(
                counts[1].item()
            ),
            "harmful": int(
                counts[2].item()
            ),
        },
        "prior": [
            float(value)
            for value in (
                prior
                .detach()
                .cpu()
                .tolist()
            )
        ],
    }


def build_checkpoint(
    *,
    student: nn.Module,
    teacher: nn.Module,
    objective: nn.Module,

    optimizer: SAM,
    decision_optimizer: Optional[
        torch.optim.Optimizer
    ],

    scheduler: torch.optim.lr_scheduler.ExponentialLR,
    decision_scheduler: Optional[
        torch.optim.lr_scheduler.ExponentialLR
    ],

    epoch: int,
    best_accuracy: float,
    best_macro_f1: float,
    epochs_without_improvement: int,

    config: RRLExperimentConfig,
    recipe: FrozenTrainingRecipe,
    metadata: PosterV2BuildMetadata,
    history: List[Dict[str, Any]],
) -> Dict[str, Any]:

    if config.decision_rectifier_enabled:
        for role, model in (
            ("student", student),
            ("teacher", teacher),
        ):
            keys = [
                key
                for key in model.state_dict()
                if key.startswith(
                    "rectifier."
                )
            ]

            if len(keys) != 7:
                raise RuntimeError(
                    "V2.4 checkpoint contract failure: "
                    f"{role} has {len(keys)} "
                    "rectifier state tensors; expected 7."
                )

    return {
        "format_version": (
            CHECKPOINT_FORMAT_VERSION
        ),
        "architecture": _architecture_name(config),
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

        "core_optimizer_state": (
            optimizer.state_dict()
        ),
        "decision_optimizer_state": (
            None
            if decision_optimizer is None
            else decision_optimizer.state_dict()
        ),

        "core_scheduler_state": (
            scheduler.state_dict()
        ),
        "decision_scheduler_state": (
            None
            if decision_scheduler is None
            else decision_scheduler.state_dict()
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
    decision_optimizer: Optional[
        torch.optim.Optimizer
    ],

    scheduler: torch.optim.lr_scheduler.ExponentialLR,
    decision_scheduler: Optional[
        torch.optim.lr_scheduler.ExponentialLR
    ],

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
            "Unsupported checkpoint format. "
            "RRL-P v2.4 requires format version 3."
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
        checkpoint[
            "core_optimizer_state"
        ]
    )

    _move_optimizer_state(
        optimizer,
        device,
    )

    _move_optimizer_state(
        optimizer.base_optimizer,
        device,
    )

    saved_decision = (
        checkpoint[
            "decision_optimizer_state"
        ]
    )

    if decision_optimizer is None:
        if saved_decision is not None:
            raise RuntimeError(
                "Checkpoint contains decision optimizer "
                "but current run has none."
            )
    else:
        if saved_decision is None:
            raise RuntimeError(
                "Current run requires decision optimizer "
                "but checkpoint contains none."
            )

        decision_optimizer.load_state_dict(
            saved_decision
        )

        _move_optimizer_state(
            decision_optimizer,
            device,
        )

    scheduler.load_state_dict(
        checkpoint[
            "core_scheduler_state"
        ]
    )

    saved_decision_scheduler = (
        checkpoint[
            "decision_scheduler_state"
        ]
    )

    if decision_scheduler is None:
        if saved_decision_scheduler is not None:
            raise RuntimeError(
                "Checkpoint contains decision scheduler "
                "but current run has none."
            )
    else:
        if saved_decision_scheduler is None:
            raise RuntimeError(
                "Current run requires decision scheduler "
                "but checkpoint contains none."
            )

        decision_scheduler.load_state_dict(
            saved_decision_scheduler
        )

    teacher.eval()

    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    _force_landmark_eval(
        student
    )

    _force_landmark_eval(
        teacher
    )

    return checkpoint




def train_one_epoch(
    *,
    student: nn.Module,
    teacher: nn.Module,
    objective: nn.Module,

    optimizer: SAM,
    decision_optimizer: Optional[
        torch.optim.Optimizer
    ],

    loader,
    device: torch.device,
    epoch: int,
    ema_decay: float,
    regional_weight: float,

    max_batches: Optional[int],
    log_interval: int,
) -> Dict[str, Any]:

    student.train()
    teacher.eval()

    _force_landmark_eval(
        student
    )

    _force_landmark_eval(
        teacher
    )

    first_totals = (
        _empty_loss_totals()
    )

    second_totals = (
        _empty_loss_totals()
    )

    decision_totals = {
        "total": 0.0,
        "regional": 0.0,
        "proposal": 0.0,
        "verifier": 0.0,
    }

    decision_counts = {
        "beneficial_proposals": 0,
        "neutral_proposals": 0,
        "harmful_proposals": 0,

        "accepted": 0,
        "wrong_to_correct": 0,
        "correct_to_wrong": 0,
        "wrong_to_wrong": 0,
        "net_corrections": 0,

        "verifier_predicted_beneficial": 0,
        "verifier_predicted_neutral": 0,
        "verifier_predicted_harmful": 0,
    }

    first_gradient_total = 0.0
    second_gradient_total = 0.0
    decision_gradient_total = 0.0

    first_hccdc_generator_gradient_total = 0.0
    second_hccdc_generator_gradient_total = 0.0

    order_digest = hashlib.sha256()

    predicted_utility_total = 0.0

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

        for sample_id in collated.sample_id:
            order_digest.update(
                str(sample_id).encode("utf-8")
                + b"\0"
            )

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
            decision_optimizer=(
                decision_optimizer
            ),

            batch=batch,
            ema_decay=ema_decay,
            regional_weight=(
                regional_weight
            ),
            gradient_clip_norm=None,
        )

        batch_size = int(
            batch.labels.shape[0]
        )

        first_values = (
            _loss_record(
                result.first_pass
            )
        )

        second_values = (
            _loss_record(
                result.second_pass
            )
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

        decision = (
            result.decision
        )

        for key in (
            "total",
            "regional",
            "proposal",
            "verifier",
        ):
            decision_totals[key] += (
                float(
                    getattr(
                        decision,
                        key,
                    )
                )
                * batch_size
            )

        for key in decision_counts:
            decision_counts[key] += int(
                getattr(
                    decision,
                    key,
                )
            )

        predicted_utility_total += (
            decision.mean_predicted_utility
            * batch_size
        )

        first_gradient_total += float(
            result.first_gradient_norm
        )

        second_gradient_total += float(
            result.second_gradient_norm
        )

        first_hccdc_generator_gradient_total += float(
            result.first_hccdc_generator_gradient_norm
        )

        second_hccdc_generator_gradient_total += float(
            result.second_hccdc_generator_gradient_norm
        )

        decision_gradient_total += float(
            decision.gradient_norm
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
                f"core1={first_values['total']:.6f} "
                f"core2={second_values['total']:.6f} "
                f"decision={decision.total:.6f} "
                f"grad1={float(result.first_gradient_norm):.4f} "
                f"grad2={float(result.second_gradient_norm):.4f} "
                f"hgrad1={float(result.first_hccdc_generator_gradient_norm):.4f} "
                f"hgrad2={float(result.second_hccdc_generator_gradient_norm):.4f} "
                f"dgrad={decision.gradient_norm:.4f} "
                f"accept={decision.accepted} "
                f"W2C={decision.wrong_to_correct} "
                f"C2W={decision.correct_to_wrong}",
                flush=True,
            )

    if sample_count == 0:
        raise RuntimeError(
            "Training epoch processed no samples."
        )

    elapsed = (
        time.time()
        - started
    )

    decision_report = {
        key: (
            value / sample_count
        )
        for key, value
        in decision_totals.items()
    }

    decision_report.update(
        decision_counts
    )

    decision_report[
        "mean_predicted_utility"
    ] = (
        predicted_utility_total
        / sample_count
    )

    decision_report[
        "mean_gradient_norm"
    ] = (
        decision_gradient_total
        / batch_count
    )

    return {
        "sample_count": sample_count,
        "batch_count": batch_count,

        "seconds": elapsed,
        "samples_per_second": (
            sample_count
            / elapsed
        ),

        "first_pass": (
            _average_losses(
                first_totals,
                sample_count,
            )
        ),

        "second_pass": (
            _average_losses(
                second_totals,
                sample_count,
            )
        ),

        "decision": (
            decision_report
        ),

        "mean_first_gradient_norm": (
            first_gradient_total
            / batch_count
        ),

        "mean_second_gradient_norm": (
            second_gradient_total
            / batch_count
        ),

        "mean_first_hccdc_generator_gradient_norm": (
            first_hccdc_generator_gradient_total
            / batch_count
        ),

        "mean_second_hccdc_generator_gradient_norm": (
            second_hccdc_generator_gradient_total
            / batch_count
        ),

        "sample_order_sha256": (
            order_digest.hexdigest()
        ),
    }



@torch.inference_mode()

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

    _force_landmark_eval(
        student
    )

    classification = (
        ClassificationMetricAccumulator(
            num_classes=num_classes,
            calibration_bins=15,
        )
    )

    reliability = (
        ReliabilityMetricAccumulator()
    )

    intervention = {
        "sample_count": 0,
        "global_error_count": 0,

        "beneficial_proposals": 0,
        "neutral_proposals": 0,
        "harmful_proposals": 0,

        "accepted": 0,
        "wrong_to_correct": 0,
        "correct_to_wrong": 0,
        "wrong_to_wrong": 0,

        "verifier_predicted_beneficial": 0,
        "verifier_predicted_neutral": 0,
        "verifier_predicted_harmful": 0,

        "predicted_utility_sum": 0.0,
        "balanced_predicted_utility_sum": 0.0,
    }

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
            dtype=torch.long,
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

        if output.rectifier is not None:

            rectifier = (
                output.rectifier
            )

            baseline_prediction = (
                output
                .baseline_logits
                .argmax(
                    dim=1
                )
            )

            final_prediction = (
                output
                .logits
                .argmax(
                    dim=1
                )
            )

            baseline_correct = (
                baseline_prediction
                == labels
            )

            final_correct = (
                final_prediction
                == labels
            )

            global_wrong = (
                ~baseline_correct
            )

            challenger = (
                rectifier
                .challenger_class
            )

            accepted = (
                rectifier
                .accept_mask
            )

            beneficial = (
                global_wrong
                & (
                    challenger
                    == labels
                )
            )

            neutral = (
                global_wrong
                & (
                    challenger
                    != labels
                )
            )

            harmful = (
                baseline_correct
            )

            wrong_to_correct = (
                accepted
                & global_wrong
                & final_correct
            )

            correct_to_wrong = (
                accepted
                & baseline_correct
                & (~final_correct)
            )

            wrong_to_wrong = (
                accepted
                & global_wrong
                & (~final_correct)
            )

            verifier_prediction = (
                rectifier
                .verifier_probabilities
                .argmax(
                    dim=1
                )
            )

            balanced_verifier_probabilities = (
                torch.softmax(
                    rectifier.verifier_logits,
                    dim=-1,
                )
            )

            balanced_predicted_utility = (
                balanced_verifier_probabilities[
                    :,
                    0
                ]
                - balanced_verifier_probabilities[
                    :,
                    2
                ]
            )

            batch_size = int(
                labels.shape[0]
            )

            intervention[
                "sample_count"
            ] += batch_size

            intervention[
                "global_error_count"
            ] += int(
                global_wrong
                .sum()
                .item()
            )

            intervention[
                "beneficial_proposals"
            ] += int(
                beneficial
                .sum()
                .item()
            )

            intervention[
                "neutral_proposals"
            ] += int(
                neutral
                .sum()
                .item()
            )

            intervention[
                "harmful_proposals"
            ] += int(
                harmful
                .sum()
                .item()
            )

            intervention[
                "accepted"
            ] += int(
                accepted
                .sum()
                .item()
            )

            intervention[
                "wrong_to_correct"
            ] += int(
                wrong_to_correct
                .sum()
                .item()
            )

            intervention[
                "correct_to_wrong"
            ] += int(
                correct_to_wrong
                .sum()
                .item()
            )

            intervention[
                "wrong_to_wrong"
            ] += int(
                wrong_to_wrong
                .sum()
                .item()
            )

            intervention[
                "verifier_predicted_beneficial"
            ] += int(
                (
                    verifier_prediction
                    == 0
                )
                .sum()
                .item()
            )

            intervention[
                "verifier_predicted_neutral"
            ] += int(
                (
                    verifier_prediction
                    == 1
                )
                .sum()
                .item()
            )

            intervention[
                "verifier_predicted_harmful"
            ] += int(
                (
                    verifier_prediction
                    == 2
                )
                .sum()
                .item()
            )

            intervention[
                "predicted_utility_sum"
            ] += float(
                rectifier
                .predicted_utility
                .sum()
                .item()
            )

            intervention[
                "balanced_predicted_utility_sum"
            ] += float(
                balanced_predicted_utility
                .sum()
                .item()
            )

        batch_count += 1

    elapsed = (
        time.time()
        - started
    )

    metrics = (
        classification.compute()
    )

    n = intervention[
        "sample_count"
    ]

    errors = intervention[
        "global_error_count"
    ]

    intervention_report = {
        key: value
        for key, value
        in intervention.items()
        if key
        not in {
            "predicted_utility_sum",
            "balanced_predicted_utility_sum",
        }
    }

    intervention_report[
        "net_corrections"
    ] = (
        intervention[
            "wrong_to_correct"
        ]
        - intervention[
            "correct_to_wrong"
        ]
    )

    intervention_report[
        "acceptance_rate"
    ] = (
        intervention["accepted"]
        / n
        if n
        else 0.0
    )

    intervention_report[
        "proposal_hit_rate_over_global_errors"
    ] = (
        intervention[
            "beneficial_proposals"
        ]
        / errors
        if errors
        else 0.0
    )

    intervention_report[
        "mean_predicted_utility"
    ] = (
        intervention[
            "predicted_utility_sum"
        ]
        / n
        if n
        else 0.0
    )

    intervention_report[
        "mean_balanced_predicted_utility"
    ] = (
        intervention[
            "balanced_predicted_utility_sum"
        ]
        / n
        if n
        else 0.0
    )

    if (
        getattr(
            student,
            "rectifier",
            None,
        )
        is not None
    ):
        intervention_report[
            "outcome_prior"
        ] = [
            float(value)
            for value in (
                student
                .rectifier
                .outcome_prior
                .detach()
                .cpu()
                .tolist()
            )
        ]

    return {
        "classification": metrics,

        "reliability": (
            reliability.compute()
        ),

        "intervention": (
            intervention_report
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
            decision_rectifier_enabled=(
                config.decision_rectifier_enabled
            ),
            hccdc_enabled=(
                config.hccdc_mode != "off"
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
            decision_rectifier_enabled=(
                config.decision_rectifier_enabled
            ),
            hccdc_enabled=(
                config.hccdc_mode != "off"
            ),
        )
    )

    if metadata != teacher_metadata:
        raise AssertionError(
            "Student and teacher build metadata differ."
        )

    # RRL-P v2.4 runtime contract.
    if config.decision_rectifier_enabled:
        for role, model in (
            ("student", student),
            ("teacher", teacher),
        ):
            rectifier = getattr(
                model,
                "rectifier",
                None,
            )

            rectifier_keys = [
                key
                for key in model.state_dict()
                if key.startswith(
                    "rectifier."
                )
            ]

            if rectifier is None:
                raise RuntimeError(
                    f"V2.4 contract failure: {role} "
                    "has no rectifier instance."
                )

            if len(rectifier_keys) != 7:
                raise RuntimeError(
                    f"V2.4 contract failure: {role} "
                    f"has {len(rectifier_keys)} "
                    "rectifier state tensors; expected 7."
                )

        print(
            "[V24 CONTRACT] "
            "student_rectifier_tensors="
            f"{len([k for k in student.state_dict() if k.startswith('rectifier.')])} "
            "teacher_rectifier_tensors="
            f"{len([k for k in teacher.state_dict() if k.startswith('rectifier.')])}",
            flush=True,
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

    decision_optimizer = (
        create_decision_optimizer(
            student=student,
            config=config,
        )
    )

    ownership = (
        assert_optimizer_partition(
            student=student,
            optimizer=optimizer,
            decision_optimizer=(
                decision_optimizer
            ),
            require_decision=(
                config
                .decision_rectifier_enabled
            ),
        )
    )

    print(
        "[V24 OPTIMIZER CONTRACT] "
        f"core={ownership['core_parameter_tensors']} "
        f"decision={ownership['decision_parameter_tensors']} "
        f"overlap={ownership['overlap_parameter_tensors']}",
        flush=True,
    )

    scheduler = (
        torch.optim.lr_scheduler
        .ExponentialLR(
            optimizer.base_optimizer,
            gamma=config.scheduler_gamma,
        )
    )

    decision_scheduler = (
        None
        if decision_optimizer is None
        else (
            torch.optim.lr_scheduler
            .ExponentialLR(
                decision_optimizer,
                gamma=config.scheduler_gamma,
            )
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
            decision_optimizer=(
                decision_optimizer
            ),
            scheduler=scheduler,
            decision_scheduler=(
                decision_scheduler
            ),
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

        decision_learning_rate_before = (
            None
            if decision_optimizer is None
            else float(
                decision_optimizer
                .param_groups[0]["lr"]
            )
        )

        decision_lr_text = (
            "OFF"
            if decision_learning_rate_before is None
            else (
                f"{decision_learning_rate_before:.10g}"
            )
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
            f"core_lr={learning_rate_before:.10g} "
            f"decision_lr={decision_lr_text}",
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
            decision_optimizer=(
                decision_optimizer
            ),
            loader=loaders.train_loader,
            device=device,
            epoch=epoch + 1,
            ema_decay=config.ema_decay,
            regional_weight=(
                config.lambda_regional
            ),
            max_batches=(
                config.max_train_batches
            ),
            log_interval=(
                config.log_interval
            ),
        )

        if config.decision_rectifier_enabled:
            prior_update = (
                update_rectifier_outcome_prior_from_training(
                    student=student,
                    teacher=teacher,
                    decision_report=(
                        training_report[
                            "decision"
                        ]
                    ),
                )
            )

            training_report[
                "decision"
            ][
                "outcome_prior_counts"
            ] = (
                prior_update[
                    "counts"
                ]
            )

            training_report[
                "decision"
            ][
                "outcome_prior_after_epoch"
            ] = (
                prior_update[
                    "prior"
                ]
            )

            print(
                "[V24 PRIOR] "
                f"B={prior_update['counts']['beneficial']} "
                f"N={prior_update['counts']['neutral']} "
                f"H={prior_update['counts']['harmful']} "
                f"prior={prior_update['prior']}",
                flush=True,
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

        if decision_scheduler is not None:
            decision_scheduler.step()

        learning_rate_after = float(
            optimizer
            .base_optimizer
            .param_groups[0]["lr"]
        )

        decision_learning_rate_after = (
            None
            if decision_optimizer is None
            else float(
                decision_optimizer
                .param_groups[0]["lr"]
            )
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
            "decision_learning_rate_before": (
                decision_learning_rate_before
            ),
            "decision_learning_rate_after": (
                decision_learning_rate_after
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
            decision_optimizer=(
                decision_optimizer
            ),
            scheduler=scheduler,
            decision_scheduler=(
                decision_scheduler
            ),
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

        if (epoch + 1) in {
            40,
            200,
        }:
            _atomic_torch_save(
                checkpoint_state,
                checkpoint_dir
                / f"epoch_{epoch + 1:03d}.pth",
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

        intervention = (
            evaluation_report[
                "intervention"
            ]
        )

        print(
            "[INTERVENTION] "
            f"proposal_hits={intervention['beneficial_proposals']} "
            f"accepted={intervention['accepted']} "
            f"W2C={intervention['wrong_to_correct']} "
            f"C2W={intervention['correct_to_wrong']} "
            f"W2W={intervention['wrong_to_wrong']} "
            f"net={intervention['net_corrections']} "
            f"accept_rate={intervention['acceptance_rate']:.6f} "
            f"U={intervention['mean_predicted_utility']:+.6f} "
            f"Ubal={intervention['mean_balanced_predicted_utility']:+.6f}",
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
        "architecture": _architecture_name(config),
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
