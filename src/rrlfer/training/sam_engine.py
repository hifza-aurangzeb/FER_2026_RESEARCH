"""SAM-compatible two-view RRL-P training step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
from torch import Tensor, nn

from rrlfer.models.crrf import CRRFTrainingObjective

from .ema import (
    EMAUpdateSummary,
    update_ema_teacher,
)


@dataclass(frozen=True)
class LossSnapshot:
    total: float
    classification: float
    availability: float
    stability: float
    usefulness: float


@dataclass(frozen=True)
class SAMTrainingStepResult:
    """Metrics from one complete two-pass SAM update."""

    first_pass: LossSnapshot
    second_pass: LossSnapshot
    first_gradient_norm: float
    second_gradient_norm: float
    ema_update: EMAUpdateSummary


@dataclass
class PreparedCRRFBatch:
    student_image: Tensor
    teacher_image: Tensor
    student_support: Tensor
    teacher_support: Tensor
    student_degradation: Tensor
    teacher_degradation: Tensor
    teacher_region_permutation: Tensor
    labels: Tensor


def prepare_crrf_batch(
    views: Any,
    labels: Tensor,
    device: torch.device,
) -> PreparedCRRFBatch:
    """Move a collated CRRF two-view batch onto one device."""

    batch_size = views.student.image.shape[0]

    if labels.ndim != 1 or labels.shape[0] != batch_size:
        raise ValueError(
            "Labels must have shape [B] matching the view batch."
        )

    return PreparedCRRFBatch(
        student_image=views.student.image.to(
            device,
            non_blocking=True,
        ),
        teacher_image=views.teacher.image.to(
            device,
            non_blocking=True,
        ),
        student_support=views.student.valid_support.to(
            device,
            non_blocking=True,
        ),
        teacher_support=views.teacher.valid_support.to(
            device,
            non_blocking=True,
        ),
        student_degradation=(
            views.student.degradation_field.to(
                device,
                non_blocking=True,
            )
        ),
        teacher_degradation=(
            views.teacher.degradation_field.to(
                device,
                non_blocking=True,
            )
        ),
        teacher_region_permutation=(
            views.teacher_region_permutation.to(
                device,
                non_blocking=True,
            )
        ),
        labels=labels.to(
            device=device,
            dtype=torch.long,
            non_blocking=True,
        ),
    )


def _loss_snapshot(loss_output: Any) -> LossSnapshot:
    return LossSnapshot(
        total=float(
            loss_output.total_loss.detach().item()
        ),
        classification=float(
            loss_output.classification_loss.detach().item()
        ),
        availability=float(
            loss_output.availability_loss.detach().item()
        ),
        stability=float(
            loss_output.stability_loss.detach().item()
        ),
        usefulness=float(
            loss_output.usefulness_loss.detach().item()
        ),
    )


def _gradient_norm(model: nn.Module) -> Tensor:
    squared_norm = None

    for parameter in model.parameters():
        gradient = parameter.grad

        if gradient is None:
            continue

        detached = gradient.detach().float()
        contribution = detached.square().sum()

        squared_norm = (
            contribution
            if squared_norm is None
            else squared_norm + contribution
        )

    if squared_norm is None:
        return torch.tensor(0.0)

    return torch.sqrt(squared_norm)


def _enforce_training_modes(
    student: nn.Module,
    teacher: nn.Module,
) -> None:
    student.train()
    teacher.eval()

    # MobileFaceNet is frozen in the reproduced POSTER++ contract.
    for model in (student, teacher):
        if hasattr(model, "bridge"):
            baseline = model.bridge.baseline

            if hasattr(baseline, "face_landback"):
                baseline.face_landback.eval()


def _student_forward(
    student: nn.Module,
    batch: PreparedCRRFBatch,
):
    return student(
        batch.student_image,
        face_support=batch.student_support,
        enable_crrf=True,
        detach_reliability_for_fusion=True,
    )


@torch.no_grad()
def _teacher_forward(
    teacher: nn.Module,
    batch: PreparedCRRFBatch,
):
    return teacher(
        batch.teacher_image,
        face_support=batch.teacher_support,
        enable_crrf=True,
        detach_reliability_for_fusion=True,
    )


def _compute_objective(
    objective: CRRFTrainingObjective,
    student_output: Any,
    teacher_output: Any,
    batch: PreparedCRRFBatch,
):
    return objective(
        student_output=student_output,
        teacher_output=teacher_output,
        labels=batch.labels,
        student_valid_support=batch.student_support,
        student_degradation_field=(
            batch.student_degradation
        ),
        teacher_valid_support=batch.teacher_support,
        teacher_degradation_field=(
            batch.teacher_degradation
        ),
        teacher_view_permutation=(
            batch.teacher_region_permutation
        ),
    )


def run_crrf_sam_step(
    *,
    student: nn.Module,
    teacher: nn.Module,
    objective: CRRFTrainingObjective,
    optimizer: Any,
    batch: PreparedCRRFBatch,
    ema_decay: float,
    gradient_clip_norm: Optional[float] = None,
) -> SAMTrainingStepResult:
    """Run both SAM passes and then update the EMA teacher."""

    if not hasattr(optimizer, "first_step"):
        raise TypeError(
            "Optimizer does not expose SAM first_step()."
        )

    if not hasattr(optimizer, "second_step"):
        raise TypeError(
            "Optimizer does not expose SAM second_step()."
        )

    if (
        gradient_clip_norm is not None
        and gradient_clip_norm <= 0
    ):
        raise ValueError(
            "gradient_clip_norm must be positive."
        )

    _enforce_training_modes(
        student,
        teacher,
    )

    optimizer.zero_grad(set_to_none=True)

    # One stable teacher target is reused across both SAM passes.
    teacher_output = _teacher_forward(
        teacher,
        batch,
    )

    first_student_output = _student_forward(
        student,
        batch,
    )

    first_loss = _compute_objective(
        objective,
        first_student_output,
        teacher_output,
        batch,
    )

    if not bool(torch.isfinite(first_loss.total_loss)):
        raise FloatingPointError(
            "First SAM loss is non-finite."
        )

    first_loss.total_loss.backward()

    first_gradient_norm = _gradient_norm(student)

    if not bool(torch.isfinite(first_gradient_norm)):
        raise FloatingPointError(
            "First SAM gradient norm is non-finite."
        )

    if gradient_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(
            student.parameters(),
            max_norm=gradient_clip_norm,
        )

    optimizer.first_step(zero_grad=True)

    _enforce_training_modes(
        student,
        teacher,
    )

    second_student_output = _student_forward(
        student,
        batch,
    )

    second_loss = _compute_objective(
        objective,
        second_student_output,
        teacher_output,
        batch,
    )

    if not bool(torch.isfinite(second_loss.total_loss)):
        raise FloatingPointError(
            "Second SAM loss is non-finite."
        )

    second_loss.total_loss.backward()

    second_gradient_norm = _gradient_norm(student)

    if not bool(torch.isfinite(second_gradient_norm)):
        raise FloatingPointError(
            "Second SAM gradient norm is non-finite."
        )

    if gradient_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(
            student.parameters(),
            max_norm=gradient_clip_norm,
        )

    optimizer.second_step(zero_grad=True)

    ema_summary = update_ema_teacher(
        student,
        teacher,
        decay=ema_decay,
        copy_buffers=True,
    )

    return SAMTrainingStepResult(
        first_pass=_loss_snapshot(first_loss),
        second_pass=_loss_snapshot(second_loss),
        first_gradient_norm=float(
            first_gradient_norm.item()
        ),
        second_gradient_norm=float(
            second_gradient_norm.item()
        ),
        ema_update=ema_summary,
    )
