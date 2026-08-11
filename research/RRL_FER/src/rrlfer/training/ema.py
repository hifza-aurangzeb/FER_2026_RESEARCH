"""Exponential-moving-average teacher utilities for RRL-FER."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class EMAUpdateSummary:
    """Summary of one EMA update."""

    decay: float
    updated_parameters: int
    copied_buffers: int


def prepare_ema_teacher(
    student: nn.Module,
    teacher: nn.Module,
) -> None:
    """Initialize and freeze an EMA teacher from the student."""

    teacher.load_state_dict(
        student.state_dict(),
        strict=True,
    )

    teacher.requires_grad_(False)
    teacher.eval()

    if hasattr(teacher, "bridge"):
        baseline = teacher.bridge.baseline

        if hasattr(baseline, "face_landback"):
            baseline.face_landback.eval()


@torch.no_grad()
def update_ema_teacher(
    student: nn.Module,
    teacher: nn.Module,
    *,
    decay: float,
    copy_buffers: bool = True,
) -> EMAUpdateSummary:
    """Update teacher parameters after a completed optimizer step."""

    if decay < 0.0 or decay >= 1.0:
        raise ValueError(
            "EMA decay must lie in [0, 1)."
        )

    student_parameters: Dict[str, Tensor] = dict(
        student.named_parameters()
    )

    teacher_parameters: Dict[str, Tensor] = dict(
        teacher.named_parameters()
    )

    if student_parameters.keys() != teacher_parameters.keys():
        raise RuntimeError(
            "Student and teacher parameter contracts differ."
        )

    updated_parameters = 0

    for name, teacher_parameter in teacher_parameters.items():
        student_parameter = student_parameters[name].detach()

        teacher_parameter.mul_(decay).add_(
            student_parameter.to(
                device=teacher_parameter.device,
                dtype=teacher_parameter.dtype,
            ),
            alpha=1.0 - decay,
        )

        updated_parameters += 1

    copied_buffers = 0

    if copy_buffers:
        student_buffers = dict(
            student.named_buffers()
        )

        teacher_buffers = dict(
            teacher.named_buffers()
        )

        if student_buffers.keys() != teacher_buffers.keys():
            raise RuntimeError(
                "Student and teacher buffer contracts differ."
            )

        for name, teacher_buffer in teacher_buffers.items():
            teacher_buffer.copy_(
                student_buffers[name].detach().to(
                    device=teacher_buffer.device,
                    dtype=teacher_buffer.dtype,
                )
            )

            copied_buffers += 1

    teacher.requires_grad_(False)
    teacher.eval()

    if hasattr(teacher, "bridge"):
        baseline = teacher.bridge.baseline

        if hasattr(baseline, "face_landback"):
            baseline.face_landback.eval()

    return EMAUpdateSummary(
        decay=float(decay),
        updated_parameters=updated_parameters,
        copied_buffers=copied_buffers,
    )
