"""Optimization-isolated two-view RRL-P v2.4 training step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional

import torch
from torch import Tensor, nn

from rrlfer.models.crrf import (
    CRRFTrainingObjective,
)
from rrlfer.models.crrf.regional_rectifier import (
    OUTCOME_BENEFICIAL,
    OUTCOME_HARMFUL,
    OUTCOME_NEUTRAL,
    regional_decision_loss,
)

from .ema import (
    EMAUpdateSummary,
    update_ema_teacher,
)


@dataclass(frozen=True)
class LossSnapshot:
    total: float
    classification: float
    rectifier: float
    regional: float

    hccdc_sufficiency: float
    hccdc_dynamic_penalty: float

    availability: float
    stability: float
    usefulness: float


@dataclass(frozen=True)
class DecisionSnapshot:
    total: float
    regional: float
    proposal: float
    verifier: float
    gradient_norm: float

    beneficial_proposals: int
    neutral_proposals: int
    harmful_proposals: int

    accepted: int
    wrong_to_correct: int
    correct_to_wrong: int
    wrong_to_wrong: int
    net_corrections: int

    verifier_predicted_beneficial: int
    verifier_predicted_neutral: int
    verifier_predicted_harmful: int

    mean_predicted_utility: float


@dataclass(frozen=True)
class SAMTrainingStepResult:
    first_pass: LossSnapshot
    second_pass: LossSnapshot
    decision: DecisionSnapshot

    first_gradient_norm: float
    second_gradient_norm: float

    first_hccdc_generator_gradient_norm: float
    second_hccdc_generator_gradient_norm: float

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

    batch_size = (
        views.student.image.shape[0]
    )

    if (
        labels.ndim != 1
        or labels.shape[0] != batch_size
    ):
        raise ValueError(
            "Labels must have shape [B] matching the view batch."
        )

    return PreparedCRRFBatch(
        student_image=(
            views.student.image.to(
                device,
                non_blocking=True,
            )
        ),
        teacher_image=(
            views.teacher.image.to(
                device,
                non_blocking=True,
            )
        ),
        student_support=(
            views.student.valid_support.to(
                device,
                non_blocking=True,
            )
        ),
        teacher_support=(
            views.teacher.valid_support.to(
                device,
                non_blocking=True,
            )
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


def _loss_snapshot(
    loss_output: Any,
) -> LossSnapshot:

    return LossSnapshot(
        total=float(
            loss_output
            .total_loss
            .detach()
            .item()
        ),
        classification=float(
            loss_output
            .classification_loss
            .detach()
            .item()
        ),
        rectifier=float(
            loss_output
            .rectifier_classification_loss
            .detach()
            .item()
        ),
        regional=float(
            loss_output
            .regional_classification_loss
            .detach()
            .item()
        ),
        hccdc_sufficiency=float(
            getattr(
                loss_output,
                "hccdc_sufficiency_loss",
                loss_output.total_loss.new_zeros(()),
            )
            .detach()
            .item()
        ),
        hccdc_dynamic_penalty=float(
            getattr(
                loss_output,
                "hccdc_dynamic_penalty",
                loss_output.total_loss.new_zeros(()),
            )
            .detach()
            .item()
        ),
        availability=float(
            loss_output
            .availability_loss
            .detach()
            .item()
        ),
        stability=float(
            loss_output
            .stability_loss
            .detach()
            .item()
        ),
        usefulness=float(
            loss_output
            .usefulness_loss
            .detach()
            .item()
        ),
    )


def _optimizer_parameters(
    optimizer,
) -> list[nn.Parameter]:

    return [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]


def _hccdc_generator_parameters(
    student: nn.Module,
) -> list[nn.Parameter]:
    """Return only trainable H-CCDC dynamic-generator parameters.

    This helper is telemetry-only. It does not modify optimizer ownership.

    Legacy/non-H-CCDC models return an empty list, which maps to an exact
    zero gradient norm through _gradient_norm().
    """

    hccdc = getattr(
        student,
        "hccdc",
        None,
    )

    if hccdc is None:
        return []

    generator = getattr(
        hccdc,
        "dynamic_generator",
        None,
    )

    if generator is None:
        raise RuntimeError(
            "H-CCDC module exists but dynamic_generator is absent."
        )

    return [
        parameter
        for parameter
        in generator.parameters()
        if parameter.requires_grad
    ]


def _gradient_norm(
    parameters: Iterable[nn.Parameter],
) -> Tensor:

    squared_norm = None

    for parameter in parameters:
        gradient = parameter.grad

        if gradient is None:
            continue

        contribution = (
            gradient
            .detach()
            .float()
            .square()
            .sum()
        )

        squared_norm = (
            contribution
            if squared_norm is None
            else squared_norm + contribution
        )

    if squared_norm is None:
        return torch.tensor(
            0.0
        )

    return torch.sqrt(
        squared_norm
    )


def _has_gradient(
    parameter: nn.Parameter,
) -> bool:

    if parameter.grad is None:
        return False

    return bool(
        torch.count_nonzero(
            parameter.grad.detach()
        ).item()
    )


def _assert_no_rectifier_gradient(
    student: nn.Module,
) -> None:

    offenders = [
        name
        for name, parameter
        in student.named_parameters()
        if (
            name.startswith(
                "rectifier."
            )
            and _has_gradient(
                parameter
            )
        )
    ]

    if offenders:
        raise RuntimeError(
            "V2.4 CORE isolation failure: "
            "rectifier gradients appeared during SAM: "
            + ", ".join(
                offenders[:8]
            )
        )


def _assert_no_core_gradient(
    student: nn.Module,
) -> None:

    offenders = [
        name
        for name, parameter
        in student.named_parameters()
        if (
            not name.startswith(
                "rectifier."
            )
            and _has_gradient(
                parameter
            )
        )
    ]

    if offenders:
        raise RuntimeError(
            "V2.4 DECISION isolation failure: "
            "core gradients appeared during decision update: "
            + ", ".join(
                offenders[:8]
            )
        )


def _enforce_training_modes(
    student: nn.Module,
    teacher: nn.Module,
) -> None:

    student.train()
    teacher.eval()

    for model in (
        student,
        teacher,
    ):
        if hasattr(
            model,
            "bridge",
        ):
            baseline = (
                model.bridge.baseline
            )

            if hasattr(
                baseline,
                "face_landback",
            ):
                baseline.face_landback.eval()



def _student_forward(
    student: nn.Module,
    batch: PreparedCRRFBatch,
):
    """Student forward compatible with both legacy CRRF and v2.4."""

    rectifier_present = (
        getattr(
            student,
            "rectifier",
            None,
        )
        is not None
    )

    return student(
        batch.student_image,
        face_support=(
            batch.student_support
        ),
        enable_crrf=True,
        enable_decision_rectifier=(
            rectifier_present
        ),
        detach_reliability_for_fusion=True,
    )




@torch.no_grad()
def _teacher_forward(
    teacher: nn.Module,
    batch: PreparedCRRFBatch,
):
    """Teacher forward compatible with both legacy CRRF and v2.4."""

    rectifier_present = (
        getattr(
            teacher,
            "rectifier",
            None,
        )
        is not None
    )

    return teacher(
        batch.teacher_image,
        face_support=(
            batch.teacher_support
        ),
        enable_crrf=True,
        enable_decision_rectifier=(
            rectifier_present
        ),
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
        student_valid_support=(
            batch.student_support
        ),
        student_degradation_field=(
            batch.student_degradation
        ),
        teacher_valid_support=(
            batch.teacher_support
        ),
        teacher_degradation_field=(
            batch.teacher_degradation
        ),
        teacher_view_permutation=(
            batch.teacher_region_permutation
        ),
    )


def _empty_decision_snapshot() -> DecisionSnapshot:

    return DecisionSnapshot(
        total=0.0,
        regional=0.0,
        proposal=0.0,
        verifier=0.0,
        gradient_norm=0.0,

        beneficial_proposals=0,
        neutral_proposals=0,
        harmful_proposals=0,

        accepted=0,
        wrong_to_correct=0,
        correct_to_wrong=0,
        wrong_to_wrong=0,
        net_corrections=0,

        verifier_predicted_beneficial=0,
        verifier_predicted_neutral=0,
        verifier_predicted_harmful=0,

        mean_predicted_utility=0.0,
    )


def _make_decision_snapshot(
    *,
    student_output: Any,
    labels: Tensor,
    loss_output: Any,
    gradient_norm: Tensor,
) -> DecisionSnapshot:

    rectifier = (
        student_output.rectifier
    )

    if rectifier is None:
        raise RuntimeError(
            "Decision telemetry requires an active rectifier."
        )

    baseline_prediction = (
        student_output
        .baseline_logits
        .detach()
        .argmax(
            dim=1
        )
    )

    final_prediction = (
        student_output
        .logits
        .detach()
        .argmax(
            dim=1
        )
    )

    labels = labels.detach()

    baseline_correct = (
        baseline_prediction
        == labels
    )

    final_correct = (
        final_prediction
        == labels
    )

    accepted = (
        rectifier
        .accept_mask
        .detach()
    )

    wrong_to_correct = (
        accepted
        & (~baseline_correct)
        & final_correct
    )

    correct_to_wrong = (
        accepted
        & baseline_correct
        & (~final_correct)
    )

    wrong_to_wrong = (
        accepted
        & (~baseline_correct)
        & (~final_correct)
    )

    verifier_prediction = (
        rectifier
        .verifier_probabilities
        .detach()
        .argmax(
            dim=1
        )
    )

    w2c = int(
        wrong_to_correct
        .sum()
        .item()
    )

    c2w = int(
        correct_to_wrong
        .sum()
        .item()
    )

    return DecisionSnapshot(
        total=float(
            loss_output
            .total_loss
            .detach()
            .item()
        ),
        regional=float(
            loss_output
            .regional_loss
            .detach()
            .item()
        ),
        proposal=float(
            loss_output
            .proposal_loss
            .detach()
            .item()
        ),
        verifier=float(
            loss_output
            .verifier_loss
            .detach()
            .item()
        ),
        gradient_norm=float(
            gradient_norm
            .detach()
            .item()
        ),

        beneficial_proposals=int(
            loss_output
            .beneficial_count
        ),
        neutral_proposals=int(
            loss_output
            .neutral_count
        ),
        harmful_proposals=int(
            loss_output
            .harmful_count
        ),

        accepted=int(
            accepted
            .sum()
            .item()
        ),
        wrong_to_correct=w2c,
        correct_to_wrong=c2w,
        wrong_to_wrong=int(
            wrong_to_wrong
            .sum()
            .item()
        ),
        net_corrections=(
            w2c - c2w
        ),

        verifier_predicted_beneficial=int(
            (
                verifier_prediction
                == OUTCOME_BENEFICIAL
            )
            .sum()
            .item()
        ),
        verifier_predicted_neutral=int(
            (
                verifier_prediction
                == OUTCOME_NEUTRAL
            )
            .sum()
            .item()
        ),
        verifier_predicted_harmful=int(
            (
                verifier_prediction
                == OUTCOME_HARMFUL
            )
            .sum()
            .item()
        ),

        mean_predicted_utility=float(
            rectifier
            .predicted_utility
            .detach()
            .mean()
            .item()
        ),
    )


def run_crrf_sam_step(
    *,
    student: nn.Module,
    teacher: nn.Module,
    objective: CRRFTrainingObjective,
    optimizer: Any,
    decision_optimizer: Optional[
        torch.optim.Optimizer
    ] = None,
    batch: PreparedCRRFBatch,
    ema_decay: float,
    regional_weight: float = 0.5,
    gradient_clip_norm: Optional[
        float
    ] = None,
) -> SAMTrainingStepResult:
    """CORE SAM -> isolated decision Adam -> EMA."""

    if not hasattr(
        optimizer,
        "first_step",
    ):
        raise TypeError(
            "Optimizer does not expose SAM first_step()."
        )

    if not hasattr(
        optimizer,
        "second_step",
    ):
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

    optimizer.zero_grad(
        set_to_none=True
    )

    if decision_optimizer is not None:
        decision_optimizer.zero_grad(
            set_to_none=True
        )

    teacher_output = (
        _teacher_forward(
            teacher,
            batch,
        )
    )

    # ==================================================================
    # CORE SAM PASS 1
    # ==================================================================

    first_student_output = (
        _student_forward(
            student,
            batch,
        )
    )

    first_loss = (
        _compute_objective(
            objective,
            first_student_output,
            teacher_output,
            batch,
        )
    )

    if not bool(
        torch.isfinite(
            first_loss.total_loss
        )
    ):
        raise FloatingPointError(
            "First SAM loss is non-finite."
        )

    first_loss.total_loss.backward()

    _assert_no_rectifier_gradient(
        student
    )

    first_gradient_norm = (
        _gradient_norm(
            _optimizer_parameters(
                optimizer
            )
        )
    )

    first_hccdc_generator_gradient_norm = (
        _gradient_norm(
            _hccdc_generator_parameters(
                student
            )
        )
    )

    if not bool(
        torch.isfinite(
            first_gradient_norm
        )
    ):
        raise FloatingPointError(
            "First SAM gradient norm is non-finite."
        )

    if not bool(
        torch.isfinite(
            first_hccdc_generator_gradient_norm
        )
    ):
        raise FloatingPointError(
            "First H-CCDC generator gradient norm is non-finite."
        )

    if gradient_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(
            _optimizer_parameters(
                optimizer
            ),
            max_norm=gradient_clip_norm,
        )

    optimizer.first_step(
        zero_grad=True
    )

    _enforce_training_modes(
        student,
        teacher,
    )

    # ==================================================================
    # CORE SAM PASS 2
    # ==================================================================

    second_student_output = (
        _student_forward(
            student,
            batch,
        )
    )

    second_loss = (
        _compute_objective(
            objective,
            second_student_output,
            teacher_output,
            batch,
        )
    )

    if not bool(
        torch.isfinite(
            second_loss.total_loss
        )
    ):
        raise FloatingPointError(
            "Second SAM loss is non-finite."
        )

    second_loss.total_loss.backward()

    _assert_no_rectifier_gradient(
        student
    )

    second_gradient_norm = (
        _gradient_norm(
            _optimizer_parameters(
                optimizer
            )
        )
    )

    second_hccdc_generator_gradient_norm = (
        _gradient_norm(
            _hccdc_generator_parameters(
                student
            )
        )
    )

    if not bool(
        torch.isfinite(
            second_gradient_norm
        )
    ):
        raise FloatingPointError(
            "Second SAM gradient norm is non-finite."
        )

    if not bool(
        torch.isfinite(
            second_hccdc_generator_gradient_norm
        )
    ):
        raise FloatingPointError(
            "Second H-CCDC generator gradient norm is non-finite."
        )

    if gradient_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(
            _optimizer_parameters(
                optimizer
            ),
            max_norm=gradient_clip_norm,
        )

    optimizer.second_step(
        zero_grad=True
    )

    # ==================================================================
    # ISOLATED DECISION STEP
    # ==================================================================

    decision_snapshot = (
        _empty_decision_snapshot()
    )

    if decision_optimizer is not None:

        decision_optimizer.zero_grad(
            set_to_none=True
        )

        # Fresh core evidence AFTER the core SAM update.
        decision_student_output = (
            _student_forward(
                student,
                batch,
            )
        )

        if (
            decision_student_output.rectifier
            is None
        ):
            raise RuntimeError(
                "Decision optimizer exists but rectifier output is absent."
            )

        if (
            decision_student_output.crrf
            is None
        ):
            raise RuntimeError(
                "Decision optimizer requires CRRF output."
            )

        decision_loss = (
            regional_decision_loss(
                output=(
                    decision_student_output
                    .rectifier
                ),
                labels=batch.labels,
                reliability=(
                    decision_student_output
                    .crrf
                    .effective_reliability
                ),
                regional_weight=(
                    regional_weight
                ),
            )
        )

        if not bool(
            torch.isfinite(
                decision_loss.total_loss
            )
        ):
            raise FloatingPointError(
                "Decision loss is non-finite."
            )

        decision_loss.total_loss.backward()

        _assert_no_core_gradient(
            student
        )

        decision_gradient_norm = (
            _gradient_norm(
                _optimizer_parameters(
                    decision_optimizer
                )
            )
        )

        if not bool(
            torch.isfinite(
                decision_gradient_norm
            )
        ):
            raise FloatingPointError(
                "Decision gradient norm is non-finite."
            )

        decision_snapshot = (
            _make_decision_snapshot(
                student_output=(
                    decision_student_output
                ),
                labels=batch.labels,
                loss_output=(
                    decision_loss
                ),
                gradient_norm=(
                    decision_gradient_norm
                ),
            )
        )

        decision_optimizer.step()

        decision_optimizer.zero_grad(
            set_to_none=True
        )

    # ==================================================================
    # EMA ONLY AFTER BOTH OWNERS HAVE UPDATED
    # ==================================================================

    ema_summary = (
        update_ema_teacher(
            student,
            teacher,
            decay=ema_decay,
            copy_buffers=True,
        )
    )

    return SAMTrainingStepResult(
        first_pass=(
            _loss_snapshot(
                first_loss
            )
        ),
        second_pass=(
            _loss_snapshot(
                second_loss
            )
        ),
        decision=decision_snapshot,
        first_gradient_norm=float(
            first_gradient_norm.item()
        ),
        second_gradient_norm=float(
            second_gradient_norm.item()
        ),
        first_hccdc_generator_gradient_norm=float(
            first_hccdc_generator_gradient_norm.item()
        ),
        second_hccdc_generator_gradient_norm=float(
            second_hccdc_generator_gradient_norm.item()
        ),
        ema_update=ema_summary,
    )
