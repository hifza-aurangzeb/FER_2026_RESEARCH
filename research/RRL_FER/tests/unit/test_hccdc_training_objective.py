"""Frozen Stage-II objective contracts for H-CCDC."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from rrlfer.models.crrf import (
    CRRFLossWeights,
    CRRFTrainingObjective,
)

from rrlfer.models.crrf.training_objective import (
    HCCDC_LAMBDA_DELTA,
    HCCDC_LAMBDA_SUFF,
)

from rrlfer.models.rrl_poster import (
    RRLPoster,
)

from tests.unit.test_rrl_poster_integration import (
    FakePoster,
)


def build_model(
    *,
    hccdc: bool,
) -> RRLPoster:

    return RRLPoster(
        baseline=FakePoster(
            embed_dim=64,
            num_classes=7,
        ),
        num_classes=7,
        middle_channels=128,
        embed_dim=64,
        num_regions=6,
        reliability_hidden_dim=32,
        initial_residual_scale=1e-3,
        crrf_enabled=True,
        classification_fusion_enabled=(
            not hccdc
        ),
        decision_rectifier_enabled=False,
        hccdc_enabled=hccdc,
    )


def make_outputs(
    *,
    hccdc: bool,
):
    torch.manual_seed(
        20260810
    )

    student = build_model(
        hccdc=hccdc
    )

    teacher = build_model(
        hccdc=hccdc
    )

    teacher.load_state_dict(
        student.state_dict(),
        strict=True,
    )

    student.train()
    teacher.eval()

    student_image = torch.randn(
        3,
        3,
        32,
        32,
    )

    teacher_image = torch.flip(
        student_image,
        dims=(-1,),
    )

    student_landmarks = (
        0.1
        + 0.8
        * torch.rand(
            3,
            68,
            2,
        )
    )

    teacher_landmarks = (
        student_landmarks.clone()
    )

    teacher_landmarks[..., 0] = (
        1.0
        - teacher_landmarks[..., 0]
    )

    student_output = student(
        student_image,
        landmarks=student_landmarks,
        enable_crrf=True,
        enable_classification_fusion=(
            False
            if hccdc
            else True
        ),
        enable_decision_rectifier=False,
        enable_hccdc=hccdc,
    )

    with torch.no_grad():
        teacher_output = teacher(
            teacher_image,
            landmarks=teacher_landmarks,
            enable_crrf=True,
            enable_classification_fusion=(
                False
                if hccdc
                else True
            ),
            enable_decision_rectifier=False,
            enable_hccdc=hccdc,
        )

    support = torch.ones(
        3,
        1,
        14,
        14,
    )

    degradation = torch.zeros_like(
        support
    )

    degradation[
        :,
        :,
        3:7,
        5:9,
    ] = 0.75

    labels = torch.tensor(
        [
            0,
            2,
            5,
        ],
        dtype=torch.long,
    )

    return {
        "student": student,
        "teacher": teacher,
        "student_output": (
            student_output
        ),
        "teacher_output": (
            teacher_output
        ),
        "support": support,
        "degradation": degradation,
        "labels": labels,
    }


def call_objective(
    objective,
    values,
):
    return objective(
        student_output=(
            values[
                "student_output"
            ]
        ),
        teacher_output=(
            values[
                "teacher_output"
            ]
        ),
        labels=values["labels"],
        student_valid_support=(
            values["support"]
        ),
        student_degradation_field=(
            values["degradation"]
        ),
        teacher_valid_support=(
            values["support"]
        ),
        teacher_degradation_field=(
            torch.zeros_like(
                values["degradation"]
            )
        ),
    )


def weights():
    return CRRFLossWeights(
        classification=1.0,
        availability=0.2,
        stability=0.3,
        usefulness=0.4,
    )


def grounded_total(
    output,
):
    w = weights()

    return (
        w.classification
        * output.classification_loss
        + w.availability
        * output.availability_loss
        + w.stability
        * output.stability_loss
        + w.usefulness
        * output.usefulness_loss
    )


def test_frozen_hccdc_constants():
    assert HCCDC_LAMBDA_DELTA == 0.01
    assert HCCDC_LAMBDA_SUFF == 1.0


@pytest.mark.parametrize(
    "mode",
    [
        "bad",
        "C3",
        "",
    ],
)
def test_invalid_hccdc_mode_rejected(
    mode,
):
    with pytest.raises(
        ValueError,
        match="hccdc_mode",
    ):
        CRRFTrainingObjective(
            hccdc_mode=mode
        )


def test_legacy_mode_preserves_baseline_ce():
    values = make_outputs(
        hccdc=False
    )

    objective = CRRFTrainingObjective(
        loss_weights=weights(),
        hccdc_mode="off",
    )

    output = call_objective(
        objective,
        values,
    )

    expected = F.cross_entropy(
        values[
            "student_output"
        ].baseline_logits,
        values["labels"],
    )

    torch.testing.assert_close(
        output.classification_loss,
        expected,
        atol=0.0,
        rtol=0.0,
    )

    assert (
        output
        .hccdc_dynamic_penalty
        .item()
        == 0.0
    )

    assert (
        output
        .hccdc_sufficiency_loss
        .item()
        == 0.0
    )

    torch.testing.assert_close(
        output.total_loss,
        grounded_total(output),
        atol=1e-7,
        rtol=1e-7,
    )


def test_c1_uses_dynamic_logits_and_exact_total():
    values = make_outputs(
        hccdc=True
    )

    student = values["student"]

    assert student.hccdc is not None

    # The H-CCDC generator is shared across classes. Changing only its
    # final scalar-output bias would add the SAME constant to every class
    # score, which cannot change softmax cross-entropy.
    #
    # For this wiring test we therefore create an explicit class-specific
    # final-logit perturbation while preserving the genuine H-CCDC output
    # and all CRRF evidence fields. The purpose is solely to prove that
    # hccdc_mode="c1" consumes student_output.logits rather than
    # student_output.baseline_logits.
    from dataclasses import replace

    original_output = values[
        "student_output"
    ]

    class_shift = torch.tensor(
        [
            0.00,
            0.35,
            -0.20,
            0.15,
            -0.10,
            0.25,
            -0.30,
        ],
        device=original_output.logits.device,
        dtype=original_output.logits.dtype,
    )

    shifted_logits = (
        original_output.logits
        + class_shift.unsqueeze(0)
    )

    values[
        "student_output"
    ] = replace(
        original_output,
        logits=shifted_logits,
        probabilities=torch.softmax(
            shifted_logits,
            dim=-1,
        ),
    )

    objective = CRRFTrainingObjective(
        loss_weights=weights(),
        hccdc_mode="c1",
    )

    output = call_objective(
        objective,
        values,
    )

    expected_ce = F.cross_entropy(
        values[
            "student_output"
        ].logits,
        values["labels"],
    )

    baseline_ce = F.cross_entropy(
        values[
            "student_output"
        ].baseline_logits,
        values["labels"],
    )

    torch.testing.assert_close(
        output.classification_loss,
        expected_ce,
        atol=0.0,
        rtol=0.0,
    )

    assert not torch.equal(
        expected_ce,
        baseline_ce,
    )

    assert (
        output
        .hccdc_sufficiency_loss
        .item()
        == 0.0
    )

    expected_total = (
        grounded_total(output)
        + HCCDC_LAMBDA_DELTA
        * output.hccdc_dynamic_penalty
    )

    torch.testing.assert_close(
        output.total_loss,
        expected_total,
        atol=1e-7,
        rtol=1e-7,
    )


def test_c2_adds_exact_sufficiency_term():
    values = make_outputs(
        hccdc=True
    )

    objective = CRRFTrainingObjective(
        loss_weights=weights(),
        hccdc_mode="c2",
    )

    output = call_objective(
        objective,
        values,
    )

    expected_sufficiency = (
        F.cross_entropy(
            values[
                "student_output"
            ]
            .hccdc
            .regional_sufficiency_logits,
            values["labels"],
        )
    )

    torch.testing.assert_close(
        output.hccdc_sufficiency_loss,
        expected_sufficiency,
        atol=0.0,
        rtol=0.0,
    )

    expected_total = (
        grounded_total(output)
        + HCCDC_LAMBDA_DELTA
        * output.hccdc_dynamic_penalty
        + HCCDC_LAMBDA_SUFF
        * output.hccdc_sufficiency_loss
    )

    torch.testing.assert_close(
        output.total_loss,
        expected_total,
        atol=1e-7,
        rtol=1e-7,
    )


def test_hccdc_mode_requires_hccdc_output():
    values = make_outputs(
        hccdc=False
    )

    objective = CRRFTrainingObjective(
        loss_weights=weights(),
        hccdc_mode="c1",
    )

    with pytest.raises(
        ValueError,
        match="student_output.hccdc",
    ):
        call_objective(
            objective,
            values,
        )


def test_c2_sufficiency_reaches_regional_representation():
    values = make_outputs(
        hccdc=True
    )

    student = values["student"]

    objective = CRRFTrainingObjective(
        loss_weights=CRRFLossWeights(
            classification=0.0,
            availability=0.0,
            stability=0.0,
            usefulness=0.0,
        ),
        hccdc_mode="c2",
    )

    output = call_objective(
        objective,
        values,
    )

    output.total_loss.backward()

    assert student.hccdc is not None

    projection_grad = (
        student
        .reasoner
        .token_extractor
        .projection
        .weight
        .grad
    )

    assert projection_grad is not None

    assert float(
        projection_grad
        .abs()
        .sum()
    ) > 0.0

    suff_grad = (
        student
        .hccdc
        .regional_sufficiency_scorer
        .weight
        .grad
    )

    assert suff_grad is not None

    assert float(
        suff_grad
        .abs()
        .sum()
    ) > 0.0
