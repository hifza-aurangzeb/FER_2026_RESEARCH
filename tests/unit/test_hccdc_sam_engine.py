"""SAM telemetry contracts for frozen H-CCDC Stage-II."""

from __future__ import annotations

import math

import torch
from torch.utils.data import default_collate

from rrlfer.data import (
    CRRFTwoViewTransform,
    CRRFViewPolicy,
)

from rrlfer.models.crrf import (
    CRRFLossWeights,
    CRRFTrainingObjective,
)

from rrlfer.models.rrl_poster import (
    RRLPoster,
)

from rrlfer.training import (
    prepare_crrf_batch,
    prepare_ema_teacher,
    run_crrf_sam_step,
)

from rrlfer.training.sam_engine import (
    _hccdc_generator_parameters,
)

from tests.unit.test_rrl_poster_integration import (
    FakePoster,
)

from third_party.posterv2_locked_v2.data_preprocessing.sam import (
    SAM,
)


def views():
    student_policy = CRRFViewPolicy(
        horizontal_flip_probability=0.0,
        brightness_jitter=0.0,
        contrast_jitter=0.0,
        saturation_jitter=0.0,
        erase_probability=1.0,
        erase_scale=(0.15, 0.15),
        erase_aspect_ratio=(1.0, 1.0),
        blur_probability=0.0,
    )

    teacher_policy = CRRFViewPolicy(
        horizontal_flip_probability=0.5,
        brightness_jitter=0.0,
        contrast_jitter=0.0,
        saturation_jitter=0.0,
        erase_probability=0.0,
        blur_probability=0.0,
    )

    transform = CRRFTwoViewTransform(
        image_size=(32, 32),
        field_size=(14, 14),
        student_policy=student_policy,
        teacher_policy=teacher_policy,
    )

    image = torch.rand(
        3,
        32,
        32,
    )

    samples = [
        transform(
            image,
            generator=torch.Generator().manual_seed(
                seed
            ),
        )
        for seed in (
            101,
            102,
        )
    ]

    return default_collate(
        samples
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
            False
            if hccdc
            else True
        ),
        decision_rectifier_enabled=False,
        hccdc_enabled=hccdc,
    )


def build_optimizer(
    model,
):
    return SAM(
        (
            parameter
            for parameter
            in model.parameters()
            if parameter.requires_grad
        ),
        torch.optim.Adam,
        rho=0.05,
        lr=1e-4,
        weight_decay=0.0,
    )


def build_batch():
    return prepare_crrf_batch(
        views(),
        labels=torch.tensor(
            [
                1,
                4,
            ],
            dtype=torch.long,
        ),
        device=torch.device(
            "cpu"
        ),
    )


def run_mode(
    mode: str,
):
    torch.manual_seed(
        20260810
    )

    hccdc = (
        mode != "off"
    )

    student = build_model(
        hccdc=hccdc
    )

    teacher = build_model(
        hccdc=hccdc
    )

    prepare_ema_teacher(
        student,
        teacher,
    )

    objective = CRRFTrainingObjective(
        loss_weights=CRRFLossWeights(
            classification=1.0,
            availability=1.0,
            stability=1.0,
            usefulness=1.0,
        ),
        hccdc_mode=mode,
    )

    result = run_crrf_sam_step(
        student=student,
        teacher=teacher,
        objective=objective,
        optimizer=build_optimizer(
            student
        ),
        decision_optimizer=None,
        batch=build_batch(),
        ema_decay=0.90,
        gradient_clip_norm=None,
    )

    return (
        student,
        teacher,
        result,
    )


def test_generator_parameter_scope_is_exact():
    model = build_model(
        hccdc=True
    )

    assert model.hccdc is not None

    actual = {
        id(parameter)
        for parameter
        in _hccdc_generator_parameters(
            model
        )
    }

    expected = {
        id(parameter)
        for parameter
        in (
            model
            .hccdc
            .dynamic_generator
            .parameters()
        )
        if parameter.requires_grad
    }

    whole_hccdc = {
        id(parameter)
        for parameter
        in model.hccdc.parameters()
        if parameter.requires_grad
    }

    assert actual == expected
    assert actual
    assert actual < whole_hccdc


def test_legacy_mode_reports_exact_zero_hccdc_telemetry():
    _, _, result = run_mode(
        "off"
    )

    assert (
        result
        .first_pass
        .hccdc_sufficiency
        == 0.0
    )

    assert (
        result
        .second_pass
        .hccdc_sufficiency
        == 0.0
    )

    assert (
        result
        .first_pass
        .hccdc_dynamic_penalty
        == 0.0
    )

    assert (
        result
        .second_pass
        .hccdc_dynamic_penalty
        == 0.0
    )

    assert (
        result
        .first_hccdc_generator_gradient_norm
        == 0.0
    )

    assert (
        result
        .second_hccdc_generator_gradient_norm
        == 0.0
    )


def test_c1_reports_dynamic_generator_gradient_and_no_sufficiency():
    student, _, result = run_mode(
        "c1"
    )

    assert student.hccdc is not None

    assert (
        result
        .first_pass
        .hccdc_sufficiency
        == 0.0
    )

    assert (
        result
        .second_pass
        .hccdc_sufficiency
        == 0.0
    )

    # Exact zero generator initialization means L_delta is exactly zero
    # on the unperturbed first SAM forward.
    assert (
        result
        .first_pass
        .hccdc_dynamic_penalty
        == 0.0
    )

    for value in (
        result
        .first_hccdc_generator_gradient_norm,
        result
        .second_hccdc_generator_gradient_norm,
    ):
        assert math.isfinite(
            value
        )

        assert value > 0.0


def test_c2_reports_sufficiency_and_generator_gradient():
    student, _, result = run_mode(
        "c2"
    )

    assert student.hccdc is not None

    assert (
        result
        .first_pass
        .hccdc_sufficiency
        > 0.0
    )

    assert (
        result
        .second_pass
        .hccdc_sufficiency
        > 0.0
    )

    assert (
        result
        .first_pass
        .hccdc_dynamic_penalty
        == 0.0
    )

    for value in (
        result
        .first_hccdc_generator_gradient_norm,
        result
        .second_hccdc_generator_gradient_norm,
    ):
        assert math.isfinite(
            value
        )

        assert value > 0.0


def test_c2_sam_updates_generator_and_sufficiency_head():
    torch.manual_seed(
        20260810
    )

    student = build_model(
        hccdc=True
    )

    teacher = build_model(
        hccdc=True
    )

    prepare_ema_teacher(
        student,
        teacher,
    )

    assert student.hccdc is not None

    generator_before = (
        student
        .hccdc
        .generator_final
        .weight
        .detach()
        .clone()
    )

    sufficiency_before = (
        student
        .hccdc
        .regional_sufficiency_scorer
        .weight
        .detach()
        .clone()
    )

    objective = CRRFTrainingObjective(
        loss_weights=CRRFLossWeights(
            classification=1.0,
            availability=1.0,
            stability=1.0,
            usefulness=1.0,
        ),
        hccdc_mode="c2",
    )

    result = run_crrf_sam_step(
        student=student,
        teacher=teacher,
        objective=objective,
        optimizer=build_optimizer(
            student
        ),
        decision_optimizer=None,
        batch=build_batch(),
        ema_decay=0.90,
        gradient_clip_norm=None,
    )

    generator_after = (
        student
        .hccdc
        .generator_final
        .weight
        .detach()
    )

    sufficiency_after = (
        student
        .hccdc
        .regional_sufficiency_scorer
        .weight
        .detach()
    )

    assert float(
        (
            generator_after
            - generator_before
        )
        .abs()
        .max()
    ) > 0.0

    assert float(
        (
            sufficiency_after
            - sufficiency_before
        )
        .abs()
        .max()
    ) > 0.0

    assert (
        result
        .first_hccdc_generator_gradient_norm
        > 0.0
    )
