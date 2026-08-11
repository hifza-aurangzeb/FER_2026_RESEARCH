"""Optimizer/SAM ownership contracts for H-CCDC Stage-II."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from rrlfer.models.rrl_poster import (
    RRLPoster,
)

from rrlfer.training.experiment import (
    assert_optimizer_partition,
    create_decision_optimizer,
    create_optimizer,
)

from tests.unit.test_rrl_poster_integration import (
    FakePoster,
)


def build_model():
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
        crrf_enabled=True,
        classification_fusion_enabled=False,
        decision_rectifier_enabled=False,
        hccdc_enabled=True,
    )


def config():
    return SimpleNamespace(
        learning_rate=3.5e-5,
        weight_decay=0.0,
        sam_rho=0.05,
        decision_rectifier_enabled=False,
    )


def optimizer_ids(
    optimizer,
):
    if optimizer is None:
        return set()

    return {
        id(parameter)
        for group
        in optimizer.param_groups
        for parameter
        in group["params"]
    }


def test_all_hccdc_parameters_are_owned_by_core_sam():
    model = build_model()

    cfg = config()

    core_optimizer = create_optimizer(
        student=model,
        config=cfg,
    )

    decision_optimizer = (
        create_decision_optimizer(
            student=model,
            config=cfg,
        )
    )

    assert decision_optimizer is None

    summary = assert_optimizer_partition(
        student=model,
        optimizer=core_optimizer,
        decision_optimizer=None,
        require_decision=False,
    )

    core_ids = optimizer_ids(
        core_optimizer
    )

    hccdc = [
        (
            name,
            parameter,
        )
        for name, parameter
        in model.named_parameters()
        if (
            parameter.requires_grad
            and name.startswith(
                "hccdc."
            )
        )
    ]

    assert hccdc

    missing = [
        name
        for name, parameter
        in hccdc
        if id(parameter)
        not in core_ids
    ]

    assert missing == []

    assert (
        summary[
            "decision_parameter_tensors"
        ]
        == 0
    )

    assert (
        summary[
            "overlap_parameter_tensors"
        ]
        == 0
    )


def test_hccdc_never_enters_decision_namespace():
    model = build_model()

    names = [
        name
        for name, parameter
        in model.named_parameters()
        if parameter.requires_grad
    ]

    hccdc_names = [
        name
        for name in names
        if name.startswith(
            "hccdc."
        )
    ]

    assert hccdc_names

    assert all(
        not name.startswith(
            "rectifier."
        )
        for name in hccdc_names
    )


def test_c1_unused_sufficiency_head_is_still_matched_architecture():
    model = build_model()

    assert model.hccdc is not None

    scorer_parameters = list(
        model
        .hccdc
        .regional_sufficiency_scorer
        .parameters()
    )

    assert scorer_parameters

    # C1 and C2 keep the SAME architecture.
    # In C1 this head receives no L_suff gradient;
    # it is not structurally removed.
    assert all(
        parameter.requires_grad
        for parameter
        in scorer_parameters
    )
