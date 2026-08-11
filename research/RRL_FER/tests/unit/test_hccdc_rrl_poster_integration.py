"""Integration contracts for H-CCDC inside RRLPoster."""

from __future__ import annotations

import gc
import inspect

import pytest
import torch
import torch.nn.functional as F

from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)
from rrlfer.models.rrl_poster import (
    RRLPoster,
)
from tests.unit.test_rrl_poster_integration import (
    FakePoster,
)


def build_fake_hccdc_model() -> RRLPoster:
    torch.manual_seed(
        20260810
    )

    model = RRLPoster(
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
        classification_fusion_enabled=False,
        decision_rectifier_enabled=False,
        hccdc_enabled=True,
    )

    model.eval()

    return model


def landmarks(
    batch_size: int,
) -> torch.Tensor:
    return (
        0.1
        + 0.8
        * torch.rand(
            batch_size,
            68,
            2,
        )
    )


def test_hccdc_wrapper_contract():
    model = build_fake_hccdc_model()

    assert model.hccdc is not None
    assert model.hccdc.internal_dim == 256
    assert model.rectifier is None

    output = model(
        torch.randn(
            2,
            3,
            32,
            32,
        ),
        landmarks=landmarks(2),
        enable_crrf=True,
        enable_classification_fusion=False,
        enable_decision_rectifier=False,
        enable_hccdc=True,
    )

    assert output.crrf is not None
    assert output.hccdc is not None
    assert output.rectifier is None

    assert output.hccdc.attention.shape == (
        2,
        7,
        6,
    )

    assert (
        output
        .hccdc
        .dynamic_weight
        .shape
        == (
            2,
            7,
            64,
        )
    )


def test_hccdc_initial_wrapper_logits_are_exact_baseline():
    model = build_fake_hccdc_model()

    image = torch.randn(
        3,
        3,
        32,
        32,
    )

    output = model(
        image,
        landmarks=landmarks(3),
        enable_crrf=True,
        enable_classification_fusion=False,
        enable_decision_rectifier=False,
        enable_hccdc=True,
    )

    assert output.hccdc is not None

    # H-CCDC reconstructs the genuine classifier score from
    # the bridge's exact global embedding and exact W,b.
    expected = F.linear(
        output
        .baseline_features
        .global_embedding,
        output
        .baseline_features
        .classifier_weight,
        output
        .baseline_features
        .classifier_bias,
    )

    assert torch.equal(
        output.hccdc.baseline_logits,
        expected,
    )

    assert torch.equal(
        output.baseline_logits,
        expected,
    )

    assert torch.equal(
        output.hccdc.dynamic_logit_shift,
        torch.zeros_like(
            output
            .hccdc
            .dynamic_logit_shift
        ),
    )

    # Defining Stage-II initialization property.
    assert torch.equal(
        output.logits,
        output.baseline_logits,
    )


def test_hccdc_wrapper_generator_receives_classification_gradient():
    model = build_fake_hccdc_model()
    model.train()

    output = model(
        torch.randn(
            4,
            3,
            32,
            32,
        ),
        landmarks=landmarks(4),
        enable_crrf=True,
        enable_classification_fusion=False,
        enable_decision_rectifier=False,
        enable_hccdc=True,
    )

    labels = torch.tensor(
        [
            0,
            1,
            2,
            3,
        ],
        dtype=torch.long,
    )

    loss = F.cross_entropy(
        output.logits,
        labels,
    )

    loss.backward()

    assert model.hccdc is not None

    gradient = (
        model
        .hccdc
        .generator_final
        .weight
        .grad
    )

    assert gradient is not None

    assert bool(
        torch.isfinite(
            gradient
        ).all()
    )

    assert float(
        gradient
        .abs()
        .sum()
    ) > 0.0


def test_default_wrapper_does_not_construct_hccdc():
    model = RRLPoster(
        baseline=FakePoster(
            embed_dim=64,
            num_classes=7,
        ),
        num_classes=7,
        middle_channels=128,
        embed_dim=64,
        num_regions=6,
        reliability_hidden_dim=32,
    )

    assert model.hccdc is None
    assert model.hccdc_enabled is False


def test_hccdc_rejects_late_residual_fusion_at_construction():
    with pytest.raises(
        ValueError,
        match="classification_fusion_enabled=False",
    ):
        RRLPoster(
            baseline=FakePoster(
                embed_dim=64,
                num_classes=7,
            ),
            num_classes=7,
            middle_channels=128,
            embed_dim=64,
            num_regions=6,
            reliability_hidden_dim=32,
            classification_fusion_enabled=True,
            decision_rectifier_enabled=False,
            hccdc_enabled=True,
        )


def test_hccdc_rejects_legacy_rectifier_at_construction():
    with pytest.raises(
        ValueError,
        match="mutually exclusive",
    ):
        RRLPoster(
            baseline=FakePoster(
                embed_dim=64,
                num_classes=7,
            ),
            num_classes=7,
            middle_channels=128,
            embed_dim=64,
            num_regions=6,
            reliability_hidden_dim=32,
            classification_fusion_enabled=False,
            decision_rectifier_enabled=True,
            hccdc_enabled=True,
        )


def test_hccdc_requires_active_crrf():
    model = build_fake_hccdc_model()

    with pytest.raises(
        RuntimeError,
        match="requires active CRRF",
    ):
        model(
            torch.randn(
                2,
                3,
                32,
                32,
            ),
            enable_crrf=False,
            enable_classification_fusion=False,
            enable_decision_rectifier=False,
            enable_hccdc=True,
        )


def test_hccdc_cannot_be_runtime_mixed_with_fusion():
    model = build_fake_hccdc_model()

    with pytest.raises(
        RuntimeError,
        match="cannot be combined",
    ):
        model(
            torch.randn(
                2,
                3,
                32,
                32,
            ),
            landmarks=landmarks(2),
            enable_crrf=True,
            enable_classification_fusion=True,
            enable_decision_rectifier=False,
            enable_hccdc=True,
        )


def test_model_factory_exposes_only_boolean_hccdc_control():
    signature = inspect.signature(
        build_locked_rrl_poster
    )

    assert (
        "hccdc_enabled"
        in signature.parameters
    )

    assert (
        signature.parameters[
            "hccdc_enabled"
        ].default
        is False
    )

    # Frozen internal dimension is intentionally not a model-factory knob.
    assert (
        "hccdc_internal_dim"
        not in signature.parameters
    )

    assert (
        "internal_dim"
        not in signature.parameters
    )


def test_real_factory_constructs_frozen_hccdc():
    model, metadata = (
        build_locked_rrl_poster(
            num_classes=7,
            device="cpu",
            crrf_enabled=True,
            classification_fusion_enabled=False,
            decision_rectifier_enabled=False,
            hccdc_enabled=True,
        )
    )

    assert metadata.num_classes == 7

    assert model.hccdc is not None
    assert model.hccdc.internal_dim == 256
    assert model.hccdc.num_regions == 6
    assert model.hccdc.num_classes == 7

    assert model.rectifier is None

    assert (
        int(
            model
            .hccdc
            .generator_final
            .weight
            .count_nonzero()
        )
        == 0
    )

    assert (
        int(
            model
            .hccdc
            .generator_final
            .bias
            .count_nonzero()
        )
        == 0
    )

    del model
    gc.collect()
