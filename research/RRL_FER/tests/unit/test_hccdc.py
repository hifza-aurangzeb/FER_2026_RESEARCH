"""Unit tests for frozen H-CCDC Stage-II classifier."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from rrlfer.models.hccdc import (
    HCCDC,
)


def build_module() -> HCCDC:
    torch.manual_seed(
        20260810
    )

    return HCCDC(
        embed_dim=16,
        internal_dim=8,
        num_classes=3,
        num_regions=6,
        descriptor_dim=4,
    )


def build_inputs(
    *,
    requires_grad_descriptors: bool = False,
    requires_grad_regions: bool = False,
    classifier_requires_grad: bool = False,
):
    torch.manual_seed(
        20260811
    )

    global_embedding = torch.randn(
        4,
        16,
    )

    refined_tokens = torch.randn(
        4,
        6,
        16,
        requires_grad=(
            requires_grad_regions
        ),
    )

    def factor():
        return torch.rand(
            4,
            6,
            requires_grad=(
                requires_grad_descriptors
            ),
        )

    availability = factor()
    stability = factor()
    usefulness = factor()
    reliability = factor()

    classifier_weight = torch.randn(
        3,
        16,
        requires_grad=(
            classifier_requires_grad
        ),
    )

    classifier_bias = torch.randn(
        3,
        requires_grad=(
            classifier_requires_grad
        ),
    )

    return {
        "global_embedding": global_embedding,
        "refined_tokens": refined_tokens,
        "availability": availability,
        "stability": stability,
        "usefulness": usefulness,
        "reliability": reliability,
        "classifier_weight": classifier_weight,
        "classifier_bias": classifier_bias,
    }


def test_hccdc_shape_contract():
    module = build_module()

    output = module(
        **build_inputs()
    )

    assert output.logits.shape == (
        4,
        3,
    )

    assert output.baseline_logits.shape == (
        4,
        3,
    )

    assert output.region_tokens.shape == (
        4,
        6,
        8,
    )

    assert output.attention.shape == (
        4,
        3,
        6,
    )

    assert output.class_contexts.shape == (
        4,
        3,
        8,
    )

    assert output.dynamic_weight.shape == (
        4,
        3,
        16,
    )

    assert output.dynamic_bias.shape == (
        4,
        3,
    )

    assert (
        output
        .regional_sufficiency_logits
        .shape
        == (
            4,
            3,
        )
    )

    assert (
        output
        .dynamic_weight_penalty
        .ndim
        == 0
    )


def test_attention_normalizes_over_regions():
    module = build_module()

    output = module(
        **build_inputs()
    )

    torch.testing.assert_close(
        output.attention.sum(
            dim=-1
        ),
        torch.ones(
            4,
            3,
        ),
        atol=1e-6,
        rtol=1e-6,
    )


def test_generator_final_layer_is_exact_zero_at_initialization():
    module = build_module()

    assert torch.equal(
        module.generator_final.weight,
        torch.zeros_like(
            module
            .generator_final
            .weight
        ),
    )

    assert torch.equal(
        module.generator_final.bias,
        torch.zeros_like(
            module
            .generator_final
            .bias
        ),
    )


def test_initial_logits_are_exact_genuine_classifier_logits():
    module = build_module()

    inputs = build_inputs()

    output = module(
        **inputs
    )

    expected = F.linear(
        inputs[
            "global_embedding"
        ],
        inputs[
            "classifier_weight"
        ],
        inputs[
            "classifier_bias"
        ],
    )

    assert torch.equal(
        output.baseline_logits,
        expected,
    )

    assert torch.equal(
        output.dynamic_weight,
        torch.zeros_like(
            output.dynamic_weight
        ),
    )

    assert torch.equal(
        output.dynamic_bias,
        torch.zeros_like(
            output.dynamic_bias
        ),
    )

    assert torch.equal(
        output.dynamic_logit_shift,
        torch.zeros_like(
            output.dynamic_logit_shift
        ),
    )

    # The defining H-CCDC initialization contract.
    assert torch.equal(
        output.logits,
        expected,
    )

    assert (
        output
        .dynamic_weight_penalty
        .item()
        == 0.0
    )


def test_zero_initialized_generator_final_receives_ce_gradient():
    module = build_module()

    output = module(
        **build_inputs()
    )

    labels = torch.tensor(
        [
            0,
            1,
            2,
            1,
        ],
        dtype=torch.long,
    )

    loss = F.cross_entropy(
        output.logits,
        labels,
    )

    loss.backward()

    gradient = (
        module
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


def test_sufficiency_trains_regional_path_but_not_reliability_descriptors():
    module = build_module()

    inputs = build_inputs(
        requires_grad_descriptors=True,
        requires_grad_regions=True,
    )

    output = module(
        **inputs
    )

    labels = torch.tensor(
        [
            0,
            1,
            2,
            1,
        ],
        dtype=torch.long,
    )

    loss = F.cross_entropy(
        output.regional_sufficiency_logits,
        labels,
    )

    loss.backward()

    refined_gradient = (
        inputs[
            "refined_tokens"
        ].grad
    )

    assert refined_gradient is not None

    assert bool(
        torch.isfinite(
            refined_gradient
        ).all()
    )

    assert float(
        refined_gradient
        .abs()
        .sum()
    ) > 0.0

    # Frozen semantic-gradient isolation:
    # Stage-II classification/sufficiency losses may consume these
    # descriptors, but may not redefine the reliability predictors.
    for name in (
        "availability",
        "stability",
        "usefulness",
        "reliability",
    ):
        assert (
            inputs[
                name
            ].grad
            is None
        )

    query_gradient = (
        module
        .class_queries
        .grad
    )

    assert query_gradient is not None

    assert float(
        query_gradient
        .abs()
        .sum()
    ) > 0.0


def test_sufficiency_scorer_is_one_shared_scalar_head():
    module = build_module()

    scorer = (
        module
        .regional_sufficiency_scorer
    )

    assert isinstance(
        scorer,
        nn.Linear,
    )

    assert scorer.in_features == 8
    assert scorer.out_features == 1


def test_dynamic_penalty_regularizes_delta_not_base_classifier_norm():
    module = build_module()

    # Move away from exact-zero initialization only for this unit test.
    with torch.no_grad():
        module.generator_final.weight.normal_(
            mean=0.0,
            std=0.01,
        )

        module.generator_final.bias.zero_()

    inputs = build_inputs(
        classifier_requires_grad=True,
    )

    output = module(
        **inputs
    )

    assert (
        output
        .dynamic_weight_penalty
        .item()
        > 0.0
    )

    output.dynamic_weight_penalty.backward()

    # W is a detached scale reference in L_delta.
    assert (
        inputs[
            "classifier_weight"
        ].grad
        is None
    )

    generator_gradient = (
        module
        .generator_final
        .weight
        .grad
    )

    assert generator_gradient is not None

    assert float(
        generator_gradient
        .abs()
        .sum()
    ) > 0.0


def test_no_eta_or_gate_parameter_exists():
    module = build_module()

    names = [
        name.lower()
        for name, _
        in module.named_parameters()
    ]

    assert not any(
        "eta" in name
        for name in names
    )

    assert not any(
        "gate" in name
        for name in names
    )


def test_dynamic_penalty_matches_frozen_plus_eps_formula():
    module = HCCDC(
        embed_dim=2,
        internal_dim=2,
        num_classes=2,
        num_regions=6,
        descriptor_dim=4,
        eps=1.0,
    )

    dynamic_weight = torch.ones(
        1,
        2,
        2,
    )

    classifier_weight = torch.tensor(
        [
            [0.5, 0.0],
            [0.5, 0.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )

    actual = (
        module
        .relative_dynamic_weight_penalty(
            dynamic_weight=dynamic_weight,
            classifier_weight=classifier_weight,
        )
    )

    expected = (
        dynamic_weight
        .square()
        .sum(dim=-1)
        / (
            classifier_weight
            .detach()
            .square()
            .sum(dim=-1)
            + module.eps
        ).unsqueeze(0)
    ).mean()

    torch.testing.assert_close(
        actual,
        expected,
        atol=0.0,
        rtol=0.0,
    )

    # Explicit numerical discriminator:
    # ||delta_w||^2 = 2
    # ||w||^2 = 0.25
    # eps = 1
    # => 2 / 1.25 = 1.6
    torch.testing.assert_close(
        actual,
        torch.tensor(1.6),
        atol=1e-7,
        rtol=0.0,
    )
