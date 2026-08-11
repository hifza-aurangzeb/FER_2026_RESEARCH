import torch

from rrlfer.models.crrf.regional_rectifier import (
    OUTCOME_BENEFICIAL,
    OUTCOME_HARMFUL,
    OUTCOME_NEUTRAL,
    RegionalDecisionRectifier,
    counterfactual_outcome_targets,
    mean_reliable_margin_scores,
    pairwise_swap_logits,
    regional_decision_loss,
)


def build_module():
    torch.manual_seed(
        20260808
    )

    return RegionalDecisionRectifier(
        embed_dim=32,
        num_classes=7,
        num_regions=6,
        verifier_hidden_dim=16,
    )


def factors(
    batch_size,
):
    return {
        "availability":
            torch.rand(
                batch_size,
                6,
            ),
        "stability":
            torch.rand(
                batch_size,
                6,
            ),
        "usefulness":
            torch.rand(
                batch_size,
                6,
            ),
    }


def test_v23_shapes_and_initial_exact_keep():
    module = build_module()

    global_logits = torch.randn(
        4,
        7,
    )

    kwargs = factors(4)

    output = module(
        global_logits=global_logits,
        refined_tokens=torch.randn(
            4,
            6,
            32,
        ),
        reliability=torch.rand(
            4,
            6,
        ) + 0.05,
        **kwargs,
    )

    assert output.logits.shape == (
        4,
        7,
    )

    assert output.regional_logits.shape == (
        4,
        6,
        7,
    )

    assert output.class_scores.shape == (
        4,
        7,
    )

    assert output.verifier_features.shape == (
        4,
        49,
    )

    assert output.verifier_logits.shape == (
        4,
        3,
    )

    assert output.accept_mask.shape == (
        4,
    )

    # Final verifier layer is zero-initialized:
    # P(B) == P(H), utility == 0, strict >0 => reject.
    assert torch.equal(
        output.accept_mask,
        torch.zeros_like(
            output.accept_mask
        ),
    )

    assert torch.equal(
        output.logits,
        global_logits,
    )


def test_v23_mean_reliable_margin_matches_manual_formula():
    regional_probabilities = torch.tensor(
        [
            [
                [0.50, 0.30, 0.20],
                [0.40, 0.50, 0.10],
            ]
        ],
        dtype=torch.float32,
    )

    global_class = torch.tensor(
        [0]
    )

    reliability = torch.tensor(
        [
            [0.25, 0.75]
        ],
        dtype=torch.float32,
    )

    (
        scores,
        rho_norm,
        _,
    ) = mean_reliable_margin_scores(
        regional_probabilities=(
            regional_probabilities
        ),
        global_class=global_class,
        reliability=reliability,
    )

    assert torch.allclose(
        rho_norm,
        torch.tensor(
            [
                [0.25, 0.75]
            ]
        ),
        atol=1e-7,
        rtol=1e-7,
    )

    # class 1:
    # 0.25*(0.30-0.50)
    # + 0.75*(0.50-0.40)
    # = 0.025
    assert torch.allclose(
        scores[:, 1],
        torch.tensor(
            [0.025]
        ),
        atol=1e-7,
        rtol=1e-7,
    )

    # class 2:
    # 0.25*(0.20-0.50)
    # + 0.75*(0.10-0.40)
    # = -0.300
    assert torch.allclose(
        scores[:, 2],
        torch.tensor(
            [-0.300]
        ),
        atol=1e-7,
        rtol=1e-7,
    )

    assert int(
        scores.argmax(
            dim=1
        )[0]
    ) == 1


def test_v23_zero_reliability_forces_exact_keep():
    module = build_module()

    # Force verifier toward beneficial outcome.
    with torch.no_grad():
        module.verifier[-1].bias.copy_(
            torch.tensor(
                [5.0, 0.0, -5.0]
            )
        )

    global_logits = torch.randn(
        3,
        7,
    )

    output = module(
        global_logits=global_logits,
        refined_tokens=torch.randn(
            3,
            6,
            32,
        ),
        reliability=torch.zeros(
            3,
            6,
        ),
        **factors(3),
    )

    assert torch.equal(
        output.accept_mask,
        torch.zeros_like(
            output.accept_mask
        ),
    )

    assert torch.equal(
        output.logits,
        global_logits,
    )


def test_v23_accepted_intervention_is_exact_two_logit_swap():
    module = build_module()

    with torch.no_grad():
        module.verifier[-1].bias.copy_(
            torch.tensor(
                [5.0, 0.0, -5.0]
            )
        )

    global_logits = torch.randn(
        5,
        7,
    )

    # Make global prediction deterministic.
    global_logits[:, 0] += 10.0

    output = module(
        global_logits=global_logits,
        refined_tokens=torch.randn(
            5,
            6,
            32,
        ),
        reliability=torch.full(
            (5, 6),
            0.5,
        ),
        **factors(5),
    )

    assert bool(
        output.accept_mask.all()
    )

    expected = pairwise_swap_logits(
        logits=global_logits,
        global_class=(
            output.global_class
        ),
        challenger_class=(
            output.challenger_class
        ),
    )

    assert torch.equal(
        output.logits,
        expected,
    )

    # The challenger must now own the original global maximum.
    assert torch.equal(
        output.logits.argmax(
            dim=1
        ),
        output.challenger_class,
    )


def test_v23_outcome_target_semantics():
    global_class = torch.tensor(
        [0, 0, 0]
    )

    challenger = torch.tensor(
        [1, 1, 1]
    )

    labels = torch.tensor(
        [
            1,  # wrong global -> correct challenger = B
            2,  # wrong global -> wrong challenger = N
            0,  # correct global = H
        ]
    )

    target = (
        counterfactual_outcome_targets(
            global_class=global_class,
            challenger_class=challenger,
            labels=labels,
        )
    )

    assert torch.equal(
        target,
        torch.tensor(
            [
                OUTCOME_BENEFICIAL,
                OUTCOME_NEUTRAL,
                OUTCOME_HARMFUL,
            ]
        ),
    )


def test_v23_decision_objective_is_gradient_isolated():
    module = build_module()

    global_logits = torch.randn(
        8,
        7,
        requires_grad=True,
    )

    refined_tokens = torch.randn(
        8,
        6,
        32,
        requires_grad=True,
    )

    reliability = (
        torch.rand(
            8,
            6,
        )
        + 0.05
    ).requires_grad_()

    availability = (
        torch.rand(
            8,
            6,
        )
    ).requires_grad_()

    stability = (
        torch.rand(
            8,
            6,
        )
    ).requires_grad_()

    usefulness = (
        torch.rand(
            8,
            6,
        )
    ).requires_grad_()

    labels = torch.tensor(
        [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            1,
        ]
    )

    output = module(
        global_logits=global_logits,
        refined_tokens=refined_tokens,
        reliability=reliability,
        availability=availability,
        stability=stability,
        usefulness=usefulness,
    )

    loss = regional_decision_loss(
        output=output,
        labels=labels,
        reliability=reliability,
        regional_weight=0.5,
    )

    loss.total_loss.backward()

    # No decision-side loss is allowed into core evidence.
    assert global_logits.grad is None
    assert refined_tokens.grad is None
    assert reliability.grad is None
    assert availability.grad is None
    assert stability.grad is None
    assert usefulness.grad is None

    # Regional classifier is trained by regional/proposal objectives.
    assert (
        module
        .regional_classifier
        .weight
        .grad
        is not None
    )

    assert float(
        module
        .regional_classifier
        .weight
        .grad
        .abs()
        .sum()
    ) > 0.0

    # Verifier is independently trainable.
    assert (
        module
        .verifier[-1]
        .weight
        .grad
        is not None
    )

    assert float(
        module
        .verifier[-1]
        .weight
        .grad
        .abs()
        .sum()
    ) > 0.0


def test_v23_disabled_mode_preserves_original_gradient_path():
    module = build_module()

    global_logits = torch.randn(
        4,
        7,
        requires_grad=True,
    )

    output = module(
        global_logits=global_logits,
        refined_tokens=torch.randn(
            4,
            6,
            32,
        ),
        reliability=torch.rand(
            4,
            6,
        ),
        enabled=False,
        **factors(4),
    )

    assert torch.equal(
        output.logits,
        global_logits,
    )

    output.logits.sum().backward()

    assert (
        global_logits.grad
        is not None
    )


def test_v23_classifier_initialization():
    module = build_module()

    weight = torch.randn(
        7,
        32,
    )

    bias = torch.randn(
        7,
    )

    module.initialize_regional_classifier(
        weight=weight,
        bias=bias,
    )

    assert torch.equal(
        module.regional_classifier.weight,
        weight,
    )

    assert torch.equal(
        module.regional_classifier.bias,
        bias,
    )



def test_v24_verifier_loss_is_batch_present_class_balanced_ce():
    import torch.nn.functional as F

    from rrlfer.models.crrf.regional_rectifier import (
        counterfactual_outcome_cross_entropy,
    )

    logits = torch.tensor(
        [
            [1.2, 0.1, -0.3],
            [0.3, -0.1, 1.0],
            [0.2, 0.0, 0.8],
            [0.4, -0.2, 1.3],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )

    targets = torch.tensor(
        [
            0,
            2,
            2,
            2,
        ],
        dtype=torch.long,
    )

    actual = (
        counterfactual_outcome_cross_entropy(
            verifier_logits=logits,
            target=targets,
        )
    )

    per_sample = F.cross_entropy(
        logits,
        targets,
        reduction="none",
    )

    expected = (
        per_sample[
            targets == 0
        ].mean()
        + per_sample[
            targets == 2
        ].mean()
    ) / 2.0

    assert torch.allclose(
        actual,
        expected,
        atol=1e-7,
        rtol=1e-7,
    )



def test_v24_outcome_prior_is_nontrainable_persistent_state():
    module = build_module()

    assert (
        "outcome_prior"
        in module.state_dict()
    )

    assert (
        "outcome_prior"
        not in dict(
            module.named_parameters()
        )
    )

    assert len(
        module.state_dict()
    ) == 7

    assert len(
        list(
            module.parameters()
        )
    ) == 6

    prior = (
        module
        .set_outcome_prior_from_counts(
            torch.tensor(
                [
                    3.0,
                    7.0,
                    90.0,
                ]
            )
        )
    )

    expected = torch.tensor(
        [
            0.03,
            0.07,
            0.90,
        ]
    )

    assert torch.allclose(
        prior,
        expected,
        atol=1e-7,
        rtol=1e-7,
    )


def test_v24_bayes_prior_correction_is_selective():
    module = build_module()

    module.set_outcome_prior(
        torch.tensor(
            [
                0.03,
                0.07,
                0.90,
            ]
        )
    )

    global_logits = torch.randn(
        4,
        7,
    )

    global_logits[:, 0] += 10.0

    inputs = {
        "global_logits": global_logits,
        "refined_tokens": torch.randn(
            4,
            6,
            32,
        ),
        "reliability": torch.full(
            (4, 6),
            0.5,
        ),
        **factors(4),
    }

    # Moderate balanced evidence for B must NOT overcome
    # the strong empirical H prior.
    with torch.no_grad():
        module.verifier[-1].weight.zero_()
        module.verifier[-1].bias.copy_(
            torch.tensor(
                [
                    2.0,
                    0.0,
                    0.0,
                ]
            )
        )

    moderate = module(
        **inputs
    )

    assert not bool(
        moderate.accept_mask.any()
    )

    # Stronger sample evidence for B DOES overcome the prior.
    with torch.no_grad():
        module.verifier[-1].bias.copy_(
            torch.tensor(
                [
                    4.0,
                    0.0,
                    0.0,
                ]
            )
        )

    strong = module(
        **inputs
    )

    assert bool(
        strong.accept_mask.all()
    )
