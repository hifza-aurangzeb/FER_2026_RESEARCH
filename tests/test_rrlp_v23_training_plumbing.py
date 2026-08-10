from types import SimpleNamespace

import torch
from torch import nn

from rrlfer.training.experiment import (
    CHECKPOINT_FORMAT_VERSION,
    assert_optimizer_partition,
    create_decision_optimizer,
    create_optimizer,
)


class TinyStudent(nn.Module):

    def __init__(self):
        super().__init__()

        self.core = nn.Sequential(
            nn.Linear(5, 8),
            nn.GELU(),
            nn.Linear(8, 3),
        )

        self.rectifier = nn.Sequential(
            nn.Linear(4, 6),
            nn.GELU(),
            nn.Linear(6, 3),
        )


def config():
    return SimpleNamespace(
        learning_rate=3.5e-5,
        weight_decay=0.0,
        sam_rho=0.05,
        decision_rectifier_enabled=True,
    )


def optimizer_ids(
    optimizer,
):
    if optimizer is None:
        return set()

    return {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }



def test_v24_checkpoint_format_version():
    assert (
        CHECKPOINT_FORMAT_VERSION
        == 3
    )



def test_v23_optimizer_partition_is_exact():
    model = TinyStudent()
    cfg = config()

    core_optimizer = (
        create_optimizer(
            student=model,
            config=cfg,
        )
    )

    decision_optimizer = (
        create_decision_optimizer(
            student=model,
            config=cfg,
        )
    )

    summary = (
        assert_optimizer_partition(
            student=model,
            optimizer=core_optimizer,
            decision_optimizer=(
                decision_optimizer
            ),
            require_decision=True,
        )
    )

    core_ids = optimizer_ids(
        core_optimizer
    )

    decision_ids = optimizer_ids(
        decision_optimizer
    )

    expected_core = {
        id(parameter)
        for name, parameter
        in model.named_parameters()
        if (
            parameter.requires_grad
            and not name.startswith(
                "rectifier."
            )
        )
    }

    expected_decision = {
        id(parameter)
        for name, parameter
        in model.named_parameters()
        if (
            parameter.requires_grad
            and name.startswith(
                "rectifier."
            )
        )
    }

    assert (
        core_ids
        == expected_core
    )

    assert (
        decision_ids
        == expected_decision
    )

    assert not (
        core_ids
        & decision_ids
    )

    assert (
        summary[
            "overlap_parameter_tensors"
        ]
        == 0
    )


def test_core_sam_cannot_change_rectifier():
    torch.manual_seed(7)

    model = TinyStudent()
    cfg = config()

    optimizer = (
        create_optimizer(
            student=model,
            config=cfg,
        )
    )

    before = {
        name:
            parameter.detach().clone()
        for name, parameter
        in model.named_parameters()
        if name.startswith(
            "rectifier."
        )
    }

    x = torch.randn(
        6,
        5,
    )

    y = torch.tensor(
        [0, 1, 2, 0, 1, 2]
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    loss = (
        torch.nn.functional
        .cross_entropy(
            model.core(x),
            y,
        )
    )

    loss.backward()

    optimizer.first_step(
        zero_grad=True
    )

    second_loss = (
        torch.nn.functional
        .cross_entropy(
            model.core(x),
            y,
        )
    )

    second_loss.backward()

    optimizer.second_step(
        zero_grad=True
    )

    for name, parameter in (
        model.named_parameters()
    ):
        if name.startswith(
            "rectifier."
        ):
            assert torch.equal(
                parameter.detach(),
                before[name],
            )


def test_decision_adam_cannot_change_core():
    torch.manual_seed(11)

    model = TinyStudent()
    cfg = config()

    optimizer = (
        create_decision_optimizer(
            student=model,
            config=cfg,
        )
    )

    before = {
        name:
            parameter.detach().clone()
        for name, parameter
        in model.named_parameters()
        if not name.startswith(
            "rectifier."
        )
    }

    optimizer.zero_grad(
        set_to_none=True
    )

    x = torch.randn(
        6,
        4,
    )

    y = torch.tensor(
        [0, 1, 2, 0, 1, 2]
    )

    loss = (
        torch.nn.functional
        .cross_entropy(
            model.rectifier(x),
            y,
        )
    )

    loss.backward()
    optimizer.step()

    for name, parameter in (
        model.named_parameters()
    ):
        if not name.startswith(
            "rectifier."
        ):
            assert torch.equal(
                parameter.detach(),
                before[name],
            )


def test_v24_training_prior_update_is_training_report_only():
    from rrlfer.models.crrf.regional_rectifier import (
        RegionalDecisionRectifier,
    )

    from rrlfer.training.experiment import (
        update_rectifier_outcome_prior_from_training,
    )

    class Holder(nn.Module):

        def __init__(self):
            super().__init__()

            self.core = nn.Linear(
                2,
                2,
            )

            self.rectifier = (
                RegionalDecisionRectifier(
                    embed_dim=4,
                    num_classes=3,
                    num_regions=2,
                    verifier_hidden_dim=4,
                )
            )

    student = Holder()
    teacher = Holder()

    result = (
        update_rectifier_outcome_prior_from_training(
            student=student,
            teacher=teacher,
            decision_report={
                "beneficial_proposals": 3,
                "neutral_proposals": 7,
                "harmful_proposals": 90,
            },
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
        student.rectifier.outcome_prior,
        expected,
        atol=1e-7,
        rtol=1e-7,
    )

    assert torch.allclose(
        teacher.rectifier.outcome_prior,
        expected,
        atol=1e-7,
        rtol=1e-7,
    )

    assert result[
        "counts"
    ] == {
        "beneficial": 3,
        "neutral": 7,
        "harmful": 90,
    }
