import hashlib
import json

import pytest
import torch
import torch.nn.functional as F

from rrlfer.training.frozen_pairwise import (
    FrozenPairwiseTargetMap,
    frozen_pairwise_loss,
)


def _sha256(path):
    digest = hashlib.sha256()
    digest.update(
        path.read_bytes()
    )
    return digest.hexdigest()


def _write_map(tmp_path):
    path = (
        tmp_path
        / "teacher.json"
    )

    rows = [
        {
            "dataset_index": 17,
            "label": 2,

            "rcpt_candidate": 4,
            "rcpt_active": True,
            "rcpt_weight": 0.5,

            "global_hn_candidate": 3,
            "global_hn_active": False,
            "global_hn_weight": 0.0,
        },
        {
            "dataset_index": 3,
            "label": 1,

            "rcpt_candidate": 5,
            "rcpt_active": False,
            "rcpt_weight": 0.0,

            "global_hn_candidate": 0,
            "global_hn_active": True,
            "global_hn_weight": 1.5,
        },
        {
            "dataset_index": 91,
            "label": 6,

            "rcpt_candidate": 2,
            "rcpt_active": True,
            "rcpt_weight": 1.5,

            "global_hn_candidate": 4,
            "global_hn_active": True,
            "global_hn_weight": 0.5,
        },
    ]

    payload = {
        "schema_version": 1,
        "official_test_used": False,
        "pairwise_lambda": 0.25,

        "summary": {
            "sample_count": 3,
            "rcpt_active_count": 2,
            "global_hn_active_count": 2,
        },

        "rows": rows,
    }

    path.write_text(
        json.dumps(
            payload
        ),
        encoding="utf-8",
    )

    return path


def test_lookup_is_dataset_index_keyed_not_batch_order(
    tmp_path,
):
    path = _write_map(
        tmp_path
    )

    target_map = (
        FrozenPairwiseTargetMap(
            path=path,
            num_classes=7,
            expected_sha256=(
                _sha256(
                    path
                )
            ),
        )
    )

    # Deliberately shuffled relative to JSON row order.
    dataset_index = torch.tensor(
        [
            91,
            17,
            3,
        ],
        dtype=torch.long,
    )

    labels = torch.tensor(
        [
            6,
            2,
            1,
        ],
        dtype=torch.long,
    )

    rcpt = target_map.lookup(
        dataset_index=(
            dataset_index
        ),
        label=labels,
        mode="frozen_rcpt",
    )

    assert (
        rcpt.candidate_class.tolist()
        == [
            2,
            4,
            5,
        ]
    )

    assert (
        rcpt.active.tolist()
        == [
            True,
            True,
            False,
        ]
    )

    assert torch.allclose(
        rcpt.weight,
        torch.tensor(
            [
                1.5,
                0.5,
                0.0,
            ]
        ),
    )

    global_hn = (
        target_map.lookup(
            dataset_index=(
                dataset_index
            ),
            label=labels,
            mode="global_hn",
        )
    )

    assert (
        global_hn.candidate_class.tolist()
        == [
            4,
            3,
            0,
        ]
    )

    assert (
        global_hn.active.tolist()
        == [
            True,
            False,
            True,
        ]
    )


def test_lookup_rejects_label_misalignment(
    tmp_path,
):
    path = _write_map(
        tmp_path
    )

    target_map = (
        FrozenPairwiseTargetMap(
            path=path,
            num_classes=7,
        )
    )

    with pytest.raises(
        RuntimeError,
        match="label mismatch",
    ):
        target_map.lookup(
            dataset_index=torch.tensor(
                [
                    17,
                ]
            ),
            label=torch.tensor(
                [
                    5,
                ]
            ),
            mode="frozen_rcpt",
        )


def test_lookup_rejects_missing_dataset_index(
    tmp_path,
):
    path = _write_map(
        tmp_path
    )

    target_map = (
        FrozenPairwiseTargetMap(
            path=path,
            num_classes=7,
        )
    )

    with pytest.raises(
        RuntimeError,
        match="target missing",
    ):
        target_map.lookup(
            dataset_index=torch.tensor(
                [
                    999,
                ]
            ),
            label=torch.tensor(
                [
                    0,
                ]
            ),
            mode="frozen_rcpt",
        )


def test_sha256_contract_is_enforced(
    tmp_path,
):
    path = _write_map(
        tmp_path
    )

    with pytest.raises(
        RuntimeError,
        match="SHA256 mismatch",
    ):
        FrozenPairwiseTargetMap(
            path=path,
            num_classes=7,
            expected_sha256=(
                "0" * 64
            ),
        )


def test_weighted_pairwise_loss_matches_manual_formula(
    tmp_path,
):
    path = _write_map(
        tmp_path
    )

    target_map = (
        FrozenPairwiseTargetMap(
            path=path,
            num_classes=7,
        )
    )

    dataset_index = torch.tensor(
        [
            91,
            17,
            3,
        ],
        dtype=torch.long,
    )

    labels = torch.tensor(
        [
            6,
            2,
            1,
        ],
        dtype=torch.long,
    )

    targets = target_map.lookup(
        dataset_index=(
            dataset_index
        ),
        label=labels,
        mode="frozen_rcpt",
    )

    logits = torch.tensor(
        [
            [
                0.1,
                0.2,
                0.3,
                0.4,
                0.5,
                0.6,
                1.3,
            ],
            [
                0.1,
                0.2,
                1.2,
                0.4,
                0.9,
                0.6,
                0.7,
            ],
            [
                0.2,
                1.0,
                0.3,
                0.4,
                0.5,
                0.6,
                0.7,
            ],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )

    output = frozen_pairwise_loss(
        baseline_logits=logits,
        labels=labels,
        targets=targets,
    )

    # Active:
    #
    # sample 0:
    # y=6, negative=2, weight=1.5
    #
    # sample 1:
    # y=2, negative=4, weight=0.5
    #
    expected_0 = F.softplus(
        logits[
            0,
            2
        ]
        - logits[
            0,
            6
        ]
    )

    expected_1 = F.softplus(
        logits[
            1,
            4
        ]
        - logits[
            1,
            2
        ]
    )

    expected = (
        1.5
        * expected_0
        + 0.5
        * expected_1
    ) / 2.0

    assert torch.allclose(
        output.loss,
        expected,
        atol=1e-7,
        rtol=0.0,
    )

    assert (
        output.active_count
        == 2
    )

    output.loss.backward()

    assert logits.grad is not None

    # Inactive sample 2 receives no pairwise gradient.
    assert torch.equal(
        logits.grad[
            2
        ],
        torch.zeros_like(
            logits.grad[
                2
            ]
        ),
    )


def test_zero_active_batch_returns_exact_differentiable_zero(
    tmp_path,
):
    path = _write_map(
        tmp_path
    )

    target_map = (
        FrozenPairwiseTargetMap(
            path=path,
            num_classes=7,
        )
    )

    dataset_index = torch.tensor(
        [
            17,
        ]
    )

    labels = torch.tensor(
        [
            2,
        ]
    )

    # Dataset index 17 is inactive in the Global-HN arm.
    targets = target_map.lookup(
        dataset_index=(
            dataset_index
        ),
        label=labels,
        mode="global_hn",
    )

    logits = torch.randn(
        1,
        7,
        requires_grad=True,
    )

    output = frozen_pairwise_loss(
        baseline_logits=logits,
        labels=labels,
        targets=targets,
    )

    assert (
        output.active_count
        == 0
    )

    assert (
        output.loss.item()
        == 0.0
    )

    output.loss.backward()

    assert torch.equal(
        logits.grad,
        torch.zeros_like(
            logits.grad
        ),
    )


def test_schema_version_two_is_supported(
    tmp_path,
):
    path = _write_map(
        tmp_path
    )

    payload = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    payload[
        "schema_version"
    ] = 2

    path.write_text(
        json.dumps(
            payload
        ),
        encoding="utf-8",
    )

    target_map = (
        FrozenPairwiseTargetMap(
            path=path,
            num_classes=7,
        )
    )

    assert (
        target_map.schema_version
        == 2
    )

    assert (
        target_map.sample_count
        == 3
    )
