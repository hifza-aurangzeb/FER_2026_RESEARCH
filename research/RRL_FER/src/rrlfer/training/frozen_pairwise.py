"""Frozen pairwise supervision for F-RCPT Gate B.

This module contains no model architecture and performs no inference-time
rectification.

Its only responsibilities are:

1. Load the cryptographically locked frozen-teacher map.
2. Retrieve targets using stable dataset indices.
3. Verify labels still correspond to the frozen map.
4. Compute the identical weighted pairwise loss used by:
      - matched global hard-negative control;
      - frozen regional counterargument transfer.

The pairwise loss modifies only the current model's global logits.
"""

from __future__ import annotations

import hashlib
import json
import math

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from torch import Tensor


PAIRWISE_MODES = (
    "global_hn",
    "frozen_rcpt",
)


def _sha256_file(
    path: Path,
) -> str:
    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as handle:
        for block in iter(
            lambda: handle.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(
                block
            )

    return digest.hexdigest()


@dataclass
class FrozenPairwiseBatchTargets:
    """Frozen supervision aligned to one shuffled training batch."""

    dataset_index: Tensor
    label: Tensor

    candidate_class: Tensor
    active: Tensor
    weight: Tensor


@dataclass
class FrozenPairwiseLossOutput:
    """Telemetry for one frozen pairwise-loss evaluation."""

    loss: Tensor

    active_count: int
    batch_size: int

    active_fraction: float
    weight_sum: float

    mean_negative_minus_true_margin: float


class FrozenPairwiseTargetMap:
    """Immutable dataset-index keyed F-RCPT supervision map."""

    def __init__(
        self,
        *,
        path: Path,
        num_classes: int,
        expected_sha256: Optional[str] = None,
    ) -> None:

        self.path = Path(
            path
        )

        if not self.path.is_file():
            raise FileNotFoundError(
                self.path
            )

        if num_classes <= 1:
            raise ValueError(
                "num_classes must be > 1."
            )

        self.num_classes = int(
            num_classes
        )

        self.sha256 = (
            _sha256_file(
                self.path
            )
        )

        if (
            expected_sha256
            is not None
            and self.sha256
            != expected_sha256
        ):
            raise RuntimeError(
                "Frozen teacher-map SHA256 mismatch: "
                f"actual={self.sha256}, "
                f"expected={expected_sha256}."
            )

        payload = json.loads(
            self.path.read_text(
                encoding="utf-8"
            )
        )

        schema_version = int(
            payload.get(
                "schema_version",
                -1,
            )
        )

        if schema_version not in (
            1,
            2,
        ):
            raise RuntimeError(
                "Unsupported frozen teacher-map schema: "
                f"{schema_version}."
            )

        self.schema_version = (
            schema_version
        )

        if (
            payload.get(
                "official_test_used"
            )
            is not False
        ):
            raise RuntimeError(
                "Frozen teacher-map contract does not "
                "explicitly state official_test_used=False."
            )

        rows = payload.get(
            "rows"
        )

        if not isinstance(
            rows,
            list,
        ):
            raise RuntimeError(
                "Frozen teacher map has no row list."
            )

        summary = payload.get(
            "summary",
            {}
        )

        expected_count = int(
            summary.get(
                "sample_count",
                -1,
            )
        )

        if len(
            rows
        ) != expected_count:
            raise RuntimeError(
                "Frozen teacher-map row-count mismatch: "
                f"rows={len(rows)}, "
                f"summary={expected_count}."
            )

        pairwise_lambda = float(
            payload.get(
                "pairwise_lambda",
                float("nan"),
            )
        )

        if (
            not math.isfinite(
                pairwise_lambda
            )
            or pairwise_lambda <= 0.0
        ):
            raise RuntimeError(
                "Invalid pairwise lambda in frozen map."
            )

        self.pairwise_lambda = (
            pairwise_lambda
        )

        self._rows: Dict[
            int,
            Dict,
        ] = {}

        for row in rows:
            self._validate_and_insert_row(
                row
            )

        if len(
            self._rows
        ) != expected_count:
            raise RuntimeError(
                "Frozen teacher map contains duplicate "
                "dataset indices."
            )

        self.sample_count = int(
            expected_count
        )

        self.rcpt_active_count = int(
            summary[
                "rcpt_active_count"
            ]
        )

        self.global_hn_active_count = int(
            summary[
                "global_hn_active_count"
            ]
        )

        if (
            self.rcpt_active_count
            != self.global_hn_active_count
        ):
            raise RuntimeError(
                "C1/C2 frozen support sizes are not matched."
            )

        if self.rcpt_active_count <= 0:
            raise RuntimeError(
                "Frozen RCPT map contains zero active samples."
            )

    def _validate_class(
        self,
        *,
        name: str,
        value: int,
    ) -> None:

        if not (
            0
            <= value
            < self.num_classes
        ):
            raise RuntimeError(
                f"{name}={value} is outside "
                f"[0,{self.num_classes - 1}]."
            )

    def _validate_and_insert_row(
        self,
        row: Dict,
    ) -> None:

        required = (
            "dataset_index",
            "label",

            "rcpt_candidate",
            "rcpt_active",
            "rcpt_weight",

            "global_hn_candidate",
            "global_hn_active",
            "global_hn_weight",
        )

        missing = [
            key
            for key in required
            if key not in row
        ]

        if missing:
            raise RuntimeError(
                "Frozen teacher row missing keys: "
                f"{missing}"
            )

        dataset_index = int(
            row[
                "dataset_index"
            ]
        )

        label = int(
            row[
                "label"
            ]
        )

        rcpt_candidate = int(
            row[
                "rcpt_candidate"
            ]
        )

        global_hn_candidate = int(
            row[
                "global_hn_candidate"
            ]
        )

        self._validate_class(
            name="label",
            value=label,
        )

        self._validate_class(
            name="rcpt_candidate",
            value=rcpt_candidate,
        )

        self._validate_class(
            name="global_hn_candidate",
            value=global_hn_candidate,
        )

        rcpt_active = bool(
            row[
                "rcpt_active"
            ]
        )

        global_active = bool(
            row[
                "global_hn_active"
            ]
        )

        rcpt_weight = float(
            row[
                "rcpt_weight"
            ]
        )

        global_weight = float(
            row[
                "global_hn_weight"
            ]
        )

        for name, weight in (
            (
                "rcpt_weight",
                rcpt_weight,
            ),
            (
                "global_hn_weight",
                global_weight,
            ),
        ):
            if (
                not math.isfinite(
                    weight
                )
                or weight < 0.0
            ):
                raise RuntimeError(
                    f"Invalid {name}={weight}."
                )

        if (
            rcpt_active
            and rcpt_candidate
            == label
        ):
            raise RuntimeError(
                "Active RCPT candidate equals "
                "the ground-truth label."
            )

        if (
            global_active
            and global_hn_candidate
            == label
        ):
            raise RuntimeError(
                "Active Global-HN candidate equals "
                "the ground-truth label."
            )

        if (
            rcpt_active
            and rcpt_weight <= 0.0
        ):
            raise RuntimeError(
                "Active RCPT row has non-positive weight."
            )

        if (
            global_active
            and global_weight <= 0.0
        ):
            raise RuntimeError(
                "Active Global-HN row has "
                "non-positive weight."
            )

        if dataset_index in self._rows:
            raise RuntimeError(
                "Duplicate frozen dataset index: "
                f"{dataset_index}."
            )

        self._rows[
            dataset_index
        ] = row

    def lookup(
        self,
        *,
        dataset_index: Tensor,
        label: Tensor,
        mode: str,
        device: Optional[
            torch.device
        ] = None,
    ) -> FrozenPairwiseBatchTargets:
        """Retrieve supervision by immutable dataset index.

        Batch order is irrelevant. This is the key safety property
        required when the training DataLoader shuffles.
        """

        if mode not in (
            PAIRWISE_MODES
        ):
            raise ValueError(
                "Unsupported pairwise mode: "
                f"{mode!r}."
            )

        if dataset_index.ndim != 1:
            raise ValueError(
                "dataset_index must have shape [B]."
            )

        if label.ndim != 1:
            raise ValueError(
                "label must have shape [B]."
            )

        if (
            dataset_index.shape
            != label.shape
        ):
            raise ValueError(
                "dataset_index and label shapes differ."
            )

        if device is None:
            device = label.device

        indices_cpu = (
            dataset_index
            .detach()
            .cpu()
            .tolist()
        )

        labels_cpu = (
            label
            .detach()
            .cpu()
            .tolist()
        )

        candidate_values = []
        active_values = []
        weight_values = []

        if mode == "frozen_rcpt":
            candidate_key = (
                "rcpt_candidate"
            )
            active_key = (
                "rcpt_active"
            )
            weight_key = (
                "rcpt_weight"
            )
        else:
            candidate_key = (
                "global_hn_candidate"
            )
            active_key = (
                "global_hn_active"
            )
            weight_key = (
                "global_hn_weight"
            )

        for dataset_value, label_value in zip(
            indices_cpu,
            labels_cpu,
        ):
            dataset_value = int(
                dataset_value
            )

            label_value = int(
                label_value
            )

            row = self._rows.get(
                dataset_value
            )

            if row is None:
                raise RuntimeError(
                    "Frozen pairwise target missing for "
                    f"dataset_index={dataset_value}."
                )

            frozen_label = int(
                row[
                    "label"
                ]
            )

            if frozen_label != label_value:
                raise RuntimeError(
                    "Frozen-map label mismatch for "
                    f"dataset_index={dataset_value}: "
                    f"batch={label_value}, "
                    f"map={frozen_label}."
                )

            candidate_values.append(
                int(
                    row[
                        candidate_key
                    ]
                )
            )

            active_values.append(
                bool(
                    row[
                        active_key
                    ]
                )
            )

            weight_values.append(
                float(
                    row[
                        weight_key
                    ]
                )
            )

        candidate = torch.tensor(
            candidate_values,
            dtype=torch.long,
            device=device,
        )

        active = torch.tensor(
            active_values,
            dtype=torch.bool,
            device=device,
        )

        weight = torch.tensor(
            weight_values,
            dtype=torch.float32,
            device=device,
        )

        label_device = label.to(
            device=device,
            dtype=torch.long,
            non_blocking=True,
        )

        index_device = dataset_index.to(
            device=device,
            dtype=torch.long,
            non_blocking=True,
        )

        if bool(
            (
                active
                & (
                    candidate
                    == label_device
                )
            ).any().item()
        ):
            raise RuntimeError(
                "Active pairwise candidate equals "
                "the ground-truth class."
            )

        return FrozenPairwiseBatchTargets(
            dataset_index=index_device,
            label=label_device,
            candidate_class=candidate,
            active=active,
            weight=weight,
        )


def frozen_pairwise_loss(
    *,
    baseline_logits: Tensor,
    labels: Tensor,
    targets: FrozenPairwiseBatchTargets,
    eps: float = 1e-8,
) -> FrozenPairwiseLossOutput:
    """Weighted pairwise logistic loss.

    For each active sample:

        softplus(z_negative - z_true)

    Frozen candidate identities and weights receive no gradients.
    Gradients flow only through ``baseline_logits``.
    """

    if baseline_logits.ndim != 2:
        raise ValueError(
            "baseline_logits must have shape [B,K]."
        )

    batch_size = int(
        baseline_logits.shape[0]
    )

    num_classes = int(
        baseline_logits.shape[1]
    )

    if tuple(
        labels.shape
    ) != (
        batch_size,
    ):
        raise ValueError(
            "Unexpected label shape."
        )

    for name, tensor in (
        (
            "candidate_class",
            targets.candidate_class,
        ),
        (
            "active",
            targets.active,
        ),
        (
            "weight",
            targets.weight,
        ),
    ):
        if tuple(
            tensor.shape
        ) != (
            batch_size,
        ):
            raise ValueError(
                f"Unexpected {name} shape."
            )

    labels = labels.to(
        device=baseline_logits.device,
        dtype=torch.long,
    )

    candidate = (
        targets
        .candidate_class
        .to(
            device=(
                baseline_logits.device
            ),
            dtype=torch.long,
        )
        .detach()
    )

    active = (
        targets
        .active
        .to(
            device=(
                baseline_logits.device
            ),
            dtype=torch.bool,
        )
        .detach()
    )

    weight = (
        targets
        .weight
        .to(
            device=(
                baseline_logits.device
            ),
            dtype=(
                baseline_logits.dtype
            ),
        )
        .detach()
        .clamp_min(
            0.0
        )
    )

    if bool(
        (
            (candidate < 0)
            | (
                candidate
                >= num_classes
            )
        ).any().item()
    ):
        raise RuntimeError(
            "Pairwise candidate outside class range."
        )

    if bool(
        (
            active
            & (
                candidate
                == labels
            )
        ).any().item()
    ):
        raise RuntimeError(
            "Active candidate equals true class."
        )

    active_count = int(
        active.sum().item()
    )

    if active_count == 0:
        # Exact differentiable zero on the correct device/dtype.
        zero = (
            baseline_logits.sum()
            * 0.0
        )

        return FrozenPairwiseLossOutput(
            loss=zero,
            active_count=0,
            batch_size=batch_size,
            active_fraction=0.0,
            weight_sum=0.0,
            mean_negative_minus_true_margin=0.0,
        )

    true_logit = (
        baseline_logits.gather(
            1,
            labels.unsqueeze(1),
        )
        .squeeze(1)
    )

    negative_logit = (
        baseline_logits.gather(
            1,
            candidate.unsqueeze(1),
        )
        .squeeze(1)
    )

    negative_minus_true = (
        negative_logit
        - true_logit
    )

    elementwise = F.softplus(
        negative_minus_true
    )

    effective_weight = (
        weight
        * active.to(
            dtype=(
                baseline_logits.dtype
            )
        )
    )

    denominator = (
        effective_weight
        .sum()
        .clamp_min(
            eps
        )
    )

    loss = (
        (
            effective_weight
            * elementwise
        ).sum()
        / denominator
    )

    active_margin = (
        negative_minus_true[
            active
        ]
    )

    return FrozenPairwiseLossOutput(
        loss=loss,

        active_count=(
            active_count
        ),

        batch_size=(
            batch_size
        ),

        active_fraction=float(
            active_count
            / batch_size
        ),

        weight_sum=float(
            effective_weight
            .sum()
            .detach()
            .cpu()
            .item()
        ),

        mean_negative_minus_true_margin=float(
            active_margin
            .mean()
            .detach()
            .cpu()
            .item()
        ),
    )
