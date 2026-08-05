"""Streaming FER classification and CRRF reliability metrics."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Dict, Iterable, Iterator, Tuple

import torch
from torch import Tensor


class ClassificationMetricAccumulator:
    def __init__(
        self,
        *,
        num_classes: int,
        calibration_bins: int = 15,
    ) -> None:
        if num_classes <= 1:
            raise ValueError(
                "num_classes must exceed one."
            )

        if calibration_bins <= 0:
            raise ValueError(
                "calibration_bins must be positive."
            )

        self.num_classes = int(num_classes)
        self.calibration_bins = int(
            calibration_bins
        )

        self.confusion = torch.zeros(
            self.num_classes,
            self.num_classes,
            dtype=torch.long,
        )

        self.sample_count = 0
        self.correct_count = 0

        self.nll_sum = 0.0
        self.brier_sum = 0.0
        self.confidence_sum = 0.0
        self.entropy_sum = 0.0

        self.bin_count = torch.zeros(
            self.calibration_bins,
            dtype=torch.long,
        )

        self.bin_confidence_sum = torch.zeros(
            self.calibration_bins,
            dtype=torch.float64,
        )

        self.bin_correct_sum = torch.zeros(
            self.calibration_bins,
            dtype=torch.float64,
        )

    @torch.no_grad()
    def update(
        self,
        logits: Tensor,
        labels: Tensor,
    ) -> None:
        if logits.ndim != 2:
            raise ValueError(
                "logits must have shape [B, C]."
            )

        if labels.ndim != 1:
            raise ValueError(
                "labels must have shape [B]."
            )

        if logits.shape[0] != labels.shape[0]:
            raise ValueError(
                "logits and labels batch sizes differ."
            )

        if logits.shape[1] != self.num_classes:
            raise ValueError(
                "Unexpected logits class dimension."
            )

        probabilities = torch.softmax(
            logits.detach().float(),
            dim=1,
        )

        labels = labels.detach().long()

        predictions = probabilities.argmax(
            dim=1
        )

        confidence = probabilities.max(
            dim=1
        ).values

        correct = predictions.eq(labels)

        batch_size = int(labels.shape[0])

        encoded = (
            labels * self.num_classes
            + predictions
        )

        confusion_increment = torch.bincount(
            encoded.cpu(),
            minlength=(
                self.num_classes
                * self.num_classes
            ),
        ).reshape(
            self.num_classes,
            self.num_classes,
        )

        self.confusion += confusion_increment

        self.sample_count += batch_size
        self.correct_count += int(
            correct.sum().item()
        )

        true_probabilities = probabilities[
            torch.arange(
                batch_size,
                device=labels.device,
            ),
            labels,
        ]

        self.nll_sum += float(
            (
                -torch.log(
                    true_probabilities.clamp_min(
                        1e-12
                    )
                )
            ).sum().item()
        )

        one_hot = torch.nn.functional.one_hot(
            labels,
            num_classes=self.num_classes,
        ).to(
            dtype=probabilities.dtype
        )

        self.brier_sum += float(
            (
                (probabilities - one_hot)
                .square()
                .sum(dim=1)
            ).sum().item()
        )

        self.confidence_sum += float(
            confidence.sum().item()
        )

        entropy = -(
            probabilities
            * torch.log(
                probabilities.clamp_min(1e-12)
            )
        ).sum(dim=1)

        self.entropy_sum += float(
            entropy.sum().item()
        )

        bin_indices = torch.clamp(
            (
                confidence
                * self.calibration_bins
            ).long(),
            min=0,
            max=self.calibration_bins - 1,
        )

        for bin_index in range(
            self.calibration_bins
        ):
            mask = bin_indices.eq(bin_index)

            if not bool(mask.any()):
                continue

            count = int(mask.sum().item())

            self.bin_count[bin_index] += count

            self.bin_confidence_sum[
                bin_index
            ] += float(
                confidence[mask].sum().item()
            )

            self.bin_correct_sum[
                bin_index
            ] += float(
                correct[mask]
                .float()
                .sum()
                .item()
            )

    def compute(self) -> Dict[str, Any]:
        if self.sample_count == 0:
            raise RuntimeError(
                "No samples were accumulated."
            )

        confusion = self.confusion.to(
            dtype=torch.float64
        )

        true_positive = confusion.diag()
        support = confusion.sum(dim=1)
        predicted = confusion.sum(dim=0)

        precision_valid = predicted > 0
        precision_denominator = torch.where(
            precision_valid,
            predicted,
            torch.ones_like(predicted),
        )

        precision = torch.where(
            precision_valid,
            true_positive / precision_denominator,
            torch.zeros_like(true_positive),
        )

        recall_valid = support > 0
        recall_denominator = torch.where(
            recall_valid,
            support,
            torch.ones_like(support),
        )

        recall = torch.where(
            recall_valid,
            true_positive / recall_denominator,
            torch.zeros_like(true_positive),
        )

        f1_denominator = precision + recall
        f1_valid = f1_denominator > 0

        safe_f1_denominator = torch.where(
            f1_valid,
            f1_denominator,
            torch.ones_like(f1_denominator),
        )

        f1 = torch.where(
            f1_valid,
            (
                2.0
                * precision
                * recall
                / safe_f1_denominator
            ),
            torch.zeros_like(precision),
        )

        macro_f1 = float(
            f1.mean().item()
        )

        total_support = float(
            support.sum().item()
        )

        weighted_f1 = float(
            (f1 * support).sum().item()
            / max(total_support, 1.0)
        )

        expected_calibration_error = 0.0

        for bin_index in range(
            self.calibration_bins
        ):
            count = int(
                self.bin_count[
                    bin_index
                ].item()
            )

            if count == 0:
                continue

            average_confidence = float(
                self.bin_confidence_sum[
                    bin_index
                ].item()
                / count
            )

            average_accuracy = float(
                self.bin_correct_sum[
                    bin_index
                ].item()
                / count
            )

            expected_calibration_error += (
                count / self.sample_count
            ) * abs(
                average_accuracy
                - average_confidence
            )

        maximum_entropy = math.log(
            self.num_classes
        )

        support_column = support.unsqueeze(1)
        normalization_valid = support_column > 0

        safe_support_column = torch.where(
            normalization_valid,
            support_column,
            torch.ones_like(support_column),
        )

        normalized_confusion = torch.where(
            normalization_valid,
            confusion / safe_support_column,
            torch.zeros_like(confusion),
        )

        per_class = []

        for class_index in range(
            self.num_classes
        ):
            per_class.append(
                {
                    "class_index": class_index,
                    "support": int(
                        support[
                            class_index
                        ].item()
                    ),
                    "precision": float(
                        precision[
                            class_index
                        ].item()
                    ),
                    "recall": float(
                        recall[
                            class_index
                        ].item()
                    ),
                    "f1": float(
                        f1[
                            class_index
                        ].item()
                    ),
                }
            )

        return {
            "sample_count": self.sample_count,
            "correct_count": self.correct_count,
            "accuracy": (
                self.correct_count
                / self.sample_count
            ),
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "nll": (
                self.nll_sum
                / self.sample_count
            ),
            "brier": (
                self.brier_sum
                / self.sample_count
            ),
            "ece": float(
                expected_calibration_error
            ),
            "mean_confidence": (
                self.confidence_sum
                / self.sample_count
            ),
            "mean_entropy": (
                self.entropy_sum
                / self.sample_count
            ),
            "normalized_mean_entropy": (
                self.entropy_sum
                / self.sample_count
                / maximum_entropy
            ),
            "per_class": per_class,
            "raw_confusion_matrix": (
                self.confusion.tolist()
            ),
            "normalized_confusion_matrix": (
                normalized_confusion.tolist()
            ),
        }



def _object_items(
    value: Any,
) -> Iterable[Tuple[str, Any]]:
    if value is None:
        return ()

    if hasattr(value, "_asdict"):
        return value._asdict().items()

    if hasattr(value, "__dict__"):
        return vars(value).items()

    return ()


def iter_tensor_fields(
    value: Any,
    *,
    prefix: str = "",
    depth: int = 0,
) -> Iterator[Tuple[str, Tensor]]:
    if value is None or depth > 2:
        return

    if torch.is_tensor(value):
        if prefix:
            yield prefix, value
        return

    for key, item in _object_items(value):
        key = str(key)

        child_prefix = (
            key
            if not prefix
            else f"{prefix}.{key}"
        )

        if torch.is_tensor(item):
            yield child_prefix, item
        else:
            yield from iter_tensor_fields(
                item,
                prefix=child_prefix,
                depth=depth + 1,
            )


class ReliabilityMetricAccumulator:
    def __init__(self) -> None:
        self._count = defaultdict(int)
        self._sum = defaultdict(float)
        self._sum_square = defaultdict(float)
        self._minimum = {}
        self._maximum = {}

        self._region_sum = {}
        self._region_count = defaultdict(int)

    @torch.no_grad()
    def update(
        self,
        crrf_output: Any,
        *,
        batch_size: int,
    ) -> None:
        for name, tensor in iter_tensor_fields(
            crrf_output
        ):
            if not tensor.is_floating_point():
                continue

            if tensor.ndim == 0:
                continue

            if tensor.shape[0] != batch_size:
                continue

            value = (
                tensor.detach()
                .float()
                .cpu()
            )

            flat = value.reshape(-1)

            if flat.numel() == 0:
                continue

            count = int(flat.numel())
            total = float(flat.sum().item())
            square_total = float(
                flat.square().sum().item()
            )

            minimum = float(
                flat.min().item()
            )

            maximum = float(
                flat.max().item()
            )

            self._count[name] += count
            self._sum[name] += total
            self._sum_square[
                name
            ] += square_total

            self._minimum[name] = min(
                self._minimum.get(
                    name,
                    minimum,
                ),
                minimum,
            )

            self._maximum[name] = max(
                self._maximum.get(
                    name,
                    maximum,
                ),
                maximum,
            )

            if (
                value.ndim == 2
                and 1 <= value.shape[1] <= 32
            ):
                region_sum = value.sum(dim=0)

                if name not in self._region_sum:
                    self._region_sum[name] = (
                        torch.zeros_like(
                            region_sum,
                            dtype=torch.float64,
                        )
                    )

                self._region_sum[name] += (
                    region_sum.to(
                        dtype=torch.float64
                    )
                )

                self._region_count[
                    name
                ] += int(value.shape[0])

    def compute(self) -> Dict[str, Any]:
        output = {}

        for name in sorted(self._count):
            count = self._count[name]

            mean = (
                self._sum[name]
                / count
            )

            variance = max(
                self._sum_square[name]
                / count
                - mean * mean,
                0.0,
            )

            record = {
                "count": count,
                "mean": mean,
                "std": math.sqrt(
                    variance
                ),
                "minimum": (
                    self._minimum[name]
                ),
                "maximum": (
                    self._maximum[name]
                ),
            }

            if name in self._region_sum:
                region_count = (
                    self._region_count[name]
                )

                record[
                    "per_region_mean"
                ] = [
                    float(value)
                    for value
                    in (
                        self._region_sum[name]
                        / region_count
                    ).tolist()
                ]

            output[name] = record

        return output
