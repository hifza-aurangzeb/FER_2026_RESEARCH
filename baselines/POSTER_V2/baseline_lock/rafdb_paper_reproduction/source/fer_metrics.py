import json
import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def _validate_inputs(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)

    if y_true.ndim != 1:
        raise ValueError(
            f"y_true must be one-dimensional, got {y_true.shape}"
        )

    if probabilities.ndim != 2:
        raise ValueError(
            "probabilities must have shape [N, C], "
            f"got {probabilities.shape}"
        )

    if len(y_true) != len(probabilities):
        raise ValueError(
            f"Sample mismatch: {len(y_true)} labels versus "
            f"{len(probabilities)} predictions"
        )

    if len(y_true) == 0:
        raise ValueError("Evaluation arrays are empty.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities contain NaN or Inf values.")

    if np.any(probabilities < 0):
        raise ValueError("Probabilities contain negative values.")

    row_sums = probabilities.sum(axis=1, keepdims=True)

    if np.any(row_sums <= 0):
        raise ValueError("Probability rows must have positive sums.")

    probabilities = probabilities / row_sums

    num_classes = probabilities.shape[1]

    if np.any(y_true < 0) or np.any(y_true >= num_classes):
        raise ValueError(
            f"Labels must be in [0, {num_classes - 1}]"
        )

    return y_true, probabilities


def expected_calibration_error(
    confidence: np.ndarray,
    correct: np.ndarray,
    num_bins: int = 15,
) -> float:
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    sample_count = len(confidence)

    for bin_index in range(num_bins):
        lower = bin_edges[bin_index]
        upper = bin_edges[bin_index + 1]

        if bin_index == 0:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence > lower) & (confidence <= upper)

        count = int(mask.sum())

        if count == 0:
            continue

        bin_accuracy = float(correct[mask].mean())
        bin_confidence = float(confidence[mask].mean())

        ece += (
            count / sample_count
        ) * abs(bin_accuracy - bin_confidence)

    return float(ece)


def adaptive_expected_calibration_error(
    confidence: np.ndarray,
    correct: np.ndarray,
    num_bins: int = 15,
) -> float:
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)

    sorted_indices = np.argsort(confidence)
    index_bins = np.array_split(sorted_indices, num_bins)

    aece = 0.0
    sample_count = len(confidence)

    for indices in index_bins:
        if len(indices) == 0:
            continue

        bin_accuracy = float(correct[indices].mean())
        bin_confidence = float(confidence[indices].mean())

        aece += (
            len(indices) / sample_count
        ) * abs(bin_accuracy - bin_confidence)

    return float(aece)


def multiclass_brier_score(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    num_classes = probabilities.shape[1]

    one_hot = np.eye(
        num_classes,
        dtype=np.float64,
    )[y_true]

    return float(
        np.mean(
            np.sum(
                (probabilities - one_hot) ** 2,
                axis=1,
            )
        )
    )


def negative_log_likelihood(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    epsilon = 1e-12

    true_probabilities = probabilities[
        np.arange(len(y_true)),
        y_true,
    ]

    return float(
        -np.mean(
            np.log(
                np.clip(
                    true_probabilities,
                    epsilon,
                    1.0,
                )
            )
        )
    )


def prediction_entropy(
    probabilities: np.ndarray,
) -> np.ndarray:
    epsilon = 1e-12

    return -np.sum(
        probabilities
        * np.log(
            np.clip(
                probabilities,
                epsilon,
                1.0,
            )
        ),
        axis=1,
    )


def build_risk_coverage_curve(
    confidence: np.ndarray,
    correct: np.ndarray,
) -> pd.DataFrame:
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.int64)

    order = np.argsort(-confidence)

    sorted_confidence = confidence[order]
    sorted_correct = correct[order]

    cumulative_errors = np.cumsum(1 - sorted_correct)
    accepted_count = np.arange(1, len(correct) + 1)

    coverage = accepted_count / len(correct)
    risk = cumulative_errors / accepted_count
    selective_accuracy = 1.0 - risk

    return pd.DataFrame({
        "accepted_samples": accepted_count,
        "coverage": coverage,
        "risk": risk,
        "selective_accuracy": selective_accuracy,
        "minimum_confidence": sorted_confidence,
    })


def compute_fer_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_names: Sequence[str],
    calibration_bins: int = 15,
) -> Dict:
    y_true, probabilities = _validate_inputs(
        y_true,
        probabilities,
    )

    num_classes = probabilities.shape[1]

    if len(class_names) != num_classes:
        raise ValueError(
            f"Received {len(class_names)} class names for "
            f"{num_classes} classes"
        )

    labels = np.arange(num_classes)
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = (predictions == y_true).astype(np.int64)

    entropy = prediction_entropy(probabilities)
    maximum_entropy = math.log(num_classes)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            predictions,
            labels=labels,
            zero_division=0,
        )
    )

    raw_confusion = confusion_matrix(
        y_true,
        predictions,
        labels=labels,
    )

    row_sums = raw_confusion.sum(
        axis=1,
        keepdims=True,
    )

    normalized_confusion = np.divide(
        raw_confusion,
        row_sums,
        out=np.zeros_like(
            raw_confusion,
            dtype=np.float64,
        ),
        where=row_sums != 0,
    )

    macro_f1 = float(np.mean(f1))
    weighted_f1 = float(
        np.average(
            f1,
            weights=support,
        )
    )

    per_class = []

    for class_index, class_name in enumerate(class_names):
        per_class.append({
            "class_index": int(class_index),
            "class_name": str(class_name),
            "precision": float(precision[class_index]),
            "recall": float(recall[class_index]),
            "f1": float(f1[class_index]),
            "support": int(support[class_index]),
        })

    metrics = {
        "num_samples": int(len(y_true)),
        "num_classes": int(num_classes),
        "accuracy": float(
            accuracy_score(
                y_true,
                predictions,
            )
        ),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                predictions,
            )
        ),
        "nll": negative_log_likelihood(
            y_true,
            probabilities,
        ),
        "brier_score": multiclass_brier_score(
            y_true,
            probabilities,
        ),
        "ece": expected_calibration_error(
            confidence,
            correct,
            num_bins=calibration_bins,
        ),
        "adaptive_ece": (
            adaptive_expected_calibration_error(
                confidence,
                correct,
                num_bins=calibration_bins,
            )
        ),
        "mean_confidence": float(
            confidence.mean()
        ),
        "mean_entropy": float(
            entropy.mean()
        ),
        "normalized_mean_entropy": float(
            entropy.mean() / maximum_entropy
        ),
        "per_class": per_class,
        "raw_confusion_matrix": raw_confusion.tolist(),
        "normalized_confusion_matrix": (
            normalized_confusion.tolist()
        ),
    }

    return metrics


def _plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: Sequence[str],
    output_path: Path,
    title: str,
    value_format: str,
) -> None:
    figure, axis = plt.subplots(
        figsize=(9, 8),
    )

    image = axis.imshow(
        matrix,
        interpolation="nearest",
    )

    figure.colorbar(
        image,
        ax=axis,
    )

    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )

    plt.setp(
        axis.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )

    threshold = (
        float(matrix.max()) / 2.0
        if matrix.size > 0
        else 0.0
    )

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]

            axis.text(
                column,
                row,
                format(value, value_format),
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > threshold
                    else "black"
                ),
            )

    figure.tight_layout()
    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)


def save_fer_evaluation(
    output_dir: Path,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_names: Sequence[str],
    paths: Optional[Sequence[str]] = None,
    relative_paths: Optional[Sequence[str]] = None,
    sample_indices: Optional[Sequence[int]] = None,
    calibration_bins: int = 15,
) -> Dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    y_true, probabilities = _validate_inputs(
        y_true,
        probabilities,
    )

    metrics = compute_fer_metrics(
        y_true=y_true,
        probabilities=probabilities,
        class_names=class_names,
        calibration_bins=calibration_bins,
    )

    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    entropy = prediction_entropy(probabilities)
    correct = (predictions == y_true).astype(np.int64)

    sample_count = len(y_true)

    if paths is None:
        paths = [""] * sample_count

    if relative_paths is None:
        relative_paths = [""] * sample_count

    if sample_indices is None:
        sample_indices = list(range(sample_count))

    if len(paths) != sample_count:
        raise ValueError("paths length does not match predictions.")

    if len(relative_paths) != sample_count:
        raise ValueError(
            "relative_paths length does not match predictions."
        )

    if len(sample_indices) != sample_count:
        raise ValueError(
            "sample_indices length does not match predictions."
        )

    prediction_data = {
        "sample_index": list(sample_indices),
        "path": list(paths),
        "relative_path": list(relative_paths),
        "true_label": y_true,
        "true_class": [
            class_names[index]
            for index in y_true
        ],
        "predicted_label": predictions,
        "predicted_class": [
            class_names[index]
            for index in predictions
        ],
        "correct": correct,
        "confidence": confidence,
        "entropy": entropy,
    }

    for class_index, class_name in enumerate(class_names):
        prediction_data[
            f"prob_{class_index}_{class_name}"
        ] = probabilities[:, class_index]

    predictions_dataframe = pd.DataFrame(
        prediction_data
    )

    predictions_dataframe.to_csv(
        output_dir / "predictions.csv",
        index=False,
    )

    per_class_dataframe = pd.DataFrame(
        metrics["per_class"]
    )

    per_class_dataframe.to_csv(
        output_dir / "per_class_metrics.csv",
        index=False,
    )

    raw_confusion = np.asarray(
        metrics["raw_confusion_matrix"],
        dtype=np.int64,
    )

    normalized_confusion = np.asarray(
        metrics["normalized_confusion_matrix"],
        dtype=np.float64,
    )

    pd.DataFrame(
        raw_confusion,
        index=class_names,
        columns=class_names,
    ).to_csv(
        output_dir / "confusion_matrix_raw.csv"
    )

    pd.DataFrame(
        normalized_confusion,
        index=class_names,
        columns=class_names,
    ).to_csv(
        output_dir / "confusion_matrix_normalized.csv"
    )

    _plot_confusion_matrix(
        matrix=raw_confusion,
        class_names=class_names,
        output_path=output_dir / "confusion_matrix_raw.png",
        title="Confusion Matrix",
        value_format="d",
    )

    _plot_confusion_matrix(
        matrix=normalized_confusion,
        class_names=class_names,
        output_path=(
            output_dir
            / "confusion_matrix_normalized.png"
        ),
        title="Normalized Confusion Matrix",
        value_format=".2f",
    )

    risk_coverage_dataframe = build_risk_coverage_curve(
        confidence=confidence,
        correct=correct,
    )

    risk_coverage_dataframe.to_csv(
        output_dir / "risk_coverage.csv",
        index=False,
    )

    with open(
        output_dir / "metrics.json",
        "w",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=2,
        )

    return metrics
