import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from datasets.expw_manifest import (
    EXPW_CLASS_NAMES,
    ExpWManifestDataset,
)
from models.PosterV2_7cls import pyramid_trans_expr2


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Read-only evaluation of a PublicTest-selected "
            "POSTER V2 checkpoint on ExpW Held-Out Test."
        )
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(
            "/home/hifza/Datasets/FER_locked/"
            "ExpW"
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "/home/hifza/Datasets/FER_locked/"
            "ExpW/"
            "protocol_benchmark_v2/test.csv"
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=144,
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--ece-bins",
        type=int,
        default=15,
    )

    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def looks_like_state_dict(value: Any) -> bool:
    if not isinstance(value, dict) or not value:
        return False

    tensor_values = sum(
        torch.is_tensor(item)
        for item in value.values()
    )

    return tensor_values >= max(
        1,
        int(0.80 * len(value)),
    )


def extract_state_dict(
    checkpoint: Any,
) -> Dict[str, torch.Tensor]:
    if looks_like_state_dict(checkpoint):
        return checkpoint

    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            "Checkpoint is neither a state dictionary "
            "nor a dictionary containing one."
        )

    candidate_keys = [
        "model_state_dict",
        "state_dict",
        "model",
        "model_state",
        "net",
        "network",
        "weights",
    ]

    for key in candidate_keys:
        value = checkpoint.get(key)

        if looks_like_state_dict(value):
            print(
                "Detected model state dictionary key:",
                key,
            )
            return value

    available = sorted(
        str(key)
        for key in checkpoint.keys()
    )

    raise RuntimeError(
        "Could not locate model parameters in checkpoint. "
        f"Available top-level keys: {available}"
    )


def normalize_state_dict_keys(
    state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    normalized = {}

    for key, value in state_dict.items():
        new_key = key

        for prefix in [
            "module.",
            "_orig_mod.",
            "model.",
        ]:
            if new_key.startswith(prefix):
                new_key = new_key[
                    len(prefix):
                ]

        normalized[new_key] = value

    return normalized


def expected_calibration_error(
    confidences: np.ndarray,
    correct: np.ndarray,
    number_of_bins: int,
) -> float:
    boundaries = np.linspace(
        0.0,
        1.0,
        number_of_bins + 1,
    )

    ece = 0.0
    number_of_samples = len(confidences)

    for lower, upper in zip(
        boundaries[:-1],
        boundaries[1:],
    ):
        if upper == 1.0:
            mask = (
                (confidences >= lower)
                & (confidences <= upper)
            )
        else:
            mask = (
                (confidences >= lower)
                & (confidences < upper)
            )

        count = int(mask.sum())

        if count == 0:
            continue

        bin_accuracy = float(
            correct[mask].mean()
        )

        bin_confidence = float(
            confidences[mask].mean()
        )

        ece += (
            count / number_of_samples
        ) * abs(
            bin_accuracy
            - bin_confidence
        )

    return float(ece)


def checkpoint_metadata(
    checkpoint: Any,
) -> Dict[str, Any]:
    if not isinstance(checkpoint, dict):
        return {}

    output = {}

    for key in [
        "epoch",
        "best_accuracy",
        "best_macro_f1",
        "best_acc",
        "best_f1",
        "seed",
    ]:
        if key not in checkpoint:
            continue

        value = checkpoint[key]

        if torch.is_tensor(value):
            if value.numel() == 1:
                value = value.item()
            else:
                continue

        if isinstance(
            value,
            (str, int, float, bool),
        ):
            output[key] = value

    return output


def save_confusion_matrix_figure(
    matrix: np.ndarray,
    path: Path,
    normalized: bool,
) -> None:
    figure, axis = plt.subplots(
        figsize=(9, 8),
    )

    image = axis.imshow(
        matrix,
        interpolation="nearest",
        cmap="Blues",
    )

    figure.colorbar(
        image,
        ax=axis,
    )

    axis.set(
        xticks=np.arange(
            len(EXPW_CLASS_NAMES)
        ),
        yticks=np.arange(
            len(EXPW_CLASS_NAMES)
        ),
        xticklabels=EXPW_CLASS_NAMES,
        yticklabels=EXPW_CLASS_NAMES,
        xlabel="Predicted label",
        ylabel="True label",
        title=(
            "ExpW Held-Out Test "
            + (
                "Normalized Confusion Matrix"
                if normalized
                else "Confusion Matrix"
            )
        ),
    )

    plt.setp(
        axis.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )

    threshold = (
        float(matrix.max()) / 2.0
        if matrix.size
        else 0.0
    )

    for row in range(matrix.shape[0]):
        for column in range(
            matrix.shape[1]
        ):
            value = matrix[row, column]

            text = (
                f"{value:.2f}"
                if normalized
                else str(int(value))
            )

            axis.text(
                column,
                row,
                text,
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > threshold
                    else "black"
                ),
                fontsize=8,
            )

    figure.tight_layout()
    figure.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)


def main():
    args = parse_args()
    set_seed(args.seed)

    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            args.checkpoint
        )

    if not args.manifest.is_file():
        raise FileNotFoundError(
            args.manifest
        )

    if not args.data_root.is_dir():
        raise FileNotFoundError(
            args.data_root
        )

    if args.output_dir.exists():
        raise RuntimeError(
            "Output directory already exists; "
            "refusing to overwrite:\n"
            f"{args.output_dir}"
        )

    args.output_dir.mkdir(
        parents=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 84)
    print("EXPW HELD-OUT TEST EVALUATION")
    print("=" * 84)
    print("Device:    ", device)

    if torch.cuda.is_available():
        print(
            "GPU:       ",
            torch.cuda.get_device_name(0),
        )

    print("Checkpoint:", args.checkpoint)
    print("Manifest:  ", args.manifest)
    print("Output:    ", args.output_dir)

    evaluation_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    dataset = ExpWManifestDataset(
        manifest_csv=args.manifest,
        image_root=args.data_root,
        transform=evaluation_transform,
        validate_paths=True,
    )

    manifest_dataframe = pd.read_csv(
        args.manifest
    )

    if len(manifest_dataframe) != 9091:
        raise RuntimeError(
            "ExpW held-out test must contain exactly "
            f"9,091 samples, found "
            f"{len(manifest_dataframe)}."
        )

    if "split" not in manifest_dataframe.columns:
        raise RuntimeError(
            "ExpW manifest has no split column."
        )

    observed_splits = set(
        manifest_dataframe["split"]
        .astype(str)
        .tolist()
    )

    if observed_splits != {"test"}:
        raise RuntimeError(
            "Manifest is not exclusively the held-out "
            f"test split: {sorted(observed_splits)}"
        )

    if "protocol" not in manifest_dataframe.columns:
        raise RuntimeError(
            "ExpW manifest has no protocol column."
        )

    observed_protocols = set(
        manifest_dataframe["protocol"]
        .astype(str)
        .tolist()
    )

    if observed_protocols != {
        "ExpW_BENCHMARK_v2.0"
    }:
        raise RuntimeError(
            "Unexpected ExpW protocol: "
            f"{sorted(observed_protocols)}"
        )

    if len(dataset) != 9091:
        raise RuntimeError(
            "ExpW dataset loader returned an unexpected "
            f"sample count: {len(dataset)}"
        )

    loader_arguments = {
        "dataset": dataset,
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.workers,
        "pin_memory": True,
        "drop_last": False,
    }

    if args.workers > 0:
        loader_arguments[
            "persistent_workers"
        ] = True

    loader = DataLoader(
        **loader_arguments
    )

    model = pyramid_trans_expr2(
        img_size=224,
        num_classes=7,
    )

    raw_checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
    )

    state_dict = extract_state_dict(
        raw_checkpoint
    )

    state_dict = normalize_state_dict_keys(
        state_dict
    )

    load_result = model.load_state_dict(
        state_dict,
        strict=True,
    )

    if (
        load_result.missing_keys
        or load_result.unexpected_keys
    ):
        raise RuntimeError(
            "Checkpoint did not load strictly.\n"
            f"Missing: {load_result.missing_keys}\n"
            "Unexpected: "
            f"{load_result.unexpected_keys}"
        )

    print(
        "Checkpoint loaded strictly:",
        True,
    )
    print(
        "Checkpoint metadata:",
        checkpoint_metadata(
            raw_checkpoint
        ),
    )

    model = model.to(device)
    model.eval()

    all_true = []
    all_predicted = []
    all_confidence = []
    all_probabilities = []
    all_paths = []
    all_relative_paths = []
    all_indices = []

    total_loss = 0.0
    total_samples = 0

    with torch.inference_mode():
        for batch_index, batch in enumerate(
            loader
        ):
            images = batch["image"].to(
                device,
                non_blocking=True,
            )

            labels = batch["label"].to(
                device,
                non_blocking=True,
            )

            logits = model(images)

            if not torch.isfinite(
                logits
            ).all():
                raise RuntimeError(
                    "Non-finite logits detected."
                )

            loss = F.cross_entropy(
                logits,
                labels,
                reduction="sum",
            )

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            confidence, predictions = (
                probabilities.max(dim=1)
            )

            batch_size = labels.size(0)

            total_loss += float(
                loss.item()
            )
            total_samples += batch_size

            all_true.extend(
                labels.cpu().tolist()
            )
            all_predicted.extend(
                predictions.cpu().tolist()
            )
            all_confidence.extend(
                confidence.cpu().tolist()
            )
            all_probabilities.extend(
                probabilities.cpu().tolist()
            )
            all_paths.extend(
                batch["path"]
            )
            all_relative_paths.extend(
                batch["relative_path"]
            )
            all_indices.extend(
                batch["index"].cpu().tolist()
            )

            if (
                batch_index % 10 == 0
                or batch_index
                == len(loader) - 1
            ):
                print(
                    f"Batch {batch_index + 1:03d}/"
                    f"{len(loader):03d}"
                )

    true_labels = np.asarray(
        all_true,
        dtype=np.int64,
    )

    predicted_labels = np.asarray(
        all_predicted,
        dtype=np.int64,
    )

    confidences = np.asarray(
        all_confidence,
        dtype=np.float64,
    )

    probabilities = np.asarray(
        all_probabilities,
        dtype=np.float64,
    )

    correct = (
        predicted_labels == true_labels
    )

    accuracy = float(
        accuracy_score(
            true_labels,
            predicted_labels,
        )
    )

    macro_f1 = float(
        f1_score(
            true_labels,
            predicted_labels,
            labels=list(range(7)),
            average="macro",
            zero_division=0,
        )
    )

    balanced_accuracy = float(
        balanced_accuracy_score(
            true_labels,
            predicted_labels,
        )
    )

    ece = expected_calibration_error(
        confidences,
        correct.astype(np.float64),
        args.ece_bins,
    )

    average_loss = (
        total_loss / total_samples
    )

    raw_confusion = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=list(range(7)),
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

    (
        precision,
        recall,
        class_f1,
        support,
    ) = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=list(range(7)),
        zero_division=0,
    )

    per_class = pd.DataFrame({
        "label": list(range(7)),
        "class_name": (
            EXPW_CLASS_NAMES
        ),
        "precision": precision,
        "recall": recall,
        "f1": class_f1,
        "support": support,
    })

    prediction_data = {
        "index": all_indices,
        "path": all_paths,
        "relative_path": (
            all_relative_paths
        ),
        "true_label": true_labels,
        "true_class": [
            EXPW_CLASS_NAMES[label]
            for label in true_labels
        ],
        "predicted_label": (
            predicted_labels
        ),
        "predicted_class": [
            EXPW_CLASS_NAMES[label]
            for label in predicted_labels
        ],
        "confidence": confidences,
        "correct": correct.astype(int),
    }

    for label, class_name in enumerate(
        EXPW_CLASS_NAMES
    ):
        prediction_data[
            f"probability_{class_name}"
        ] = probabilities[:, label]

    predictions = pd.DataFrame(
        prediction_data
    )

    raw_confusion_dataframe = (
        pd.DataFrame(
            raw_confusion,
            index=EXPW_CLASS_NAMES,
            columns=EXPW_CLASS_NAMES,
        )
    )

    normalized_confusion_dataframe = (
        pd.DataFrame(
            normalized_confusion,
            index=EXPW_CLASS_NAMES,
            columns=EXPW_CLASS_NAMES,
        )
    )

    metrics = {
        "dataset": "ExpW",
        "evaluation_split": "held_out_test",
        "samples": int(total_samples),
        "checkpoint": str(
            args.checkpoint.resolve()
        ),
        "checkpoint_sha256": (
            sha256_file(
                args.checkpoint
            )
        ),
        "manifest": str(
            args.manifest.resolve()
        ),
        "manifest_sha256": (
            sha256_file(
                args.manifest
            )
        ),
        "loss": float(average_loss),
        "accuracy": accuracy,
        "accuracy_percent": (
            accuracy * 100.0
        ),
        "macro_f1": macro_f1,
        "macro_f1_percent": (
            macro_f1 * 100.0
        ),
        "balanced_accuracy": (
            balanced_accuracy
        ),
        "balanced_accuracy_percent": (
            balanced_accuracy * 100.0
        ),
        "ece": ece,
        "ece_bins": args.ece_bins,
        "class_order": list(
            EXPW_CLASS_NAMES
        ),
        "checkpoint_metadata": (
            checkpoint_metadata(
                raw_checkpoint
            )
        ),
        "selection_policy": (
            "Checkpoint selected using the frozen validation "
            "split only. The held-out ExpW test split "
            "was not used for training, early stopping, "
            "checkpoint selection, or hyperparameter tuning."
        ),
    }

    (
        args.output_dir
        / "metrics.json"
    ).write_text(
        json.dumps(
            metrics,
            indent=2,
        )
    )

    per_class.to_csv(
        args.output_dir
        / "per_class_metrics.csv",
        index=False,
    )

    predictions.to_csv(
        args.output_dir
        / "predictions.csv",
        index=False,
    )

    raw_confusion_dataframe.to_csv(
        args.output_dir
        / "confusion_matrix_raw.csv"
    )

    normalized_confusion_dataframe.to_csv(
        args.output_dir
        / "confusion_matrix_normalized.csv"
    )

    save_confusion_matrix_figure(
        raw_confusion,
        args.output_dir
        / "confusion_matrix_raw.png",
        normalized=False,
    )

    save_confusion_matrix_figure(
        normalized_confusion,
        args.output_dir
        / "confusion_matrix_normalized.png",
        normalized=True,
    )

    command = " ".join(
        [
            "python",
            "evaluate_expw_test.py",
            "--checkpoint",
            str(args.checkpoint),
            "--output-dir",
            str(args.output_dir),
            "--batch-size",
            str(args.batch_size),
            "--workers",
            str(args.workers),
            "--seed",
            str(args.seed),
        ]
    )

    (
        args.output_dir
        / "command.txt"
    ).write_text(
        command + "\n"
    )

    (
        args.output_dir
        / "EVALUATION_COMPLETED"
    ).touch()

    print("\n" + "=" * 84)
    print("EXPW HELD-OUT TEST RESULTS")
    print("=" * 84)
    print(
        f"Samples:             "
        f"{total_samples:,}"
    )
    print(
        f"Loss:                "
        f"{average_loss:.6f}"
    )
    print(
        f"Accuracy:            "
        f"{accuracy * 100:.3f}%"
    )
    print(
        f"Macro F1:            "
        f"{macro_f1 * 100:.3f}%"
    )
    print(
        f"Balanced accuracy:   "
        f"{balanced_accuracy * 100:.3f}%"
    )
    print(
        f"ECE ({args.ece_bins} bins):       "
        f"{ece:.6f}"
    )
    print(
        "Output:",
        args.output_dir,
    )
    print(
        "\nExpW HELD-OUT TEST "
        "EVALUATION COMPLETED"
    )


if __name__ == "__main__":
    main()
