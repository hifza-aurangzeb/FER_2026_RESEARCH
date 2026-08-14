import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from data_preprocessing.dataset_controlled_manifest import (
    ControlledManifestDataset,
)
from evaluation.fer_metrics import (
    save_fer_evaluation,
)
from models.emotion_hyp import pyramid_trans_expr
from pretrained_contract import prepare_pretrained_contract


CLASS_NAMES = [
    "neutral",
    "happy",
    "sad",
    "surprise",
    "fear",
    "disgust",
    "angry",
]

CLASS_TO_IDX = {
    name: idx
    for idx, name in enumerate(CLASS_NAMES)
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "FERMam held-out test evaluation "
            "for controlled FER2013/ExpW runs."
        )
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=["fer2013", "expw"],
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        required=True,
    )
    parser.add_argument(
        "--data-base",
        default="/home/hifza/Datasets",
    )
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        dest="batch_size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--modeltype",
        default="large",
    )
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_spec(args):
    base = Path(args.data_base)
    audits = base / "DATASET_AUDITS"

    if args.dataset == "fer2013":
        return {
            "dataset_name": "FER2013",
            "protocol": "FER2013_LOCKED_v1.0",
            "image_root": (
                base / "FER_locked" / "FER2013"
            ),
            "test_manifest": (
                audits
                / "fer2013"
                / "fer2013_locked_v1_test_manifest.csv"
            ),
            "expected_test": 3589,
            "expected_train": 39126,
            "expected_val": 3589,
        }

    return {
        "dataset_name": "ExpW",
        "protocol": "ExpW_CONTROLLED_v1",
        "image_root": (
            base / "FER_locked" / "ExpW"
        ),
        "test_manifest": (
            audits
            / "expw"
            / "expw_locked_v1_test_manifest.csv"
        ),
        "expected_test": 9091,
        "expected_train": 57827,
        "expected_val": 6426,
    }


def unpack_batch(batch):
    if isinstance(batch, dict):
        return (
            batch["image"],
            batch["label"],
        )

    if isinstance(batch, (tuple, list)):
        if len(batch) < 2:
            raise RuntimeError(
                "Dataset batch has fewer than 2 fields."
            )

        return batch[0], batch[1]

    raise TypeError(
        f"Unsupported batch type: {type(batch)}"
    )


def get_logits(model_output):
    if isinstance(
        model_output,
        (tuple, list),
    ):
        return model_output[0]

    return model_output


def main():
    args = parse_args()
    set_seed(args.seed)

    prepare_pretrained_contract()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    spec = build_spec(args)

    checkpoint_path = Path(
        args.checkpoint
    ).resolve()

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: "
            f"{checkpoint_path}"
        )

    output_dir = Path(
        args.output_dir
    ).resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        ),
    ])

    test_dataset = ControlledManifestDataset(
        manifest=spec["test_manifest"],
        image_root=spec["image_root"],
        transform=transform,
    )

    if (
        len(test_dataset)
        != spec["expected_test"]
    ):
        raise RuntimeError(
            "Unexpected test sample count: "
            f"{len(test_dataset)} != "
            f"{spec['expected_test']}"
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
    )

    device = torch.device("cuda:0")

    print("=" * 80)
    print("FERMam CONTROLLED HELD-OUT TEST")
    print("=" * 80)
    print(
        "Dataset:",
        spec["dataset_name"],
    )
    print(
        "Protocol:",
        spec["protocol"],
    )
    print(
        "Seed:",
        args.seed,
    )
    print(
        "CUDA_VISIBLE_DEVICES:",
        os.environ.get(
            "CUDA_VISIBLE_DEVICES"
        ),
    )
    print(
        "GPU:",
        torch.cuda.get_device_name(0),
    )
    print(
        "Held-out test samples:",
        len(test_dataset),
    )
    print(
        "Checkpoint:",
        checkpoint_path,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    if (
        checkpoint.get("dataset")
        != spec["dataset_name"]
    ):
        raise RuntimeError(
            "Checkpoint dataset mismatch: "
            f"{checkpoint.get('dataset')} "
            f"!= {spec['dataset_name']}"
        )

    if (
        checkpoint.get("protocol")
        != spec["protocol"]
    ):
        raise RuntimeError(
            "Checkpoint protocol mismatch: "
            f"{checkpoint.get('protocol')} "
            f"!= {spec['protocol']}"
        )

    if (
        checkpoint.get(
            "test_access_during_training"
        )
        is not False
    ):
        raise RuntimeError(
            "Checkpoint does not prove "
            "test_access_during_training=False."
        )

    if (
        checkpoint.get(
            "debug_limited_batches",
            False,
        )
    ):
        raise RuntimeError(
            "Refusing to evaluate a "
            "debug/smoke checkpoint."
        )

    if (
        checkpoint.get("classes")
        != CLASS_NAMES
    ):
        raise RuntimeError(
            "Checkpoint class-order mismatch."
        )

    if (
        checkpoint.get("class_to_idx")
        != CLASS_TO_IDX
    ):
        raise RuntimeError(
            "Checkpoint class_to_idx mismatch."
        )

    if (
        int(
            checkpoint.get(
                "training_samples",
                -1,
            )
        )
        != spec["expected_train"]
    ):
        raise RuntimeError(
            "Checkpoint training-sample "
            "count mismatch."
        )

    if (
        int(
            checkpoint.get(
                "validation_samples",
                -1,
            )
        )
        != spec["expected_val"]
    ):
        raise RuntimeError(
            "Checkpoint validation-sample "
            "count mismatch."
        )

    checkpoint_seed = int(
        checkpoint.get("seed", -1)
    )

    if checkpoint_seed != args.seed:
        raise RuntimeError(
            "Checkpoint seed mismatch: "
            f"{checkpoint_seed} "
            f"!= {args.seed}"
        )

    model = pyramid_trans_expr(
        img_size=224,
        num_classes=7,
        type=args.modeltype,
    ).to(device)

    state_dict = checkpoint.get(
        "model_state_dict"
    )

    if state_dict is None:
        raise RuntimeError(
            "Checkpoint has no "
            "model_state_dict."
        )

    load_result = model.load_state_dict(
        state_dict,
        strict=True,
    )

    print(
        "Checkpoint load:",
        load_result,
    )

    criterion = nn.CrossEntropyLoss()

    probabilities_all = []
    targets_all = []

    paths_all = []
    relative_paths_all = []
    split_ids_all = []
    sample_indices_all = []

    total_loss = 0.0
    total_samples = 0

    start_time = time.time()

    model.eval()

    dataset_cursor = 0

    with torch.no_grad():
        for batch in test_loader:
            images, targets = unpack_batch(
                batch
            )

            images = images.to(
                device,
                non_blocking=True,
            )
            targets = targets.to(
                device,
                non_blocking=True,
            )

            logits = get_logits(
                model(images)
            )

            loss = criterion(
                logits,
                targets,
            )

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            batch_size = targets.size(0)

            total_loss += (
                loss.item()
                * batch_size
            )
            total_samples += batch_size

            probabilities_all.append(
                probabilities.cpu().numpy()
            )

            targets_all.append(
                targets.cpu().numpy()
            )

            batch_samples = (
                test_dataset.samples[
                    dataset_cursor:
                    dataset_cursor
                    + batch_size
                ]
            )

            if (
                len(batch_samples)
                != batch_size
            ):
                raise RuntimeError(
                    "Dataset metadata cursor "
                    "mismatch."
                )

            for local_idx, sample in enumerate(
                batch_samples
            ):
                paths_all.append(
                    sample["path"]
                )
                relative_paths_all.append(
                    sample["relative_path"]
                )
                split_ids_all.append(
                    sample["split_id"]
                )
                sample_indices_all.append(
                    dataset_cursor
                    + local_idx
                )

            dataset_cursor += batch_size

    if (
        total_samples
        != spec["expected_test"]
    ):
        raise RuntimeError(
            "Held-out evaluation produced "
            f"{total_samples} samples, "
            f"expected "
            f"{spec['expected_test']}."
        )

    if (
        dataset_cursor
        != spec["expected_test"]
    ):
        raise RuntimeError(
            "Metadata cursor did not cover "
            "the entire test dataset."
        )

    probabilities = np.concatenate(
        probabilities_all,
        axis=0,
    )

    targets = np.concatenate(
        targets_all,
        axis=0,
    )

    saved_metrics = save_fer_evaluation(
        output_dir=output_dir,
        y_true=targets,
        probabilities=probabilities,
        class_names=CLASS_NAMES,
        paths=paths_all,
        relative_paths=relative_paths_all,
        sample_indices=sample_indices_all,
    )

    predictions = probabilities.argmax(
        axis=1
    )

    confidence = probabilities.max(
        axis=1
    )

    id_map_path = (
        output_dir
        / "sample_ids.csv"
    )

    with id_map_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)

        writer.writerow([
            "sample_index",
            "split_id",
            "relative_path",
            "path",
            "ground_truth",
            "prediction",
            "confidence",
        ])

        for idx in range(total_samples):
            writer.writerow([
                sample_indices_all[idx],
                split_ids_all[idx],
                relative_paths_all[idx],
                paths_all[idx],
                int(targets[idx]),
                int(predictions[idx]),
                float(confidence[idx]),
            ])

    saved_metrics["loss"] = (
        total_loss / total_samples
    )
    saved_metrics[
        "duration_seconds"
    ] = (
        time.time() - start_time
    )
    saved_metrics["checkpoint"] = str(
        checkpoint_path
    )
    saved_metrics[
        "checkpoint_epoch"
    ] = int(
        checkpoint["epoch"]
    )
    saved_metrics["seed"] = args.seed
    saved_metrics["model"] = "FERMam"
    saved_metrics["dataset"] = (
        spec["dataset_name"]
    )
    saved_metrics["protocol"] = (
        spec["protocol"]
    )
    saved_metrics[
        "evaluation_scope"
    ] = (
        "heldout_test_once_after_training"
    )
    saved_metrics[
        "training_samples"
    ] = spec["expected_train"]
    saved_metrics[
        "validation_samples"
    ] = spec["expected_val"]
    saved_metrics[
        "test_samples"
    ] = spec["expected_test"]
    saved_metrics[
        "test_access_during_training"
    ] = False
    saved_metrics[
        "class_to_idx"
    ] = CLASS_TO_IDX

    metrics_path = (
        output_dir
        / "metrics.json"
    )

    metrics_path.write_text(
        json.dumps(
            saved_metrics,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 80)
    print("FINAL FERMam CONTROLLED RESULT")
    print("=" * 80)

    for key in [
        "num_samples",
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "balanced_accuracy",
        "nll",
        "brier_score",
        "ece",
        "adaptive_ece",
    ]:
        print(
            f"{key:24s}: "
            f"{saved_metrics[key]}"
        )

    print(
        f"{'checkpoint_epoch':24s}: "
        f"{saved_metrics['checkpoint_epoch']}"
    )
    print(
        f"{'test_access_training':24s}: "
        "False"
    )
    print(
        "Saved:",
        metrics_path,
    )


if __name__ == "__main__":
    main()
