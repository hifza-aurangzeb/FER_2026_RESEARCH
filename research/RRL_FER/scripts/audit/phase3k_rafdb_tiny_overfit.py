"""Balanced RAF-DB tiny-subset memorization diagnostic."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from typing import Dict, List

from rrlfer.data.locked_manifest import (
    get_locked_protocol_split,
    load_locked_manifest_records,
)
from rrlfer.training.experiment import (
    RRLExperimentConfig,
    run_training,
)


PROJECT = Path("/home/hifza/RRL_FER")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--required-accuracy",
        type=float,
        default=0.95,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            PROJECT
            / "audits"
            / "phase3"
            / "phase3k_rafdb_tiny_overfit"
        ),
    )

    arguments = parser.parse_args()

    if arguments.samples_per_class <= 0:
        raise ValueError(
            "--samples-per-class must be positive."
        )

    if arguments.epochs <= 0:
        raise ValueError(
            "--epochs must be positive."
        )

    if arguments.lr <= 0.0:
        raise ValueError(
            "--lr must be positive."
        )

    if not 0.0 <= arguments.required_accuracy <= 1.0:
        raise ValueError(
            "--required-accuracy must lie in [0, 1]."
        )

    return arguments


def select_balanced_indices(
    *,
    records,
    samples_per_class: int,
    seed: int,
    num_classes: int = 7,
) -> List[int]:
    indices_by_class: Dict[int, List[int]] = (
        defaultdict(list)
    )

    for index, record in enumerate(records):
        indices_by_class[
            int(record.label)
        ].append(index)

    random_generator = random.Random(seed)
    selected: List[int] = []

    for label in range(num_classes):
        candidates = list(
            indices_by_class[label]
        )

        if len(candidates) < samples_per_class:
            raise RuntimeError(
                f"RAF-DB class {label} has only "
                f"{len(candidates)} samples."
            )

        random_generator.shuffle(candidates)

        selected.extend(
            candidates[:samples_per_class]
        )

    random_generator.shuffle(selected)

    selected_histogram = defaultdict(int)

    for index in selected:
        selected_histogram[
            int(records[index].label)
        ] += 1

    expected = {
        label: samples_per_class
        for label in range(num_classes)
    }

    if dict(
        sorted(selected_histogram.items())
    ) != expected:
        raise AssertionError(
            "Balanced selection failed: "
            f"{dict(selected_histogram)}"
        )

    return selected


def main() -> None:
    arguments = parse_arguments()

    specification = get_locked_protocol_split(
        "rafdb",
        "train",
    )

    records = load_locked_manifest_records(
        specification
    )

    selected = select_balanced_indices(
        records=records,
        samples_per_class=(
            arguments.samples_per_class
        ),
        seed=arguments.seed,
        num_classes=7,
    )

    selected_tuple = tuple(selected)

    arguments.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    selection_report = {
        "dataset": "rafdb",
        "split": "train",
        "seed": arguments.seed,
        "samples_per_class": (
            arguments.samples_per_class
        ),
        "indices": selected,
        "samples": [
            {
                "index": index,
                "sample_id": (
                    records[index].sample_id
                ),
                "label": int(
                    records[index].label
                ),
                "image_path": str(
                    records[index].image_path
                ),
            }
            for index in selected
        ],
    }

    selection_path = (
        arguments.output_dir
        / "selection.json"
    )

    selection_path.write_text(
        json.dumps(
            selection_report,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    config = RRLExperimentConfig(
        dataset="rafdb",
        output_dir=arguments.output_dir,
        seed=arguments.seed,
        device=arguments.device,
        epochs=arguments.epochs,
        patience=arguments.epochs,
        batch_size=len(selected),
        workers=0,
        learning_rate=arguments.lr,
        weight_decay=0.0,
        sam_rho=0.05,
        scheduler_gamma=0.98,
        ema_decay=0.99,
        lambda_availability=1.0,
        lambda_stability=1.0,
        lambda_usefulness=1.0,
        max_train_batches=None,
        max_evaluation_batches=None,
        log_interval=1,
        resume=arguments.resume,
        evaluation_split_override="train",
        train_indices=selected_tuple,
        evaluation_indices=selected_tuple,
        deterministic=True,
    )

    summary = run_training(config)

    best_accuracy = float(
        summary["best_accuracy"]
    )

    passed = (
        best_accuracy
        >= arguments.required_accuracy
    )

    result = {
        "status": (
            "PASS" if passed else "FAIL"
        ),
        "best_accuracy": best_accuracy,
        "required_accuracy": (
            arguments.required_accuracy
        ),
        "selection_path": str(
            selection_path
        ),
        "training_summary": summary,
    }

    result_path = (
        arguments.output_dir
        / "tiny_overfit_result.json"
    )

    result_path.write_text(
        json.dumps(
            result,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 88)
    print(
        "Tiny-overfit best accuracy: "
        f"{best_accuracy:.6f}"
    )
    print(
        "Required accuracy: "
        f"{arguments.required_accuracy:.6f}"
    )
    print(
        f"FINAL STATUS: {result['status']}"
    )
    print(f"Result: {result_path}")

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
