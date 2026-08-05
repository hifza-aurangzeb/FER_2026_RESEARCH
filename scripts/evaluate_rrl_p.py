"""Evaluate an RRL-P student checkpoint on a locked FER split."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from rrlfer.data.loader_factory import (
    build_locked_evaluation_loader,
)
from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)
from rrlfer.training.experiment import (
    evaluate_student,
)
from rrlfer.training.recipes import (
    FROZEN_TRAINING_RECIPES,
    get_frozen_training_recipe,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(
            FROZEN_TRAINING_RECIPES
        ),
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--split",
        default=None,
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
        "--device",
        default="cuda:0",
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
    )

    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()

    recipe = get_frozen_training_recipe(
        arguments.dataset
    )

    split = arguments.split

    if split is None:
        split = (
            recipe.final_test_split
            or recipe.validation_split
        )

    device = torch.device(
        arguments.device
    )

    loader, _, _ = (
        build_locked_evaluation_loader(
            protocol_key=(
                recipe.protocol_key
            ),
            split=split,
            batch_size=(
                arguments.batch_size
            ),
            workers=arguments.workers,
            seed=arguments.seed,
            pin_memory=(
                device.type == "cuda"
            ),
        )
    )

    model, metadata = (
        build_locked_rrl_poster(
            num_classes=recipe.num_classes,
            device=device,
            crrf_enabled=True,
        )
    )

    checkpoint = torch.load(
        arguments.checkpoint,
        map_location=device,
    )

    checkpoint_dataset = str(
        checkpoint["config"]["dataset"]
    )

    if (
        checkpoint_dataset
        != recipe.protocol_key
    ):
        raise RuntimeError(
            "Checkpoint dataset mismatch: "
            f"{checkpoint_dataset}"
        )

    model.load_state_dict(
        checkpoint["student_state"],
        strict=True,
    )

    report = evaluate_student(
        student=model,
        loader=loader,
        device=device,
        num_classes=recipe.num_classes,
        max_batches=arguments.max_batches,
    )

    output = {
        "status": "PASS",
        "architecture": "RRL-P",
        "dataset": recipe.protocol_key,
        "split": split,
        "checkpoint": str(
            arguments.checkpoint
        ),
        "checkpoint_epoch": int(
            checkpoint["epoch"]
        ),
        "seed": arguments.seed,
        "model_metadata": asdict(
            metadata
        ),
        "metrics": report,
    }

    arguments.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    arguments.output.write_text(
        json.dumps(
            output,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    classification = report[
        "classification"
    ]

    print("FINAL STATUS: PASS")
    print(
        f"Accuracy: "
        f"{classification['accuracy']:.6f}"
    )
    print(
        f"Macro-F1: "
        f"{classification['macro_f1']:.6f}"
    )
    print(
        f"Weighted-F1: "
        f"{classification['weighted_f1']:.6f}"
    )
    print(f"Output: {arguments.output}")


if __name__ == "__main__":
    main()
