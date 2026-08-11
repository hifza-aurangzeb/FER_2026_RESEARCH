#!/usr/bin/env python3

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets.rafdb_manifest import RAFDBManifestDataset

from main_rafdb_official_code_full_eval import (
    set_seed,
    seed_worker,
    build_transforms,
    build_model,
    build_optimizer,
    train_one_epoch,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "POSTER++ RAF-DB strict fixed-horizon training. "
            "Official test is NEVER loaded by this script."
        )
    )

    parser.add_argument(
        "--manifest-root",
        type=str,
        default=(
            "/home/hifza/Datasets/FER_locked/"
            "RAFDB/protocol_benchmark_v1"
        ),
    )

    parser.add_argument(
        "--image-root",
        type=str,
        default=(
            "/home/hifza/Datasets/FER_locked/"
            "RAFDB/DATASET"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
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
        "--lr",
        type=float,
        default=3.5e-5,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--scheduler-gamma",
        type=float,
        default=0.98,
    )

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--print-freq",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Smoke testing only.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Strict final protocol is fixed at 200 epochs.
    if (
        args.max_train_batches is None
        and args.epochs != 200
    ):
        raise RuntimeError(
            "Final RAF protocol is frozen at exactly 200 epochs."
        )

    set_seed(args.seed)

    output_dir = Path(args.output_dir).resolve()

    if output_dir.exists():
        raise RuntimeError(
            "Output directory already exists; refusing to overwrite:\n"
            f"{output_dir}"
        )

    checkpoint_dir = output_dir / "checkpoints"

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    (output_dir / "run_config.json").write_text(
        json.dumps(
            vars(args),
            indent=2,
        )
    )

    (output_dir / "command.txt").write_text(
        " ".join(sys.argv) + "\n"
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 90)
    print("POSTER++ RAF-DB STRICT FIXED-200 TRAINING")
    print("=" * 90)
    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    print("Seed:", args.seed)
    print("Epochs:", args.epochs)
    print("Output:", output_dir)

    # IMPORTANT:
    # Only train.csv is ever constructed in this script.
    manifest_root = Path(args.manifest_root)

    train_transform, _ = build_transforms()

    train_dataset = RAFDBManifestDataset(
        manifest_csv=(
            manifest_root / "train.csv"
        ),
        image_root=args.image_root,
        transform=train_transform,
        validate_paths=False,
    )

    if len(train_dataset) != 12271:
        raise RuntimeError(
            "Expected exactly 12,271 RAF-DB "
            f"training samples, found {len(train_dataset)}."
        )

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    loader_args = {
        "dataset": train_dataset,
        "batch_size": args.batch_size,
        "shuffle": True,
        "drop_last": False,
        "num_workers": args.workers,
        "pin_memory": True,
        "worker_init_fn": seed_worker,
        "generator": generator,
    }

    if args.workers > 0:
        loader_args["persistent_workers"] = True

    train_loader = DataLoader(
        **loader_args
    )

    print("Training samples:", len(train_dataset))
    print(
        "OFFICIAL TEST ACCESS DURING TRAINING: NONE"
    )

    model = build_model(device)

    criterion = nn.CrossEntropyLoss()

    optimizer, scheduler = build_optimizer(
        model,
        args,
    )

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"Total parameters: {total_parameters:,}"
    )

    history = []

    overall_start = time.time()

    for epoch in range(
        1,
        args.epochs + 1,
    ):
        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        print()
        print("=" * 90)
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d}"
        )
        print("=" * 90)

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            print_freq=args.print_freq,
            max_batches=args.max_train_batches,
        )

        scheduler.step()

        row = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_loss": (
                train_metrics["loss"]
            ),
            "train_accuracy": (
                train_metrics["accuracy"]
            ),
            "train_samples": (
                train_metrics["samples"]
            ),
            "train_duration_seconds": (
                train_metrics[
                    "duration_seconds"
                ]
            ),
        }

        history.append(row)

        pd.DataFrame(history).to_csv(
            output_dir / "epoch_metrics.csv",
            index=False,
        )

        print(
            f"Train loss: "
            f"{train_metrics['loss']:.6f}"
        )

        print(
            f"Train accuracy: "
            f"{train_metrics['accuracy'] * 100:.3f}%"
        )

    final_checkpoint = {
        "epoch": args.epochs,
        "state_dict": model.state_dict(),
        "seed": args.seed,
        "arguments": vars(args),
        "protocol": (
            "RAFDB_STRICT_FIXED200_FULLTRAIN_TEST_ONCE"
        ),
        "official_test_access_during_training": False,
    }

    checkpoint_path = (
        checkpoint_dir
        / "final_epoch200.pth"
    )

    torch.save(
        final_checkpoint,
        checkpoint_path,
    )

    elapsed = time.time() - overall_start

    completion = {
        "seed": args.seed,
        "epochs_completed": args.epochs,
        "training_samples": len(train_dataset),
        "checkpoint": str(checkpoint_path),
        "official_test_access_during_training": False,
        "training_duration_seconds": elapsed,
    }

    (
        output_dir
        / "training_summary.json"
    ).write_text(
        json.dumps(
            completion,
            indent=2,
        )
    )

    (
        output_dir
        / "TRAINING_COMPLETED"
    ).touch()

    print()
    print("=" * 90)
    print("STRICT RAF TRAINING COMPLETED")
    print("=" * 90)
    print("Seed:", args.seed)
    print("Checkpoint:", checkpoint_path)
    print(
        "Official test was NOT accessed."
    )


if __name__ == "__main__":
    main()
