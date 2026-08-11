import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchsampler import ImbalancedDatasetSampler

from data_preprocessing.sam import SAM
from datasets.affectnet8_manifest import (
    AFFECTNET8_CLASS_NAMES,
    AffectNet8ManifestDataset,
)
from evaluation.fer_metrics import (
    compute_fer_metrics,
    save_fer_evaluation,
)
from models.PosterV2_8cls import pyramid_trans_expr2


def parse_args():
    parser = argparse.ArgumentParser(
        description="POSTER V2 AffectNet-8 locked baseline"
    )

    parser.add_argument(
        "--manifest-root",
        type=str,
        default="/home/hifza/Datasets/FER_locked/AffectNet",
    )
    parser.add_argument(
        "--image-root",
        type=str,
        default=(
            "/home/hifza/Datasets/FER_RAW/"
            "AffectNet_raw/Manually_Annotated_Images"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/posterv2_affectnet8_seed42",
    )

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=144)
    parser.add_argument("--workers", type=int, default=4)

    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--scheduler-gamma", type=float, default=0.98)
    parser.add_argument("--sam-rho", type=float, default=0.05)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print-freq", type=int, default=100)

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume full training checkpoint.",
    )
    parser.add_argument(
        "--evaluate",
        type=str,
        default=None,
        help="Evaluate a checkpoint without training.",
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Debugging only. Limit training batches.",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=None,
        help="Debugging only. Limit validation batches.",
    )

    return parser.parse_args()


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        transforms.RandomErasing(
            p=1.0,
            scale=(0.05, 0.05),
        ),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return train_transform, val_transform


def build_dataloaders(args):
    manifest_root = Path(args.manifest_root)

    train_transform, val_transform = build_transforms()

    train_dataset = AffectNet8ManifestDataset(
        manifest_csv=manifest_root / "train_8class.csv",
        image_root=args.image_root,
        transform=train_transform,
        validate_paths=False,
    )

    val_dataset = AffectNet8ManifestDataset(
        manifest_csv=manifest_root / "val_8class.csv",
        image_root=args.image_root,
        transform=val_transform,
        validate_paths=False,
    )

    if len(train_dataset) != 279470:
        raise RuntimeError(
            f"Unexpected training size: {len(train_dataset)}"
        )

    if len(val_dataset) != 3993:
        raise RuntimeError(
            f"Unexpected validation size: {len(val_dataset)}"
        )

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_sampler = ImbalancedDatasetSampler(
        train_dataset
    )

    common_loader_args = {
        "num_workers": args.workers,
        "pin_memory": True,
        "worker_init_fn": seed_worker,
        "generator": generator,
    }

    if args.workers > 0:
        common_loader_args["persistent_workers"] = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=False,
        drop_last=False,
        **common_loader_args,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        **common_loader_args,
    )

    return (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
    )


def build_model(device: torch.device):
    model = pyramid_trans_expr2(
        img_size=224,
        num_classes=8,
    )

    model = model.to(device)

    return model


def build_optimizer(model, args):
    base_optimizer = torch.optim.Adam

    optimizer = SAM(
        model.parameters(),
        base_optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        rho=args.sam_rho,
        adaptive=False,
    )

    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer.base_optimizer,
        gamma=args.scheduler_gamma,
    )

    return optimizer, scheduler


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    epoch,
    print_freq,
    max_batches=None,
):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    epoch_start = time.time()

    for batch_index, batch in enumerate(loader):
        if (
            max_batches is not None
            and batch_index >= max_batches
        ):
            break

        images = batch["image"].to(
            device,
            non_blocking=True,
        )
        targets = batch["label"].to(
            device,
            non_blocking=True,
        )

        batch_size = images.size(0)

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, targets)

        loss.backward()
        optimizer.first_step(zero_grad=True)

        perturbed_logits = model(images)
        perturbed_loss = criterion(
            perturbed_logits,
            targets,
        )

        perturbed_loss.backward()
        optimizer.second_step(zero_grad=True)

        predictions = logits.argmax(dim=1)

        total_loss += loss.item() * batch_size
        total_correct += (
            predictions == targets
        ).sum().item()
        total_samples += batch_size

        if batch_index % print_freq == 0:
            running_loss = total_loss / total_samples
            running_accuracy = (
                total_correct / total_samples
            )

            print(
                f"Epoch {epoch:03d} "
                f"Batch {batch_index:05d}/{len(loader):05d} "
                f"Loss {running_loss:.5f} "
                f"Accuracy {running_accuracy * 100:.3f}%"
            )

    duration = time.time() - epoch_start

    if total_samples == 0:
        raise RuntimeError(
            "Training processed zero samples."
        )

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "samples": total_samples,
        "duration_seconds": duration,
    }


@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    device,
    max_batches=None,
):
    model.eval()

    all_probabilities = []
    all_targets = []
    all_paths = []
    all_relative_paths = []
    all_indices = []

    total_loss = 0.0
    total_samples = 0

    validation_start = time.time()

    for batch_index, batch in enumerate(loader):
        if (
            max_batches is not None
            and batch_index >= max_batches
        ):
            break

        images = batch["image"].to(
            device,
            non_blocking=True,
        )
        targets = batch["label"].to(
            device,
            non_blocking=True,
        )

        logits = model(images)
        loss = criterion(logits, targets)

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        all_probabilities.append(
            probabilities.cpu().numpy()
        )
        all_targets.append(
            targets.cpu().numpy()
        )

        all_paths.extend(batch["path"])
        all_relative_paths.extend(
            batch["relative_path"]
        )
        all_indices.extend(
            batch["index"].cpu().numpy().tolist()
        )

    if total_samples == 0:
        raise RuntimeError(
            "Validation processed zero samples."
        )

    probabilities = np.concatenate(
        all_probabilities,
        axis=0,
    )
    targets = np.concatenate(
        all_targets,
        axis=0,
    )

    metrics = compute_fer_metrics(
        y_true=targets,
        probabilities=probabilities,
        class_names=AFFECTNET8_CLASS_NAMES,
    )

    metrics["loss"] = (
        total_loss / total_samples
    )
    metrics["duration_seconds"] = (
        time.time() - validation_start
    )

    outputs = {
        "targets": targets,
        "probabilities": probabilities,
        "paths": all_paths,
        "relative_paths": all_relative_paths,
        "indices": all_indices,
    }

    return metrics, outputs


def atomic_torch_save(state, output_path: Path):
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    torch.save(state, temporary_path)
    temporary_path.replace(output_path)


def build_checkpoint(
    epoch,
    model,
    optimizer,
    scheduler,
    args,
    best_accuracy,
    best_macro_f1,
    epochs_no_improve,
    val_metrics,
):
    return {
        "epoch": epoch,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_accuracy": best_accuracy,
        "best_macro_f1": best_macro_f1,
        "epochs_no_improve": epochs_no_improve,
        "validation_metrics": val_metrics,
        "seed": args.seed,
        "arguments": vars(args),
        "class_names": list(
            AFFECTNET8_CLASS_NAMES
        ),
    }


def load_checkpoint(
    checkpoint_path,
    model,
    device,
    optimizer=None,
    scheduler=None,
):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    if (
        optimizer is not None
        and "optimizer" in checkpoint
    ):
        optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

    if (
        scheduler is not None
        and "scheduler" in checkpoint
    ):
        scheduler.load_state_dict(
            checkpoint["scheduler"]
        )

    return checkpoint


def save_epoch_history(
    history,
    output_path: Path,
):
    dataframe = pd.DataFrame(history)
    dataframe.to_csv(
        output_path,
        index=False,
    )


def save_full_evaluation(
    model,
    loader,
    criterion,
    device,
    checkpoint_path,
    evaluation_dir,
    max_val_batches=None,
):
    checkpoint = load_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        device=device,
    )

    metrics, outputs = validate(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        max_batches=max_val_batches,
    )

    saved_metrics = save_fer_evaluation(
        output_dir=evaluation_dir,
        y_true=outputs["targets"],
        probabilities=outputs["probabilities"],
        class_names=AFFECTNET8_CLASS_NAMES,
        paths=outputs["paths"],
        relative_paths=outputs[
            "relative_paths"
        ],
        sample_indices=outputs["indices"],
    )

    saved_metrics["loss"] = metrics["loss"]
    saved_metrics["duration_seconds"] = (
        metrics["duration_seconds"]
    )
    saved_metrics["checkpoint"] = str(
        checkpoint_path
    )
    saved_metrics["checkpoint_epoch"] = int(
        checkpoint["epoch"]
    )

    with open(
        Path(evaluation_dir) / "metrics.json",
        "w",
    ) as file:
        json.dump(
            saved_metrics,
            file,
            indent=2,
        )

    return saved_metrics


def main():
    args = parse_args()

    set_seed(args.seed)

    output_dir = Path(
        args.output_dir
    ).resolve()

    checkpoint_dir = (
        output_dir / "checkpoints"
    )
    evaluation_root = (
        output_dir / "evaluation"
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    evaluation_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_dir / "run_config.json",
        "w",
    ) as file:
        json.dump(
            vars(args),
            file,
            indent=2,
        )

    with open(
        output_dir / "command.txt",
        "w",
    ) as file:
        file.write(
            " ".join(sys.argv) + "\n"
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 72)
    print("POSTER V2 AFFECTNET-8 LOCKED BASELINE")
    print("=" * 72)
    print("Device:", device)
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
        if device.type == "cuda"
        else "CPU",
    )
    print("Seed:", args.seed)
    print("Output:", output_dir)

    (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
    ) = build_dataloaders(args)

    print("Train samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print(
        "Class order:",
        AFFECTNET8_CLASS_NAMES,
    )

    model = build_model(device)
    criterion = nn.CrossEntropyLoss()

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(
        f"Total parameters: "
        f"{total_parameters:,}"
    )
    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    if args.evaluate is not None:
        metrics = save_full_evaluation(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            checkpoint_path=Path(
                args.evaluate
            ),
            evaluation_dir=(
                evaluation_root
                / "manual_evaluation"
            ),
            max_val_batches=(
                args.max_val_batches
            ),
        )

        print(json.dumps(metrics, indent=2))
        return

    optimizer, scheduler = build_optimizer(
        model,
        args,
    )

    start_epoch = 1
    best_accuracy = -1.0
    best_macro_f1 = -1.0
    epochs_no_improve = 0
    history = []

    if args.resume is not None:
        checkpoint = load_checkpoint(
            checkpoint_path=args.resume,
            model=model,
            device=device,
            optimizer=optimizer,
            scheduler=scheduler,
        )

        start_epoch = (
            int(checkpoint["epoch"]) + 1
        )
        best_accuracy = float(
            checkpoint.get(
                "best_accuracy",
                -1.0,
            )
        )
        best_macro_f1 = float(
            checkpoint.get(
                "best_macro_f1",
                -1.0,
            )
        )
        epochs_no_improve = int(
            checkpoint.get(
                "epochs_no_improve",
                0,
            )
        )

        history_path = (
            output_dir / "epoch_metrics.csv"
        )

        if history_path.is_file():
            history = pd.read_csv(
                history_path
            ).to_dict("records")

        print(
            f"Resumed from epoch {start_epoch - 1}"
        )

    for epoch in range(
        start_epoch,
        args.epochs + 1,
    ):
        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        print("\n" + "=" * 72)
        print(
            f"Epoch {epoch}/{args.epochs}"
        )
        print(
            f"Learning rate: "
            f"{current_lr:.10g}"
        )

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

        val_metrics, _ = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            max_batches=args.max_val_batches,
        )

        scheduler.step()

        accuracy_improved = (
            val_metrics["accuracy"]
            > best_accuracy
        )

        macro_f1_improved = (
            val_metrics["macro_f1"]
            > best_macro_f1
        )

        if accuracy_improved:
            best_accuracy = (
                val_metrics["accuracy"]
            )
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if macro_f1_improved:
            best_macro_f1 = (
                val_metrics["macro_f1"]
            )

        epoch_record = {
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
            "val_loss": (
                val_metrics["loss"]
            ),
            "val_accuracy": (
                val_metrics["accuracy"]
            ),
            "val_macro_f1": (
                val_metrics["macro_f1"]
            ),
            "val_weighted_f1": (
                val_metrics["weighted_f1"]
            ),
            "val_balanced_accuracy": (
                val_metrics[
                    "balanced_accuracy"
                ]
            ),
            "val_nll": (
                val_metrics["nll"]
            ),
            "val_brier_score": (
                val_metrics[
                    "brier_score"
                ]
            ),
            "val_ece": (
                val_metrics["ece"]
            ),
            "val_adaptive_ece": (
                val_metrics[
                    "adaptive_ece"
                ]
            ),
            "val_mean_confidence": (
                val_metrics[
                    "mean_confidence"
                ]
            ),
            "val_mean_entropy": (
                val_metrics[
                    "mean_entropy"
                ]
            ),
            "val_duration_seconds": (
                val_metrics[
                    "duration_seconds"
                ]
            ),
            "best_accuracy": (
                best_accuracy
            ),
            "best_macro_f1": (
                best_macro_f1
            ),
            "epochs_no_improve": (
                epochs_no_improve
            ),
        }

        history.append(epoch_record)

        save_epoch_history(
            history=history,
            output_path=(
                output_dir
                / "epoch_metrics.csv"
            ),
        )

        checkpoint_state = build_checkpoint(
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            args=args,
            best_accuracy=best_accuracy,
            best_macro_f1=best_macro_f1,
            epochs_no_improve=(
                epochs_no_improve
            ),
            val_metrics=val_metrics,
        )

        atomic_torch_save(
            checkpoint_state,
            checkpoint_dir
            / "last_checkpoint.pth",
        )

        if accuracy_improved:
            atomic_torch_save(
                checkpoint_state,
                checkpoint_dir
                / "best_accuracy.pth",
            )

        if macro_f1_improved:
            atomic_torch_save(
                checkpoint_state,
                checkpoint_dir
                / "best_macro_f1.pth",
            )

        print(
            f"Train loss: "
            f"{train_metrics['loss']:.5f}"
        )
        print(
            f"Train accuracy: "
            f"{train_metrics['accuracy'] * 100:.3f}%"
        )
        print(
            f"Validation loss: "
            f"{val_metrics['loss']:.5f}"
        )
        print(
            f"Validation accuracy: "
            f"{val_metrics['accuracy'] * 100:.3f}%"
        )
        print(
            f"Validation Macro F1: "
            f"{val_metrics['macro_f1'] * 100:.3f}%"
        )
        print(
            f"Validation balanced accuracy: "
            f"{val_metrics['balanced_accuracy'] * 100:.3f}%"
        )
        print(
            f"Validation ECE: "
            f"{val_metrics['ece']:.5f}"
        )
        print(
            f"Best accuracy: "
            f"{best_accuracy * 100:.3f}%"
        )
        print(
            f"Best Macro F1: "
            f"{best_macro_f1 * 100:.3f}%"
        )
        print(
            f"No accuracy improvement: "
            f"{epochs_no_improve}/"
            f"{args.patience}"
        )

        if (
            epochs_no_improve
            >= args.patience
        ):
            print(
                "Early stopping activated."
            )
            break

    best_accuracy_path = (
        checkpoint_dir
        / "best_accuracy.pth"
    )
    best_macro_f1_path = (
        checkpoint_dir
        / "best_macro_f1.pth"
    )

    print("\nRunning final full evaluations...")

    if best_accuracy_path.is_file():
        accuracy_metrics = (
            save_full_evaluation(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                checkpoint_path=(
                    best_accuracy_path
                ),
                evaluation_dir=(
                    evaluation_root
                    / "best_accuracy"
                ),
                max_val_batches=(
                    args.max_val_batches
                ),
            )
        )

        print(
            "Best-accuracy checkpoint:",
            f"{accuracy_metrics['accuracy'] * 100:.3f}%",
        )

    if best_macro_f1_path.is_file():
        macro_metrics = (
            save_full_evaluation(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                checkpoint_path=(
                    best_macro_f1_path
                ),
                evaluation_dir=(
                    evaluation_root
                    / "best_macro_f1"
                ),
                max_val_batches=(
                    args.max_val_batches
                ),
            )
        )

        print(
            "Best-Macro-F1 checkpoint:",
            f"{macro_metrics['macro_f1'] * 100:.3f}%",
        )

    print(
        "\nPOSTER V2 AFFECTNET-8 "
        "POSTER V2 AFFECTNET-8 RUN COMPLETED"
    )


if __name__ == "__main__":
    main()
