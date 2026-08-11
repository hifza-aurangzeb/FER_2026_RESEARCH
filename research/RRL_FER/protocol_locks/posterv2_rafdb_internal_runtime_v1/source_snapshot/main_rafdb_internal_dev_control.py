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
from torch.utils.data import DataLoader, Dataset

from datasets.rafdb_manifest import (
    RAFDB_CLASS_NAMES,
    RAFDBManifestDataset,
)
from evaluation.fer_metrics import (
    compute_fer_metrics,
    save_fer_evaluation,
)
from data_preprocessing.sam import SAM
from models.PosterV2_7cls import pyramid_trans_expr2

def _load_indices_file(path_value):
    path = Path(path_value).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(
            f"Index file does not exist: {path}"
        )

    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    if isinstance(payload, list):
        values = payload
    elif isinstance(payload, dict):
        lists = [
            value
            for value in payload.values()
            if isinstance(value, list)
        ]

        if len(lists) != 1:
            raise ValueError(
                "Index JSON dictionary must contain "
                "exactly one list."
            )

        values = lists[0]
    else:
        raise TypeError(
            "Index JSON must be a list or a dictionary "
            "containing exactly one list."
        )

    indices = [int(value) for value in values]

    if not indices:
        raise ValueError(
            f"Index file is empty: {path}"
        )

    if len(indices) != len(set(indices)):
        raise ValueError(
            f"Duplicate indices detected: {path}"
        )

    if min(indices) < 0:
        raise ValueError(
            f"Negative index detected: {path}"
        )

    return indices


class IndexedDatasetView(Dataset):
    """Index-preserving view of an official RAF-DB dataset."""

    def __init__(
        self,
        base_dataset,
        indices,
    ):
        super().__init__()

        self.base_dataset = base_dataset
        self.indices = tuple(
            int(index)
            for index in indices
        )

        if not self.indices:
            raise ValueError(
                "Indexed dataset view cannot be empty."
            )

        if min(self.indices) < 0:
            raise ValueError(
                "Dataset indices must be non-negative."
            )

        if max(self.indices) >= len(base_dataset):
            raise IndexError(
                "Dataset index exceeds base-dataset "
                "length."
            )

        if len(self.indices) != len(
            set(self.indices)
        ):
            raise ValueError(
                "Dataset indices contain duplicates."
            )

        if hasattr(
            base_dataset,
            "get_labels",
        ):
            full_targets = list(
                base_dataset.get_labels()
            )
        elif hasattr(
            base_dataset,
            "targets",
        ):
            full_targets = list(
                base_dataset.targets
            )
        else:
            full_targets = [
                int(
                    base_dataset[index]["label"]
                )
                for index in range(
                    len(base_dataset)
                )
            ]

        self.targets = [
            int(full_targets[index])
            for index in self.indices
        ]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.base_dataset[
            self.indices[index]
        ]

    def get_labels(self):
        return list(self.targets)

    def __getattr__(self, name):
        base_dataset = object.__getattribute__(
            self,
            "base_dataset",
        )

        return getattr(
            base_dataset,
            name,
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="POSTER V2 RAF-DB locked benchmark"
    )

    parser.add_argument(
        "--manifest-root",
        type=str,
        default="/home/hifza/Datasets/FER_locked/RAFDB/protocol_benchmark_v1",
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
        default="results/posterv2_rafdb_seed42",
    )

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=144)
    parser.add_argument("--workers", type=int, default=4)

    parser.add_argument("--lr", type=float, default=3.5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--scheduler-gamma", type=float, default=0.98)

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
        "--max-test-batches",
        type=int,
        default=None,
        help="Debugging only. Limit test batches.",
    )

    parser.add_argument(
        "--train-indices-file",
        type=str,
        required=True,
        help=(
            "JSON indices selecting the RAF-DB "
            "development subtrain from the official "
            "training manifest."
        ),
    )
    parser.add_argument(
        "--evaluation-indices-file",
        type=str,
        required=True,
        help=(
            "JSON indices selecting internal "
            "validation samples from the official "
            "training manifest."
        ),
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
            p=0.5,
            scale=(0.02, 0.10),
        ),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return train_transform, test_transform


def build_dataloaders(args):
    manifest_root = Path(args.manifest_root)

    train_transform, test_transform = build_transforms()

    train_dataset = RAFDBManifestDataset(
        manifest_csv=manifest_root / "train.csv",
        image_root=args.image_root,
        transform=train_transform,
        validate_paths=False,
    )

    internal_validation_base_dataset = RAFDBManifestDataset(manifest_csv=manifest_root / 'train.csv', image_root=args.image_root, transform=test_transform, validate_paths=False)
    train_indices = _load_indices_file(
        args.train_indices_file
    )
    internal_validation_indices = _load_indices_file(
        args.evaluation_indices_file
    )
    train_dataset = IndexedDatasetView(
        train_dataset,
        train_indices,
    )
    test_dataset = IndexedDatasetView(
        internal_validation_base_dataset,
        internal_validation_indices,
    )


    if len(train_dataset) != 10429:
        raise RuntimeError(
            f"Unexpected RAF-DB training size: "
            f"{len(train_dataset)}"
        )

    if len(test_dataset) != 1842:
        raise RuntimeError(
            f"Unexpected RAF-DB test size: "
            f"{len(test_dataset)}"
        )

    generator = torch.Generator()
    generator.manual_seed(args.seed)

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
        shuffle=True,
        drop_last=False,
        **common_loader_args,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        **common_loader_args,
    )

    return (
        train_dataset,
        test_dataset,
        train_loader,
        test_loader,
    )


def build_model(device: torch.device):
    model = pyramid_trans_expr2(
        img_size=224,
        num_classes=7,
    )

    model = model.to(device)

    return model


def build_optimizer(model, args):
    optimizer = SAM(
        model.parameters(),
        torch.optim.Adam,
        lr=args.lr,
        rho=0.05,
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

    test_start = time.time()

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
            "Test processed zero samples."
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
        class_names=RAFDB_CLASS_NAMES,
    )

    metrics["loss"] = (
        total_loss / total_samples
    )
    metrics["duration_seconds"] = (
        time.time() - test_start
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
    test_metrics,
):
    return {
        "epoch": epoch,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_accuracy": best_accuracy,
        "best_macro_f1": best_macro_f1,
        "epochs_no_improve": epochs_no_improve,
        "test_metrics": test_metrics,
        "seed": args.seed,
        "arguments": vars(args),
        "class_names": list(
            RAFDB_CLASS_NAMES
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
    max_test_batches=None,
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
        max_batches=max_test_batches,
    )

    saved_metrics = save_fer_evaluation(
        output_dir=evaluation_dir,
        y_true=outputs["targets"],
        probabilities=outputs["probabilities"],
        class_names=RAFDB_CLASS_NAMES,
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
    print("POSTER V2 RAF-DB LOCKED BENCHMARK")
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
        test_dataset,
        train_loader,
        test_loader,
    ) = build_dataloaders(args)

    print("Train samples:", len(train_dataset))
    print("Internal-validation samples:", len(test_dataset))
    print(
        "Class order:",
        RAFDB_CLASS_NAMES,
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
            loader=test_loader,
            criterion=criterion,
            device=device,
            checkpoint_path=Path(
                args.evaluate
            ),
            evaluation_dir=(
                evaluation_root
                / "manual_evaluation"
            ),
            max_test_batches=(
                args.max_test_batches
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

        test_metrics, _ = validate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            max_batches=args.max_test_batches,
        )

        scheduler.step()

        accuracy_improved = (
            test_metrics["accuracy"]
            > best_accuracy
        )

        macro_f1_improved = (
            test_metrics["macro_f1"]
            > best_macro_f1
        )

        if accuracy_improved:
            best_accuracy = (
                test_metrics["accuracy"]
            )
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if macro_f1_improved:
            best_macro_f1 = (
                test_metrics["macro_f1"]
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
            "test_loss": (
                test_metrics["loss"]
            ),
            "test_accuracy": (
                test_metrics["accuracy"]
            ),
            "test_macro_f1": (
                test_metrics["macro_f1"]
            ),
            "test_weighted_f1": (
                test_metrics["weighted_f1"]
            ),
            "test_balanced_accuracy": (
                test_metrics[
                    "balanced_accuracy"
                ]
            ),
            "test_nll": (
                test_metrics["nll"]
            ),
            "test_brier_score": (
                test_metrics[
                    "brier_score"
                ]
            ),
            "test_ece": (
                test_metrics["ece"]
            ),
            "test_adaptive_ece": (
                test_metrics[
                    "adaptive_ece"
                ]
            ),
            "test_mean_confidence": (
                test_metrics[
                    "mean_confidence"
                ]
            ),
            "test_mean_entropy": (
                test_metrics[
                    "mean_entropy"
                ]
            ),
            "test_duration_seconds": (
                test_metrics[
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
            test_metrics=test_metrics,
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
            f"Internal-validation loss: "
            f"{test_metrics['loss']:.5f}"
        )
        print(
            f"Internal-validation accuracy: "
            f"{test_metrics['accuracy'] * 100:.3f}%"
        )
        print(
            f"Internal-validation Macro F1: "
            f"{test_metrics['macro_f1'] * 100:.3f}%"
        )
        print(
            f"Internal-validation balanced accuracy: "
            f"{test_metrics['balanced_accuracy'] * 100:.3f}%"
        )
        print(
            f"Internal-validation ECE: "
            f"{test_metrics['ece']:.5f}"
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
                loader=test_loader,
                criterion=criterion,
                device=device,
                checkpoint_path=(
                    best_accuracy_path
                ),
                evaluation_dir=(
                    evaluation_root
                    / "best_accuracy"
                ),
                max_test_batches=(
                    args.max_test_batches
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
                loader=test_loader,
                criterion=criterion,
                device=device,
                checkpoint_path=(
                    best_macro_f1_path
                ),
                evaluation_dir=(
                    evaluation_root
                    / "best_macro_f1"
                ),
                max_test_batches=(
                    args.max_test_batches
                ),
            )
        )

        print(
            "Best-Macro-F1 checkpoint:",
            f"{macro_metrics['macro_f1'] * 100:.3f}%",
        )

    print(
        "\nPOSTER V2 AFFECTNET-7 "
        "RUN COMPLETED"
    )


if __name__ == "__main__":
    main()
