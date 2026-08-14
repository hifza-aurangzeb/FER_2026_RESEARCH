import warnings
warnings.filterwarnings("ignore")

import argparse
import csv
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from data_preprocessing.dataset_controlled_manifest import (
    ControlledManifestDataset,
)
from data_preprocessing.sam import SAM
from evaluation.fer_metrics import compute_fer_metrics
from models.emotion_hyp import pyramid_trans_expr
from utils import LabelSmoothingCrossEntropy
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
            "FERMam controlled training for the locked "
            "FER2013 and ExpW protocols."
        )
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=["fer2013", "expw"],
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
        "--expw-protocol-root",
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        "--batch_size",
        dest="batch_size",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--val-batch-size",
        "--val_batch_size",
        dest="val_batch_size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
    )
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--modeltype",
        default="large",
    )
    parser.add_argument(
        "--optimizer",
        choices=["adam", "adamw", "sgd"],
        default="adam",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=4e-5,
    )
    parser.add_argument(
        "--scheduler-gamma",
        type=float,
        default=0.98,
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.9,
    )

    parser.add_argument(
        "--log-every",
        type=int,
        default=100,
    )

    # Debug/smoke only. Never use for final runs.
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=None,
    )

    return parser.parse_args()


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_repo_root():
    # .../FER_2026_RESEARCH_MEHRAN/
    return Path(__file__).resolve().parents[3]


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
            "train_manifest": (
                audits
                / "fer2013"
                / "fer2013_locked_v1_train_manifest.csv"
            ),
            "val_manifest": (
                audits
                / "fer2013"
                / "fer2013_locked_v1_val_manifest.csv"
            ),
            "train_ids": None,
            "val_ids": None,
            "expected_train": 39126,
            "expected_val": 3589,
        }

    if args.expw_protocol_root:
        protocol_root = Path(
            args.expw_protocol_root
        )
    else:
        protocol_root = (
            get_repo_root()
            / "shared"
            / "protocols"
            / "expw_controlled_v1"
        )

    if not protocol_root.is_dir():
        raise FileNotFoundError(
            f"ExpW protocol root not found: "
            f"{protocol_root}"
        )

    manifest = (
        audits
        / "expw"
        / "expw_locked_v1_train_manifest.csv"
    )

    return {
        "dataset_name": "ExpW",
        "protocol": "ExpW_CONTROLLED_v1",
        "image_root": (
            base / "FER_locked" / "ExpW"
        ),
        "train_manifest": manifest,
        "val_manifest": manifest,
        "train_ids": (
            protocol_root / "train_ids.txt"
        ),
        "val_ids": (
            protocol_root / "val_ids.txt"
        ),
        "expected_train": 57827,
        "expected_val": 6426,
    }


def build_transforms():
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        ),
        transforms.RandomErasing(
            scale=(0.02, 0.10),
        ),
    ])

    val_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        ),
    ])

    return train_transform, val_transform


def build_optimizer(args, model):
    if args.optimizer == "adam":
        base_optimizer = torch.optim.Adam
        kwargs = {}

    elif args.optimizer == "adamw":
        base_optimizer = torch.optim.AdamW
        kwargs = {}

    else:
        base_optimizer = torch.optim.SGD
        kwargs = {
            "momentum": args.momentum,
        }

    return SAM(
        model.parameters(),
        base_optimizer,
        lr=args.lr,
        rho=0.05,
        adaptive=False,
        **kwargs,
    )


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


def atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp = Path(str(path) + ".tmp")

    torch.save(
        payload,
        tmp,
    )

    tmp.replace(path)


def save_history(path, rows):
    if not rows:
        return

    with Path(path).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def evaluate_validation(
    model,
    loader,
    criterion,
    device,
    max_batches=None,
):
    model.eval()

    probabilities_all = []
    targets_all = []

    total_loss = 0.0
    total_samples = 0

    for batch_idx, batch in enumerate(loader):
        if (
            max_batches is not None
            and batch_idx >= max_batches
        ):
            break

        images, targets = unpack_batch(batch)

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

        n = targets.size(0)

        total_loss += (
            loss.item() * n
        )
        total_samples += n

        probabilities_all.append(
            probabilities.cpu().numpy()
        )
        targets_all.append(
            targets.cpu().numpy()
        )

    if total_samples == 0:
        raise RuntimeError(
            "Validation processed zero samples."
        )

    probabilities = np.concatenate(
        probabilities_all,
        axis=0,
    )

    targets = np.concatenate(
        targets_all,
        axis=0,
    )

    metrics = compute_fer_metrics(
        y_true=targets,
        probabilities=probabilities,
        class_names=CLASS_NAMES,
    )

    metrics["loss"] = (
        total_loss / total_samples
    )

    return metrics


def main():
    args = parse_args()
    set_seed(args.seed)

    pretrained_artifacts = prepare_pretrained_contract()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    spec = build_spec(args)

    output_dir = Path(
        args.output_dir
    ).resolve()

    checkpoint_dir = (
        output_dir / "checkpoints"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        train_transform,
        val_transform,
    ) = build_transforms()

    train_dataset = ControlledManifestDataset(
        manifest=spec["train_manifest"],
        image_root=spec["image_root"],
        transform=train_transform,
        allowed_ids_file=spec["train_ids"],
    )

    val_dataset = ControlledManifestDataset(
        manifest=spec["val_manifest"],
        image_root=spec["image_root"],
        transform=val_transform,
        allowed_ids_file=spec["val_ids"],
    )

    if (
        len(train_dataset)
        != spec["expected_train"]
    ):
        raise RuntimeError(
            "Unexpected train sample count: "
            f"{len(train_dataset)} != "
            f"{spec['expected_train']}"
        )

    if (
        len(val_dataset)
        != spec["expected_val"]
    ):
        raise RuntimeError(
            "Unexpected validation sample count: "
            f"{len(val_dataset)} != "
            f"{spec['expected_val']}"
        )

    if (
        train_dataset.targets.min() < 0
        or train_dataset.targets.max() > 6
    ):
        raise RuntimeError(
            "Training labels are outside 0..6."
        )

    if (
        val_dataset.targets.min() < 0
        or val_dataset.targets.max() > 6
    ):
        raise RuntimeError(
            "Validation labels are outside 0..6."
        )

    print("=" * 80)
    print("FERMam CONTROLLED TRAINING")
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
        "Train samples:",
        len(train_dataset),
    )
    print(
        "Validation samples:",
        len(val_dataset),
    )
    print(
        "Class names:",
        CLASS_NAMES,
    )
    print(
        "Train distribution:",
        Counter(
            train_dataset.targets.tolist()
        ),
    )
    print(
        "Validation distribution:",
        Counter(
            val_dataset.targets.tolist()
        ),
    )
    print(
        "TEST ACCESS DURING TRAINING: FALSE"
    )
    print("=" * 80)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
    )

    device = torch.device("cuda:0")

    model = pyramid_trans_expr(
        img_size=224,
        num_classes=7,
        type=args.modeltype,
    ).to(device)

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )
    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"Total parameters: "
        f"{total_params:,}"
    )
    print(
        f"Trainable parameters: "
        f"{trainable_params:,}"
    )

    optimizer = build_optimizer(
        args,
        model,
    )

    scheduler = (
        torch.optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=args.scheduler_gamma,
        )
    )

    ce_criterion = nn.CrossEntropyLoss()

    lsce_criterion = (
        LabelSmoothingCrossEntropy(
            smoothing=0.2
        )
    )

    best_accuracy = -1.0
    best_epoch = 0
    no_improve = 0

    history = []

    training_start = time.time()

    debug_mode = (
        args.max_train_batches is not None
        or args.max_val_batches is not None
    )

    epochs_completed = 0

    for epoch in range(
        1,
        args.epochs + 1,
    ):
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0
        processed_batches = 0

        epoch_start = time.time()

        for batch_idx, batch in enumerate(
            train_loader
        ):
            if (
                args.max_train_batches
                is not None
                and batch_idx
                >= args.max_train_batches
            ):
                break

            images, targets = unpack_batch(batch)

            images = images.to(
                device,
                non_blocking=True,
            )
            targets = targets.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad()

            first_logits = get_logits(
                model(images)
            )

            first_loss = (
                ce_criterion(
                    first_logits,
                    targets,
                )
                + 2
                * lsce_criterion(
                    first_logits,
                    targets,
                )
            )

            first_loss.backward()

            optimizer.first_step(
                zero_grad=True
            )

            second_logits = get_logits(
                model(images)
            )

            second_loss = (
                ce_criterion(
                    second_logits,
                    targets,
                )
                + 2
                * lsce_criterion(
                    second_logits,
                    targets,
                )
            )

            second_loss.backward()

            optimizer.second_step(
                zero_grad=True
            )

            running_loss += (
                first_loss.item()
            )

            predictions = (
                second_logits.argmax(dim=1)
            )

            correct += (
                predictions == targets
            ).sum().item()

            total += targets.size(0)
            processed_batches += 1

            if (
                args.log_every > 0
                and processed_batches
                % args.log_every == 0
            ):
                print(
                    f"Epoch {epoch:03d} | "
                    f"Batch "
                    f"{processed_batches:05d}/"
                    f"{len(train_loader):05d} | "
                    f"Train Loss "
                    f"{running_loss / processed_batches:.4f} | "
                    f"Train Acc "
                    f"{correct / total:.4f}",
                    flush=True,
                )

        if total == 0:
            raise RuntimeError(
                "Training processed zero samples."
            )

        train_loss = (
            running_loss
            / processed_batches
        )
        train_accuracy = (
            correct / total
        )

        scheduler.step()

        val_metrics = evaluate_validation(
            model=model,
            loader=val_loader,
            criterion=ce_criterion,
            device=device,
            max_batches=(
                args.max_val_batches
            ),
        )

        if (
            args.max_val_batches is None
            and val_metrics["num_samples"]
            != len(val_dataset)
        ):
            raise RuntimeError(
                "Validation sample-count mismatch."
            )

        epochs_completed = epoch

        improved = (
            val_metrics["accuracy"]
            > best_accuracy
        )

        if improved:
            best_accuracy = float(
                val_metrics["accuracy"]
            )
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        row = {
            "epoch": epoch,
            "lr": (
                scheduler.get_last_lr()[0]
            ),
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "train_samples_processed": total,
            "val_loss": val_metrics["loss"],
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
            "val_nll": val_metrics["nll"],
            "val_brier_score": (
                val_metrics["brier_score"]
            ),
            "val_ece": val_metrics["ece"],
            "val_adaptive_ece": (
                val_metrics[
                    "adaptive_ece"
                ]
            ),
            "best_accuracy": best_accuracy,
            "best_epoch": best_epoch,
            "epochs_no_improve": no_improve,
            "epoch_seconds": (
                time.time() - epoch_start
            ),
        }

        history.append(row)

        save_history(
            output_dir
            / "epoch_metrics.csv",
            history,
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": (
                model.state_dict()
            ),
            "optimizer_state_dict": (
                optimizer.state_dict()
            ),
            "scheduler_state_dict": (
                scheduler.state_dict()
            ),
            "dataset": (
                spec["dataset_name"]
            ),
            "protocol": (
                spec["protocol"]
            ),
            "seed": args.seed,
            "classes": CLASS_NAMES,
            "class_to_idx": CLASS_TO_IDX,
            "training_samples": (
                len(train_dataset)
            ),
            "validation_samples": (
                len(val_dataset)
            ),
            "test_access_during_training": False,
            "pretrained_artifacts": pretrained_artifacts,
            "best_accuracy": best_accuracy,
            "best_epoch": best_epoch,
            "validation_metrics": (
                val_metrics
            ),
            "debug_limited_batches": (
                debug_mode
            ),
            "args": vars(args),
        }

        atomic_torch_save(
            checkpoint,
            checkpoint_dir
            / "last_checkpoint.pth",
        )

        if improved:
            atomic_torch_save(
                checkpoint,
                checkpoint_dir
                / "best_model.pth",
            )

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"LR: "
            f"{scheduler.get_last_lr()[0]:.8g} | "
            f"Train Loss: "
            f"{train_loss:.4f} | "
            f"Train Acc: "
            f"{train_accuracy:.4f}",
            flush=True,
        )

        print(
            f"Val Loss: "
            f"{val_metrics['loss']:.4f} | "
            f"Val Acc: "
            f"{val_metrics['accuracy']:.4f} | "
            f"Macro F1: "
            f"{val_metrics['macro_f1']:.4f} | "
            f"BalAcc: "
            f"{val_metrics['balanced_accuracy']:.4f}",
            flush=True,
        )

        print(
            f"Best Val Acc: "
            f"{best_accuracy:.4f} "
            f"at epoch {best_epoch} | "
            f"No improvement: "
            f"{no_improve}/{args.patience}",
            flush=True,
        )

        if (
            not debug_mode
            and no_improve
            >= args.patience
        ):
            print(
                f"Early stopping at "
                f"epoch {epoch}.",
                flush=True,
            )
            break

        if debug_mode:
            print(
                "DEBUG/SMOKE MODE: "
                "ending after one epoch.",
                flush=True,
            )
            break

    duration = (
        time.time() - training_start
    )

    summary = {
        "dataset": spec["dataset_name"],
        "protocol": spec["protocol"],
        "model": "FERMam",
        "seed": args.seed,
        "epochs_completed": epochs_completed,
        "best_epoch": best_epoch,
        "best_validation_accuracy": (
            best_accuracy
        ),
        "training_samples": (
            len(train_dataset)
        ),
        "validation_samples": (
            len(val_dataset)
        ),
        "test_access_during_training": False,
        "debug_limited_batches": (
            debug_mode
        ),
        "duration_seconds": duration,
    }

    (
        output_dir
        / "training_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if debug_mode:
        (
            output_dir
            / "SMOKE_COMPLETED"
        ).touch()
    else:
        (
            output_dir
            / "TRAINING_COMPLETED"
        ).touch()

    print()
    print("=" * 80)
    print("TRAINING FINISHED")
    print("=" * 80)
    print(
        f"Best Val Acc: "
        f"{best_accuracy:.4f} "
        f"at epoch {best_epoch}"
    )
    print(
        f"Duration: "
        f"{duration / 3600:.2f} hours"
    )
    print(
        f"Output: {output_dir}"
    )


if __name__ == "__main__":
    main()
