import warnings
warnings.filterwarnings("ignore")

import os
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
from torchvision import transforms
from sklearn.metrics import f1_score

from data_preprocessing.dataset_affectnet_8class import Affectdataset_8class
from data_preprocessing.sam import SAM
from utils import LabelSmoothingCrossEntropy
from models.emotion_hyp import pyramid_trans_expr


def parse_args():
    parser = argparse.ArgumentParser(
        description="FERMam AffectNet-7 training using ImageFolder dataset and single-GPU safe Mamba execution."
    )

    # Dataset
    parser.add_argument(
        "--data-root",
        type=str,
        default="/home/hifza/Datasets/AffectNet_8class_author_style",
        help="AffectNet ImageFolder root containing train/ and test/ folders.",
    )

    # Training
    parser.add_argument("--batch_size", type=int, default=32, help="Train batch size")
    parser.add_argument("--val_batch_size", type=int, default=64, help="Validation batch size")
    parser.add_argument("--epochs", type=int, default=260, help="Total epochs")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader workers")

    # Model / optimizer
    parser.add_argument("--modeltype", type=str, default="large", help="Model depth: small | base | large")
    parser.add_argument("--optimizer", type=str, default="adam", help="Optimizer: adam | adamw | sgd")
    parser.add_argument("--lr", type=float, default=4e-5, help="Learning rate")
    parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum")

    # Runtime
    parser.add_argument("--gpu", type=str, default="0", help="Single GPU id, e.g. 0")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint path to resume/fine-tune from.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="checkpoint/affectnet7_imagefolder_single_gpu",
        help="Directory for saving checkpoints.",
    )

    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def load_pretrained_weights(model, checkpoint):
    """
    Loads only matching keys/shapes.
    Handles:
      - raw state_dict
      - {'state_dict': ...}
      - {'model_state_dict': ...}
      - DataParallel 'module.' prefix
    """
    import collections

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model_dict = model.state_dict()
    new_state = collections.OrderedDict()
    matched = []

    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[7:]

        if k in model_dict and model_dict[k].size() == v.size():
            new_state[k] = v
            matched.append(k)

    model_dict.update(new_state)
    model.load_state_dict(model_dict)

    print(f"Loaded {len(matched)} matching layers from checkpoint")
    return model


def build_transforms():
    """
    This version is for torchvision ImageFolder, which returns PIL images.
    Therefore we do NOT use transforms.ToPILImage().
    """
    train_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
        transforms.RandomErasing(scale=(0.02, 0.1)),
    ])

    val_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    return train_transforms, val_transforms


def build_optimizer(args, model):
    if args.optimizer == "adamw":
        base_opt = torch.optim.AdamW
        base_kwargs = {}
    elif args.optimizer == "adam":
        base_opt = torch.optim.Adam
        base_kwargs = {}
    elif args.optimizer == "sgd":
        base_opt = torch.optim.SGD
        base_kwargs = {"momentum": args.momentum}
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")

    optimizer = SAM(
        model.parameters(),
        base_opt,
        lr=args.lr,
        rho=0.05,
        adaptive=False,
        **base_kwargs,
    )
    return optimizer


def run_training():
    args = parse_args()
    set_seed(args.seed)

    # Single-GPU safe setting. Avoid nn.DataParallel because the Mamba/SS2D
    # module can keep internal tensors on cuda:0 and crash on replica cuda:1.
    # os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Please check the fermam environment/GPU.")

    device = torch.device("cuda:0")
    print("CUDA_VISIBLE_DEVICES:", os.environ["CUDA_VISIBLE_DEVICES"])
    print("Device:", device)
    print("GPU:", torch.cuda.get_device_name(0))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_transforms, val_transforms = build_transforms()

    train_ds = Affectdataset_8class(args.data_root, train=True, transform=train_transforms, basic_aug=True)

    val_ds = Affectdataset_8class(args.data_root, train=False, transform=val_transforms)

    num_classes = 8

    print("Dataset: AffectNet-8 ImageFolder")
    print("AffectNet root:", args.data_root)
    print("Train samples:", len(train_ds), "Val/Test samples:", len(val_ds))
    print("Classes: author order = [anger, contempt, disgust, fear, happy, neutral, sad, surprise]")
    print("Class to idx: {anger:0, contempt:1, disgust:2, fear:3, happy:4, neutral:5, sad:6, surprise:7}")

    train_loader = data.DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
    )

    val_loader = data.DataLoader(
        val_ds,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    model = pyramid_trans_expr(
        img_size=224,
        num_classes=num_classes,
        type=args.modeltype,
    )
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    if args.checkpoint:
        print("Loading checkpoint:", args.checkpoint)
        ckpt = torch.load(args.checkpoint, map_location=device)
        model = load_pretrained_weights(model, ckpt)

    optimizer = build_optimizer(args, model)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.98)

    ce_crit = nn.CrossEntropyLoss()
    lsce_crit = LabelSmoothingCrossEntropy(smoothing=0.2)

    best_acc = 0.0
    best_epoch = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for imgs, targets in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()

            outputs, feats = model(imgs)
            loss1 = ce_crit(outputs, targets)
            loss2 = lsce_crit(outputs, targets)
            loss = loss1 + 2 * loss2

            loss.backward()
            optimizer.first_step(zero_grad=True)

            outputs, _ = model(imgs)
            loss1 = ce_crit(outputs, targets)
            loss2 = lsce_crit(outputs, targets)
            second_loss = loss1 + 2 * loss2

            second_loss.backward()
            optimizer.second_step(zero_grad=True)

            running_loss += loss.item()

            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

        train_acc = correct / max(1, total)
        train_loss = running_loss / max(1, len(train_loader))

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"LR: {current_lr:.8g} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f}"
        )

        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                outputs, _ = model(imgs)
                loss = ce_crit(outputs, targets)

                val_loss += loss.item()

                preds = outputs.argmax(dim=1)
                correct += (preds == targets).sum().item()
                total += targets.size(0)

                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

        val_acc = correct / max(1, total)
        val_loss = val_loss / max(1, len(val_loader))
        val_f1 = f1_score(all_targets, all_preds, average="macro")
        score = 0.67 * val_f1 + 0.33 * val_acc

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Macro F1: {val_f1:.4f} | "
            f"Score: {score:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch

            save_path = output_dir / f"best_epoch{epoch}_acc{val_acc:.4f}.pth"
            latest_best_path = output_dir / "best_model.pth"

            save_obj = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_acc": best_acc,
                "classes": ["anger", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise"],
                "class_to_idx": {"anger":0, "contempt":1, "disgust":2, "fear":3, "happy":4, "neutral":5, "sad":6, "surprise":7},
                "args": vars(args),
            }

            torch.save(save_obj, save_path)
            torch.save(save_obj, latest_best_path)

            print(f"Model saved: {save_path}")

    elapsed = time.time() - start_time

    print("\nTraining finished.")
    print(f"Best Val Acc: {best_acc:.4f} at epoch {best_epoch}")
    print(f"Total time: {elapsed / 3600:.2f} hours")
    print(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
    run_training()
