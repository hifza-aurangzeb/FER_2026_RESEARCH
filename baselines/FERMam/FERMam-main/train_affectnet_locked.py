import warnings
warnings.filterwarnings("ignore")

import os
import csv
import time
import argparse
import random
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
from torchvision import transforms

from data_preprocessing.sam import SAM
from utils import LabelSmoothingCrossEntropy
from models.emotion_hyp import pyramid_trans_expr


class LockedAffectNetDataset(data.Dataset):
    def __init__(self, locked_root, split=7, train=True, transform=None, basic_aug=False):
        self.locked_root = Path(locked_root)
        self.raw_img_root = Path("/home/hifza/Datasets/AffectNet_raw/Manually_Annotated_Images")
        self.split = int(split)
        self.train = train
        self.transform = transform
        self.basic_aug = basic_aug

        csv_name = f"{'train' if train else 'val'}_{self.split}class.csv"
        csv_path = self.locked_root / csv_name

        if not csv_path.exists():
            raise FileNotFoundError(f"Missing locked CSV: {csv_path}")

        self.file_paths = []
        self.targets = []

        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = self.raw_img_root / row["path"]
                label = int(row["label"])

                if img_path.exists():
                    self.file_paths.append(str(img_path))
                    self.targets.append(label)

        self.targets = np.array(self.targets, dtype=np.int64)

    def __len__(self):
        return len(self.file_paths)

    def get_labels(self):
        return self.targets.tolist()

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        image = cv2.imread(path)

        if image is None:
            raise RuntimeError(f"Failed to read image: {path}")

        image = image[:, :, ::-1]  # BGR to RGB
        target = int(self.targets[idx])

        if self.train and self.basic_aug:
            if random.random() > 0.5:
                image = cv2.flip(image, 1)
            if random.random() > 0.5:
                image = add_gaussian_noise(image)

        if self.transform is not None:
            image = self.transform(image)

        return image, target


def add_gaussian_noise(image_array, mean=0.0, var=30):
    std = var ** 0.5
    noisy_img = image_array + np.random.normal(mean, std, image_array.shape)
    return np.clip(noisy_img, 0, 255).astype(np.uint8)


def macro_f1_score(y_true, y_pred, num_classes):
    f1s = []
    for c in range(num_classes):
        tp = sum((yt == c and yp == c) for yt, yp in zip(y_true, y_pred))
        fp = sum((yt != c and yp == c) for yt, yp in zip(y_true, y_pred))
        fn = sum((yt == c and yp != c) for yt, yp in zip(y_true, y_pred))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        f1s.append(f1)

    return float(sum(f1s) / len(f1s))


def parse_args():
    parser = argparse.ArgumentParser("FERMam training on AffectNet_LOCKED")

    parser.add_argument("--data-root", type=str, default="/home/hifza/Datasets/AffectNet_LOCKED")
    parser.add_argument("--split", type=int, choices=[7, 8], default=7)

    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--val_batch_size", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--workers", type=int, default=2)

    parser.add_argument("--modeltype", type=str, default="large")
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "adamw", "sgd"])
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--momentum", type=float, default=0.9)

    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--checkpoint", type=str, default=None)

    parser.add_argument("--output-dir", type=str, default="results/fermam_locked")

    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_pretrained_weights(model, checkpoint):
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
        raise ValueError(args.optimizer)

    return SAM(
        model.parameters(),
        base_opt,
        lr=args.lr,
        rho=0.05,
        adaptive=False,
        **base_kwargs,
    )


def get_class_names(split):
    if split == 7:
        return ["neutral", "happy", "sad", "surprise", "fear", "disgust", "anger"]
    return ["neutral", "happy", "sad", "surprise", "fear", "disgust", "anger", "contempt"]


def run_training():
    args = parse_args()
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda:0")

    print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("Device:", device)
    print("GPU:", torch.cuda.get_device_name(0))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_transforms, val_transforms = build_transforms()

    train_ds = LockedAffectNetDataset(
        args.data_root,
        split=args.split,
        train=True,
        transform=train_transforms,
        basic_aug=False,
    )

    val_ds = LockedAffectNetDataset(
        args.data_root,
        split=args.split,
        train=False,
        transform=val_transforms,
        basic_aug=False,
    )

    num_classes = args.split
    class_names = get_class_names(args.split)

    print(f"Dataset: AffectNet-LOCKED-{args.split}")
    print("AffectNet root:", args.data_root)
    print("Train samples:", len(train_ds), "Val samples:", len(val_ds))
    print("Class names:", class_names)
    print("Train label distribution:", Counter(train_ds.targets.tolist()))
    print("Val label distribution:", Counter(val_ds.targets.tolist()))

    train_loader = data.DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = data.DataLoader(
        val_ds,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
    )

    model = pyramid_trans_expr(
        img_size=224,
        num_classes=num_classes,
        type=args.modeltype,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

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
    no_improve = 0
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

            outputs, _ = model(imgs)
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

                all_preds.extend(preds.cpu().tolist())
                all_targets.extend(targets.cpu().tolist())

        val_acc = correct / max(1, total)
        val_loss = val_loss / max(1, len(val_loader))
        val_f1 = macro_f1_score(all_targets, all_preds, num_classes)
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
            no_improve = 0

            save_path = output_dir / f"best_epoch{epoch}_acc{val_acc:.4f}.pth"
            latest_best_path = output_dir / "best_model.pth"

            save_obj = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_acc": best_acc,
                "classes": class_names,
                "args": vars(args),
            }

            torch.save(save_obj, save_path)
            torch.save(save_obj, latest_best_path)

            print(f"Model saved: {save_path}")
        else:
            no_improve += 1
            print(f"No improvement for {no_improve}/{args.patience} epochs")

        if no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch}. Best Val Acc: {best_acc:.4f} at epoch {best_epoch}")
            break

    elapsed = time.time() - start_time

    print("\nTraining finished.")
    print(f"Best Val Acc: {best_acc:.4f} at epoch {best_epoch}")
    print(f"Total time: {elapsed / 3600:.2f} hours")
    print(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
    run_training()