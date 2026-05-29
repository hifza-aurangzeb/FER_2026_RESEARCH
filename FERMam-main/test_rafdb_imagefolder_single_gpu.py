import warnings
warnings.filterwarnings("ignore")

import os
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
from torchvision import transforms
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from data_preprocessing.dataset_raf_imagefolder import RafImageFolder
from models.emotion_hyp import pyramid_trans_expr


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raf-root", type=str, default="/home/hifza/Datasets/New_RAFDB/DATASET")
    parser.add_argument("-c", "--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="checkpoint/rafdb_imagefolder_eval")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--modeltype", type=str, default="large")
    return parser.parse_args()


def load_checkpoint_state(path):
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt

    clean = {}
    for k, v in state.items():
        if k.startswith("module."):
            k = k[7:]
        clean[k] = v
    return clean, ckpt


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    device = torch.device("cuda:0")
    print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("GPU:", torch.cuda.get_device_name(0))

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    test_dataset = RafImageFolder(args.raf_root, train=False, transform=test_transform)

    print("Test samples:", len(test_dataset))
    print("Classes:", test_dataset.classes)
    print("Class to idx:", test_dataset.class_to_idx)

    test_loader = data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    model = pyramid_trans_expr(img_size=224, num_classes=7, type=args.modeltype)
    state, raw_ckpt = load_checkpoint_state(args.checkpoint)
    load_result = model.load_state_dict(state, strict=False)

    print("Checkpoint:", args.checkpoint)
    print("Missing keys:", len(load_result.missing_keys))
    print("Unexpected keys:", len(load_result.unexpected_keys))

    if isinstance(raw_ckpt, dict):
        if "epoch" in raw_ckpt:
            print("Checkpoint epoch:", raw_ckpt["epoch"])
        if "best_acc" in raw_ckpt:
            print("Checkpoint best_acc:", raw_ckpt["best_acc"])

    model = model.to(device)
    model.eval()

    criterion = nn.CrossEntropyLoss()
    y_true, y_pred = [], []
    loss_sum = 0.0

    with torch.no_grad():
        for imgs, targets in test_loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs, _ = model(imgs)
            loss = criterion(outputs, targets)
            preds = outputs.argmax(dim=1)

            loss_sum += loss.item()
            y_true.extend(targets.cpu().numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())

    test_loss = loss_sum / max(1, len(test_loader))
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    report = classification_report(
        y_true,
        y_pred,
        target_names=test_dataset.classes,
        digits=4,
        zero_division=0,
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(test_dataset.classes))))

    print("\nClassification Report:")
    print(report)

    print("\nSummary:")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    with open(output_dir / "classification_report.txt", "w") as f:
        f.write(report)

    np.savetxt(output_dir / "confusion_matrix.csv", cm, delimiter=",", fmt="%d")

    with open(output_dir / "summary.txt", "w") as f:
        f.write(f"checkpoint: {args.checkpoint}\n")
        f.write(f"test_loss: {test_loss:.6f}\n")
        f.write(f"test_accuracy: {acc:.6f}\n")
        f.write(f"macro_f1: {macro_f1:.6f}\n")
        f.write(f"weighted_f1: {weighted_f1:.6f}\n")
        f.write(f"classes: {test_dataset.classes}\n")
        f.write(f"class_to_idx: {test_dataset.class_to_idx}\n")

    print("Outputs saved to:", output_dir)


if __name__ == "__main__":
    main()
