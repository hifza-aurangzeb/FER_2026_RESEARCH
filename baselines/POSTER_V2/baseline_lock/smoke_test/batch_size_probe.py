import argparse
import time
from types import SimpleNamespace

import torch
import torch.nn as nn

from main_affectnet7_locked_full_eval import (
    build_dataloaders,
    build_model,
    build_optimizer,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--batch-size",
        type=int,
        required=True,
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
    )
    return parser.parse_args()


def main():
    cli_args = parse_args()

    args = SimpleNamespace(
        manifest_root=(
            "/home/hifza/Datasets/"
            "FER_locked/AffectNet"
        ),
        image_root=(
            "/home/hifza/Datasets/FER_RAW/"
            "AffectNet_raw/"
            "Manually_Annotated_Images"
        ),
        batch_size=cli_args.batch_size,
        workers=cli_args.workers,
        seed=42,
        lr=1e-6,
        weight_decay=0.0,
        scheduler_gamma=0.98,
        sam_rho=0.05,
    )

    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    device = torch.device("cuda")

    print("=" * 72)
    print("POSTER V2 SAM BATCH-SIZE PROBE")
    print("=" * 72)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Batch size:", args.batch_size)

    (
        _,
        _,
        train_loader,
        _,
    ) = build_dataloaders(args)

    model = build_model(device)
    criterion = nn.CrossEntropyLoss()

    optimizer, _ = build_optimizer(
        model,
        args,
    )

    batch = next(iter(train_loader))

    images = batch["image"].to(
        device,
        non_blocking=True,
    )
    targets = batch["label"].to(
        device,
        non_blocking=True,
    )

    print("Image tensor:", tuple(images.shape))
    print("Target tensor:", tuple(targets.shape))

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()

    start_time = time.time()

    try:
        optimizer.zero_grad()

        logits = model(images)
        first_loss = criterion(
            logits,
            targets,
        )

        first_loss.backward()
        optimizer.first_step(
            zero_grad=True,
        )

        perturbed_logits = model(images)
        second_loss = criterion(
            perturbed_logits,
            targets,
        )

        second_loss.backward()
        optimizer.second_step(
            zero_grad=True,
        )

        torch.cuda.synchronize()

    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            print("\nCUDA OUT OF MEMORY")
            print("Batch size failed:", args.batch_size)
            raise SystemExit(2)

        raise

    elapsed = time.time() - start_time

    allocated_gb = (
        torch.cuda.max_memory_allocated(device)
        / (1024 ** 3)
    )
    reserved_gb = (
        torch.cuda.max_memory_reserved(device)
        / (1024 ** 3)
    )

    print("\n" + "=" * 72)
    print("RESULT")
    print("=" * 72)
    print("First loss:", first_loss.item())
    print("Second loss:", second_loss.item())
    print("Elapsed seconds:", elapsed)
    print(
        "Peak allocated GPU memory:",
        f"{allocated_gb:.3f} GB",
    )
    print(
        "Peak reserved GPU memory:",
        f"{reserved_gb:.3f} GB",
    )
    print(
        "Remaining approximate capacity:",
        f"{24.0 - reserved_gb:.3f} GB",
    )

    assert torch.isfinite(first_loss)
    assert torch.isfinite(second_loss)

    print(
        f"\nBATCH SIZE {args.batch_size} "
        "SAM PROBE PASSED"
    )


if __name__ == "__main__":
    main()
