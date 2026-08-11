from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import shutil
import sys

import torch


ROOT = Path("/home/hifza/RRL_FER")

sys.path.insert(
    0,
    str(ROOT / "scripts"),
)

import crrf_hn_long_horizon as base


def load_indices(path: Path):
    payload = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    values = [
        int(x)
        for x in payload
    ]

    if len(values) != len(set(values)):
        raise RuntimeError(
            f"Duplicate indices: {path}"
        )

    return values


def sha256_file(path: Path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1 << 20),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fold-id",
        type=int,
        required=True,
        choices=(1, 2, 3, 4),
    )

    parser.add_argument(
        "--train-indices-file",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--monitor-indices-file",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--holdout-indices-file",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=35,
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max-eval-batches",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--log-interval",
        type=int,
        default=20,
    )

    args = parser.parse_args()

    if args.epochs > base.FORMAL_EPOCH:
        raise RuntimeError(
            f"Requested {args.epochs} epochs but "
            f"base FORMAL_EPOCH={base.FORMAL_EPOCH}."
        )

    if base.ARMS["F00"]["crrf"]:
        raise RuntimeError(
            "F00 unexpectedly has CRRF enabled."
        )

    if base.ARMS["F00"]["hn"]:
        raise RuntimeError(
            "F00 unexpectedly has HN enabled."
        )

    train_file = (
        args.train_indices_file
        .resolve()
    )

    monitor_file = (
        args.monitor_indices_file
        .resolve()
    )

    holdout_file = (
        args.holdout_indices_file
        .resolve()
    )

    train = load_indices(
        train_file
    )

    monitor = load_indices(
        monitor_file
    )

    holdout = load_indices(
        holdout_file
    )

    train_set = set(train)
    monitor_set = set(monitor)
    holdout_set = set(holdout)

    if not monitor_set.issubset(
        train_set
    ):
        raise RuntimeError(
            "Monitor set is not wholly inside "
            "the fold training complement."
        )

    if train_set & holdout_set:
        raise RuntimeError(
            "TRAIN/HOLDOUT LEAKAGE."
        )

    if monitor_set & holdout_set:
        raise RuntimeError(
            "MONITOR/HOLDOUT LEAKAGE."
        )

    if len(train) + len(holdout) != 10429:
        raise RuntimeError(
            "Fold does not partition the "
            "locked 10,429 subtrain."
        )

    # ---------------------------------------------------------------
    # Transactionally redirect only the split interface used by the
    # already-validated F00 long-horizon runner.
    #
    # The actual POSTER++ model, SAM update, scheduler, augmentation,
    # metric code and checkpoint code remain untouched.
    # ---------------------------------------------------------------

    base.NTRAIN = len(train)
    base.NVAL = len(monitor)
    base.SEED = 42

    base.legacy.TRAIN_IDX = (
        train_file
    )

    base.legacy.VAL_IDX = (
        monitor_file
    )

    output_root = (
        args.output_root
        .resolve()
    )

    run_args = SimpleNamespace(
        arm="F00",

        epochs=int(
            args.epochs
        ),

        device=str(
            args.device
        ),

        output_root=str(
            output_root
        ),

        batch_size=None,

        workers=int(
            args.workers
        ),

        max_train_batches=(
            args.max_train_batches
        ),

        max_eval_batches=(
            args.max_eval_batches
        ),

        log_interval=int(
            args.log_interval
        ),

        allow_existing=False,
    )

    print("=" * 100)
    print(
        "CROSS-FIT POSTER++ FOLD EXPERT"
    )
    print("=" * 100)

    print(
        "fold                 :",
        args.fold_id,
    )

    print(
        "train N              :",
        len(train),
    )

    print(
        "monitor N            :",
        len(monitor),
    )

    print(
        "OOF holdout N        :",
        len(holdout),
    )

    print(
        "fixed epochs         :",
        args.epochs,
    )

    print(
        "holdout used in train: NO"
    )

    print(
        "holdout used monitor : NO"
    )

    print(
        "official RAF test    : NO"
    )

    print("=" * 100)

    base.train_arm(
        run_args
    )

    run_dir = (
        output_root
        / "F00"
    )

    checkpoint_path = (
        run_dir
        / "checkpoints"
        / "last_checkpoint.pth"
    )

    if not checkpoint_path.is_file():
        raise RuntimeError(
            "Fixed final checkpoint missing."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    actual_epoch = (
        int(
            checkpoint["epoch"]
        )
        + 1
    )

    if (
        args.max_train_batches
        is None
        and actual_epoch
        != args.epochs
    ):
        raise RuntimeError(
            f"Fixed checkpoint epoch={actual_epoch}, "
            f"expected={args.epochs}."
        )

    # Existing history.jsonl is exactly the
    # in-complement monitor trajectory.
    source_history = (
        run_dir
        / "history.jsonl"
    )

    monitor_history = (
        run_dir
        / "monitor_history.jsonl"
    )

    if source_history.is_file():
        shutil.copy2(
            source_history,
            monitor_history,
        )

    contract = {
        "fold_id": int(
            args.fold_id
        ),

        "expert": (
            "genuine_POSTER++_F00"
        ),

        "seed": 42,

        "fixed_epoch_horizon": int(
            args.epochs
        ),

        "fixed_checkpoint": str(
            checkpoint_path
        ),

        "fixed_checkpoint_epoch": int(
            actual_epoch
        ),

        "train_n": int(
            len(train)
        ),

        "monitor_n": int(
            len(monitor)
        ),

        "oof_holdout_n": int(
            len(holdout)
        ),

        "train_indices_sha256": (
            sha256_file(
                train_file
            )
        ),

        "monitor_indices_sha256": (
            sha256_file(
                monitor_file
            )
        ),

        "holdout_indices_sha256": (
            sha256_file(
                holdout_file
            )
        ),

        "monitor_subset_of_train": True,

        "train_holdout_overlap": 0,

        "monitor_holdout_overlap": 0,

        "holdout_influenced_optimization": False,

        "holdout_influenced_checkpoint_selection": False,

        "official_test_used": False,

        "base_runner": str(
            Path(
                base.__file__
            ).resolve()
        ),

        "base_runner_sha256": (
            sha256_file(
                Path(
                    base.__file__
                )
            )
        ),
    }

    (
        run_dir
        / "crossfit_contract.json"
    ).write_text(
        json.dumps(
            contract,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    (
        run_dir
        / "CROSSFIT_FIXED_CHECKPOINT_PASS"
    ).write_text(
        "PASS\n",
        encoding="utf-8",
    )

    print()
    print(
        "CROSS-FIT POSTER FOLD: PASS"
    )

    print(
        "Fixed checkpoint:",
        checkpoint_path,
    )


if __name__ == "__main__":
    main()
