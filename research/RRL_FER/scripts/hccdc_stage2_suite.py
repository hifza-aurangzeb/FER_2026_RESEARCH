"""Matched Stage-II H-CCDC RAF development harness.

C0 = genuine POSTER++
C1 = CRRF + H-CCDC
C2 = CRRF + H-CCDC + regional sufficiency

Official RAF test is never accessed here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


# This runner deliberately reuses validated sibling scripts.
# When executed normally, scripts/ is already on sys.path.
# Unit tests load this file through importlib, so make that
# sibling-script dependency explicit and deterministic here.
SCRIPT_DIR = Path(__file__).resolve().parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(
        0,
        str(SCRIPT_DIR),
    )


import crrf_hn_long_horizon as poster_runner
import train_frcpt_gate_b as legacy

from rrlfer.models.model_factory import (
    build_locked_posterv2_baseline,
    build_locked_rrl_poster,
)

from rrlfer.training import experiment as exp

from rrlfer.training.recipes import (
    get_frozen_training_recipe,
)


ROOT = Path("/home/hifza/RRL_FER")

DEFAULT_ROOT = (
    ROOT
    / "audits/architecture_v11/"
      "hccdc_stage2/matched_seed42_v1"
)

SEED = 42
NTRAIN = 10429
NVAL = 1842
FORMAL_EPOCH = 200
SCREENING_EPOCH = 40

ARMS = (
    "C0",
    "C1",
    "C2",
)

# Logical Stage-II arm -> physical output used by its native runner.
#
# C0 intentionally reuses the already-validated historical F00 genuine
# POSTER++ path. We preserve F00 inside its native provenance rather than
# renaming/re-writing historical-runner artifacts.
ARM_STORAGE = {
    "C0": "F00",
    "C1": "C1",
    "C2": "C2",
}


def exact_state_equal(
    left,
    right,
) -> bool:
    left_state = left.state_dict()
    right_state = right.state_dict()

    if left_state.keys() != right_state.keys():
        return False

    return all(
        torch.equal(
            left_state[key].cpu(),
            right_state[key].cpu(),
        )
        for key in left_state
    )


def baseline_of_rrl(model):
    return model.bridge.baseline


def build_hccdc_model(
    device,
):
    model, metadata = (
        build_locked_rrl_poster(
            num_classes=7,
            device=device,
            crrf_enabled=True,
            initial_residual_scale=0.128,
            classification_fusion_enabled=False,
            decision_rectifier_enabled=False,
            hccdc_enabled=True,
        )
    )

    return model, metadata


def preflight(
    output_root: Path,
):
    device = torch.device("cpu")

    recipe = get_frozen_training_recipe(
        "rafdb"
    )

    if recipe.source_sha256 != poster_runner.RECIPE_SHA:
        raise RuntimeError(
            "Frozen RAF recipe SHA changed."
        )

    exp.seed_everything(
        SEED,
        deterministic=True,
    )

    c0, _ = build_locked_posterv2_baseline(
        num_classes=7,
        device=device,
    )

    exp.seed_everything(
        SEED,
        deterministic=True,
    )

    c1, _ = build_hccdc_model(
        device
    )

    exp.seed_everything(
        SEED,
        deterministic=True,
    )

    c2, _ = build_hccdc_model(
        device
    )

    if not exact_state_equal(
        c0,
        baseline_of_rrl(c1),
    ):
        raise RuntimeError(
            "C0/C1 POSTER++ initialization differs."
        )

    if not exact_state_equal(
        baseline_of_rrl(c1),
        baseline_of_rrl(c2),
    ):
        raise RuntimeError(
            "C1/C2 POSTER++ initialization differs."
        )

    if not exact_state_equal(
        c1,
        c2,
    ):
        raise RuntimeError(
            "C1/C2 complete initialization differs."
        )

    if c1.hccdc is None:
        raise RuntimeError(
            "C1 H-CCDC missing."
        )

    if c2.hccdc is None:
        raise RuntimeError(
            "C2 H-CCDC missing."
        )

    if int(
        c1.hccdc
        .generator_final
        .weight
        .count_nonzero()
    ) != 0:
        raise RuntimeError(
            "C1 generator is not zero initialized."
        )

    if int(
        c2.hccdc
        .generator_final
        .weight
        .count_nonzero()
    ) != 0:
        raise RuntimeError(
            "C2 generator is not zero initialized."
        )

    report = {
        "status": "PASS",
        "seed": SEED,
        "official_test_used": False,
        "screening_epoch": SCREENING_EPOCH,
        "formal_epoch": FORMAL_EPOCH,
        "c0_is_genuine_posterv2": True,
        "c0_c1_baseline_initialization_identical": True,
        "c1_c2_baseline_initialization_identical": True,
        "c1_c2_full_initialization_identical": True,
        "c1_c2_only_formal_difference": (
            "hccdc_mode: c1 versus c2"
        ),
        "generator_zero_initialization": True,
        "logical_to_physical_arm_storage": (
            ARM_STORAGE
        ),
        "ntrain": NTRAIN,
        "nval": NVAL,
    }

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        output_root
        / "preflight.json"
    )

    path.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
    )

    return report


def build_rrl_config(
    *,
    arm: str,
    output_root: Path,
    device: str,
    epochs: int,
    batch_size,
    workers,
    max_train_batches,
    max_eval_batches,
    log_interval: int,
):
    if arm not in (
        "C1",
        "C2",
    ):
        raise ValueError(
            "RRL config only supports C1/C2."
        )

    recipe = get_frozen_training_recipe(
        "rafdb"
    )

    train_indices = legacy.load_indices(
        legacy.TRAIN_IDX,
        NTRAIN,
    )

    val_indices = legacy.load_indices(
        legacy.VAL_IDX,
        NVAL,
    )

    return exp.RRLExperimentConfig(
        dataset="rafdb",
        output_dir=(
            output_root
            / arm
        ),
        seed=SEED,
        device=device,
        epochs=epochs,
        patience=FORMAL_EPOCH,
        batch_size=(
            recipe.batch_size
            if batch_size is None
            else batch_size
        ),
        workers=(
            recipe.workers
            if workers is None
            else workers
        ),
        learning_rate=(
            recipe.learning_rate
        ),
        weight_decay=(
            recipe.weight_decay
        ),
        sam_rho=(
            recipe.sam_rho
        ),
        scheduler_gamma=(
            recipe.scheduler_gamma
        ),
        ema_decay=0.99,
        lambda_availability=1.0,
        lambda_stability=1.0,
        lambda_usefulness=1.0,
        lambda_regional=0.5,
        initial_residual_scale=0.128,
        classification_fusion_enabled=False,
        decision_rectifier_enabled=False,
        hccdc_mode=arm.lower(),
        max_train_batches=max_train_batches,
        max_evaluation_batches=max_eval_batches,
        log_interval=log_interval,
        resume=None,
        evaluation_split_override="train",
        train_indices=train_indices,
        evaluation_indices=val_indices,
        deterministic=True,
    )


def train_c0(args):
    namespace = SimpleNamespace(
        arm="F00",
        output_root=Path(
            args.output_root
        ),
        epochs=args.epochs,
        device=args.device,
        batch_size=args.batch_size,
        workers=args.workers,
        max_train_batches=(
            args.max_train_batches
        ),
        max_eval_batches=(
            args.max_eval_batches
        ),
        log_interval=args.log_interval,
        allow_existing=(
            args.allow_existing
        ),
    )

    poster_runner.train_arm(
        namespace
    )


def train_hccdc(
    arm,
    args,
):
    config = build_rrl_config(
        arm=arm,
        output_root=Path(
            args.output_root
        ),
        device=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        workers=args.workers,
        max_train_batches=(
            args.max_train_batches
        ),
        max_eval_batches=(
            args.max_eval_batches
        ),
        log_interval=args.log_interval,
    )

    config.validate()

    return exp.run_training(
        config
    )


def train_arm(args):
    arm = str(
        args.arm
    ).upper()

    if arm not in ARMS:
        raise ValueError(
            f"Unknown arm: {arm}"
        )

    if not (
        1
        <= args.epochs
        <= FORMAL_EPOCH
    ):
        raise ValueError(
            "epochs must lie in [1,200]."
        )

    if arm == "C0":
        return train_c0(
            args
        )

    return train_hccdc(
        arm,
        args,
    )


def smoke(args):
    root = Path(
        args.output_root
    )

    preflight(
        root
    )

    for arm in ARMS:
        print()
        print(
            "=" * 100
        )
        print(
            f"SMOKE ARM {arm}"
        )
        print(
            "=" * 100
        )

        namespace = SimpleNamespace(
            arm=arm,
            output_root=root,
            epochs=1,
            device=args.device,
            batch_size=args.batch_size,
            workers=args.workers,
            max_train_batches=2,
            max_eval_batches=2,
            log_interval=1,
            allow_existing=False,
        )

        train_arm(
            namespace
        )

    print(
        "H-CCDC MATCHED THREE-ARM SMOKE: PASS"
    )


def parser():
    p = argparse.ArgumentParser()

    sub = p.add_subparsers(
        dest="mode",
        required=True,
    )

    pre = sub.add_parser(
        "preflight"
    )

    pre.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_ROOT,
    )

    train = sub.add_parser(
        "train"
    )

    train.add_argument(
        "--arm",
        choices=ARMS,
        required=True,
    )

    train.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_ROOT,
    )

    train.add_argument(
        "--epochs",
        type=int,
        default=FORMAL_EPOCH,
    )

    train.add_argument(
        "--device",
        default="cuda:0",
    )

    train.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    train.add_argument(
        "--workers",
        type=int,
        default=None,
    )

    train.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
    )

    train.add_argument(
        "--max-eval-batches",
        type=int,
        default=None,
    )

    train.add_argument(
        "--log-interval",
        type=int,
        default=20,
    )

    train.add_argument(
        "--allow-existing",
        action="store_true",
    )

    smoke_parser = sub.add_parser(
        "smoke"
    )

    smoke_parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
    )

    smoke_parser.add_argument(
        "--device",
        default="cuda:0",
    )

    smoke_parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    smoke_parser.add_argument(
        "--workers",
        type=int,
        default=2,
    )

    return p


def main():
    args = parser().parse_args()

    if args.mode == "preflight":
        preflight(
            args.output_root
        )

    elif args.mode == "train":
        train_arm(
            args
        )

    elif args.mode == "smoke":
        smoke(
            args
        )

    else:
        raise RuntimeError(
            args.mode
        )


if __name__ == "__main__":
    main()
