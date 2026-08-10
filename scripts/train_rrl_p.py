"""Train RRL-P on one locked FER protocol."""

from __future__ import annotations

import json
import math

import argparse
from pathlib import Path

from rrlfer.training.experiment import (
    RRLExperimentConfig,
    run_training,
)
from rrlfer.training.recipes import (
    FROZEN_TRAINING_RECIPES,
    get_frozen_training_recipe,
)


PROJECT = Path("/home/hifza/RRL_FER")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(
            FROZEN_TRAINING_RECIPES
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--sam-rho",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--scheduler-gamma",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.99,
    )

    parser.add_argument(
        "--lambda-availability",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--lambda-stability",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--lambda-usefulness",
        type=float,
        default=1.0,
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
        default=50,
    )

    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--evaluation-split",
        default=None,
    )

    parser.add_argument(
        "--non-deterministic",
        action="store_true",
    )


    parser.add_argument(
        "--train-indices-file",
        type=Path,
        default=None,
        help=(
            "JSON list of indices from the locked "
            "training split used for optimization."
        ),
    )

    parser.add_argument(
        "--evaluation-indices-file",
        type=Path,
        default=None,
        help=(
            "JSON list of indices from the selected "
            "evaluation split."
        ),
    )

    parser.add_argument(
        "--initial-residual-scale",
        type=_positive_finite_float,
        default=0.128,
        help=(
            "Initial effective CRRF residual-fusion "
            "scale. Default: 0.128."
        ),
    )


    parser.add_argument(
        "--hccdc-mode",
        choices=(
            "off",
            "c1",
            "c2",
        ),
        default="off",
        help=(
            "Frozen Stage-II mode. "
            "c1/c2 automatically disable legacy "
            "classification fusion."
        ),
    )

    parser.add_argument(
        "--disable-classification-fusion",
        action="store_true",
        help=(
            "Keep CRRF reliability learning active but "
            "disable its residual contribution to the "
            "classification embedding."
        ),
    )

    parser.add_argument(
        "--lambda-regional",
        type=float,
        default=0.5,
        help=(
            "Weight of detached-reliability regional "
            "classification loss."
        ),
    )

    parser.add_argument(
        "--decision-rectifier",
        action="store_true",
        help=(
            "Enable region-preserving class-conditional "
            "reliability rectification."
        ),
    )

    return parser.parse_args()



def _load_indices_file(
    path: Path | None,
) -> tuple[int, ...] | None:
    """Load and validate a JSON list of dataset indices."""

    if path is None:
        return None

    if not path.is_file():
        raise ValueError(
            f"Index file does not exist: {path}"
        )

    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(payload, list):
        raise ValueError(
            f"Index file must contain a JSON list: {path}"
        )

    if not payload:
        raise ValueError(
            f"Index file is empty: {path}"
        )

    indices = []

    for position, value in enumerate(payload):
        if isinstance(value, bool) or not isinstance(
            value,
            int,
        ):
            raise ValueError(
                "Each index must be an integer; "
                f"position={position}, value={value!r}"
            )

        if value < 0:
            raise ValueError(
                "Indices must be non-negative; "
                f"position={position}, value={value}"
            )

        indices.append(int(value))

    if len(set(indices)) != len(indices):
        raise ValueError(
            f"Duplicate indices detected in: {path}"
        )

    return tuple(indices)


def _positive_finite_float(
    value: str,
) -> float:
    parsed = float(value)

    if (
        not math.isfinite(parsed)
        or parsed <= 0.0
    ):
        raise ValueError(
            "Value must be positive and finite, "
            f"got {value!r}."
        )

    return parsed


def main() -> None:
    arguments = parse_arguments()

    recipe = get_frozen_training_recipe(
        arguments.dataset
    )

    output_dir = (
        arguments.output_dir
        if arguments.output_dir is not None
        else (
            PROJECT
            / "results"
            / "rrl_p"
            / recipe.protocol_key
            / f"seed_{arguments.seed}"
        )
    )

    config = RRLExperimentConfig(
        dataset=recipe.protocol_key,
        output_dir=output_dir,
        seed=arguments.seed,
        device=arguments.device,
        epochs=(
            recipe.epochs
            if arguments.epochs is None
            else arguments.epochs
        ),
        patience=(
            recipe.patience
            if arguments.patience is None
            else arguments.patience
        ),
        batch_size=(
            recipe.batch_size
            if arguments.batch_size is None
            else arguments.batch_size
        ),
        workers=(
            recipe.workers
            if arguments.workers is None
            else arguments.workers
        ),
        learning_rate=(
            recipe.learning_rate
            if arguments.lr is None
            else arguments.lr
        ),
        weight_decay=(
            recipe.weight_decay
            if arguments.weight_decay is None
            else arguments.weight_decay
        ),
        sam_rho=(
            recipe.sam_rho
            if arguments.sam_rho is None
            else arguments.sam_rho
        ),
        scheduler_gamma=(
            recipe.scheduler_gamma
            if arguments.scheduler_gamma is None
            else arguments.scheduler_gamma
        ),
        ema_decay=arguments.ema_decay,
        lambda_availability=(
            arguments.lambda_availability
        ),
        lambda_stability=(
            arguments.lambda_stability
        ),
        lambda_usefulness=(
            arguments.lambda_usefulness
        ),
        lambda_regional=(
            arguments.lambda_regional
        ),
        max_train_batches=(
            arguments.max_train_batches
        ),
        max_evaluation_batches=(
            arguments.max_eval_batches
        ),
        log_interval=arguments.log_interval,
        resume=arguments.resume,
        evaluation_split_override=(
            arguments.evaluation_split
        ),
        deterministic=(
            not arguments.non_deterministic
        ),
        initial_residual_scale=arguments.initial_residual_scale,
        classification_fusion_enabled=(
            False
            if arguments.hccdc_mode != "off"
            else (
                not arguments.disable_classification_fusion
            )
        ),
        decision_rectifier_enabled=(
            arguments.decision_rectifier
        ),
        hccdc_mode=(
            arguments.hccdc_mode
        ),
        train_indices=_load_indices_file(arguments.train_indices_file),
        evaluation_indices=_load_indices_file(arguments.evaluation_indices_file),
    )

    run_training(config)


if __name__ == "__main__":
    main()
