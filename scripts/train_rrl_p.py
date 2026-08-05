"""Train RRL-P on one locked FER protocol."""

from __future__ import annotations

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

    return parser.parse_args()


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
    )

    run_training(config)


if __name__ == "__main__":
    main()
