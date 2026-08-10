from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import (
    f1_score,
    recall_score,
)

# Reuse the already validated F-RCPT Gate-B machinery.
import train_frcpt_gate_b as legacy

from rrlfer.data.loader_factory import (
    build_locked_dataloaders,
    build_locked_evaluation_loader,
    set_locked_dataset_epoch,
)

from rrlfer.models.model_factory import (
    build_locked_posterv2_baseline,
    build_locked_rrl_poster,
)

from rrlfer.training import (
    experiment as exp,
    sam_engine as sam,
)

from rrlfer.training.frozen_pairwise import (
    FrozenPairwiseTargetMap,
    frozen_pairwise_loss,
)

from rrlfer.training.metrics import (
    ClassificationMetricAccumulator,
)

from rrlfer.training.recipes import (
    get_frozen_training_recipe,
)


# =============================================================================
# LOCKED EXPERIMENT
# =============================================================================

ROOT = Path("/home/hifza/RRL_FER")

DEFAULT_ROOT = (
    ROOT
    / "audits/architecture_v11/"
      "frozen_hn_long_horizon_s42_v1"
)

MAP = (
    ROOT
    / "audits/architecture_v11/frcpt_gate_b/"
      "frcpt_frozen_teacher_map_e82_s42_v2.json"
)

MAP_SHA = (
    "28683c17662455ced22013cf60710e3b"
    "8449f00d269700b1055fd881ec6ffbc0"
)

RECIPE_SHA = (
    "78d027119cf160a3223b0e865ae9c830"
    "ebc57168fb87655ff5dd8ab9c642fcfa"
)

EXPECTED_RRL_INITIAL_SHA = (
    "267987852ff9b1e788113778762ca14e8"
    "c99a0523ee647ab33ceea31522758ea"
)

SEED = 42

NTRAIN = 10429
NVAL = 1842

NACTIVE = 1567
LAMBDA_PAIR = 0.25

FORMAL_EPOCH = 200

BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 20260809

ACC_PROTECTION_PP = 0.10
MF1_PROTECTION_PP = 0.20

ARMS = {
    "F00": {
        "crrf": False,
        "hn": False,
        "description": "POSTER++",
    },
    "F10": {
        "crrf": True,
        "hn": False,
        "description": "POSTER++ + CRRF-Aux",
    },
    "F01": {
        "crrf": False,
        "hn": True,
        "description": "POSTER++ + frozen Global-HN",
    },
    "F11": {
        "crrf": True,
        "hn": True,
        "description": (
            "POSTER++ + CRRF-Aux + frozen Global-HN"
        ),
    },
}


# Historical numbers are diagnostics only.
HISTORICAL = {
    "F10": {
        "accuracy": 0.89522258,
        "macro_f1": 0.83078344,
    },
    "F11": {
        "accuracy": 0.90010858,
        "macro_f1": 0.84311029,
    },
}


# =============================================================================
# GENERIC UTILITIES
# =============================================================================

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1 << 20),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def model_sha256(model) -> str:
    return legacy.model_sha(model)


def shared_baseline(model, *, crrf: bool):
    if crrf:
        return model.bridge.baseline

    return model


def parameter_report(
    model,
    *,
    crrf: bool,
):
    baseline = shared_baseline(
        model,
        crrf=crrf,
    )

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    baseline_total = sum(
        p.numel()
        for p in baseline.parameters()
    )

    baseline_trainable = sum(
        p.numel()
        for p in baseline.parameters()
        if p.requires_grad
    )

    return {
        "total_parameters": int(total),
        "trainable_parameters": int(
            trainable
        ),

        "baseline_total_parameters": int(
            baseline_total
        ),

        "baseline_trainable_parameters": int(
            baseline_trainable
        ),

        "additional_total_vs_baseline": int(
            total
            - baseline_total
        ),

        "additional_trainable_vs_baseline": int(
            trainable
            - baseline_trainable
        ),
    }


def force_landmark_eval(
    model,
    *,
    crrf: bool,
):
    baseline = shared_baseline(
        model,
        crrf=crrf,
    )

    landmark = baseline.face_landback

    landmark.eval()

    for parameter in landmark.parameters():
        parameter.requires_grad_(False)


def percentile_ci(values):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    lo, hi = np.percentile(
        values,
        [2.5, 97.5],
    )

    return [
        float(lo),
        float(hi),
    ]


def paired_bootstrap_mean(
    values,
    *,
    seed_offset,
):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    if values.ndim != 1:
        raise ValueError(
            "Bootstrap values must be 1D."
        )

    n = len(values)

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
        + int(seed_offset)
    )

    means = np.empty(
        BOOTSTRAPS,
        dtype=np.float64,
    )

    for b in range(
        BOOTSTRAPS
    ):
        index = rng.integers(
            0,
            n,
            size=n,
        )

        means[b] = float(
            values[
                index
            ].mean()
        )

    return {
        "n": int(n),

        "mean": float(
            values.mean()
        ),

        "median": float(
            np.median(values)
        ),

        "ci95": percentile_ci(
            means
        ),

        "replicates": BOOTSTRAPS,
    }


# =============================================================================
# ARM CONSTRUCTION
# =============================================================================

def build_arm_model(
    arm: str,
    device: torch.device,
):
    spec = ARMS[arm]

    if spec["crrf"]:
        model, metadata = (
            build_locked_rrl_poster(
                num_classes=7,
                device=device,

                crrf_enabled=True,

                initial_residual_scale=0.128,

                classification_fusion_enabled=False,

                decision_rectifier_enabled=False,
            )
        )
    else:
        model, metadata = (
            build_locked_posterv2_baseline(
                num_classes=7,
                device=device,
            )
        )

    force_landmark_eval(
        model,
        crrf=spec["crrf"],
    )

    return model, metadata


# =============================================================================
# PURE POSTER++ SAM
# =============================================================================

def poster_pairwise_term(
    logits,
    labels,
    targets,
):
    if targets is None:
        return (
            logits.sum() * 0.0,
            0,
        )

    report = frozen_pairwise_loss(
        baseline_logits=logits,
        labels=labels,
        targets=targets,
    )

    if not bool(
        torch.isfinite(
            report.loss
        )
    ):
        raise FloatingPointError(
            "POSTER factorial pairwise "
            "loss is non-finite."
        )

    return (
        report.loss,
        int(
            report.active_count
        ),
    )


def poster_sam_step(
    *,
    student,
    optimizer,
    image,
    labels,
    targets,
):
    student.train()

    force_landmark_eval(
        student,
        crrf=False,
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    # -----------------------------------------------------------------
    # SAM PASS 1
    # -----------------------------------------------------------------

    logits1 = student(
        image
    )

    ce1 = F.cross_entropy(
        logits1,
        labels,
    )

    pair1, active1 = (
        poster_pairwise_term(
            logits1,
            labels,
            targets,
        )
    )

    total1 = (
        ce1
        if targets is None
        else (
            ce1
            + LAMBDA_PAIR
            * pair1
        )
    )

    if not bool(
        torch.isfinite(
            total1
        )
    ):
        raise FloatingPointError(
            "POSTER first SAM loss "
            "is non-finite."
        )

    total1.backward()

    grad1 = sam._gradient_norm(
        sam._optimizer_parameters(
            optimizer
        )
    )

    optimizer.first_step(
        zero_grad=True
    )

    # -----------------------------------------------------------------
    # SAM PASS 2
    # -----------------------------------------------------------------

    student.train()

    force_landmark_eval(
        student,
        crrf=False,
    )

    logits2 = student(
        image
    )

    ce2 = F.cross_entropy(
        logits2,
        labels,
    )

    pair2, active2 = (
        poster_pairwise_term(
            logits2,
            labels,
            targets,
        )
    )

    if active1 != active2:
        raise RuntimeError(
            "POSTER pairwise support "
            "changed between SAM passes."
        )

    total2 = (
        ce2
        if targets is None
        else (
            ce2
            + LAMBDA_PAIR
            * pair2
        )
    )

    if not bool(
        torch.isfinite(
            total2
        )
    ):
        raise FloatingPointError(
            "POSTER second SAM loss "
            "is non-finite."
        )

    total2.backward()

    grad2 = sam._gradient_norm(
        sam._optimizer_parameters(
            optimizer
        )
    )

    optimizer.second_step(
        zero_grad=True
    )

    return {
        "core1": float(
            ce1.detach().item()
        ),

        "core2": float(
            ce2.detach().item()
        ),

        "pair1": float(
            pair1.detach().item()
        ),

        "pair2": float(
            pair2.detach().item()
        ),

        "combined1": float(
            total1.detach().item()
        ),

        "combined2": float(
            total2.detach().item()
        ),

        "active": int(
            active1
        ),

        "grad1": float(
            grad1.detach().item()
        ),

        "grad2": float(
            grad2.detach().item()
        ),
    }


def train_poster_epoch(
    *,
    arm,
    student,
    optimizer,
    loader,
    device,
    epoch,
    target_map,
    resolver,
    max_batches,
    log_interval,
):
    core1 = 0.0
    core2 = 0.0

    pair1 = 0.0
    pair2 = 0.0

    combined1 = 0.0
    combined2 = 0.0

    grad1 = 0.0
    grad2 = 0.0

    samples = 0
    batches = 0
    active = 0

    sample_ids = []

    order_digest = hashlib.sha256()

    use_hn = ARMS[
        arm
    ][
        "hn"
    ]

    for batch_index, collated in enumerate(
        loader,
        start=1,
    ):
        if (
            max_batches is not None
            and batch_index
            > max_batches
        ):
            break

        for sample_id in collated.sample_id:
            sample_id = str(
                sample_id
            )

            sample_ids.append(
                sample_id
            )

            order_digest.update(
                sample_id.encode()
                + b"\0"
            )

        targets = None

        if use_hn:
            targets = (
                legacy.resolve_targets(
                    target_map,
                    "global_hn",
                    collated,
                    resolver,
                    device,
                )
            )

        image = (
            collated.views
            .student
            .image
            .to(
                device,
                non_blocking=True,
            )
        )

        labels = collated.label.to(
            device=device,
            dtype=torch.long,
            non_blocking=True,
        )

        result = poster_sam_step(
            student=student,
            optimizer=optimizer,
            image=image,
            labels=labels,
            targets=targets,
        )

        batch_size = int(
            labels.shape[0]
        )

        samples += batch_size
        batches += 1

        core1 += (
            result["core1"]
            * batch_size
        )

        core2 += (
            result["core2"]
            * batch_size
        )

        pair1 += result[
            "pair1"
        ]

        pair2 += result[
            "pair2"
        ]

        combined1 += result[
            "combined1"
        ]

        combined2 += result[
            "combined2"
        ]

        grad1 += result[
            "grad1"
        ]

        grad2 += result[
            "grad2"
        ]

        active += result[
            "active"
        ]

        if (
            batch_index == 1
            or batch_index
            % log_interval == 0
        ):
            print(
                f"[FACTORIAL TRAIN] "
                f"arm={arm} "
                f"epoch={epoch:03d} "
                f"batch={batch_index:05d} "
                f"ce1={result['core1']:.6f} "
                f"pair1={result['pair1']:.6f} "
                f"all1={result['combined1']:.6f} "
                f"ce2={result['core2']:.6f} "
                f"pair2={result['pair2']:.6f} "
                f"all2={result['combined2']:.6f} "
                f"active={result['active']} "
                f"grad1={result['grad1']:.4f} "
                f"grad2={result['grad2']:.4f}",
                flush=True,
            )

    if samples == 0:
        raise RuntimeError(
            "No POSTER training "
            "samples processed."
        )

    unique_samples = len(
        set(sample_ids)
    )

    if max_batches is None:
        if (
            samples != NTRAIN
            or unique_samples
            != NTRAIN
        ):
            raise RuntimeError(
                "POSTER shuffle exposure "
                "contract failed: "
                f"samples={samples}, "
                f"unique={unique_samples}"
            )

        expected_active = (
            NACTIVE
            if use_hn
            else 0
        )

        if active != expected_active:
            raise RuntimeError(
                "POSTER frozen-HN "
                "exposure failed: "
                f"observed={active}, "
                f"expected="
                f"{expected_active}"
            )

    return {
        "sample_count": int(
            samples
        ),

        "unique_sample_ids": int(
            unique_samples
        ),

        "batch_count": int(
            batches
        ),

        "sample_order_sha256": (
            order_digest.hexdigest()
        ),

        "active_exposures": int(
            active
        ),

        "mean_core1": (
            core1 / samples
        ),

        "mean_core2": (
            core2 / samples
        ),

        "mean_pair1": (
            pair1 / batches
        ),

        "mean_pair2": (
            pair2 / batches
        ),

        "mean_combined1": (
            combined1 / batches
        ),

        "mean_combined2": (
            combined2 / batches
        ),

        "mean_grad1": (
            grad1 / batches
        ),

        "mean_grad2": (
            grad2 / batches
        ),
    }


@torch.inference_mode()
def evaluate_poster(
    *,
    model,
    loader,
    device,
    max_batches,
):
    model.eval()

    force_landmark_eval(
        model,
        crrf=False,
    )

    metric = ClassificationMetricAccumulator(
        num_classes=7,
        calibration_bins=15,
    )

    for batch_index, collated in enumerate(
        loader,
        start=1,
    ):
        if (
            max_batches is not None
            and batch_index
            > max_batches
        ):
            break

        image = (
            collated.views
            .teacher
            .image
            .to(
                device,
                non_blocking=True,
            )
        )

        labels = collated.label.to(
            device=device,
            dtype=torch.long,
            non_blocking=True,
        )

        logits = model(
            image
        )

        metric.update(
            logits,
            labels,
        )

    return metric.compute()


# =============================================================================
# ONE ARM
# =============================================================================

def train_arm(args):
    arm = str(
        args.arm
    ).upper()

    if arm not in ARMS:
        raise ValueError(
            f"Unknown arm={arm}"
        )

    spec = ARMS[
        arm
    ]

    if not (
        1
        <= args.epochs
        <= FORMAL_EPOCH
    ):
        raise ValueError(
            "epochs must lie in [1,40]."
        )

    train_indices = (
        legacy.load_indices(
            legacy.TRAIN_IDX,
            NTRAIN,
        )
    )

    val_indices = (
        legacy.load_indices(
            legacy.VAL_IDX,
            NVAL,
        )
    )

    recipe = (
        get_frozen_training_recipe(
            "rafdb"
        )
    )

    if (
        recipe.source_sha256
        != RECIPE_SHA
    ):
        raise RuntimeError(
            "Frozen RAF recipe "
            "SHA changed."
        )

    if (
        recipe.sampling_policy
        != "shuffle"
    ):
        raise RuntimeError(
            "Factorial requires "
            "shuffle sampling."
        )

    if spec["hn"]:
        if file_sha256(
            MAP
        ) != MAP_SHA:
            raise RuntimeError(
                "Frozen HN map SHA "
                "changed."
            )

    batch_size = (
        recipe.batch_size
        if args.batch_size
        is None
        else args.batch_size
    )

    workers = (
        recipe.workers
        if args.workers
        is None
        else args.workers
    )

    output_dir = (
        Path(
            args.output_root
        )
        .resolve()
        / arm
    )

    checkpoint_dir = (
        output_dir
        / "checkpoints"
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_path = (
        output_dir
        / "history.jsonl"
    )

    if (
        history_path.exists()
        and not args.allow_existing
    ):
        raise RuntimeError(
            "Output already contains "
            f"a run: {output_dir}"
        )

    config = exp.RRLExperimentConfig(
        dataset="rafdb",
        output_dir=output_dir,

        seed=SEED,
        device=args.device,

        epochs=args.epochs,
        patience=200,

        batch_size=batch_size,
        workers=workers,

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

        # Retain historical config.
        # With no rectifier this contributes
        # no decision-side regional loss.
        lambda_regional=0.5,

        initial_residual_scale=0.128,

        classification_fusion_enabled=False,
        decision_rectifier_enabled=False,

        max_train_batches=(
            args.max_train_batches
        ),

        max_evaluation_batches=(
            args.max_eval_batches
        ),

        log_interval=(
            args.log_interval
        ),

        resume=None,

        evaluation_split_override=(
            "train"
        ),

        train_indices=train_indices,

        evaluation_indices=(
            val_indices
        ),

        deterministic=True,
    )

    config.validate()

    # Every arm begins from the exact same
    # seed in an independent process.
    exp.seed_everything(
        SEED,
        deterministic=True,
    )

    device = torch.device(
        args.device
    )

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA unavailable."
            )

        torch.cuda.set_device(
            device
        )

        torch.cuda.empty_cache()

    loaders = build_locked_dataloaders(
        recipe=recipe,
        seed=SEED,

        batch_size=batch_size,
        workers=workers,

        train_indices=(
            train_indices
        ),

        evaluation_split="train",

        evaluation_indices=(
            val_indices
        ),

        pin_memory=(
            device.type
            == "cuda"
        ),
    )

    if (
        len(
            loaders.train_dataset
        )
        != NTRAIN
        or len(
            loaders.evaluation_dataset
        )
        != NVAL
    ):
        raise RuntimeError(
            "Locked split sizes changed."
        )

    resolver = legacy.build_resolver(
        loaders.train_dataset
    )

    student, metadata = build_arm_model(
        arm,
        device,
    )

    full_initial_sha = model_sha256(
        student
    )

    baseline_initial_sha = model_sha256(
        shared_baseline(
            student,
            crrf=spec["crrf"],
        )
    )

    params = parameter_report(
        student,
        crrf=spec["crrf"],
    )

    teacher = None
    objective = None

    if spec["crrf"]:
        teacher, teacher_metadata = (
            build_locked_rrl_poster(
                num_classes=7,
                device=device,

                crrf_enabled=True,

                initial_residual_scale=0.128,

                classification_fusion_enabled=False,

                decision_rectifier_enabled=False,
            )
        )

        if metadata != teacher_metadata:
            raise RuntimeError(
                "Student/teacher "
                "metadata mismatch."
            )

        from rrlfer.training.ema import (
            prepare_ema_teacher,
        )

        prepare_ema_teacher(
            student,
            teacher,
        )

        objective = (
            exp.create_objective(
                num_classes=7,
                config=config,
                device=device,
            )
        )

        if (
            args.max_train_batches
            is None
            and full_initial_sha
            != EXPECTED_RRL_INITIAL_SHA
        ):
            raise RuntimeError(
                "Fresh CRRF initialization "
                "does not reproduce historical "
                "Gate-B initialization.\n"
                f"actual={full_initial_sha}\n"
                f"expected="
                f"{EXPECTED_RRL_INITIAL_SHA}"
            )

    optimizer = exp.create_optimizer(
        student=student,
        config=config,
    )

    ownership = (
        exp.assert_optimizer_partition(
            student=student,

            optimizer=optimizer,

            decision_optimizer=None,

            require_decision=False,
        )
    )

    scheduler = (
        torch.optim.lr_scheduler
        .ExponentialLR(
            optimizer.base_optimizer,

            gamma=(
                recipe.scheduler_gamma
            ),
        )
    )

    target_map = None

    if spec["hn"]:
        target_map = (
            FrozenPairwiseTargetMap(
                path=MAP,
                num_classes=7,

                expected_sha256=(
                    MAP_SHA
                ),
            )
        )

    provenance = {
        "experiment": (
            "CRRF-HN-2x2-Factorial"
        ),

        "arm": arm,

        "description": (
            spec["description"]
        ),

        "seed": SEED,

        "crrf_aux": bool(
            spec["crrf"]
        ),

        "frozen_global_hn": bool(
            spec["hn"]
        ),

        "lambda_pair": (
            LAMBDA_PAIR
            if spec["hn"]
            else 0.0
        ),

        "official_test_used": False,

        "evaluation_split": "train",

        "train_count": NTRAIN,
        "internal_val_count": NVAL,

        "frozen_hn_active_count": (
            NACTIVE
            if spec["hn"]
            else 0
        ),

        "frozen_map_sha256": (
            MAP_SHA
            if spec["hn"]
            else None
        ),

        "initial_student_sha256": (
            full_initial_sha
        ),

        "initial_shared_baseline_sha256": (
            baseline_initial_sha
        ),

        "parameter_report": params,

        "recipe_sha256": (
            recipe.source_sha256
        ),

        "train_indices_sha256": (
            legacy.fsha(
                legacy.TRAIN_IDX
            )
        ),

        "validation_indices_sha256": (
            legacy.fsha(
                legacy.VAL_IDX
            )
        ),

        "factorial_runner_sha256": (
            file_sha256(
                Path(__file__)
            )
        ),

        "legacy_gate_b_runner_sha256": (
            file_sha256(
                ROOT
                / "scripts/"
                  "train_frcpt_gate_b.py"
            )
        ),

        "sampling_policy": (
            recipe.sampling_policy
        ),

        "optimizer_ownership": (
            ownership
        ),

        "cuda_visible_devices": (
            os.environ.get(
                "CUDA_VISIBLE_DEVICES",
                "UNSET",
            )
        ),

        "independent_process": True,

        "inference_classification_path": (
            "exact POSTER++ logits"
            if not spec["crrf"]
            else (
                "protected POSTER++ global logits; "
                "CRRF fusion disabled; "
                "rectifier disabled"
            )
        ),

        "retrain_rationale": (
            "All four factorial cells are "
            "trained fresh through one runner "
            "and one evaluation contract to "
            "avoid mixed-harness comparisons."
        ),

        "config": (
            exp.config_to_dict(
                config
            )
        ),
    }

    (
        output_dir
        / "resolved_config.json"
    ).write_text(
        json.dumps(
            provenance,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print("=" * 100)
    print("CRRF × GLOBAL-HN FACTORIAL")
    print("=" * 100)

    print("arm                  :", arm)
    print(
        "description          :",
        spec["description"],
    )
    print(
        "CRRF-Aux             :",
        spec["crrf"],
    )
    print(
        "Frozen Global-HN     :",
        spec["hn"],
    )
    print(
        "lambda_pair          :",
        LAMBDA_PAIR
        if spec["hn"]
        else 0.0,
    )
    print(
        "train                :",
        NTRAIN,
    )
    print(
        "internal validation  :",
        NVAL,
    )
    print(
        "official RAF test    : NO"
    )

    print(
        "initial model SHA    :",
        full_initial_sha,
    )

    print(
        "shared baseline SHA  :",
        baseline_initial_sha,
    )

    print(
        "total params         :",
        params[
            "total_parameters"
        ],
    )

    print(
        "trainable params     :",
        params[
            "trainable_parameters"
        ],
    )

    print("=" * 100)

    history = []

    # Secondary/deployment checkpoint selection.
    # Strict > preserves the earliest epoch on exact ties.
    best_macro_f1 = float("-inf")
    best_macro_f1_epoch = None

    # Descriptive only.
    best_accuracy = float("-inf")
    best_accuracy_epoch = None

    for epoch_index in range(
        args.epochs
    ):
        epoch = epoch_index + 1

        set_locked_dataset_epoch(
            loaders.train_dataset,
            epoch_index,
        )

        if spec["crrf"]:
            historical_arm = (
                "global_hn"
                if spec["hn"]
                else "control"
            )

            training = legacy.train_epoch(
                arm=historical_arm,

                student=student,
                teacher=teacher,

                objective=objective,
                optimizer=optimizer,

                loader=(
                    loaders.train_loader
                ),

                device=device,

                epoch=epoch,

                target_map=target_map,

                resolver=resolver,

                max_batches=(
                    args.max_train_batches
                ),

                log_interval=(
                    args.log_interval
                ),
            )

            validation = (
                legacy.evaluate_global(
                    student,
                    loaders.evaluation_loader,
                    device,
                    args.max_eval_batches,
                )
            )

        else:
            training = train_poster_epoch(
                arm=arm,

                student=student,
                optimizer=optimizer,

                loader=(
                    loaders.train_loader
                ),

                device=device,

                epoch=epoch,

                target_map=target_map,

                resolver=resolver,

                max_batches=(
                    args.max_train_batches
                ),

                log_interval=(
                    args.log_interval
                ),
            )

            validation = evaluate_poster(
                model=student,

                loader=(
                    loaders
                    .evaluation_loader
                ),

                device=device,

                max_batches=(
                    args.max_eval_batches
                ),
            )

        scheduler.step()

        record = {
            "epoch": epoch,

            "training": training,

            "validation": validation,
        }

        history.append(
            record
        )

        with history_path.open(
            "a",
            encoding="utf-8",
        ) as handle:
            handle.write(
                json.dumps(
                    record,
                    sort_keys=True,
                )
                + "\n"
            )

        print(
            f"[FACTORIAL EVAL] "
            f"arm={arm} "
            f"epoch={epoch:03d} "
            f"acc="
            f"{validation['accuracy']:.6f} "
            f"mf1="
            f"{validation['macro_f1']:.6f} "
            f"active="
            f"{training['active_exposures']} "
            f"order="
            f"{training['sample_order_sha256'][:12]}",
            flush=True,
        )

        checkpoint = {
            "format_version": 1,

            "architecture": (
                "CRRF-HN-2x2-Factorial"
            ),

            "arm": arm,

            "model_kind": (
                "rrl_crrf"
                if spec["crrf"]
                else "posterv2"
            ),

            "epoch": epoch_index,

            "student_state": (
                student.state_dict()
            ),

            "teacher_state": (
                teacher.state_dict()
                if teacher is not None
                else None
            ),

            "objective_state": (
                objective.state_dict()
                if objective is not None
                else None
            ),

            "core_optimizer_state": (
                optimizer.state_dict()
            ),

            "core_scheduler_state": (
                scheduler.state_dict()
            ),

            "provenance": provenance,

            "history": history,
        }

        exp._atomic_torch_save(
            checkpoint,

            checkpoint_dir
            / "last_checkpoint.pth",
        )

        current_macro_f1 = float(
            validation["macro_f1"]
        )

        if current_macro_f1 > best_macro_f1:
            best_macro_f1 = current_macro_f1
            best_macro_f1_epoch = epoch

            exp._atomic_torch_save(
                checkpoint,

                checkpoint_dir
                / "best_macro_f1.pth",
            )

            print(
                f"[HN200 SELECT] "
                f"arm={arm} "
                f"new_best_mf1_epoch={epoch:03d} "
                f"mf1={best_macro_f1:.8f}",
                flush=True,
            )

        current_accuracy = float(
            validation["accuracy"]
        )

        if current_accuracy > best_accuracy:
            best_accuracy = current_accuracy
            best_accuracy_epoch = epoch

            exp._atomic_torch_save(
                checkpoint,

                checkpoint_dir
                / "best_accuracy.pth",
            )

        if epoch in (
            40,
            100,
            150,
            200,
        ):
            exp._atomic_torch_save(
                checkpoint,

                checkpoint_dir
                / f"epoch_{epoch:03d}.pth",
            )

    summary = {
        "status": "PASS",

        "arm": arm,

        "description": (
            spec["description"]
        ),

        "epochs": args.epochs,

        "initial_student_sha256": (
            full_initial_sha
        ),

        "initial_shared_baseline_sha256": (
            baseline_initial_sha
        ),

        "parameter_report": params,

        "best_macro_f1": float(
            best_macro_f1
        ),

        "best_macro_f1_epoch": (
            int(best_macro_f1_epoch)
            if best_macro_f1_epoch is not None
            else None
        ),

        "best_accuracy": float(
            best_accuracy
        ),

        "best_accuracy_epoch": (
            int(best_accuracy_epoch)
            if best_accuracy_epoch is not None
            else None
        ),

        "last_training": (
            history[-1][
                "training"
            ]
        ),

        "last_validation": (
            history[-1][
                "validation"
            ]
        ),
    }

    (
        output_dir
        / "training_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print(
        "FACTORIAL ARM RUN: PASS"
    )


# =============================================================================
# FORMAL EPOCH-40 EVALUATION
# =============================================================================

def build_eval_model(
    arm,
    checkpoint,
    device,
):
    spec = ARMS[
        arm
    ]

    model, _ = build_arm_model(
        arm,
        device,
    )

    model.load_state_dict(
        checkpoint[
            "student_state"
        ],
        strict=True,
    )

    model.eval()

    force_landmark_eval(
        model,
        crrf=spec["crrf"],
    )

    return model


@torch.inference_mode()
def collect_eval_predictions(
    *,
    arm,
    model,
    loader,
    device,
):
    spec = ARMS[
        arm
    ]

    logits_store = []
    labels_store = []
    ids_store = []

    for collated in loader:
        image = (
            collated.views
            .teacher
            .image
            .to(
                device,
                non_blocking=True,
            )
        )

        labels = collated.label.to(
            device=device,
            dtype=torch.long,
            non_blocking=True,
        )

        if spec["crrf"]:
            support = (
                collated.views
                .teacher
                .valid_support
                .to(
                    device,
                    non_blocking=True,
                )
            )

            output = model(
                image,

                face_support=support,

                enable_crrf=True,

                enable_classification_fusion=False,

                enable_decision_rectifier=False,

                detach_reliability_for_fusion=True,
            )

            legacy.assert_global_only(
                output
            )

            logits = (
                output.baseline_logits
            )

        else:
            logits = model(
                image
            )

        logits_store.append(
            logits.cpu()
        )

        labels_store.append(
            labels.cpu()
        )

        ids_store.extend(
            [
                str(x)
                for x in collated.sample_id
            ]
        )

    logits = torch.cat(
        logits_store
    )

    labels = torch.cat(
        labels_store
    ).long()

    if len(labels) != NVAL:
        raise RuntimeError(
            "Formal validation N changed: "
            f"{len(labels)}"
        )

    log_probs = F.log_softmax(
        logits,
        dim=1,
    )

    nll = (
        -log_probs[
            torch.arange(
                len(labels)
            ),
            labels,
        ]
    ).numpy()

    probabilities = F.softmax(
        logits,
        dim=1,
    ).numpy()

    prediction = logits.argmax(
        dim=1
    ).numpy()

    y = labels.numpy()

    accuracy = float(
        (
            prediction == y
        ).mean()
    )

    macro_f1 = float(
        f1_score(
            y,
            prediction,

            labels=list(
                range(7)
            ),

            average="macro",

            zero_division=0,
        )
    )

    per_class_recall = (
        recall_score(
            y,
            prediction,

            labels=list(
                range(7)
            ),

            average=None,

            zero_division=0,
        )
        .astype(
            np.float64
        )
        .tolist()
    )

    return {
        "sample_id": np.asarray(
            ids_store,
            dtype=str,
        ),

        "labels": y,

        "logits": logits.numpy(),

        "probabilities": probabilities,

        "nll": nll,

        "prediction": prediction,

        "accuracy": accuracy,

        "macro_f1": macro_f1,

        "mean_nll": float(
            nll.mean()
        ),

        "per_class_recall": (
            per_class_recall
        ),
    }


def evaluate_factorial(args):
    output_root = Path(
        args.output_root
    ).resolve()

    checkpoints = {}

    for arm in ARMS:
        path = (
            output_root
            / arm
            / "checkpoints"
            / "epoch_040.pth"
        )

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing formal "
                f"checkpoint: {path}"
            )

        checkpoint = torch.load(
            path,
            map_location="cpu",
        )

        if (
            checkpoint.get(
                "architecture"
            )
            != "CRRF-HN-2x2-Factorial"
        ):
            raise RuntimeError(
                f"{arm}: wrong architecture."
            )

        if (
            checkpoint.get(
                "arm"
            )
            != arm
        ):
            raise RuntimeError(
                f"{arm}: arm mismatch."
            )

        if (
            int(
                checkpoint[
                    "epoch"
                ]
            )
            + 1
            != FORMAL_EPOCH
        ):
            raise RuntimeError(
                f"{arm}: not epoch 40."
            )

        provenance = checkpoint[
            "provenance"
        ]

        if bool(
            provenance[
                "official_test_used"
            ]
        ):
            raise RuntimeError(
                "OFFICIAL TEST USED. ABORT."
            )

        if (
            provenance[
                "evaluation_split"
            ]
            != "train"
        ):
            raise RuntimeError(
                "Evaluation split is not "
                "internal train partition."
            )

        if ARMS[arm]["hn"]:
            if (
                provenance[
                    "frozen_map_sha256"
                ]
                != MAP_SHA
            ):
                raise RuntimeError(
                    f"{arm}: HN map SHA "
                    "mismatch."
                )

        checkpoints[
            arm
        ] = (
            path,
            checkpoint,
        )

    # -----------------------------------------------------------------
    # Cross-arm provenance
    # -----------------------------------------------------------------

    baseline_shas = {
        arm: checkpoints[
            arm
        ][1][
            "provenance"
        ][
            "initial_shared_baseline_sha256"
        ]
        for arm in ARMS
    }

    if len(
        set(
            baseline_shas.values()
        )
    ) != 1:
        raise RuntimeError(
            "Initial shared POSTER++ "
            "states differ across arms:\n"
            + json.dumps(
                baseline_shas,
                indent=2,
            )
        )

    # F00/F01 must have identical topology.
    p00 = checkpoints[
        "F00"
    ][1][
        "provenance"
    ][
        "parameter_report"
    ]

    p01 = checkpoints[
        "F01"
    ][1][
        "provenance"
    ][
        "parameter_report"
    ]

    if p00 != p01:
        raise RuntimeError(
            "F00/F01 parameter topology differs."
        )

    # F10/F11 must have identical topology.
    p10 = checkpoints[
        "F10"
    ][1][
        "provenance"
    ][
        "parameter_report"
    ]

    p11 = checkpoints[
        "F11"
    ][1][
        "provenance"
    ][
        "parameter_report"
    ]

    if p10 != p11:
        raise RuntimeError(
            "F10/F11 parameter topology differs."
        )

    # All epoch-wise training orders must match.
    order_hashes = {}

    for arm, (
        _,
        checkpoint,
    ) in checkpoints.items():
        order_hashes[
            arm
        ] = [
            row[
                "training"
            ][
                "sample_order_sha256"
            ]
            for row in checkpoint[
                "history"
            ]
        ]

    reference_order = order_hashes[
        "F00"
    ]

    for arm in (
        "F10",
        "F01",
        "F11",
    ):
        if (
            order_hashes[
                arm
            ]
            != reference_order
        ):
            raise RuntimeError(
                f"Training sample-order "
                f"mismatch: F00 vs {arm}"
            )

    # -----------------------------------------------------------------
    # Locked internal-validation loader
    # -----------------------------------------------------------------

    recipe = (
        get_frozen_training_recipe(
            "rafdb"
        )
    )

    val_indices = (
        legacy.load_indices(
            legacy.VAL_IDX,
            NVAL,
        )
    )

    (
        eval_loader,
        eval_dataset,
        resolved_indices,
    ) = build_locked_evaluation_loader(
        protocol_key=(
            recipe.protocol_key
        ),

        split="train",

        batch_size=64,

        workers=2,

        seed=SEED,

        indices=val_indices,

        pin_memory=True,
    )

    if len(
        eval_dataset
    ) != NVAL:
        raise RuntimeError(
            "Internal validation size changed."
        )

    device = torch.device(
        args.device
    )

    results = {}

    for arm in (
        "F00",
        "F10",
        "F01",
        "F11",
    ):
        print(
            f"[FORMAL EVAL] {arm}",
            flush=True,
        )

        model = build_eval_model(
            arm,
            checkpoints[
                arm
            ][1],
            device,
        )

        results[
            arm
        ] = (
            collect_eval_predictions(
                arm=arm,
                model=model,

                loader=eval_loader,

                device=device,
            )
        )

        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # -----------------------------------------------------------------
    # Exact paired alignment
    # -----------------------------------------------------------------

    reference_ids = results[
        "F00"
    ][
        "sample_id"
    ]

    reference_labels = results[
        "F00"
    ][
        "labels"
    ]

    for arm in (
        "F10",
        "F01",
        "F11",
    ):
        if not np.array_equal(
            results[
                arm
            ][
                "sample_id"
            ],
            reference_ids,
        ):
            raise RuntimeError(
                f"{arm}: validation sample "
                "order differs."
            )

        if not np.array_equal(
            results[
                arm
            ][
                "labels"
            ],
            reference_labels,
        ):
            raise RuntimeError(
                f"{arm}: validation labels differ."
            )

    # -----------------------------------------------------------------
    # PREDECLARED PAIRED STATISTICS
    # -----------------------------------------------------------------

    n00 = results[
        "F00"
    ][
        "nll"
    ]

    n10 = results[
        "F10"
    ][
        "nll"
    ]

    n01 = results[
        "F01"
    ][
        "nll"
    ]

    n11 = results[
        "F11"
    ][
        "nll"
    ]

    d11_00 = (
        n11 - n00
    )

    d11_10 = (
        n11 - n10
    )

    d11_01 = (
        n11 - n01
    )

    interaction = (
        n11
        - n10
        - n01
        + n00
    )

    stat_11_00 = (
        paired_bootstrap_mean(
            d11_00,
            seed_offset=100,
        )
    )

    stat_11_10 = (
        paired_bootstrap_mean(
            d11_10,
            seed_offset=200,
        )
    )

    stat_11_01 = (
        paired_bootstrap_mean(
            d11_01,
            seed_offset=300,
        )
    )

    stat_interaction = (
        paired_bootstrap_mean(
            interaction,
            seed_offset=400,
        )
    )

    complete_effect_pass = bool(
        stat_11_00[
            "ci95"
        ][1] < 0.0
    )

    hn_earns_place_given_crrf = bool(
        stat_11_10[
            "ci95"
        ][1] < 0.0
    )

    crrf_earns_place_given_hn = bool(
        stat_11_01[
            "ci95"
        ][1] < 0.0
    )

    synergy_pass = bool(
        stat_interaction[
            "ci95"
        ][1] < 0.0
    )

    best_parent_acc = max(
        results[
            "F10"
        ][
            "accuracy"
        ],
        results[
            "F01"
        ][
            "accuracy"
        ],
    )

    best_parent_mf1 = max(
        results[
            "F10"
        ][
            "macro_f1"
        ],
        results[
            "F01"
        ][
            "macro_f1"
        ],
    )

    acc_protection = bool(
        results[
            "F11"
        ][
            "accuracy"
        ]
        >= (
            best_parent_acc
            - ACC_PROTECTION_PP
            / 100.0
        )
    )

    mf1_protection = bool(
        results[
            "F11"
        ][
            "macro_f1"
        ]
        >= (
            best_parent_mf1
            - MF1_PROTECTION_PP
            / 100.0
        )
    )

    both_components_earn_place = bool(
        hn_earns_place_given_crrf
        and crrf_earns_place_given_hn
    )

    architecture_gate_pass = bool(
        complete_effect_pass
        and both_components_earn_place
        and acc_protection
        and mf1_protection
    )

    if architecture_gate_pass:
        if synergy_pass:
            verdict = (
                "PASS_COMPLETE_MODEL_"
                "BOTH_COMPONENTS_EARNED_"
                "SYNERGY_SUPPORTED"
            )
        else:
            verdict = (
                "PASS_COMPLETE_MODEL_"
                "BOTH_COMPONENTS_EARNED_"
                "NO_SYNERGY_CLAIM"
            )

    elif (
        complete_effect_pass
        and acc_protection
        and mf1_protection
    ):
        verdict = (
            "PARTIAL_COMPLETE_MODEL_"
            "BEATS_BASELINE_BUT_ONE_OR_BOTH_"
            "COMPONENTS_NOT_INDEPENDENTLY_EARNED"
        )

    else:
        verdict = (
            "FAIL_FACTORIAL_ARCHITECTURE_GATE"
        )

    # -----------------------------------------------------------------
    # Save per-sample evidence
    # -----------------------------------------------------------------

    npz_path = (
        output_root
        / "factorial_epoch40_per_sample.npz"
    )

    np.savez_compressed(
        npz_path,

        sample_id=reference_ids,

        label=reference_labels,

        nll_F00=n00,
        nll_F10=n10,
        nll_F01=n01,
        nll_F11=n11,

        d11_00=d11_00,
        d11_10=d11_10,
        d11_01=d11_01,

        interaction=interaction,

        logits_F00=results[
            "F00"
        ][
            "logits"
        ],

        logits_F10=results[
            "F10"
        ][
            "logits"
        ],

        logits_F01=results[
            "F01"
        ][
            "logits"
        ],

        logits_F11=results[
            "F11"
        ][
            "logits"
        ],
    )

    # -----------------------------------------------------------------
    # Serializable report
    # -----------------------------------------------------------------

    arm_metrics = {}

    for arm in (
        "F00",
        "F10",
        "F01",
        "F11",
    ):
        arm_metrics[
            arm
        ] = {
            "description": (
                ARMS[
                    arm
                ][
                    "description"
                ]
            ),

            "accuracy": (
                results[
                    arm
                ][
                    "accuracy"
                ]
            ),

            "macro_f1": (
                results[
                    arm
                ][
                    "macro_f1"
                ]
            ),

            "mean_nll": (
                results[
                    arm
                ][
                    "mean_nll"
                ]
            ),

            "per_class_recall": (
                results[
                    arm
                ][
                    "per_class_recall"
                ]
            ),

            "parameter_report": (
                checkpoints[
                    arm
                ][1][
                    "provenance"
                ][
                    "parameter_report"
                ]
            ),
        }

    payload = {
        "experiment": (
            "CRRF-HN-2x2-Factorial"
        ),

        "formal_epoch": (
            FORMAL_EPOCH
        ),

        "seed": SEED,

        "official_test_used": False,

        "bootstrap": {
            "replicates": (
                BOOTSTRAPS
            ),

            "seed": (
                BOOTSTRAP_SEED
            ),

            "method": (
                "paired sample-level "
                "percentile bootstrap"
            ),
        },

        "arm_metrics": (
            arm_metrics
        ),

        "initial_shared_baseline_sha256": (
            baseline_shas[
                "F00"
            ]
        ),

        "training_order_contract": (
            "PASS"
        ),

        "paired_tests": {
            "F11_minus_F00": (
                stat_11_00
            ),

            "F11_minus_F10": (
                stat_11_10
            ),

            "F11_minus_F01": (
                stat_11_01
            ),

            "factorial_interaction": (
                stat_interaction
            ),
        },

        "predeclared_gates": {
            "complete_model_effect": {
                "rule": (
                    "upper95(mean "
                    "NLL_F11-NLL_F00) < 0"
                ),

                "pass": (
                    complete_effect_pass
                ),
            },

            "hn_earns_place_given_crrf": {
                "rule": (
                    "upper95(mean "
                    "NLL_F11-NLL_F10) < 0"
                ),

                "pass": (
                    hn_earns_place_given_crrf
                ),
            },

            "crrf_earns_place_given_hn": {
                "rule": (
                    "upper95(mean "
                    "NLL_F11-NLL_F01) < 0"
                ),

                "pass": (
                    crrf_earns_place_given_hn
                ),
            },

            "synergy": {
                "rule": (
                    "upper95(mean "
                    "factorial interaction) < 0"
                ),

                "pass": (
                    synergy_pass
                ),

                "required_for_architecture_pass": (
                    False
                ),
            },

            "accuracy_protection": {
                "rule": (
                    "F11 >= best parent "
                    "- 0.10 pp"
                ),

                "pass": (
                    acc_protection
                ),
            },

            "macro_f1_protection": {
                "rule": (
                    "F11 >= best parent "
                    "- 0.20 pp"
                ),

                "pass": (
                    mf1_protection
                ),
            },

            "both_components_earn_place": (
                both_components_earn_place
            ),

            "architecture_gate_pass": (
                architecture_gate_pass
            ),
        },

        "formal_verdict": verdict,

        "per_sample_artifact": {
            "path": str(
                npz_path
            ),

            "sha256": (
                file_sha256(
                    npz_path
                )
            ),
        },
    }

    json_path = (
        output_root
        / "factorial_epoch40_formal_result.json"
    )

    json_path.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    # -----------------------------------------------------------------
    # Human-readable report
    # -----------------------------------------------------------------

    print()
    print("=" * 116)
    print(
        "CRRF × GLOBAL-HN "
        "2×2 FACTORIAL — FORMAL EPOCH 40"
    )
    print("=" * 116)

    print(
        f"{'Arm':5s} "
        f"{'Acc%':>10s} "
        f"{'MF1%':>10s} "
        f"{'NLL':>12s} "
        f"{'Trainable Params':>18s}"
    )

    for arm in (
        "F00",
        "F10",
        "F01",
        "F11",
    ):
        row = arm_metrics[
            arm
        ]

        print(
            f"{arm:5s} "
            f"{100*row['accuracy']:10.4f} "
            f"{100*row['macro_f1']:10.4f} "
            f"{row['mean_nll']:12.6f} "
            f"{row['parameter_report']['trainable_parameters']:18d}"
        )

    print()
    print("-" * 116)
    print("PAIRED NLL TESTS")
    print("-" * 116)

    for name, stat in (
        (
            "F11 - F00",
            stat_11_00,
        ),
        (
            "F11 - F10",
            stat_11_10,
        ),
        (
            "F11 - F01",
            stat_11_01,
        ),
        (
            "Interaction",
            stat_interaction,
        ),
    ):
        print(
            f"{name:16s} "
            f"mean={stat['mean']:+.8f} "
            f"CI95=["
            f"{stat['ci95'][0]:+.8f}, "
            f"{stat['ci95'][1]:+.8f}]"
        )

    print()
    print("-" * 116)
    print("PREDECLARED GATES")
    print("-" * 116)

    print(
        "Complete F11 vs F00       :",
        "PASS"
        if complete_effect_pass
        else "FAIL",
    )

    print(
        "HN earns place | CRRF     :",
        "PASS"
        if hn_earns_place_given_crrf
        else "FAIL",
    )

    print(
        "CRRF earns place | HN     :",
        "PASS"
        if crrf_earns_place_given_hn
        else "FAIL",
    )

    print(
        "Synergy claim             :",
        "PASS"
        if synergy_pass
        else "NO",
    )

    print(
        "Accuracy protection       :",
        "PASS"
        if acc_protection
        else "FAIL",
    )

    print(
        "Macro-F1 protection       :",
        "PASS"
        if mf1_protection
        else "FAIL",
    )

    print(
        "Both components earned    :",
        "YES"
        if both_components_earn_place
        else "NO",
    )

    print()
    print(
        "FORMAL ARCHITECTURE GATE  :",
        "PASS"
        if architecture_gate_pass
        else "FAIL",
    )

    print(
        "FORMAL VERDICT            :",
        verdict,
    )

    print()
    print(
        "Official RAF-DB test used : NO"
    )

    print(
        "Initial POSTER++ SHA      :",
        baseline_shas[
            "F00"
        ],
    )

    print(
        "Training-order contract   : PASS"
    )

    print(
        "Saved JSON                :",
        json_path,
    )

    print(
        "Saved paired artifact     :",
        npz_path,
    )

    print("=" * 116)


# =============================================================================
# INDEPENDENT-PROCESS SUITE LAUNCHER
# =============================================================================

def run_process(
    *,
    arm,
    gpu,
    args,
):
    output_root = Path(
        args.output_root
    ).resolve()

    log_path = (
        output_root
        / f"{arm}_console.txt"
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    command = [
        sys.executable,
        "-B",
        str(
            Path(__file__).resolve()
        ),

        "train",

        "--arm",
        arm,

        "--output-root",
        str(
            output_root
        ),

        "--epochs",
        str(
            args.epochs
        ),

        "--device",
        "cuda:0",

        "--log-interval",
        str(
            args.log_interval
        ),
    ]

    if args.batch_size is not None:
        command.extend(
            [
                "--batch-size",
                str(
                    args.batch_size
                ),
            ]
        )

    if args.workers is not None:
        command.extend(
            [
                "--workers",
                str(
                    args.workers
                ),
            ]
        )

    if (
        args.max_train_batches
        is not None
    ):
        command.extend(
            [
                "--max-train-batches",
                str(
                    args.max_train_batches
                ),
            ]
        )

    if (
        args.max_eval_batches
        is not None
    ):
        command.extend(
            [
                "--max-eval-batches",
                str(
                    args.max_eval_batches
                ),
            ]
        )

    env = os.environ.copy()

    # Each child sees exactly one physical GPU
    # and therefore uses local cuda:0.
    env[
        "CUDA_VISIBLE_DEVICES"
    ] = str(
        gpu
    )

    handle = log_path.open(
        "w",
        encoding="utf-8",
    )

    process = subprocess.Popen(
        command,

        stdout=handle,
        stderr=subprocess.STDOUT,

        cwd=str(ROOT),

        env=env,
    )

    return (
        process,
        handle,
        log_path,
    )


def wait_pair(
    pair,
):
    pending = list(
        pair
    )

    failed = None

    while pending:
        for item in list(
            pending
        ):
            process, _, log_path = (
                item
            )

            code = process.poll()

            if code is None:
                continue

            pending.remove(
                item
            )

            if code != 0:
                failed = (
                    code,
                    log_path,
                )

                break

        if failed is not None:
            for (
                process,
                _,
                _,
            ) in pending:
                if process.poll() is None:
                    process.terminate()

            for (
                process,
                handle,
                _,
            ) in pair:
                try:
                    process.wait(
                        timeout=30
                    )
                except Exception:
                    if (
                        process.poll()
                        is None
                    ):
                        process.kill()

                handle.close()

            raise RuntimeError(
                "Factorial child failed: "
                f"code={failed[0]}, "
                f"log={failed[1]}"
            )

        if pending:
            time.sleep(
                10
            )

    for (
        process,
        handle,
        _,
    ) in pair:
        process.wait()
        handle.close()


def suite(args):
    output_root = Path(
        args.output_root
    ).resolve()

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 100)
    print(
        "CRRF × HN FACTORIAL SUITE"
    )
    print("=" * 100)

    print(
        "Stage 1:"
        " GPU0=F00, GPU1=F01"
    )

    print(
        "Stage 2:"
        " GPU0=F11, GPU1=F10"
    )

    print(
        "Each arm runs in an "
        "independent Python process."
    )

    print(
        "Official RAF-DB test: NO"
    )

    print("=" * 100)

    # -------------------------------------------------------------
    # Stage 1
    # -------------------------------------------------------------

    f00 = run_process(
        arm="F00",
        gpu=0,
        args=args,
    )

    f01 = run_process(
        arm="F01",
        gpu=1,
        args=args,
    )

    print(
        "Started F00 PID=",
        f00[0].pid,
        "log=",
        f00[2],
    )

    print(
        "Started F01 PID=",
        f01[0].pid,
        "log=",
        f01[2],
    )

    wait_pair(
        [
            f00,
            f01,
        ]
    )

    print(
        "Stage 1 complete.",
        flush=True,
    )

    # -------------------------------------------------------------
    # Stage 2
    # -------------------------------------------------------------

    f11 = run_process(
        arm="F11",
        gpu=0,
        args=args,
    )

    f10 = run_process(
        arm="F10",
        gpu=1,
        args=args,
    )

    print(
        "Started F11 PID=",
        f11[0].pid,
        "log=",
        f11[2],
    )

    print(
        "Started F10 PID=",
        f10[0].pid,
        "log=",
        f10[2],
    )

    wait_pair(
        [
            f11,
            f10,
        ]
    )

    print(
        "Stage 2 complete.",
        flush=True,
    )

    # Smoke suites intentionally stop here.
    if args.epochs != FORMAL_EPOCH:
        print()
        print(
            "NON-FORMAL SUITE COMPLETE."
        )
        print(
            "Formal evaluator skipped "
            "because epochs != 40."
        )
        return

    # -------------------------------------------------------------
    # Formal evaluator in another fresh process
    # -------------------------------------------------------------

    evaluator_log = (
        output_root
        / "formal_evaluator_console.txt"
    )

    command = [
        sys.executable,
        "-B",
        str(
            Path(__file__).resolve()
        ),

        "evaluate",

        "--output-root",
        str(
            output_root
        ),

        "--device",
        "cuda:0",
    ]

    env = os.environ.copy()

    env[
        "CUDA_VISIBLE_DEVICES"
    ] = "0"

    with evaluator_log.open(
        "w",
        encoding="utf-8",
    ) as handle:

        code = subprocess.call(
            command,

            stdout=handle,
            stderr=subprocess.STDOUT,

            cwd=str(ROOT),

            env=env,
        )

    if code != 0:
        raise RuntimeError(
            "Formal evaluator failed. "
            f"See {evaluator_log}"
        )

    print()
    print(
        "FACTORIAL SUITE: PASS"
    )

    print(
        "Formal evaluator log:",
        evaluator_log,
    )


# =============================================================================
# CLI
# =============================================================================

def build_parser():
    parser = argparse.ArgumentParser()

    sub = parser.add_subparsers(
        dest="mode",
        required=True,
    )

    # -----------------------------------------------------------------
    # train
    # -----------------------------------------------------------------

    train = sub.add_parser(
        "train"
    )

    train.add_argument(
        "--arm",
        required=True,
        choices=tuple(
            ARMS.keys()
        ),
    )

    train.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_ROOT,
    )

    train.add_argument(
        "--epochs",
        type=int,
        default=40,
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

    # -----------------------------------------------------------------
    # evaluate
    # -----------------------------------------------------------------

    evaluate = sub.add_parser(
        "evaluate"
    )

    evaluate.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_ROOT,
    )

    evaluate.add_argument(
        "--device",
        default="cuda:0",
    )

    # -----------------------------------------------------------------
    # suite
    # -----------------------------------------------------------------

    suite_parser = sub.add_parser(
        "suite"
    )

    suite_parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_ROOT,
    )

    suite_parser.add_argument(
        "--epochs",
        type=int,
        default=40,
    )

    suite_parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    suite_parser.add_argument(
        "--workers",
        type=int,
        default=None,
    )

    suite_parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
    )

    suite_parser.add_argument(
        "--max-eval-batches",
        type=int,
        default=None,
    )

    suite_parser.add_argument(
        "--log-interval",
        type=int,
        default=20,
    )

    return parser


def main():
    args = build_parser().parse_args()

    if args.mode == "train":
        train_arm(
            args
        )

    elif args.mode == "evaluate":
        evaluate_factorial(
            args
        )

    elif args.mode == "suite":
        suite(
            args
        )

    else:
        raise RuntimeError(
            f"Unknown mode={args.mode}"
        )


if __name__ == "__main__":
    main()
