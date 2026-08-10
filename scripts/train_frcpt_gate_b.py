from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.utils.data import Subset

from rrlfer.data.loader_factory import (
    build_locked_dataloaders,
    set_locked_dataset_epoch,
)

from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)

from rrlfer.training import (
    experiment as exp,
    sam_engine as sam,
)

from rrlfer.training.ema import (
    prepare_ema_teacher,
    update_ema_teacher,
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


ROOT = Path("/home/hifza/RRL_FER")

SPLIT = (
    ROOT
    / "audits/phase4/phase4r_internal_validation/"
      "rafdb_split_s20260806"
)

TRAIN_IDX = (
    SPLIT
    / "rafdb_subtrain_indices_s20260806.json"
)

VAL_IDX = (
    SPLIT
    / "rafdb_internal_val_indices_s20260806.json"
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

SEED = 42
LAM = 0.25

NTRAIN = 10429
NVAL = 1842
NACTIVE = 1567


def fsha(path):
    digest = hashlib.sha256()

    with open(path, "rb") as handle:
        for chunk in iter(
            lambda: handle.read(1 << 20),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_indices(path, expected):
    values = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if (
        not isinstance(values, list)
        or len(values) != expected
        or len(set(values)) != expected
    ):
        raise RuntimeError(
            f"Bad index contract: {path}"
        )

    return tuple(
        int(value)
        for value in values
    )


def model_sha(model):
    digest = hashlib.sha256()

    for name, value in sorted(
        model.state_dict().items()
    ):
        tensor = (
            value.detach()
            .cpu()
            .contiguous()
        )

        digest.update(
            name.encode()
        )

        digest.update(
            str(tensor.dtype).encode()
        )

        digest.update(
            str(
                tuple(
                    tensor.shape
                )
            ).encode()
        )

        digest.update(
            tensor.reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )

    return digest.hexdigest()


def build_resolver(dataset):
    if (
        not isinstance(
            dataset,
            Subset,
        )
        or not hasattr(
            dataset.dataset,
            "records",
        )
    ):
        raise RuntimeError(
            "Expected locked RAF Subset."
        )

    resolver = {}

    for base_index in dataset.indices:
        base_index = int(
            base_index
        )

        sample_id = str(
            dataset.dataset.records[
                base_index
            ].sample_id
        )

        if sample_id in resolver:
            raise RuntimeError(
                "sample_id collision: "
                f"{sample_id}"
            )

        resolver[
            sample_id
        ] = base_index

    if len(resolver) != len(dataset):
        raise RuntimeError(
            "sample_id resolver size mismatch."
        )

    return resolver


def active_count(
    report,
    targets,
):
    for owner in (
        report,
        targets,
    ):
        for name in (
            "active_count",
            "num_active",
        ):
            value = getattr(
                owner,
                name,
                None,
            )

            if value is not None:
                if torch.is_tensor(
                    value
                ):
                    return int(
                        value.item()
                    )

                return int(
                    value
                )

    for name in (
        "active_mask",
        "mask",
    ):
        value = getattr(
            targets,
            name,
            None,
        )

        if torch.is_tensor(
            value
        ):
            return int(
                value.bool()
                .sum()
                .item()
            )

    for name in (
        "weight",
        "weights",
        "sample_weight",
        "sample_weights",
    ):
        value = getattr(
            targets,
            name,
            None,
        )

        if torch.is_tensor(
            value
        ):
            return int(
                (
                    value > 0
                )
                .sum()
                .item()
            )

    raise RuntimeError(
        "Cannot determine frozen-pairwise "
        "active count."
    )


def resolve_targets(
    target_map,
    arm,
    collated,
    resolver,
    device,
):
    if arm == "control":
        return None

    dataset_index = torch.tensor(
        [
            resolver[
                str(sample_id)
            ]
            for sample_id
            in collated.sample_id
        ],
        dtype=torch.long,
    )

    return target_map.lookup(
        dataset_index=dataset_index,
        label=collated.label,
        mode=arm,
        device=device,
    )


def assert_global_only(
    output,
):
    if output.rectifier is not None:
        raise RuntimeError(
            "Gate-B violation: "
            "decision rectifier is active."
        )

    if not torch.equal(
        output.logits,
        output.baseline_logits,
    ):
        maximum = float(
            (
                output.logits
                - output.baseline_logits
            )
            .abs()
            .max()
            .item()
        )

        raise RuntimeError(
            "Gate-B violation: final logits "
            "differ from protected global logits. "
            f"max_abs={maximum:.12g}"
        )


def pairwise_term(
    output,
    labels,
    targets,
):
    if targets is None:
        return (
            output.baseline_logits.sum()
            * 0.0,
            0,
        )

    report = frozen_pairwise_loss(
        baseline_logits=(
            output.baseline_logits
        ),
        labels=labels,
        targets=targets,
    )

    if not bool(
        torch.isfinite(
            report.loss
        )
    ):
        raise FloatingPointError(
            "Frozen pairwise loss "
            "is non-finite."
        )

    return (
        report.loss,
        active_count(
            report,
            targets,
        ),
    )


def gate_b_sam_step(
    student,
    teacher,
    objective,
    optimizer,
    batch,
    targets,
):
    sam._enforce_training_modes(
        student,
        teacher,
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    teacher_output = (
        sam._teacher_forward(
            teacher,
            batch,
        )
    )

    # ================================================================
    # CORE SAM PASS 1
    # ================================================================

    first_output = (
        sam._student_forward(
            student,
            batch,
        )
    )

    assert_global_only(
        first_output
    )

    first_core = (
        sam._compute_objective(
            objective,
            first_output,
            teacher_output,
            batch,
        )
    )

    first_pair, active1 = (
        pairwise_term(
            first_output,
            batch.labels,
            targets,
        )
    )

    first_total = (
        first_core.total_loss
        if targets is None
        else (
            first_core.total_loss
            + LAM * first_pair
        )
    )

    if not bool(
        torch.isfinite(
            first_total
        )
    ):
        raise FloatingPointError(
            "First Gate-B SAM loss "
            "is non-finite."
        )

    first_total.backward()

    sam._assert_no_rectifier_gradient(
        student
    )

    gradient1 = (
        sam._gradient_norm(
            sam._optimizer_parameters(
                optimizer
            )
        )
    )

    optimizer.first_step(
        zero_grad=True
    )

    # ================================================================
    # CORE SAM PASS 2
    # ================================================================

    sam._enforce_training_modes(
        student,
        teacher,
    )

    second_output = (
        sam._student_forward(
            student,
            batch,
        )
    )

    assert_global_only(
        second_output
    )

    second_core = (
        sam._compute_objective(
            objective,
            second_output,
            teacher_output,
            batch,
        )
    )

    second_pair, active2 = (
        pairwise_term(
            second_output,
            batch.labels,
            targets,
        )
    )

    if active1 != active2:
        raise RuntimeError(
            "Frozen pairwise support changed "
            "between SAM passes."
        )

    second_total = (
        second_core.total_loss
        if targets is None
        else (
            second_core.total_loss
            + LAM * second_pair
        )
    )

    if not bool(
        torch.isfinite(
            second_total
        )
    ):
        raise FloatingPointError(
            "Second Gate-B SAM loss "
            "is non-finite."
        )

    second_total.backward()

    sam._assert_no_rectifier_gradient(
        student
    )

    gradient2 = (
        sam._gradient_norm(
            sam._optimizer_parameters(
                optimizer
            )
        )
    )

    optimizer.second_step(
        zero_grad=True
    )

    update_ema_teacher(
        student,
        teacher,
        decay=0.99,
        copy_buffers=True,
    )

    return {
        "core1": float(
            first_core.total_loss
            .detach()
            .item()
        ),
        "core2": float(
            second_core.total_loss
            .detach()
            .item()
        ),
        "pair1": float(
            first_pair.detach().item()
        ),
        "pair2": float(
            second_pair.detach().item()
        ),
        "combined1": float(
            first_total.detach().item()
        ),
        "combined2": float(
            second_total.detach().item()
        ),
        "active": int(
            active1
        ),
        "grad1": float(
            gradient1.detach().item()
        ),
        "grad2": float(
            gradient2.detach().item()
        ),
    }


def train_epoch(
    *,
    arm,
    student,
    teacher,
    objective,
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

    active = 0
    samples = 0
    batches = 0

    sample_ids = []

    order_digest = (
        hashlib.sha256()
    )

    for batch_index, collated in enumerate(
        loader,
        start=1,
    ):
        if (
            max_batches is not None
            and batch_index > max_batches
        ):
            break

        for sample_id in (
            collated.sample_id
        ):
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

        targets = resolve_targets(
            target_map,
            arm,
            collated,
            resolver,
            device,
        )

        batch = (
            sam.prepare_crrf_batch(
                collated.views,
                collated.label,
                device,
            )
        )

        result = gate_b_sam_step(
            student,
            teacher,
            objective,
            optimizer,
            batch,
            targets,
        )

        batch_size = int(
            batch.labels.shape[0]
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

        pair1 += result["pair1"]
        pair2 += result["pair2"]

        combined1 += (
            result["combined1"]
        )

        combined2 += (
            result["combined2"]
        )

        grad1 += result["grad1"]
        grad2 += result["grad2"]

        active += result["active"]

        if (
            batch_index == 1
            or batch_index % log_interval == 0
        ):
            print(
                f"[GATE-B TRAIN] "
                f"arm={arm} "
                f"epoch={epoch:03d} "
                f"batch={batch_index:05d} "
                f"core1={result['core1']:.6f} "
                f"pair1={result['pair1']:.6f} "
                f"all1={result['combined1']:.6f} "
                f"core2={result['core2']:.6f} "
                f"pair2={result['pair2']:.6f} "
                f"all2={result['combined2']:.6f} "
                f"active={result['active']} "
                f"grad1={result['grad1']:.4f} "
                f"grad2={result['grad2']:.4f}",
                flush=True,
            )

    if samples == 0:
        raise RuntimeError(
            "No training samples processed."
        )

    unique_samples = len(
        set(
            sample_ids
        )
    )

    # Formal/full-epoch exposure contract.
    if max_batches is None:
        if (
            samples != NTRAIN
            or unique_samples != NTRAIN
        ):
            raise RuntimeError(
                "Shuffle exposure contract failed: "
                f"samples={samples}, "
                f"unique={unique_samples}"
            )

        expected_active = (
            0
            if arm == "control"
            else NACTIVE
        )

        if active != expected_active:
            raise RuntimeError(
                "Frozen active exposure "
                "contract failed: "
                f"arm={arm}, "
                f"observed={active}, "
                f"expected={expected_active}"
            )

    return {
        "sample_count": samples,
        "unique_sample_ids": (
            unique_samples
        ),
        "batch_count": batches,
        "sample_order_sha256": (
            order_digest.hexdigest()
        ),
        "active_exposures": active,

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
def evaluate_global(
    model,
    loader,
    device,
    max_batches,
):
    model.eval()

    exp._force_landmark_eval(
        model
    )

    metric = (
        ClassificationMetricAccumulator(
            num_classes=7,
            calibration_bins=15,
        )
    )

    for batch_index, collated in enumerate(
        loader,
        start=1,
    ):
        if (
            max_batches is not None
            and batch_index > max_batches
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

        support = (
            collated.views
            .teacher
            .valid_support
            .to(
                device,
                non_blocking=True,
            )
        )

        labels = (
            collated.label.to(
                device,
                dtype=torch.long,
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

        assert_global_only(
            output
        )

        # Gate-B evaluation is explicitly GLOBAL ONLY.
        metric.update(
            output.baseline_logits,
            labels,
        )

    return metric.compute()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--arm",
        required=True,
        choices=(
            "control",
            "global_hn",
            "frozen_rcpt",
        ),
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=40,
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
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

    if not 1 <= args.epochs <= 40:
        raise ValueError(
            "Gate-B epochs must be in [1, 40]."
        )

    train_indices = load_indices(
        TRAIN_IDX,
        NTRAIN,
    )

    val_indices = load_indices(
        VAL_IDX,
        NVAL,
    )

    recipe = (
        get_frozen_training_recipe(
            "rafdb"
        )
    )

    if (
        recipe.sampling_policy
        != "shuffle"
    ):
        raise RuntimeError(
            "Gate-B requires "
            "sampling_policy=shuffle."
        )

    if (
        recipe.source_sha256
        != RECIPE_SHA
    ):
        raise RuntimeError(
            "Frozen RAF recipe SHA changed."
        )

    if args.arm != "control":
        if fsha(MAP) != MAP_SHA:
            raise RuntimeError(
                "Frozen target map SHA changed."
            )

    batch_size = (
        recipe.batch_size
        if args.batch_size is None
        else args.batch_size
    )

    workers = (
        recipe.workers
        if args.workers is None
        else args.workers
    )

    output_dir = (
        args.output_dir.resolve()
    )

    checkpoint_dir = (
        output_dir / "checkpoints"
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = (
        exp.RRLExperimentConfig(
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

            evaluation_split_override="train",

            train_indices=(
                train_indices
            ),
            evaluation_indices=(
                val_indices
            ),

            deterministic=True,
        )
    )

    config.validate()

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

    loaders = (
        build_locked_dataloaders(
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
    )

    if (
        len(loaders.train_dataset)
        != NTRAIN
        or len(
            loaders.evaluation_dataset
        )
        != NVAL
    ):
        raise RuntimeError(
            "Locked split sizes changed."
        )

    sample_resolver = (
        build_resolver(
            loaders.train_dataset
        )
    )

    student, metadata = (
        build_locked_rrl_poster(
            num_classes=7,
            device=device,

            crrf_enabled=True,

            initial_residual_scale=0.128,

            classification_fusion_enabled=False,

            decision_rectifier_enabled=False,
        )
    )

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
            "Student/teacher metadata differ."
        )

    initial_sha = model_sha(
        student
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

    optimizer = (
        exp.create_optimizer(
            student=student,
            config=config,
        )
    )

    ownership = (
        exp.assert_optimizer_partition(
            student=student,
            optimizer=optimizer,
            decision_optimizer=None,
            require_decision=False,
        )
    )

    if (
        ownership[
            "overlap_parameter_tensors"
        ]
        != 0
    ):
        raise RuntimeError(
            "Optimizer ownership overlap."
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

    if args.arm != "control":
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
        "arm": args.arm,
        "seed": SEED,
        "lambda_pair": LAM,

        "initial_student_sha256": (
            initial_sha
        ),

        "frozen_map_sha256": (
            None
            if args.arm == "control"
            else MAP_SHA
        ),

        "recipe_sha256": (
            recipe.source_sha256
        ),

        "train_indices_sha256": (
            fsha(TRAIN_IDX)
        ),

        "validation_indices_sha256": (
            fsha(VAL_IDX)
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

        "config": (
            exp.config_to_dict(
                config
            )
        ),
    }

    (
        output_dir
        / "gate_b_resolved_config.json"
    ).write_text(
        json.dumps(
            provenance,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "=" * 90
    )

    print(
        "F-RCPT GATE-B"
    )

    print(
        f"arm={args.arm}"
    )

    print(
        f"seed={SEED}"
    )

    print(
        f"lambda_pair={LAM}"
    )

    print(
        f"sampling_policy="
        f"{recipe.sampling_policy}"
    )

    print(
        f"train={NTRAIN}"
    )

    print(
        f"internal_val={NVAL}"
    )

    print(
        "classification_fusion=False"
    )

    print(
        "decision_rectifier=False"
    )

    print(
        f"initial_student_sha256="
        f"{initial_sha}"
    )

    print(
        "=" * 90,
        flush=True,
    )

    history = []

    for epoch_index in range(
        args.epochs
    ):
        epoch = (
            epoch_index
            + 1
        )

        set_locked_dataset_epoch(
            loaders.train_dataset,
            epoch_index,
        )

        training = train_epoch(
            arm=args.arm,

            student=student,
            teacher=teacher,

            objective=objective,
            optimizer=optimizer,

            loader=(
                loaders.train_loader
            ),

            device=device,

            epoch=epoch,

            target_map=(
                target_map
            ),

            resolver=(
                sample_resolver
            ),

            max_batches=(
                args.max_train_batches
            ),

            log_interval=(
                args.log_interval
            ),
        )

        validation = (
            evaluate_global(
                student,
                loaders.evaluation_loader,
                device,
                args.max_eval_batches,
            )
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

        with (
            output_dir
            / "history.jsonl"
        ).open(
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
            f"[GATE-B EVAL] "
            f"arm={args.arm} "
            f"epoch={epoch:03d} "
            f"acc={validation['accuracy']:.6f} "
            f"mf1={validation['macro_f1']:.6f} "
            f"active="
            f"{training['active_exposures']} "
            f"order="
            f"{training['sample_order_sha256'][:12]}",
            flush=True,
        )

        checkpoint = {
            "format_version": 1,

            "architecture": (
                "RRL-P-F-RCPT-GateB"
            ),

            "arm": args.arm,

            "epoch": epoch_index,

            "student_state": (
                student.state_dict()
            ),

            "teacher_state": (
                teacher.state_dict()
            ),

            "objective_state": (
                objective.state_dict()
            ),

            "core_optimizer_state": (
                optimizer.state_dict()
            ),

            "core_scheduler_state": (
                scheduler.state_dict()
            ),

            "provenance": (
                provenance
            ),

            "history": (
                history
            ),
        }

        exp._atomic_torch_save(
            checkpoint,
            checkpoint_dir
            / "last_checkpoint.pth",
        )

        if epoch in (
            20,
            30,
            40,
        ):
            exp._atomic_torch_save(
                checkpoint,
                checkpoint_dir
                / f"epoch_{epoch:03d}.pth",
            )

    summary = {
        "status": "PASS",

        "arm": args.arm,

        "epochs": args.epochs,

        "initial_student_sha256": (
            initial_sha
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
        "F-RCPT GATE-B RUN: PASS"
    )


if __name__ == "__main__":
    main()
