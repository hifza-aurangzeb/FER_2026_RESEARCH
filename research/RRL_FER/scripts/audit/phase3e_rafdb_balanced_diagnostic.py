"""Bounded real-data RRL-P diagnostic on locked RAF-DB.

This diagnostic validates:

- locked RAF-DB manifest loading;
- exact class-balanced real-image batches;
- paired student and teacher views;
- automatic MobileFaceNet landmarks;
- mixed per-sample flip correspondence;
- two-pass SAM updates;
- EMA teacher updates;
- grounded four-term CRRF objective;
- regional reliability statistics;
- checkpoint serialization and strict reload.

This is not an accuracy experiment.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
from typing import Dict, List, Sequence

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from rrlfer.data import (
    CRRFTwoViewTransform,
    CRRFViewPolicy,
    LockedFERCRRFDataset,
)
from rrlfer.models.crrf import (
    CRRFLossWeights,
    CRRFTrainingObjective,
)
from rrlfer.models.rrl_poster import RRLPoster
from rrlfer.training import (
    prepare_crrf_batch,
    prepare_ema_teacher,
    run_crrf_sam_step,
)
from third_party.posterv2_locked_v2.data_preprocessing.sam import (
    SAM,
)
from third_party.posterv2_locked_v2.models.PosterV2_7cls import (
    pyramid_trans_expr2 as PosterV2Seven,
)


PROJECT = Path("/home/hifza/RRL_FER")

DEFAULT_REPORT = (
    PROJECT
    / "audits"
    / "phase3"
    / "phase3e_rafdb_balanced_diagnostic.json"
)

DEFAULT_CHECKPOINT = (
    PROJECT
    / "audits"
    / "phase3"
    / "phase3e_rafdb_balanced_diagnostic_checkpoint.pt"
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--samples-per-class-per-step",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.99,
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT,
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )

    arguments = parser.parse_args()

    if arguments.steps <= 0:
        raise ValueError(
            "--steps must be positive."
        )

    if arguments.samples_per_class_per_step <= 0:
        raise ValueError(
            "--samples-per-class-per-step must be positive."
        )

    if arguments.learning_rate <= 0.0:
        raise ValueError(
            "--learning-rate must be positive."
        )

    if not (
        0.0 <= arguments.ema_decay < 1.0
    ):
        raise ValueError(
            "--ema-decay must lie in [0, 1)."
        )

    return arguments


def create_transform() -> CRRFTwoViewTransform:
    """Create the diagnostic paired-view policy."""

    student_policy = CRRFViewPolicy(
        horizontal_flip_probability=0.50,
        brightness_jitter=0.12,
        contrast_jitter=0.12,
        saturation_jitter=0.08,
        erase_probability=0.50,
        erase_scale=(0.04, 0.20),
        erase_aspect_ratio=(0.50, 2.00),
        erase_severity=1.0,
        blur_probability=0.25,
        blur_scale=(0.05, 0.20),
        blur_aspect_ratio=(0.50, 2.00),
        blur_severity=0.50,
        blur_sigma=(0.80, 2.00),
    )

    teacher_policy = CRRFViewPolicy(
        horizontal_flip_probability=0.50,
        brightness_jitter=0.05,
        contrast_jitter=0.05,
        saturation_jitter=0.03,
        erase_probability=0.00,
        blur_probability=0.00,
    )

    return CRRFTwoViewTransform(
        image_size=(224, 224),
        field_size=(14, 14),
        student_policy=student_policy,
        teacher_policy=teacher_policy,

        # This diagnostic deliberately does not lock final normalization.
        normalization_mean=None,
        normalization_std=None,
    )


def create_model(
    device: torch.device,
) -> RRLPoster:
    baseline = PosterV2Seven(
        num_classes=7,
    )

    model = RRLPoster(
        baseline=baseline,
        num_classes=7,
        middle_channels=128,
        embed_dim=768,
        num_regions=6,
        reliability_hidden_dim=256,
        diffusion_strength=0.50,
        agreement_temperature=0.25,
        initial_residual_scale=1e-3,
        crrf_enabled=True,
    )

    return model.to(device)


def build_balanced_batches(
    *,
    labels: Sequence[int],
    num_classes: int,
    steps: int,
    samples_per_class_per_step: int,
    seed: int,
) -> List[List[int]]:
    """Construct exact class-balanced index batches."""

    indices_by_class: Dict[int, List[int]] = (
        defaultdict(list)
    )

    for index, label in enumerate(labels):
        indices_by_class[int(label)].append(index)

    required_per_class = (
        steps * samples_per_class_per_step
    )

    random_generator = random.Random(seed)

    for label in range(num_classes):
        available = indices_by_class[label]

        if len(available) < required_per_class:
            raise RuntimeError(
                f"Class {label} has only {len(available)} "
                f"samples; {required_per_class} are required."
            )

        random_generator.shuffle(available)

    batches: List[List[int]] = []

    for step in range(steps):
        batch: List[int] = []

        start = (
            step * samples_per_class_per_step
        )

        end = (
            start + samples_per_class_per_step
        )

        for label in range(num_classes):
            batch.extend(
                indices_by_class[label][start:end]
            )

        random_generator.shuffle(batch)

        histogram = Counter(
            int(labels[index])
            for index in batch
        )

        expected = {
            label: samples_per_class_per_step
            for label in range(num_classes)
        }

        if dict(sorted(histogram.items())) != expected:
            raise AssertionError(
                "Balanced-batch construction failed: "
                f"{dict(histogram)}"
            )

        batches.append(batch)

    return batches


def projection_weight(
    model: RRLPoster,
) -> Tensor:
    return (
        model.reasoner
        .token_extractor
        .projection
        .weight
    )


def cpu_state_dict(
    module: nn.Module,
) -> Dict[str, Tensor]:
    return {
        name: tensor.detach().cpu()
        for name, tensor
        in module.state_dict().items()
    }


@torch.no_grad()
def evaluate_batch_state(
    *,
    student: RRLPoster,
    batch,
) -> Dict[str, object]:
    student.eval()
    student.bridge.baseline.face_landback.eval()

    output = student(
        batch.student_image,
        face_support=batch.student_support,
        enable_crrf=True,
        detach_reliability_for_fusion=True,
    )

    if output.crrf is None:
        raise AssertionError(
            "Active RRL-P output contains no CRRF result."
        )

    reliability = (
        output.crrf
        .effective_reliability
        .detach()
        .float()
    )

    if tuple(reliability.shape[1:]) != (6,):
        raise AssertionError(
            "Unexpected reliability shape: "
            f"{tuple(reliability.shape)}"
        )

    if not bool(torch.isfinite(reliability).all()):
        raise FloatingPointError(
            "Regional reliability contains NaN or Inf."
        )

    predictions = output.logits.argmax(dim=1)

    correct = int(
        (predictions == batch.labels)
        .sum()
        .item()
    )

    batch_size = int(batch.labels.shape[0])

    region_means = (
        reliability.mean(dim=0)
        .detach()
        .cpu()
        .tolist()
    )

    return {
        "batch_accuracy": (
            correct / float(batch_size)
        ),
        "correct": correct,
        "batch_size": batch_size,
        "reliability_minimum": float(
            reliability.min().item()
        ),
        "reliability_maximum": float(
            reliability.max().item()
        ),
        "reliability_mean": float(
            reliability.mean().item()
        ),
        "region_mean_reliability": [
            float(value)
            for value in region_means
        ],
        "automatic_landmarks": (
            output.landmark_source
            == "mobilefacenet_interleaved_xy"
        ),
    }


def main() -> None:
    arguments = parse_arguments()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for Phase 3E."
        )

    visible_devices = os.environ.get(
        "CUDA_VISIBLE_DEVICES",
        "UNSET",
    )

    device = torch.device("cuda:0")

    torch.cuda.set_device(device)
    torch.cuda.init()

    initialization_tensor = torch.empty(
        1,
        device=device,
    )

    del initialization_tensor

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    torch.manual_seed(arguments.seed)
    torch.cuda.manual_seed_all(arguments.seed)
    random.seed(arguments.seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    print(
        "===== RRL-FER PHASE 3E RAF-DB BALANCED DIAGNOSTIC ====="
    )
    print(
        f"CUDA_VISIBLE_DEVICES: {visible_devices}"
    )
    print(f"Logical device: {device}")
    print(
        "CUDA device: "
        f"{torch.cuda.get_device_name(device)}"
    )
    print(f"PyTorch: {torch.__version__}")
    print(f"Seed: {arguments.seed}")
    print(f"Steps: {arguments.steps}")
    print(
        "Samples per class per step: "
        f"{arguments.samples_per_class_per_step}"
    )
    print()

    transform = create_transform()

    dataset = LockedFERCRRFDataset(
        protocol_key="rafdb",
        split="train",
        transform=transform,
        base_seed=arguments.seed,
    )

    dataset.set_epoch(0)

    labels = [
        record.label
        for record in dataset.records
    ]

    dataset_histogram = Counter(labels)

    print(
        "[PASS] Locked RAF-DB records loaded: "
        f"{len(dataset)}"
    )

    print(
        "[INFO] Dataset class histogram: "
        f"{dict(sorted(dataset_histogram.items()))}"
    )

    balanced_batches = build_balanced_batches(
        labels=labels,
        num_classes=7,
        steps=arguments.steps,
        samples_per_class_per_step=(
            arguments.samples_per_class_per_step
        ),
        seed=arguments.seed,
    )

    expected_batch_size = (
        7
        * arguments.samples_per_class_per_step
    )

    print(
        "[PASS] Balanced diagnostic batches: "
        f"{len(balanced_batches)}"
    )

    print(
        "[INFO] Diagnostic batch size: "
        f"{expected_batch_size}"
    )

    selected_samples = []

    for step_index, indices in enumerate(
        balanced_batches
    ):
        sample_ids = [
            dataset.records[index].sample_id
            for index in indices
        ]

        sample_labels = [
            dataset.records[index].label
            for index in indices
        ]

        selected_samples.append(
            {
                "step": step_index + 1,
                "indices": indices,
                "sample_ids": sample_ids,
                "labels": sample_labels,
            }
        )

    loader = DataLoader(
        dataset,
        batch_sampler=balanced_batches,
        num_workers=0,
        pin_memory=True,
    )

    print("Constructing real RRL-P student...")
    student = create_model(device)

    print("Constructing real EMA teacher...")
    teacher = create_model(device)

    prepare_ema_teacher(
        student,
        teacher,
    )

    objective = CRRFTrainingObjective(
        num_regions=6,
        diffusion_strength=0.50,
        agreement_temperature=0.25,
        counterfactual_probe_scale=1.0,
        stability_embedding_temperature=1.0,
        stability_probability_temperature=1.0,
        usefulness_temperature=0.10,
        smooth_l1_beta=1.0,
        loss_weights=CRRFLossWeights(
            classification=1.0,
            availability=1.0,
            stability=1.0,
            usefulness=1.0,
        ),
    ).to(device)

    optimizer = SAM(
        (
            parameter
            for parameter in student.parameters()
            if parameter.requires_grad
        ),
        torch.optim.Adam,
        rho=0.05,
        lr=arguments.learning_rate,
        weight_decay=0.0,
    )

    student_projection_before = (
        projection_weight(student)
        .detach()
        .clone()
    )

    teacher_projection_before = (
        projection_weight(teacher)
        .detach()
        .clone()
    )

    step_reports: List[Dict[str, object]] = []

    for step_index, collated in enumerate(
        loader,
        start=1,
    ):
        if tuple(collated.label.shape) != (
            expected_batch_size,
        ):
            raise AssertionError(
                "Unexpected label-batch shape: "
                f"{tuple(collated.label.shape)}"
            )

        label_histogram = Counter(
            int(value)
            for value
            in collated.label.tolist()
        )

        expected_histogram = {
            label: (
                arguments
                .samples_per_class_per_step
            )
            for label in range(7)
        }

        if (
            dict(sorted(label_histogram.items()))
            != expected_histogram
        ):
            raise AssertionError(
                "DataLoader changed balanced-batch labels."
            )

        batch = prepare_crrf_batch(
            collated.views,
            collated.label,
            device,
        )

        print()
        print(
            f"===== SAM STEP "
            f"{step_index}/{arguments.steps} ====="
        )

        print(
            "[PASS] Class-balanced labels: "
            f"{dict(sorted(label_histogram.items()))}"
        )

        print(
            "[INFO] Student degradation sum: "
            f"{float(batch.student_degradation.sum().item()):.6f}"
        )

        relative_flip_count = int(
            (
                batch.teacher_region_permutation
                != torch.arange(
                    6,
                    device=device,
                ).view(1, 6)
            )
            .any(dim=1)
            .sum()
            .item()
        )

        print(
            "[INFO] Relative-flip samples: "
            f"{relative_flip_count}/"
            f"{expected_batch_size}"
        )

        result = run_crrf_sam_step(
            student=student,
            teacher=teacher,
            objective=objective,
            optimizer=optimizer,
            batch=batch,
            ema_decay=arguments.ema_decay,
            gradient_clip_norm=None,
        )

        state = evaluate_batch_state(
            student=student,
            batch=batch,
        )

        if not state["automatic_landmarks"]:
            raise AssertionError(
                "Real diagnostic did not use automatic landmarks."
            )

        print(
            "[LOSS] first total: "
            f"{result.first_pass.total:.8f}"
        )
        print(
            "[LOSS] first classification: "
            f"{result.first_pass.classification:.8f}"
        )
        print(
            "[LOSS] first availability: "
            f"{result.first_pass.availability:.8f}"
        )
        print(
            "[LOSS] first stability: "
            f"{result.first_pass.stability:.8f}"
        )
        print(
            "[LOSS] first usefulness: "
            f"{result.first_pass.usefulness:.8f}"
        )

        print(
            "[LOSS] second total: "
            f"{result.second_pass.total:.8f}"
        )
        print(
            "[INFO] First gradient norm: "
            f"{result.first_gradient_norm:.8f}"
        )
        print(
            "[INFO] Second gradient norm: "
            f"{result.second_gradient_norm:.8f}"
        )
        print(
            "[INFO] Reliability range: "
            f"{state['reliability_minimum']:.6f} "
            f"to {state['reliability_maximum']:.6f}"
        )
        print(
            "[INFO] Mean reliability: "
            f"{state['reliability_mean']:.6f}"
        )
        print(
            "[INFO] Region means: "
            + ", ".join(
                f"{value:.6f}"
                for value
                in state[
                    "region_mean_reliability"
                ]
            )
        )
        print(
            "[INFO] Diagnostic batch accuracy: "
            f"{state['batch_accuracy']:.4f}"
        )
        print(
            "[PASS] SAM update and EMA update completed."
        )

        step_reports.append(
            {
                "step": step_index,
                "class_histogram": dict(
                    sorted(label_histogram.items())
                ),
                "relative_flip_count": (
                    relative_flip_count
                ),
                "student_degradation_sum": float(
                    batch
                    .student_degradation
                    .sum()
                    .item()
                ),
                "first_pass": {
                    "total": (
                        result.first_pass.total
                    ),
                    "classification": (
                        result
                        .first_pass
                        .classification
                    ),
                    "availability": (
                        result
                        .first_pass
                        .availability
                    ),
                    "stability": (
                        result
                        .first_pass
                        .stability
                    ),
                    "usefulness": (
                        result
                        .first_pass
                        .usefulness
                    ),
                },
                "second_pass": {
                    "total": (
                        result.second_pass.total
                    ),
                    "classification": (
                        result
                        .second_pass
                        .classification
                    ),
                    "availability": (
                        result
                        .second_pass
                        .availability
                    ),
                    "stability": (
                        result
                        .second_pass
                        .stability
                    ),
                    "usefulness": (
                        result
                        .second_pass
                        .usefulness
                    ),
                },
                "first_gradient_norm": (
                    result.first_gradient_norm
                ),
                "second_gradient_norm": (
                    result.second_gradient_norm
                ),
                "ema_update": {
                    "decay": (
                        result.ema_update.decay
                    ),
                    "updated_parameters": (
                        result
                        .ema_update
                        .updated_parameters
                    ),
                    "copied_buffers": (
                        result
                        .ema_update
                        .copied_buffers
                    ),
                },
                "state": state,
            }
        )

    student_projection_after = (
        projection_weight(student).detach()
    )

    teacher_projection_after = (
        projection_weight(teacher).detach()
    )

    student_projection_change = float(
        (
            student_projection_after
            - student_projection_before
        )
        .abs()
        .max()
        .item()
    )

    teacher_projection_change = float(
        (
            teacher_projection_after
            - teacher_projection_before
        )
        .abs()
        .max()
        .item()
    )

    if student_projection_change <= 0.0:
        raise AssertionError(
            "Student projection was not updated."
        )

    if teacher_projection_change <= 0.0:
        raise AssertionError(
            "EMA teacher projection was not updated."
        )

    teacher_gradient_count = sum(
        parameter.grad is not None
        for parameter in teacher.parameters()
    )

    if teacher_gradient_count != 0:
        raise AssertionError(
            "Frozen EMA teacher received gradients."
        )

    print()
    print(
        "[PASS] Student projection changed: "
        f"{student_projection_change:.12f}"
    )
    print(
        "[PASS] Teacher EMA projection changed: "
        f"{teacher_projection_change:.12f}"
    )
    print(
        "[PASS] Teacher gradient count: 0"
    )

    arguments.checkpoint.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "format_version": 1,
        "phase": "phase3e",
        "purpose": (
            "bounded_real_data_diagnostic_not_reportable"
        ),
        "dataset": "RAF-DB",
        "protocol": "RAFDB_BENCHMARK_v1",
        "seed": arguments.seed,
        "completed_steps": arguments.steps,
        "student_state": cpu_state_dict(student),
        "teacher_state": cpu_state_dict(teacher),
        "objective_state": cpu_state_dict(objective),
        "optimizer_state": optimizer.state_dict(),
        "configuration": {
            "learning_rate": (
                arguments.learning_rate
            ),
            "sam_rho": 0.05,
            "weight_decay": 0.0,
            "ema_decay": arguments.ema_decay,
            "normalization": "none_diagnostic_only",
            "samples_per_class_per_step": (
                arguments
                .samples_per_class_per_step
            ),
        },
        "selected_samples": selected_samples,
        "step_reports": step_reports,
    }

    torch.save(
        checkpoint,
        arguments.checkpoint,
    )

    print(
        "[PASS] Checkpoint written: "
        f"{arguments.checkpoint}"
    )

    loaded = torch.load(
        arguments.checkpoint,
        map_location="cpu",
    )

    required_checkpoint_keys = {
        "student_state",
        "teacher_state",
        "objective_state",
        "optimizer_state",
        "configuration",
        "step_reports",
    }

    missing_checkpoint_keys = (
        required_checkpoint_keys
        - set(loaded)
    )

    if missing_checkpoint_keys:
        raise AssertionError(
            "Checkpoint is missing keys: "
            f"{sorted(missing_checkpoint_keys)}"
        )

    student.load_state_dict(
        loaded["student_state"],
        strict=True,
    )

    teacher.load_state_dict(
        loaded["teacher_state"],
        strict=True,
    )

    objective.load_state_dict(
        loaded["objective_state"],
        strict=True,
    )

    optimizer.load_state_dict(
        loaded["optimizer_state"]
    )

    print(
        "[PASS] Student, teacher, objective, and "
        "optimizer checkpoint state reloaded."
    )

    torch.cuda.synchronize(device)

    peak_memory = int(
        torch.cuda.max_memory_allocated(device)
    )

    print(
        "[INFO] Peak allocated GPU memory: "
        f"{peak_memory / 1024**3:.3f} GiB"
    )

    report = {
        "status": "PASS",
        "purpose": (
            "bounded_real_data_diagnostic_not_reportable"
        ),
        "cuda_visible_devices": visible_devices,
        "logical_device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device)
        ),
        "torch_version": torch.__version__,
        "dataset": "RAF-DB",
        "protocol": "RAFDB_BENCHMARK_v1",
        "dataset_record_count": len(dataset),
        "dataset_class_histogram": {
            str(label): int(count)
            for label, count
            in sorted(dataset_histogram.items())
        },
        "steps": arguments.steps,
        "batch_size": expected_batch_size,
        "samples_per_class_per_step": (
            arguments.samples_per_class_per_step
        ),
        "seed": arguments.seed,
        "learning_rate": arguments.learning_rate,
        "ema_decay": arguments.ema_decay,
        "normalization": "none_diagnostic_only",
        "selected_samples": selected_samples,
        "step_reports": step_reports,
        "student_projection_change": (
            student_projection_change
        ),
        "teacher_projection_change": (
            teacher_projection_change
        ),
        "teacher_gradient_count": (
            teacher_gradient_count
        ),
        "checkpoint_path": str(
            arguments.checkpoint
        ),
        "checkpoint_reload_passed": True,
        "peak_gpu_memory_bytes": peak_memory,
    }

    arguments.report.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    arguments.report.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 88)
    print("FINAL STATUS")
    print("=" * 88)
    print("PASS")
    print(
        "Balanced real RAF-DB SAM/EMA diagnostic completed."
    )
    print(
        "This diagnostic is not an accuracy result."
    )
    print(f"JSON report: {arguments.report}")
    print(f"Checkpoint: {arguments.checkpoint}")


if __name__ == "__main__":
    main()
