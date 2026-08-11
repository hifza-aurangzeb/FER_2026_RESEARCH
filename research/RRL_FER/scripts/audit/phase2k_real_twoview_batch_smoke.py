"""Real raw-image, two-view RRL-P training-batch smoke test.

This test connects:

raw FER images
-> paired student/teacher transforms
-> automatic MobileFaceNet landmarks
-> per-sample flip correspondence
-> exact degradation fields
-> four-term CRRF objective
-> backward and optimizer update

The labels are synthetic because this is a pipeline test, not an accuracy run.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List

import torch
from PIL import Image
from torch.utils.data import default_collate

from rrlfer.data import (
    CRRFTwoViewTransform,
    CRRFViewPolicy,
)
from rrlfer.models.crrf import (
    CRRFLossWeights,
    CRRFTrainingObjective,
)
from rrlfer.models.rrl_poster import RRLPoster
from third_party.posterv2_locked_v2.models.PosterV2_7cls import (
    pyramid_trans_expr2 as PosterV2Seven,
)


PROJECT = Path("/home/hifza/RRL_FER")

IMAGE_LIST = (
    PROJECT
    / "audits"
    / "phase2"
    / "landmark_semantics"
    / "image_list.txt"
)

REPORT_PATH = (
    PROJECT
    / "audits"
    / "phase2"
    / "phase2k_real_twoview_batch_smoke.json"
)


def select_face_images(
    image_list: Path,
    count: int = 2,
) -> List[Path]:
    selected: List[Path] = []

    for line in image_list.read_text(
        encoding="utf-8"
    ).splitlines():
        path = Path(line.strip())

        if not path.is_file():
            continue

        try:
            with Image.open(path) as image:
                width, height = image.size

                if min(width, height) < 48:
                    continue

                aspect_ratio = width / float(height)

                # Exclude contact sheets and extremely elongated images.
                if aspect_ratio < 0.55 or aspect_ratio > 1.80:
                    continue

                image.verify()

        except Exception:
            continue

        selected.append(path)

        if len(selected) == count:
            break

    if len(selected) < count:
        raise RuntimeError(
            f"Only {len(selected)} valid face images were found."
        )

    return selected


def make_transform(
    *,
    teacher_flip: bool,
) -> CRRFTwoViewTransform:
    student_policy = CRRFViewPolicy(
        horizontal_flip_probability=0.0,
        brightness_jitter=0.12,
        contrast_jitter=0.12,
        saturation_jitter=0.08,
        erase_probability=1.0,
        erase_scale=(0.08, 0.18),
        erase_aspect_ratio=(0.6, 1.8),
        erase_severity=1.0,
        blur_probability=0.50,
        blur_scale=(0.06, 0.16),
        blur_aspect_ratio=(0.7, 1.5),
        blur_severity=0.50,
    )

    teacher_policy = CRRFViewPolicy(
        horizontal_flip_probability=(
            1.0 if teacher_flip else 0.0
        ),
        brightness_jitter=0.05,
        contrast_jitter=0.05,
        saturation_jitter=0.03,
        erase_probability=0.0,
        blur_probability=0.0,
    )

    return CRRFTwoViewTransform(
        image_size=(224, 224),
        field_size=(14, 14),
        student_policy=student_policy,
        teacher_policy=teacher_policy,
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
        diffusion_strength=0.5,
        agreement_temperature=0.25,
        initial_residual_scale=1e-3,
        crrf_enabled=True,
    )

    return model.to(device)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this smoke test."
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

    torch.manual_seed(20260806)
    torch.cuda.manual_seed_all(20260806)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    image_paths = select_face_images(
        IMAGE_LIST,
        count=2,
    )

    print("===== RRL-FER PHASE 2K REAL TWO-VIEW BATCH =====")
    print(
        "CUDA_VISIBLE_DEVICES: "
        f"{os.environ.get('CUDA_VISIBLE_DEVICES', 'UNSET')}"
    )
    print(
        f"Device: {torch.cuda.get_device_name(device)}"
    )

    samples = []

    for index, path in enumerate(image_paths):
        with Image.open(path) as image:
            image = image.convert("RGB")

            transform = make_transform(
                teacher_flip=(index == 1),
            )

            sample = transform(
                image,
                generator=torch.Generator().manual_seed(
                    9000 + index
                ),
            )

        samples.append(sample)

        print(f"[IMAGE {index}] {path}")

    batch = default_collate(samples)

    expected_permutations = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5],
            [1, 0, 2, 3, 5, 4],
        ],
        dtype=torch.long,
    )

    if not torch.equal(
        batch.teacher_region_permutation,
        expected_permutations,
    ):
        raise AssertionError(
            "Unexpected per-sample region permutations."
        )

    student_image = batch.student.image.to(device)
    teacher_image = batch.teacher.image.to(device)

    student_support = (
        batch.student.valid_support.to(device)
    )

    teacher_support = (
        batch.teacher.valid_support.to(device)
    )

    student_degradation = (
        batch.student.degradation_field.to(device)
    )

    teacher_degradation = (
        batch.teacher.degradation_field.to(device)
    )

    permutations = (
        batch.teacher_region_permutation.to(device)
    )

    if float(student_degradation.sum()) <= 0.0:
        raise AssertionError(
            "Student degradation field is unexpectedly empty."
        )

    print(
        "[PASS] Student batch: "
        f"{tuple(student_image.shape)}"
    )
    print(
        "[PASS] Teacher batch: "
        f"{tuple(teacher_image.shape)}"
    )
    print(
        "[PASS] Degradation fields: "
        f"{tuple(student_degradation.shape)}"
    )
    print(
        "[PASS] Mixed per-sample permutations: "
        f"{permutations.tolist()}"
    )

    student = create_model(device)
    teacher = create_model(device)

    teacher.load_state_dict(
        student.state_dict(),
        strict=True,
    )

    teacher.requires_grad_(False)

    student.train()
    teacher.eval()

    student.bridge.baseline.face_landback.eval()
    teacher.bridge.baseline.face_landback.eval()

    objective = CRRFTrainingObjective(
        num_regions=6,
        diffusion_strength=0.5,
        agreement_temperature=0.25,
        counterfactual_probe_scale=1.0,
        stability_embedding_temperature=1.0,
        stability_probability_temperature=1.0,
        usefulness_temperature=0.10,
        loss_weights=CRRFLossWeights(
            classification=1.0,
            availability=1.0,
            stability=1.0,
            usefulness=1.0,
        ),
    ).to(device)

    optimizer = torch.optim.SGD(
        (
            parameter
            for parameter in student.parameters()
            if parameter.requires_grad
        ),
        lr=1e-4,
        momentum=0.0,
        weight_decay=0.0,
    )

    optimizer.zero_grad(set_to_none=True)

    student_output = student(
        student_image,
        enable_crrf=True,
        detach_reliability_for_fusion=True,
    )

    with torch.no_grad():
        teacher_output = teacher(
            teacher_image,
            enable_crrf=True,
            detach_reliability_for_fusion=True,
        )

    if student_output.landmark_source != (
        "mobilefacenet_interleaved_xy"
    ):
        raise AssertionError(
            "Student did not use automatic landmarks."
        )

    if teacher_output.landmark_source != (
        "mobilefacenet_interleaved_xy"
    ):
        raise AssertionError(
            "Teacher did not use automatic landmarks."
        )

    labels = torch.tensor(
        [1, 4],
        dtype=torch.long,
        device=device,
    )

    loss_output = objective(
        student_output=student_output,
        teacher_output=teacher_output,
        labels=labels,
        student_valid_support=student_support,
        student_degradation_field=(
            student_degradation
        ),
        teacher_valid_support=teacher_support,
        teacher_degradation_field=(
            teacher_degradation
        ),
        teacher_view_permutation=permutations,
    )

    losses = {
        "total": loss_output.total_loss,
        "classification": (
            loss_output.classification_loss
        ),
        "availability": (
            loss_output.availability_loss
        ),
        "stability": loss_output.stability_loss,
        "usefulness": loss_output.usefulness_loss,
    }

    for name, loss in losses.items():
        if not bool(torch.isfinite(loss)):
            raise AssertionError(
                f"{name} loss is non-finite."
            )

        print(
            f"[LOSS] {name}: "
            f"{float(loss.detach().item()):.8f}"
        )

    loss_output.total_loss.backward()

    reliability_gradient_sum = 0.0

    for parameter in (
        student.reasoner
        .reliability_heads
        .parameters()
    ):
        if parameter.grad is not None:
            if not bool(
                torch.isfinite(parameter.grad).all()
            ):
                raise AssertionError(
                    "Reliability gradient is non-finite."
                )

            reliability_gradient_sum += float(
                parameter.grad.abs().sum().item()
            )

    if reliability_gradient_sum <= 0.0:
        raise AssertionError(
            "Reliability heads received no nonzero gradient."
        )

    teacher_gradient_count = sum(
        parameter.grad is not None
        for parameter in teacher.parameters()
    )

    if teacher_gradient_count != 0:
        raise AssertionError(
            "Frozen teacher received gradients."
        )

    gradient_norm = torch.nn.utils.clip_grad_norm_(
        (
            parameter
            for parameter in student.parameters()
            if parameter.requires_grad
        ),
        max_norm=5.0,
    )

    if not bool(torch.isfinite(gradient_norm)):
        raise AssertionError(
            "Gradient norm is non-finite."
        )

    optimizer.step()

    print(
        "[PASS] Automatic student and teacher landmarks."
    )
    print(
        "[PASS] Batched flip correspondence reached the stability target."
    )
    print(
        "[PASS] Reliability heads received finite nonzero gradients."
    )
    print(
        "[PASS] Frozen teacher received no gradients."
    )
    print(
        "[INFO] Pre-clipping gradient norm: "
        f"{float(gradient_norm.item()):.8f}"
    )

    availability_target = (
        loss_output
        .student_availability_target
        .target
    )

    print(
        "[INFO] Student availability-target range: "
        f"{float(availability_target.min().item()):.6f} "
        f"to "
        f"{float(availability_target.max().item()):.6f}"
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
        "selected_images": [
            str(path)
            for path in image_paths
        ],
        "student_image_shape": list(
            student_image.shape
        ),
        "teacher_image_shape": list(
            teacher_image.shape
        ),
        "teacher_region_permutations": (
            permutations.detach().cpu().tolist()
        ),
        "losses": {
            name: float(loss.detach().item())
            for name, loss in losses.items()
        },
        "student_landmark_source": (
            student_output.landmark_source
        ),
        "teacher_landmark_source": (
            teacher_output.landmark_source
        ),
        "student_availability_target_minimum": float(
            availability_target.min().item()
        ),
        "student_availability_target_maximum": float(
            availability_target.max().item()
        ),
        "reliability_gradient_sum": (
            reliability_gradient_sum
        ),
        "teacher_gradient_count": (
            teacher_gradient_count
        ),
        "pre_clipping_gradient_norm": float(
            gradient_norm.item()
        ),
        "peak_gpu_memory_bytes": peak_memory,
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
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
        "Real raw-image two-view RRL-P training batch completed."
    )
    print(f"JSON report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
