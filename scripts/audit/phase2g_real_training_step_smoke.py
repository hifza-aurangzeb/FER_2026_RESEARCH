"""Real one-step RRL-P training smoke test on POSTER++.

This test verifies:

- real POSTER++ forward execution;
- student and frozen teacher paths;
- four-term CRRF objective;
- vectorized counterfactual usefulness;
- backward propagation;
- semantic-gradient isolation;
- finite gradients;
- one optimizer update.

The optimizer used here is smoke-test infrastructure, not the locked final
training recipe.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable, Tuple

import torch
from torch import Tensor, nn

from rrlfer.models.crrf import (
    CRRFLossWeights,
    CRRFTrainingObjective,
    FLIP_REGION_PERMUTATION,
)
from rrlfer.models.rrl_poster import RRLPoster
from third_party.posterv2_locked_v2.models.PosterV2_7cls import (
    pyramid_trans_expr2 as PosterV2Seven,
)


PROJECT = Path("/home/hifza/RRL_FER")

REPORT_PATH = (
    PROJECT
    / "audits"
    / "phase2"
    / "phase2g_real_training_step_smoke.json"
)


def gradient_summary(
    parameters: Iterable[Tuple[str, nn.Parameter]],
) -> Dict[str, object]:
    """Summarize gradients for a parameter group."""

    parameter_count = 0
    parameter_elements = 0
    tensors_with_gradient = 0
    gradient_elements = 0
    finite = True
    absolute_sum = 0.0
    maximum_absolute_gradient = 0.0

    for _, parameter in parameters:
        if not parameter.requires_grad:
            continue

        parameter_count += 1
        parameter_elements += parameter.numel()

        gradient = parameter.grad

        if gradient is None:
            continue

        tensors_with_gradient += 1
        gradient_elements += gradient.numel()

        detached = gradient.detach().float()

        finite = finite and bool(
            torch.isfinite(detached).all()
        )

        absolute_sum += float(
            detached.abs().sum().item()
        )

        maximum_absolute_gradient = max(
            maximum_absolute_gradient,
            float(detached.abs().max().item()),
        )

    return {
        "parameter_tensors": parameter_count,
        "parameter_elements": parameter_elements,
        "tensors_with_gradient": tensors_with_gradient,
        "gradient_elements": gradient_elements,
        "finite": finite,
        "absolute_gradient_sum": absolute_sum,
        "maximum_absolute_gradient": (
            maximum_absolute_gradient
        ),
    }


def require_nonzero_finite_gradient(
    summary: Dict[str, object],
    name: str,
) -> None:
    """Require a parameter group to receive a finite nonzero gradient."""

    if not bool(summary["finite"]):
        raise AssertionError(
            f"{name} contains non-finite gradients."
        )

    if int(summary["tensors_with_gradient"]) == 0:
        raise AssertionError(
            f"{name} received no gradients."
        )

    if float(summary["absolute_gradient_sum"]) <= 0.0:
        raise AssertionError(
            f"{name} received only zero gradients."
        )


def create_model(device: torch.device) -> RRLPoster:
    """Construct a real seven-class RRL-P model."""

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
            "CUDA is required for the real training-step smoke test."
        )

    visible_devices = os.environ.get(
        "CUDA_VISIBLE_DEVICES",
        "UNSET",
    )

    device = torch.device("cuda:0")

    torch.manual_seed(20260806)
    torch.cuda.manual_seed_all(20260806)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # Explicitly initialize the visible logical CUDA device before
    # resetting its memory statistics. With CUDA_VISIBLE_DEVICES=1,
    # physical GPU 1 is exposed to this process as logical cuda:0.
    torch.cuda.set_device(device)
    torch.cuda.init()
    _cuda_initialization_tensor = torch.empty(
        1,
        device=device,
    )
    torch.cuda.synchronize(device)
    del _cuda_initialization_tensor

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    print("===== RRL-FER PHASE 2G REAL TRAINING-STEP SMOKE =====")
    print(f"CUDA_VISIBLE_DEVICES: {visible_devices}")
    print(f"Logical device: {device}")
    print(
        "CUDA device: "
        f"{torch.cuda.get_device_name(device)}"
    )
    print(f"PyTorch: {torch.__version__}")
    print()

    print("Constructing student model...")
    student = create_model(device)

    print("Constructing teacher model...")
    teacher = create_model(device)

    teacher.load_state_dict(
        student.state_dict(),
        strict=True,
    )

    teacher.requires_grad_(False)

    student.train()
    teacher.eval()

    # The frozen MobileFaceNet branch must remain in evaluation mode so its
    # BatchNorm statistics are not modified during RRL-P training.
    student.bridge.baseline.face_landback.eval()
    teacher.bridge.baseline.face_landback.eval()

    batch_size = 2

    student_image = torch.randn(
        batch_size,
        3,
        224,
        224,
        device=device,
    )

    teacher_image = torch.flip(
        student_image,
        dims=(-1,),
    )

    teacher_image = (
        teacher_image
        + 0.005 * torch.randn_like(teacher_image)
    )

    # Synthetic normalized coordinates are used only for integration and
    # gradient validation. They are not treated as verified MobileFaceNet
    # landmark semantics.
    student_landmarks = (
        0.10
        + 0.80
        * torch.rand(
            batch_size,
            68,
            2,
            device=device,
        )
    )

    teacher_landmarks = student_landmarks.clone()
    teacher_landmarks[..., 0] = (
        1.0 - teacher_landmarks[..., 0]
    )

    labels = torch.tensor(
        [1, 4],
        device=device,
        dtype=torch.long,
    )

    valid_support = torch.ones(
        batch_size,
        1,
        14,
        14,
        device=device,
    )

    student_degradation = torch.zeros_like(
        valid_support
    )

    student_degradation[
        :,
        :,
        4:10,
        2:7,
    ] = 0.80

    teacher_degradation = torch.flip(
        student_degradation,
        dims=(-1,),
    )

    objective = CRRFTrainingObjective(
        num_regions=6,
        diffusion_strength=0.5,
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

    # Smoke-only optimizer. This is not the locked experimental recipe.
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

    projection_before = (
        student.reasoner
        .token_extractor
        .projection
        .weight
        .detach()
        .clone()
    )

    print("Running student forward...")

    student_output = student(
        student_image,
        landmarks=student_landmarks,
        enable_crrf=True,
        detach_reliability_for_fusion=True,
    )

    print("Running frozen teacher forward...")

    with torch.no_grad():
        teacher_output = teacher(
            teacher_image,
            landmarks=teacher_landmarks,
            enable_crrf=True,
            detach_reliability_for_fusion=True,
        )

    print("Computing four-term CRRF objective...")

    loss_output = objective(
        student_output=student_output,
        teacher_output=teacher_output,
        labels=labels,
        student_valid_support=valid_support,
        student_degradation_field=(
            student_degradation
        ),
        teacher_valid_support=valid_support,
        teacher_degradation_field=(
            teacher_degradation
        ),
        teacher_view_permutation=(
            FLIP_REGION_PERMUTATION
        ),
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
        if loss.ndim != 0:
            raise AssertionError(
                f"{name} loss is not scalar."
            )

        if not bool(torch.isfinite(loss)):
            raise AssertionError(
                f"{name} loss is non-finite."
            )

        print(
            f"[LOSS] {name}: "
            f"{float(loss.detach().item()):.8f}"
        )

    print("Running backward pass...")

    loss_output.total_loss.backward()

    baseline_gradients = gradient_summary(
        (
            (name, parameter)
            for name, parameter
            in student.bridge.baseline.named_parameters()
            if not name.startswith("face_landback.")
        )
    )

    regional_projection_gradients = gradient_summary(
        student.reasoner
        .token_extractor
        .projection
        .named_parameters()
    )

    reliability_gradients = gradient_summary(
        student.reasoner
        .reliability_heads
        .named_parameters()
    )

    fusion_gradients = gradient_summary(
        student.fusion.named_parameters()
    )

    require_nonzero_finite_gradient(
        baseline_gradients,
        "POSTER++ trainable baseline",
    )

    require_nonzero_finite_gradient(
        regional_projection_gradients,
        "CRRF regional projection",
    )

    require_nonzero_finite_gradient(
        reliability_gradients,
        "CRRF reliability heads",
    )

    require_nonzero_finite_gradient(
        fusion_gradients,
        "CRRF residual fusion",
    )

    teacher_gradients = [
        name
        for name, parameter in teacher.named_parameters()
        if parameter.grad is not None
    ]

    if teacher_gradients:
        raise AssertionError(
            "Frozen teacher unexpectedly received gradients: "
            + ", ".join(teacher_gradients[:10])
        )

    print("[PASS] POSTER++ baseline gradients are finite and nonzero.")
    print("[PASS] CRRF projection gradients are finite and nonzero.")
    print("[PASS] Reliability-head gradients are finite and nonzero.")
    print("[PASS] Residual-fusion gradients are finite and nonzero.")
    print("[PASS] Frozen teacher received no gradients.")

    total_gradient_norm = torch.nn.utils.clip_grad_norm_(
        (
            parameter
            for parameter in student.parameters()
            if parameter.requires_grad
        ),
        max_norm=5.0,
    )

    if not bool(torch.isfinite(total_gradient_norm)):
        raise AssertionError(
            "Total gradient norm is non-finite."
        )

    print(
        "[INFO] Pre-clipping total gradient norm: "
        f"{float(total_gradient_norm.item()):.8f}"
    )

    optimizer.step()

    projection_after = (
        student.reasoner
        .token_extractor
        .projection
        .weight
        .detach()
    )

    projection_change = (
        projection_after - projection_before
    ).abs()

    maximum_projection_change = float(
        projection_change.max().item()
    )

    if maximum_projection_change <= 0.0:
        raise AssertionError(
            "Optimizer step did not change the regional projection."
        )

    print(
        "[PASS] Optimizer updated the regional projection."
    )
    print(
        "[INFO] Maximum projection update: "
        f"{maximum_projection_change:.12f}"
    )

    counterfactual_shape = tuple(
        loss_output
        .counterfactual_probe
        .counterfactual_probabilities
        .shape
    )

    if counterfactual_shape != (
        batch_size,
        6,
        7,
    ):
        raise AssertionError(
            "Unexpected counterfactual shape: "
            f"{counterfactual_shape}."
        )

    print(
        "[PASS] Vectorized counterfactual probabilities: "
        f"{counterfactual_shape}"
    )

    reliability_shape = tuple(
        student_output
        .crrf
        .effective_reliability
        .shape
    )

    if reliability_shape != (
        batch_size,
        6,
    ):
        raise AssertionError(
            "Unexpected reliability shape: "
            f"{reliability_shape}."
        )

    print(
        "[PASS] Regional reliability tensor: "
        f"{reliability_shape}"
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
        "cuda_visible_devices": visible_devices,
        "logical_device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "batch_size": batch_size,
        "losses": {
            name: float(loss.detach().item())
            for name, loss in losses.items()
        },
        "gradient_groups": {
            "baseline": baseline_gradients,
            "regional_projection": (
                regional_projection_gradients
            ),
            "reliability_heads": (
                reliability_gradients
            ),
            "residual_fusion": fusion_gradients,
        },
        "teacher_gradient_count": len(
            teacher_gradients
        ),
        "pre_clipping_gradient_norm": float(
            total_gradient_norm.item()
        ),
        "maximum_projection_update": (
            maximum_projection_change
        ),
        "counterfactual_probability_shape": list(
            counterfactual_shape
        ),
        "reliability_shape": list(
            reliability_shape
        ),
        "peak_gpu_memory_bytes": peak_memory,
        "student_reliability_minimum": float(
            student_output
            .crrf
            .effective_reliability
            .detach()
            .min()
            .item()
        ),
        "student_reliability_maximum": float(
            student_output
            .crrf
            .effective_reliability
            .detach()
            .max()
            .item()
        ),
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
    print("Real RRL-P forward, backward, and optimizer step completed.")
    print(f"JSON report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
