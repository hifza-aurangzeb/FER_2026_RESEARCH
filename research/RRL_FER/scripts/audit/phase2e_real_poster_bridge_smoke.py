"""Real POSTER++ to RRL-P integration smoke test.

Runs the locked seven-class and eight-class POSTER++ implementations through
the single-pass feature bridge on one CUDA device.

This is an architecture integration test, not an accuracy evaluation.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from typing import Any, Dict, Type

import torch
from torch import Tensor, nn

from rrlfer.models.rrl_poster import RRLPoster
from third_party.posterv2_locked_v2.models.PosterV2_7cls import (
    pyramid_trans_expr2 as PosterV2Seven,
)
from third_party.posterv2_locked_v2.models.PosterV2_8cls import (
    pyramid_trans_expr2 as PosterV2Eight,
)


PROJECT = Path("/home/hifza/RRL_FER")
REPORT_PATH = (
    PROJECT
    / "audits"
    / "phase2"
    / "phase2e_real_poster_bridge_smoke.json"
)


def tensor_statistics(tensor: Tensor) -> Dict[str, Any]:
    detached = tensor.detach().float()

    return {
        "shape": list(detached.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "finite": bool(torch.isfinite(detached).all()),
        "minimum": float(detached.min().item()),
        "maximum": float(detached.max().item()),
        "mean": float(detached.mean().item()),
        "standard_deviation": float(
            detached.std(unbiased=False).item()
        ),
        "absolute_mean": float(detached.abs().mean().item()),
    }


def comparison(
    first: Tensor,
    second: Tensor,
) -> Dict[str, Any]:
    if first.shape != second.shape:
        return {
            "same_shape": False,
            "exact_equal": False,
            "maximum_absolute_difference": None,
            "mean_absolute_difference": None,
        }

    difference = (
        first.detach().float()
        - second.detach().float()
    ).abs()

    return {
        "same_shape": True,
        "exact_equal": bool(torch.equal(first, second)),
        "maximum_absolute_difference": float(
            difference.max().item()
        ),
        "mean_absolute_difference": float(
            difference.mean().item()
        ),
    }


def count_parameters(model: nn.Module) -> Dict[str, int]:
    return {
        "total": sum(
            parameter.numel()
            for parameter in model.parameters()
        ),
        "trainable": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    }


def assert_shape(
    tensor: Tensor,
    expected: tuple,
    name: str,
) -> None:
    observed = tuple(tensor.shape)

    if observed != expected:
        raise AssertionError(
            f"{name} shape mismatch: "
            f"expected {expected}, observed {observed}."
        )


def assert_finite(
    tensor: Tensor,
    name: str,
) -> None:
    if not bool(torch.isfinite(tensor).all()):
        raise AssertionError(
            f"{name} contains NaN or Inf values."
        )


def run_variant(
    *,
    name: str,
    constructor: Type[nn.Module],
    num_classes: int,
    device: torch.device,
) -> Dict[str, Any]:
    print()
    print("=" * 88)
    print(f"RUNNING {name}")
    print("=" * 88)

    torch.manual_seed(20260806)
    torch.cuda.manual_seed_all(20260806)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    baseline = constructor(
        num_classes=num_classes,
    ).to(device)

    baseline.eval()

    model = RRLPoster(
        baseline=baseline,
        num_classes=num_classes,
        middle_channels=128,
        embed_dim=768,
        num_regions=6,
        reliability_hidden_dim=256,
        diffusion_strength=0.5,
        agreement_temperature=0.25,
        initial_residual_scale=1e-3,
        crrf_enabled=True,
    ).to(device)

    model.eval()

    image = torch.randn(
        1,
        3,
        224,
        224,
        device=device,
    )

    # Synthetic coordinates are used only to execute the active CRRF path.
    # They are not treated as MobileFaceNet landmark semantics.
    landmarks = (
        0.10
        + 0.80
        * torch.rand(
            1,
            68,
            2,
            device=device,
        )
    )

    zero_reliability = torch.zeros(
        1,
        6,
        device=device,
    )

    with torch.inference_mode():
        direct_baseline_logits = baseline(image)

        disabled_output = model(
            image,
            enable_crrf=False,
        )

        zero_output = model(
            image,
            landmarks=landmarks,
            enable_crrf=True,
            reliability_override=zero_reliability,
        )

        active_output = model(
            image,
            landmarks=landmarks,
            enable_crrf=True,
        )

    torch.cuda.synchronize(device)

    bundle = disabled_output.baseline_features

    assert_shape(
        direct_baseline_logits,
        (1, num_classes),
        f"{name} direct logits",
    )

    assert_shape(
        bundle.baseline_logits,
        (1, num_classes),
        f"{name} bridged logits",
    )

    assert_shape(
        bundle.middle_fused_map,
        (1, 128, 14, 14),
        f"{name} middle fused map",
    )

    assert_shape(
        bundle.global_embedding,
        (1, 768),
        f"{name} global embedding",
    )

    assert_shape(
        bundle.raw_landmark_output,
        (1, 136),
        f"{name} raw landmark output",
    )

    assert_shape(
        bundle.classifier_weight,
        (num_classes, 768),
        f"{name} classifier weight",
    )

    assert_shape(
        active_output.logits,
        (1, num_classes),
        f"{name} active logits",
    )

    assert_shape(
        active_output.crrf.effective_reliability,
        (1, 6),
        f"{name} reliability",
    )

    assert_shape(
        active_output.crrf.regional_evidence,
        (1, 768),
        f"{name} regional evidence",
    )

    assert_shape(
        active_output.crrf.diffusion.adjacency,
        (1, 6, 6),
        f"{name} adjacency",
    )

    assert_finite(
        bundle.middle_fused_map,
        f"{name} middle fused map",
    )

    assert_finite(
        bundle.global_embedding,
        f"{name} global embedding",
    )

    assert_finite(
        bundle.raw_landmark_output,
        f"{name} raw landmark output",
    )

    assert_finite(
        active_output.logits,
        f"{name} active logits",
    )

    assert_finite(
        active_output.crrf.effective_reliability,
        f"{name} reliability",
    )

    disabled_comparison = comparison(
        direct_baseline_logits,
        disabled_output.logits,
    )

    zero_logits_comparison = comparison(
        zero_output.baseline_logits,
        zero_output.logits,
    )

    zero_embedding_comparison = comparison(
        zero_output.baseline_features.global_embedding,
        zero_output.fusion.fused_embedding,
    )

    if not disabled_comparison["exact_equal"]:
        raise AssertionError(
            f"{name}: disabled RRL-P logits are not exactly "
            "equal to direct POSTER++ logits."
        )

    if not zero_logits_comparison["exact_equal"]:
        raise AssertionError(
            f"{name}: zero-reliability active logits are not "
            "exactly equal to baseline logits."
        )

    if not zero_embedding_comparison["exact_equal"]:
        raise AssertionError(
            f"{name}: zero-reliability fusion is not an exact "
            "embedding identity."
        )

    reliability = (
        active_output.crrf.effective_reliability
    )

    reliability_minimum = float(
        reliability.min().item()
    )
    reliability_maximum = float(
        reliability.max().item()
    )

    if reliability_minimum < 0.0:
        raise AssertionError(
            f"{name}: reliability fell below zero."
        )

    if reliability_maximum > 1.0:
        raise AssertionError(
            f"{name}: reliability exceeded one."
        )

    result: Dict[str, Any] = {
        "name": name,
        "num_classes": num_classes,
        "parameter_counts": count_parameters(model),
        "baseline_logits": tensor_statistics(
            bundle.baseline_logits
        ),
        "middle_fused_map": tensor_statistics(
            bundle.middle_fused_map
        ),
        "global_embedding": tensor_statistics(
            bundle.global_embedding
        ),
        "raw_landmark_output": tensor_statistics(
            bundle.raw_landmark_output
        ),
        "classifier_weight": tensor_statistics(
            bundle.classifier_weight
        ),
        "active_logits": tensor_statistics(
            active_output.logits
        ),
        "predicted_availability": tensor_statistics(
            active_output.crrf.reliability_factors.availability
        ),
        "predicted_stability": tensor_statistics(
            active_output.crrf.reliability_factors.stability
        ),
        "predicted_usefulness": tensor_statistics(
            active_output.crrf.reliability_factors.usefulness
        ),
        "predicted_reliability": tensor_statistics(
            active_output.crrf.effective_reliability
        ),
        "regional_evidence": tensor_statistics(
            active_output.crrf.regional_evidence
        ),
        "adjacency": tensor_statistics(
            active_output.crrf.diffusion.adjacency
        ),
        "reliable_conflict": tensor_statistics(
            active_output.diagnostics.reliable_conflict
        ),
        "insufficient_evidence": tensor_statistics(
            active_output.diagnostics.insufficient_evidence
        ),
        "disabled_mode_comparison": (
            disabled_comparison
        ),
        "zero_reliability_logits_comparison": (
            zero_logits_comparison
        ),
        "zero_reliability_embedding_comparison": (
            zero_embedding_comparison
        ),
        "peak_gpu_memory_bytes": int(
            torch.cuda.max_memory_allocated(device)
        ),
    }

    print(
        f"[PASS] {name} direct logits: "
        f"{tuple(direct_baseline_logits.shape)}"
    )
    print(
        f"[PASS] {name} middle map: "
        f"{tuple(bundle.middle_fused_map.shape)}"
    )
    print(
        f"[PASS] {name} global representation: "
        f"{tuple(bundle.global_embedding.shape)}"
    )
    print(
        f"[PASS] {name} hidden MobileFaceNet output: "
        f"{tuple(bundle.raw_landmark_output.shape)}"
    )
    print(
        f"[PASS] {name} disabled exact equivalence: "
        f"{disabled_comparison['exact_equal']}"
    )
    print(
        f"[PASS] {name} zero-reliability logits identity: "
        f"{zero_logits_comparison['exact_equal']}"
    )
    print(
        f"[PASS] {name} zero-reliability embedding identity: "
        f"{zero_embedding_comparison['exact_equal']}"
    )
    print(
        f"[INFO] {name} raw 136-D range: "
        f"{result['raw_landmark_output']['minimum']:.6f} "
        f"to "
        f"{result['raw_landmark_output']['maximum']:.6f}"
    )
    print(
        f"[INFO] {name} predicted reliability range: "
        f"{reliability_minimum:.6f} "
        f"to {reliability_maximum:.6f}"
    )
    print(
        f"[INFO] {name} peak allocated GPU memory: "
        f"{result['peak_gpu_memory_bytes'] / 1024**3:.3f} GiB"
    )

    del active_output
    del zero_output
    del disabled_output
    del direct_baseline_logits
    del image
    del landmarks
    del model
    del baseline

    gc.collect()
    torch.cuda.empty_cache()

    return result


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for the real POSTER++ bridge smoke test."
        )

    visible_devices = os.environ.get(
        "CUDA_VISIBLE_DEVICES",
        "UNSET",
    )

    device = torch.device("cuda:0")

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    print("===== RRL-FER PHASE 2E REAL POSTER++ BRIDGE SMOKE =====")
    print(f"CUDA_VISIBLE_DEVICES: {visible_devices}")
    print(f"Logical CUDA device: {device}")
    print(
        "CUDA device name: "
        f"{torch.cuda.get_device_name(device)}"
    )
    print(f"PyTorch: {torch.__version__}")
    print()

    results = {
        "status": "PASS",
        "cuda_visible_devices": visible_devices,
        "logical_device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "variants": [],
    }

    results["variants"].append(
        run_variant(
            name="POSTER++ 7-class",
            constructor=PosterV2Seven,
            num_classes=7,
            device=device,
        )
    )

    results["variants"].append(
        run_variant(
            name="POSTER++ 8-class",
            constructor=PosterV2Eight,
            num_classes=8,
            device=device,
        )
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(
            results,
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
    print("Real seven-class and eight-class POSTER++ bridge tests passed.")
    print(f"JSON report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
