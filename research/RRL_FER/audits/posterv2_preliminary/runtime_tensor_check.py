#!/usr/bin/env python3

import inspect
import json
import platform
import sys
from pathlib import Path
from typing import Any

import torch

from models.PosterV2_7cls import pyramid_trans_expr2


REPO_ROOT = Path("/home/hifza/POSTER_V2")
OUTPUT_JSON = REPO_ROOT / "rrl_audit" / "runtime_tensor_shapes.json"


def describe(value: Any) -> Any:
    """Return a JSON-serializable tensor structure description."""
    if torch.is_tensor(value):
        finite = bool(torch.isfinite(value).all().item())
        return {
            "type": "tensor",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
            "finite": finite,
        }

    if isinstance(value, tuple):
        return {
            "type": "tuple",
            "items": [describe(item) for item in value],
        }

    if isinstance(value, list):
        return {
            "type": "list",
            "items": [describe(item) for item in value],
        }

    if isinstance(value, dict):
        return {
            "type": "dict",
            "items": {str(key): describe(item) for key, item in value.items()},
        }

    return {
        "type": type(value).__name__,
        "value": str(value),
    }


def parameter_count(module: torch.nn.Module) -> dict:
    total = sum(parameter.numel() for parameter in module.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
    )
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }


def print_source(title: str, callable_object: Any) -> None:
    print()
    print(f"===== SOURCE: {title} =====")
    try:
        print(inspect.getsource(callable_object))
    except (OSError, TypeError) as error:
        print(f"Could not retrieve source: {error}")


def main() -> int:
    torch.manual_seed(2026)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("===== RRL-P RUNTIME TENSOR CHECK =====")
    print(f"Python: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Selected device: {device}")

    if torch.cuda.is_available():
        print(f"CUDA runtime: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print()
    print("===== MODEL INITIALIZATION =====")
    model = pyramid_trans_expr2(
        img_size=224,
        num_classes=7,
        window_size=[28, 14, 7],
        num_heads=[2, 4, 8],
        dims=[64, 128, 256],
        embed_dim=768,
    )

    model = model.to(device)
    model.eval()

    counts = {
        "whole_model": parameter_count(model),
        "landmark_backbone": parameter_count(model.face_landback),
        "ir50_backbone": parameter_count(model.ir_back),
        "vision_transformer": parameter_count(model.VIT),
    }

    print()
    print("===== PARAMETER COUNTS =====")
    for name, values in counts.items():
        print(
            f"{name}: "
            f"total={values['total']:,}, "
            f"trainable={values['trainable']:,}, "
            f"frozen={values['frozen']:,}"
        )

    captures = {}
    hook_handles = []

    modules_to_capture = {
        "face_landback": model.face_landback,
        "ir_back": model.ir_back,

        "conv1": model.conv1,
        "conv2": model.conv2,
        "conv3": model.conv3,

        "attn1": model.attn1,
        "attn2": model.attn2,
        "attn3": model.attn3,

        "ffn1_cross_fused": model.ffn1,
        "ffn2_cross_fused": model.ffn2,
        "ffn3_cross_fused": model.ffn3,

        "embed_q": model.embed_q,
        "embed_k": model.embed_k,
        "embed_v": model.embed_v,

        "vit_blocks": model.VIT.blocks,
        "vit_norm": model.VIT.norm,
        "vit_se_block": model.VIT.se_block,
        "vit_classifier": model.VIT.head,
    }

    def make_hook(name: str):
        def hook(_module, inputs, output):
            captures[name] = {
                "input": describe(inputs),
                "output": describe(output),
            }
        return hook

    for name, module in modules_to_capture.items():
        hook_handles.append(module.register_forward_hook(make_hook(name)))

    input_tensor = torch.randn(
        1,
        3,
        224,
        224,
        device=device,
        dtype=torch.float32,
    )

    print()
    print("===== FORWARD PASS =====")

    with torch.inference_mode():
        output = model(input_tensor)

    for handle in hook_handles:
        handle.remove()

    captures["model_input"] = describe(input_tensor)
    captures["model_output"] = describe(output)

    print(f"Input: {input_tensor.shape}")
    print(f"Output: {output.shape}")
    print(f"Output finite: {bool(torch.isfinite(output).all().item())}")

    print()
    print("===== CAPTURED TENSOR STRUCTURES =====")
    for name, information in captures.items():
        print()
        print(f"[{name}]")
        print(json.dumps(information, indent=2))

    expected_shapes = {
        "ffn1_cross_fused": [1, 28, 28, 64],
        "ffn2_cross_fused": [1, 14, 14, 128],
        "ffn3_cross_fused": [1, 7, 7, 256],
        "embed_q": [1, 768, 7, 7],
        "embed_k": [1, 768, 7, 7],
        "embed_v": [1, 49, 768],
        "vit_blocks": [1, 148, 768],
        "vit_norm": [1, 148, 768],
        "vit_se_block": [1, 768],
        "vit_classifier": [1, 7],
        "model_output": [1, 7],
    }

    shape_checks = {}

    print()
    print("===== EXPECTED SHAPE CHECKS =====")

    for name, expected in expected_shapes.items():
        if name == "model_output":
            actual = list(output.shape)
        else:
            actual_description = captures[name]["output"]
            actual = actual_description.get("shape")

        passed = actual == expected
        shape_checks[name] = {
            "expected": expected,
            "actual": actual,
            "passed": passed,
        }

        status = "PASS" if passed else "FAIL"
        print(
            f"[{status}] {name}: "
            f"expected={expected}, actual={actual}"
        )

    all_checks_passed = all(
        item["passed"] for item in shape_checks.values()
    )

    report = {
        "device": str(device),
        "torch_version": torch.__version__,
        "parameter_counts": counts,
        "captures": captures,
        "shape_checks": shape_checks,
        "all_shape_checks_passed": all_checks_passed,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print()
    print(f"JSON report: {OUTPUT_JSON}")
    print(
        "FINAL STATUS: "
        + ("PASS" if all_checks_passed else "FAIL")
    )

    print_source(
        "pyramid_trans_expr2.forward",
        model.forward,
    )
    print_source(
        "MobileFaceNet.forward",
        model.face_landback.forward,
    )
    print_source(
        "IR50 Backbone.forward",
        model.ir_back.forward,
    )
    print_source(
        "VisionTransformer.forward_features",
        model.VIT.forward_features,
    )

    return 0 if all_checks_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
