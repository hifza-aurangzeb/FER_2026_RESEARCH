"""Audit the real runtime tensor interface of RRL-P and CRRF."""

from __future__ import annotations

from dataclasses import is_dataclass, fields
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch import Tensor

from rrlfer.data.loader_factory import (
    build_locked_dataloaders,
)
from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)
from rrlfer.training.recipes import (
    get_frozen_training_recipe,
)


PROJECT = Path("/home/hifza/RRL_FER")

OUTPUT_JSON = (
    PROJECT
    / "audits"
    / "phase4"
    / "phase4b_real_crrf_interface_audit.json"
)

OUTPUT_TEXT = (
    PROJECT
    / "audits"
    / "phase4"
    / "phase4b_real_crrf_interface_audit.txt"
)


def describe_tensor(value: Tensor) -> Dict[str, Any]:
    detached = value.detach()

    record: Dict[str, Any] = {
        "type": "Tensor",
        "shape": list(detached.shape),
        "dtype": str(detached.dtype),
        "device": str(detached.device),
        "requires_grad": bool(
            value.requires_grad
        ),
        "finite": bool(
            torch.isfinite(detached).all().item()
        ),
    }

    if (
        detached.numel() > 0
        and detached.is_floating_point()
    ):
        floating = detached.float()

        record.update(
            {
                "minimum": float(
                    floating.min().item()
                ),
                "maximum": float(
                    floating.max().item()
                ),
                "mean": float(
                    floating.mean().item()
                ),
                "std": float(
                    floating.std(
                        unbiased=False
                    ).item()
                ),
            }
        )

    return record


def object_items(value: Any):
    if value is None:
        return []

    if isinstance(value, dict):
        return list(value.items())

    if hasattr(value, "_asdict"):
        return list(
            value._asdict().items()
        )

    if is_dataclass(value):
        return [
            (
                field.name,
                getattr(value, field.name),
            )
            for field in fields(value)
        ]

    if hasattr(value, "__dict__"):
        return list(vars(value).items())

    return []


def describe(
    value: Any,
    *,
    depth: int = 0,
    max_depth: int = 5,
) -> Any:
    if torch.is_tensor(value):
        return describe_tensor(value)

    if value is None:
        return {
            "type": "None"
        }

    if depth >= max_depth:
        return {
            "type": type(value).__name__,
            "truncated": True,
        }

    if isinstance(value, (str, int, float, bool)):
        return {
            "type": type(value).__name__,
            "value": value,
        }

    if isinstance(value, (list, tuple)):
        return {
            "type": type(value).__name__,
            "length": len(value),
            "items": [
                describe(
                    item,
                    depth=depth + 1,
                    max_depth=max_depth,
                )
                for item in value
            ],
        }

    items = object_items(value)

    if items:
        return {
            "type": type(value).__name__,
            "fields": {
                str(key): describe(
                    item,
                    depth=depth + 1,
                    max_depth=max_depth,
                )
                for key, item in items
            },
        }

    return {
        "type": type(value).__name__,
        "repr": repr(value)[:500],
    }


def flatten_tensor_paths(
    description: Any,
    *,
    prefix: str = "",
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    if not isinstance(description, dict):
        return records

    if description.get("type") == "Tensor":
        records.append(
            {
                "path": prefix or "<root>",
                **description,
            }
        )
        return records

    fields_value = description.get("fields")

    if isinstance(fields_value, dict):
        for key, child in fields_value.items():
            child_prefix = (
                key
                if not prefix
                else f"{prefix}.{key}"
            )

            records.extend(
                flatten_tensor_paths(
                    child,
                    prefix=child_prefix,
                )
            )

    items = description.get("items")

    if isinstance(items, list):
        for index, child in enumerate(items):
            child_prefix = (
                f"[{index}]"
                if not prefix
                else f"{prefix}[{index}]"
            )

            records.extend(
                flatten_tensor_paths(
                    child,
                    prefix=child_prefix,
                )
            )

    return records


def main() -> None:
    device = torch.device("cuda:0")

    recipe = get_frozen_training_recipe(
        "rafdb"
    )

    loaders = build_locked_dataloaders(
        recipe=recipe,
        seed=42,
        batch_size=2,
        workers=0,
        pin_memory=True,
    )

    batch = next(
        iter(loaders.evaluation_loader)
    )

    model, metadata = build_locked_rrl_poster(
        num_classes=7,
        device=device,
        crrf_enabled=True,
    )

    model.eval()

    images = (
        batch.views.teacher.image
        .to(device)
    )

    support = (
        batch.views.teacher.valid_support
        .to(device)
    )

    labels = batch.label.to(device)

    hook_records: Dict[str, Any] = {}
    hooks = []

    selected_terms = (
        "crrf",
        "region",
        "reliability",
        "reasoner",
        "diffusion",
        "counterfactual",
        "fusion",
    )

    for name, module in model.named_modules():
        lowered = name.lower()

        if not name:
            continue

        if not any(
            term in lowered
            for term in selected_terms
        ):
            continue

        def make_hook(module_name: str):
            def hook(
                module,
                inputs,
                output,
            ):
                del module
                del inputs

                hook_records[
                    module_name
                ] = describe(
                    output,
                    max_depth=4,
                )

            return hook

        hooks.append(
            module.register_forward_hook(
                make_hook(name)
            )
        )

    try:
        with torch.inference_mode():
            output = model(
                images,
                face_support=support,
                enable_crrf=True,
                detach_reliability_for_fusion=True,
            )
    finally:
        for handle in hooks:
            handle.remove()

    batch_description = describe(
        batch,
        max_depth=5,
    )

    output_description = describe(
        output,
        max_depth=6,
    )

    hook_description = {
        key: value
        for key, value
        in sorted(hook_records.items())
    }

    output_tensor_paths = flatten_tensor_paths(
        output_description
    )

    hook_tensor_paths = []

    for module_name, description in (
        hook_description.items()
    ):
        for record in flatten_tensor_paths(
            description
        ):
            hook_tensor_paths.append(
                {
                    **record,
                    "path": (
                        f"{module_name}::"
                        f"{record['path']}"
                    ),
                }
            )

    report = {
        "status": "PASS",
        "device": str(device),
        "labels": labels.cpu().tolist(),
        "model_type": type(model).__name__,
        "metadata": {
            "num_classes": metadata.num_classes,
            "lock_version": metadata.lock_version,
            "model_module": metadata.model_module,
        },
        "forward_signature": str(
            inspect.signature(model.forward)
        ),
        "batch": batch_description,
        "output": output_description,
        "selected_module_outputs": (
            hook_description
        ),
        "output_tensor_paths": (
            output_tensor_paths
        ),
        "hook_tensor_paths": (
            hook_tensor_paths
        ),
    }

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_JSON.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    lines = [
        "===== PHASE 4B REAL CRRF INTERFACE AUDIT =====",
        "",
        f"model: {report['model_type']}",
        f"forward: {report['forward_signature']}",
        f"labels: {report['labels']}",
        "",
        "===== DIRECT MODEL OUTPUT TENSORS =====",
    ]

    for record in output_tensor_paths:
        lines.append(
            f"{record['path']}: "
            f"shape={record['shape']} "
            f"dtype={record['dtype']} "
            f"finite={record['finite']}"
        )

    lines.extend(
        [
            "",
            "===== SELECTED MODULE OUTPUT TENSORS =====",
        ]
    )

    for record in hook_tensor_paths:
        lines.append(
            f"{record['path']}: "
            f"shape={record['shape']} "
            f"dtype={record['dtype']} "
            f"finite={record['finite']}"
        )

    lines.extend(
        [
            "",
            "===== SELECTED MODULE NAMES =====",
        ]
    )

    for module_name in sorted(
        hook_description
    ):
        lines.append(module_name)

    lines.extend(
        [
            "",
            "FINAL STATUS: PASS",
        ]
    )

    rendered = "\n".join(lines) + "\n"

    OUTPUT_TEXT.write_text(
        rendered,
        encoding="utf-8",
    )

    print(rendered, end="")
    print(f"JSON report: {OUTPUT_JSON}")
    print(f"Text report: {OUTPUT_TEXT}")


if __name__ == "__main__":
    main()
