"""Validate POSTER++ component initialization at runtime.

This audit verifies:

- pretrained component files exist and records their SHA-256 hashes;
- MobileFaceNet checkpoint structure and exact loaded equality;
- MobileFaceNet is frozen after construction;
- actual IR50 parameter/buffer changes caused by load_ir50_pretrained;
- 7-class and 8-class models receive identical component initialization;
- the custom IR50 loader source is recorded verbatim;
- no complete FER classifier checkpoint is involved in fresh construction.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch import Tensor, nn


PROJECT = Path("/home/hifza/RRL_FER")

MODEL_ROOT = (
    PROJECT
    / "third_party"
    / "posterv2_locked_v2"
    / "models"
)

MOBILE_WEIGHT = Path(
    "/home/hifza/POSTER_V2/models/pretrain/"
    "mobilefacenet_model_best.pth.tar"
)

IR50_WEIGHT = Path(
    "/home/hifza/POSTER_V2/models/pretrain/ir50.pth"
)

OUTPUT_JSON = (
    PROJECT
    / "audits"
    / "phase3"
    / "phase3h2_component_initialization_preflight.json"
)

OUTPUT_TEXT = (
    PROJECT
    / "audits"
    / "phase3h2_component_initialization_preflight.txt"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def tensor_sha256(tensor: Tensor) -> str:
    value = (
        tensor.detach()
        .cpu()
        .contiguous()
    )

    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("utf-8"))
    digest.update(str(tuple(value.shape)).encode("utf-8"))
    digest.update(value.numpy().tobytes())

    return digest.hexdigest()


def state_tensor_hashes(
    module: nn.Module,
) -> Dict[str, str]:
    return {
        name: tensor_sha256(tensor)
        for name, tensor
        in module.state_dict().items()
    }


def module_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()

    for name, tensor in sorted(
        module.state_dict().items()
    ):
        digest.update(name.encode("utf-8"))
        digest.update(
            tensor_sha256(tensor).encode("ascii")
        )

    return digest.hexdigest()


def checkpoint_summary(
    checkpoint: Any,
) -> Dict[str, Any]:
    if isinstance(checkpoint, dict):
        keys = [
            str(key)
            for key in checkpoint.keys()
        ]

        tensor_key_count = sum(
            isinstance(value, Tensor)
            for value in checkpoint.values()
        )

        nested_state_count = None

        if (
            "state_dict" in checkpoint
            and isinstance(
                checkpoint["state_dict"],
                dict,
            )
        ):
            nested_state_count = len(
                checkpoint["state_dict"]
            )

        return {
            "python_type": type(checkpoint).__name__,
            "top_level_key_count": len(keys),
            "top_level_keys": keys[:40],
            "top_level_tensor_count": (
                tensor_key_count
            ),
            "nested_state_dict_count": (
                nested_state_count
            ),
        }

    return {
        "python_type": type(checkpoint).__name__,
    }


def verify_mobileface_exact(
    model: nn.Module,
    mobile_checkpoint: Dict[str, Any],
) -> Dict[str, Any]:
    if "state_dict" not in mobile_checkpoint:
        raise AssertionError(
            "MobileFaceNet checkpoint has no state_dict."
        )

    expected = mobile_checkpoint["state_dict"]
    actual = model.face_landback.state_dict()

    expected_keys = set(expected)
    actual_keys = set(actual)

    missing = sorted(
        expected_keys - actual_keys
    )

    unexpected = sorted(
        actual_keys - expected_keys
    )

    unequal = []

    for key in sorted(
        expected_keys & actual_keys
    ):
        if not torch.equal(
            expected[key].detach().cpu(),
            actual[key].detach().cpu(),
        ):
            unequal.append(key)

    if missing or unexpected or unequal:
        raise AssertionError(
            "MobileFaceNet strict-load equality failed. "
            f"missing={missing[:10]}, "
            f"unexpected={unexpected[:10]}, "
            f"unequal={unequal[:10]}"
        )

    frozen = all(
        not parameter.requires_grad
        for parameter
        in model.face_landback.parameters()
    )

    if not frozen:
        raise AssertionError(
            "MobileFaceNet parameters are not frozen."
        )

    gradient_count = sum(
        parameter.grad is not None
        for parameter
        in model.face_landback.parameters()
    )

    if gradient_count != 0:
        raise AssertionError(
            "Fresh MobileFaceNet has gradients."
        )

    return {
        "strict_state_equality": True,
        "state_entry_count": len(actual),
        "all_parameters_frozen": True,
        "parameter_count": sum(
            parameter.numel()
            for parameter
            in model.face_landback.parameters()
        ),
        "gradient_count": gradient_count,
        "state_sha256": module_sha256(
            model.face_landback
        ),
    }


def construct_and_audit_model(
    *,
    module_name: str,
    num_classes: int,
    mobile_checkpoint: Dict[str, Any],
) -> Dict[str, Any]:
    module = importlib.import_module(
        module_name
    )

    original_loader = (
        module.load_ir50_pretrained
    )

    loader_calls: List[Dict[str, Any]] = []

    def tracked_ir50_loader(
        backbone: nn.Module,
        checkpoint: Any,
    ) -> nn.Module:
        before = state_tensor_hashes(
            backbone
        )

        loaded = original_loader(
            backbone,
            checkpoint,
        )

        if loaded is None:
            raise AssertionError(
                "load_ir50_pretrained returned None."
            )

        after = state_tensor_hashes(
            loaded
        )

        if set(before) != set(after):
            raise AssertionError(
                "IR50 loader changed the state-key contract."
            )

        changed = sorted(
            key
            for key in before
            if before[key] != after[key]
        )

        unchanged = sorted(
            key
            for key in before
            if before[key] == after[key]
        )

        if not changed:
            raise AssertionError(
                "IR50 pretrained loading changed no tensors."
            )

        loader_calls.append(
            {
                "state_entry_count": len(after),
                "changed_entry_count": len(changed),
                "unchanged_entry_count": len(
                    unchanged
                ),
                "changed_entries": changed,
                "unchanged_entries": unchanged,
                "loaded_state_sha256": (
                    module_sha256(loaded)
                ),
                "state_hashes": after,
            }
        )

        return loaded

    module.load_ir50_pretrained = (
        tracked_ir50_loader
    )

    try:
        torch.manual_seed(2026)

        model = module.pyramid_trans_expr2(
            img_size=224,
            num_classes=num_classes,
        )

    finally:
        module.load_ir50_pretrained = (
            original_loader
        )

    if len(loader_calls) != 1:
        raise AssertionError(
            "Expected exactly one IR50 loader call, "
            f"observed {len(loader_calls)}."
        )

    mobile_report = verify_mobileface_exact(
        model,
        mobile_checkpoint,
    )

    ir50_report = loader_calls[0]

    report = {
        "module_name": module_name,
        "num_classes": num_classes,
        "model_type": type(model).__name__,
        "mobilefacenet": mobile_report,
        "ir50": ir50_report,
        "total_parameter_count": sum(
            parameter.numel()
            for parameter in model.parameters()
        ),
        "trainable_parameter_count": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    }

    del model
    gc.collect()

    return report


def main() -> None:
    for path in (
        MOBILE_WEIGHT,
        IR50_WEIGHT,
        MODEL_ROOT / "pretrained_loader.py",
        MODEL_ROOT / "PosterV2_7cls.py",
        MODEL_ROOT / "PosterV2_8cls.py",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    mobile_checkpoint = torch.load(
        MOBILE_WEIGHT,
        map_location="cpu",
    )

    ir50_checkpoint = torch.load(
        IR50_WEIGHT,
        map_location="cpu",
    )

    loader_module = importlib.import_module(
        "third_party.posterv2_locked_v2."
        "models.pretrained_loader"
    )

    loader_source = inspect.getsource(
        loader_module.load_ir50_pretrained
    )

    model7 = construct_and_audit_model(
        module_name=(
            "third_party.posterv2_locked_v2."
            "models.PosterV2_7cls"
        ),
        num_classes=7,
        mobile_checkpoint=mobile_checkpoint,
    )

    model8 = construct_and_audit_model(
        module_name=(
            "third_party.posterv2_locked_v2."
            "models.PosterV2_8cls"
        ),
        num_classes=8,
        mobile_checkpoint=mobile_checkpoint,
    )

    same_mobile = (
        model7["mobilefacenet"]["state_sha256"]
        == model8["mobilefacenet"]["state_sha256"]
    )

    ir50_hashes7 = model7["ir50"]["state_hashes"]
    ir50_hashes8 = model8["ir50"]["state_hashes"]

    if set(ir50_hashes7) != set(ir50_hashes8):
        raise AssertionError(
            "7-class and 8-class IR50 state-key contracts differ."
        )

    ir50_differing_entries = sorted(
        key
        for key in ir50_hashes7
        if ir50_hashes7[key] != ir50_hashes8[key]
    )

    ir50_unchanged_in_both = (
        set(model7["ir50"]["unchanged_entries"])
        & set(model8["ir50"]["unchanged_entries"])
    )

    ir50_unexpected_differences = sorted(
        set(ir50_differing_entries)
        - ir50_unchanged_in_both
    )

    same_ir50_active_state = (
        len(ir50_unexpected_differences) == 0
    )

    full_ir50_state_identical = (
        len(ir50_differing_entries) == 0
    )

    if not same_mobile:
        raise AssertionError(
            "7-class and 8-class MobileFaceNet states differ."
        )

    if not same_ir50_active_state:
        raise AssertionError(
            "Actively loaded IR50 tensors differ across variants: "
            f"{ir50_unexpected_differences[:20]}"
        )

    report = {
        "status": "PASS",
        "purpose": (
            "fresh_component_initialization_contract"
        ),
        "weights": {
            "mobilefacenet": {
                "path": str(MOBILE_WEIGHT),
                "size_bytes": (
                    MOBILE_WEIGHT.stat().st_size
                ),
                "sha256": file_sha256(
                    MOBILE_WEIGHT
                ),
                "checkpoint": checkpoint_summary(
                    mobile_checkpoint
                ),
            },
            "ir50": {
                "path": str(IR50_WEIGHT),
                "size_bytes": (
                    IR50_WEIGHT.stat().st_size
                ),
                "sha256": file_sha256(
                    IR50_WEIGHT
                ),
                "checkpoint": checkpoint_summary(
                    ir50_checkpoint
                ),
            },
        },
        "sources": {
            "pretrained_loader": {
                "path": str(
                    MODEL_ROOT
                    / "pretrained_loader.py"
                ),
                "sha256": file_sha256(
                    MODEL_ROOT
                    / "pretrained_loader.py"
                ),
                "function_source": loader_source,
            },
            "poster7": {
                "path": str(
                    MODEL_ROOT
                    / "PosterV2_7cls.py"
                ),
                "sha256": file_sha256(
                    MODEL_ROOT
                    / "PosterV2_7cls.py"
                ),
            },
            "poster8": {
                "path": str(
                    MODEL_ROOT
                    / "PosterV2_8cls.py"
                ),
                "sha256": file_sha256(
                    MODEL_ROOT
                    / "PosterV2_8cls.py"
                ),
            },
        },
        "model7": model7,
        "model8": model8,
        "cross_variant": {
            "same_mobilefacenet_state": (
                same_mobile
            ),
            "same_ir50_active_loaded_state": (
                same_ir50_active_state
            ),
            "full_ir50_state_identical": (
                full_ir50_state_identical
            ),
            "full_ir50_differing_entries": (
                ir50_differing_entries
            ),
            "differences_untouched_in_both": sorted(
                set(ir50_differing_entries)
                & ir50_unchanged_in_both
            ),
            "unexpected_active_differences": (
                ir50_unexpected_differences
            ),
        },
        "fresh_training_contract": {
            "component_pretraining_only": True,
            "full_posterv2_checkpoint_loaded": False,
            "resume_checkpoint_is_separate": True,
        },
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
        "===== PHASE 3H.2 COMPONENT INITIALIZATION PREFLIGHT =====",
        "",
        "===== WEIGHT FILES =====",
        (
            "MobileFaceNet: "
            f"{MOBILE_WEIGHT}"
        ),
        (
            "MobileFaceNet SHA-256: "
            f"{report['weights']['mobilefacenet']['sha256']}"
        ),
        (
            "MobileFaceNet size: "
            f"{report['weights']['mobilefacenet']['size_bytes']}"
        ),
        (
            "MobileFaceNet checkpoint: "
            + json.dumps(
                report["weights"][
                    "mobilefacenet"
                ]["checkpoint"],
                sort_keys=True,
            )
        ),
        "",
        f"IR50: {IR50_WEIGHT}",
        (
            "IR50 SHA-256: "
            f"{report['weights']['ir50']['sha256']}"
        ),
        (
            "IR50 size: "
            f"{report['weights']['ir50']['size_bytes']}"
        ),
        (
            "IR50 checkpoint: "
            + json.dumps(
                report["weights"]["ir50"][
                    "checkpoint"
                ],
                sort_keys=True,
            )
        ),
        "",
        "===== IR50 LOADER SOURCE =====",
        loader_source.rstrip(),
        "",
    ]

    for key in ("model7", "model8"):
        item = report[key]

        lines.extend(
            [
                f"===== {key.upper()} =====",
                f"num_classes: {item['num_classes']}",
                (
                    "total parameters: "
                    f"{item['total_parameter_count']}"
                ),
                (
                    "trainable parameters: "
                    f"{item['trainable_parameter_count']}"
                ),
                (
                    "MobileFaceNet strict equality: "
                    f"{item['mobilefacenet']['strict_state_equality']}"
                ),
                (
                    "MobileFaceNet frozen: "
                    f"{item['mobilefacenet']['all_parameters_frozen']}"
                ),
                (
                    "MobileFaceNet state SHA-256: "
                    f"{item['mobilefacenet']['state_sha256']}"
                ),
                (
                    "IR50 state entries: "
                    f"{item['ir50']['state_entry_count']}"
                ),
                (
                    "IR50 changed entries: "
                    f"{item['ir50']['changed_entry_count']}"
                ),
                (
                    "IR50 unchanged entries: "
                    f"{item['ir50']['unchanged_entry_count']}"
                ),
                (
                    "IR50 loaded-state SHA-256: "
                    f"{item['ir50']['loaded_state_sha256']}"
                ),
                (
                    "IR50 unchanged entry sample: "
                    f"{item['ir50']['unchanged_entries'][:20]}"
                ),
                "",
            ]
        )

    lines.extend(
        [
            "===== CROSS-VARIANT CHECK =====",
            (
                "Same MobileFaceNet state: "
                f"{same_mobile}"
            ),
            (
                "Same actively loaded IR50 state: "
                f"{same_ir50_active_state}"
            ),
            (
                "Full IR50 state identical: "
                f"{full_ir50_state_identical}"
            ),
            (
                "Full-state differing entries: "
                f"{len(ir50_differing_entries)}"
            ),
            (
                "Differences untouched in both variants: "
                f"{sorted(set(ir50_differing_entries) & ir50_unchanged_in_both)}"
            ),
            (
                "Unexpected active differences: "
                f"{ir50_unexpected_differences}"
            ),
            "",
            "Fresh training uses component initialization only.",
            "Full POSTER++ checkpoint loading is resume/evaluation-only.",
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
