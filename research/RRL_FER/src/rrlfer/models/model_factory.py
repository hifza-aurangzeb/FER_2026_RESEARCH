"""Validated construction of locked POSTER++ and RRL-P models."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib
import json
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
from torch import nn

from .rrl_poster import RRLPoster


INITIALIZATION_LOCK_PATH = (
    Path(__file__).resolve().parent
    / "locks"
    / "posterv2_component_initialization_v1.json"
)

SUPPORTED_CLASS_COUNTS = (7, 8)

_MODEL_VARIANTS = {
    7: {
        "module": (
            "third_party.posterv2_locked_v2."
            "models.PosterV2_7cls"
        ),
        "source_key": "poster7",
    },
    8: {
        "module": (
            "third_party.posterv2_locked_v2."
            "models.PosterV2_8cls"
        ),
        "source_key": "poster8",
    },
}


@dataclass(frozen=True)
class PosterV2BuildMetadata:
    """Provenance for one validated model construction."""

    lock_version: str
    num_classes: int
    model_module: str
    mobilefacenet_path: str
    mobilefacenet_sha256: str
    ir50_path: str
    ir50_sha256: str
    source_sha256: str
    active_ir50_contract_verified: bool
    unused_ir50_differences: Tuple[str, ...]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def load_posterv2_initialization_lock(
    path: Path = INITIALIZATION_LOCK_PATH,
) -> Dict[str, object]:
    """Load and structurally validate the initialization lock."""

    if not path.is_file():
        raise FileNotFoundError(
            f"POSTER++ initialization lock is missing: {path}"
        )

    lock = json.loads(
        path.read_text(encoding="utf-8")
    )

    required = {
        "lock_version",
        "weights",
        "sources",
        "contract",
    }

    missing = required - set(lock)

    if missing:
        raise ValueError(
            "Initialization lock is missing keys: "
            f"{sorted(missing)}"
        )

    contract = lock["contract"]

    if not contract[
        "component_pretraining_only"
    ]:
        raise ValueError(
            "Fresh training must use component initialization."
        )

    if contract[
        "full_posterv2_checkpoint_loaded"
    ]:
        raise ValueError(
            "Fresh model construction may not load a full "
            "POSTER++ FER checkpoint."
        )

    if not contract[
        "same_active_ir50_state_across_variants"
    ]:
        raise ValueError(
            "The active IR50 cross-variant contract is invalid."
        )

    if contract["unexpected_active_differences"]:
        raise ValueError(
            "Unexpected active IR50 differences are present."
        )

    allowed = set(
        contract[
            "allowed_unused_cross_variant_differences"
        ]
    )

    expected = {
        "output_layer.3.weight",
        "output_layer.3.bias",
    }

    if allowed != expected:
        raise ValueError(
            "Unexpected allowed unused IR50 differences: "
            f"{sorted(allowed)}"
        )

    return lock


def _validate_locked_file(
    record: Dict[str, object],
    *,
    description: str,
) -> None:
    path = Path(str(record["path"]))

    if not path.is_file():
        raise FileNotFoundError(
            f"{description} is missing: {path}"
        )

    expected_size = int(record["size_bytes"])

    if path.stat().st_size != expected_size:
        raise RuntimeError(
            f"{description} size mismatch for {path}: "
            f"expected {expected_size}, "
            f"observed {path.stat().st_size}."
        )

    expected_hash = str(record["sha256"])
    observed_hash = _sha256_file(path)

    if observed_hash != expected_hash:
        raise RuntimeError(
            f"{description} SHA-256 mismatch for {path}: "
            f"expected {expected_hash}, "
            f"observed {observed_hash}."
        )


def _validate_locked_source(
    record: Dict[str, object],
    *,
    description: str,
) -> None:
    path = Path(str(record["path"]))

    if not path.is_file():
        raise FileNotFoundError(
            f"{description} source is missing: {path}"
        )

    expected_hash = str(record["sha256"])
    observed_hash = _sha256_file(path)

    if observed_hash != expected_hash:
        raise RuntimeError(
            f"{description} source SHA-256 mismatch for "
            f"{path}: expected {expected_hash}, "
            f"observed {observed_hash}."
        )


@lru_cache(maxsize=1)
def validate_posterv2_initialization_lock() -> Dict[str, object]:
    """Validate all frozen sources and component checkpoints once."""

    lock = load_posterv2_initialization_lock()

    _validate_locked_file(
        lock["weights"]["mobilefacenet"],
        description="MobileFaceNet checkpoint",
    )

    _validate_locked_file(
        lock["weights"]["ir50"],
        description="IR50 checkpoint",
    )

    for key in (
        "pretrained_loader",
        "poster7",
        "poster8",
    ):
        _validate_locked_source(
            lock["sources"][key],
            description=key,
        )

    return lock


def build_locked_posterv2_baseline(
    *,
    num_classes: int,
    device: Optional[
        Union[str, torch.device]
    ] = None,
) -> Tuple[nn.Module, PosterV2BuildMetadata]:
    """Construct the exact component-pretrained POSTER++ baseline."""

    if num_classes not in SUPPORTED_CLASS_COUNTS:
        raise ValueError(
            "num_classes must be 7 or 8, "
            f"but received {num_classes}."
        )

    lock = validate_posterv2_initialization_lock()
    variant = _MODEL_VARIANTS[num_classes]

    module = importlib.import_module(
        variant["module"]
    )

    constructor = getattr(
        module,
        "pyramid_trans_expr2",
    )

    baseline = constructor(
        img_size=224,
        num_classes=num_classes,
    )

    if not hasattr(
        baseline,
        "face_landback",
    ):
        raise AssertionError(
            "Constructed POSTER++ has no face_landback."
        )

    if not hasattr(
        baseline,
        "ir_back",
    ):
        raise AssertionError(
            "Constructed POSTER++ has no ir_back."
        )

    if any(
        parameter.requires_grad
        for parameter
        in baseline.face_landback.parameters()
    ):
        raise AssertionError(
            "MobileFaceNet must remain frozen."
        )

    if device is not None:
        baseline = baseline.to(
            torch.device(device)
        )

    source_record = lock["sources"][
        variant["source_key"]
    ]

    metadata = PosterV2BuildMetadata(
        lock_version=str(
            lock["lock_version"]
        ),
        num_classes=num_classes,
        model_module=str(
            variant["module"]
        ),
        mobilefacenet_path=str(
            lock["weights"]["mobilefacenet"]["path"]
        ),
        mobilefacenet_sha256=str(
            lock["weights"]["mobilefacenet"]["sha256"]
        ),
        ir50_path=str(
            lock["weights"]["ir50"]["path"]
        ),
        ir50_sha256=str(
            lock["weights"]["ir50"]["sha256"]
        ),
        source_sha256=str(
            source_record["sha256"]
        ),
        active_ir50_contract_verified=True,
        unused_ir50_differences=tuple(
            sorted(
                lock["contract"][
                    "allowed_unused_cross_variant_differences"
                ]
            )
        ),
    )

    return baseline, metadata


def build_locked_rrl_poster(
    *,
    num_classes: int,
    device: Optional[
        Union[str, torch.device]
    ] = None,
    crrf_enabled: bool = True,
    initial_residual_scale: float = 0.128,
    classification_fusion_enabled: bool = True,
    decision_rectifier_enabled: bool = False,
    hccdc_enabled: bool = False,
) -> Tuple[RRLPoster, PosterV2BuildMetadata]:
    """Construct the frozen RRL-P architecture around locked POSTER++."""

    baseline, metadata = (
        build_locked_posterv2_baseline(
            num_classes=num_classes,
            device=None,
        )
    )

    model = RRLPoster(
        baseline=baseline,
        num_classes=num_classes,
        middle_channels=128,
        embed_dim=768,
        num_regions=6,
        reliability_hidden_dim=256,
        diffusion_strength=0.50,
        agreement_temperature=0.25,
        initial_residual_scale=initial_residual_scale,
        crrf_enabled=crrf_enabled,
        classification_fusion_enabled=(
            classification_fusion_enabled
        ),
        decision_rectifier_enabled=(
            decision_rectifier_enabled
        ),
        hccdc_enabled=(
            hccdc_enabled
        ),
    )

    if device is not None:
        model = model.to(
            torch.device(device)
        )

    if any(
        parameter.requires_grad
        for parameter
        in model.bridge.baseline.face_landback.parameters()
    ):
        raise AssertionError(
            "RRL-P construction unfroze MobileFaceNet."
        )

    return model, metadata
