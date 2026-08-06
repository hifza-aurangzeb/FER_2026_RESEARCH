"""Verify identical initialization for full and fusion-disabled controls."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)


OUTPUT = Path(
    "audits/phase4/phase4t_matched_control/"
    "phase4t_initialization_parity.json"
)


def reset_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tensor_digest(
    state_dict,
) -> str:
    digest = hashlib.sha256()

    for key in sorted(state_dict):
        tensor = (
            state_dict[key]
            .detach()
            .cpu()
            .contiguous()
        )

        digest.update(key.encode("utf-8"))
        digest.update(
            str(tuple(tensor.shape)).encode("utf-8")
        )
        digest.update(
            str(tensor.dtype).encode("utf-8")
        )
        digest.update(tensor.numpy().tobytes())

    return digest.hexdigest()


def main() -> None:
    reset_seed(42)

    full, _ = build_locked_rrl_poster(
        num_classes=7,
        device="cpu",
        crrf_enabled=True,
        initial_residual_scale=0.128,
        classification_fusion_enabled=True,
    )

    reset_seed(42)

    control, _ = build_locked_rrl_poster(
        num_classes=7,
        device="cpu",
        crrf_enabled=True,
        initial_residual_scale=0.128,
        classification_fusion_enabled=False,
    )

    full_state = full.state_dict()
    control_state = control.state_dict()

    if full_state.keys() != control_state.keys():
        raise RuntimeError(
            "State-dict keys differ between variants."
        )

    mismatches = []

    for key in full_state:
        if not torch.equal(
            full_state[key],
            control_state[key],
        ):
            mismatches.append(key)

    report = {
        "status": (
            "PASS"
            if not mismatches
            else "FAIL"
        ),
        "seed": 42,
        "full_crrf_enabled": full.crrf_enabled,
        "control_crrf_enabled": (
            control.crrf_enabled
        ),
        "full_classification_fusion_enabled": (
            full.classification_fusion_enabled
        ),
        "control_classification_fusion_enabled": (
            control.classification_fusion_enabled
        ),
        "parameter_and_buffer_key_count": len(
            full_state
        ),
        "mismatch_count": len(mismatches),
        "mismatched_keys": mismatches,
        "full_state_sha256": tensor_digest(
            full_state
        ),
        "control_state_sha256": tensor_digest(
            control_state
        ),
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
    )

    if mismatches:
        raise RuntimeError(
            "Initialization parity failed."
        )

    if not control.crrf_enabled:
        raise RuntimeError(
            "Control incorrectly disabled CRRF."
        )

    print("PHASE 4T INITIALIZATION PARITY: PASS")


if __name__ == "__main__":
    main()
