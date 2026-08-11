#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/hifza/RRL_FER

source /home/hifza/miniconda3/etc/profile.d/conda.sh
conda activate rrlfer

export PYTHONPATH=/home/hifza/RRL_FER/src:/home/hifza/RRL_FER
export CUDA_VISIBLE_DEVICES=1

ROOT="audits/phase4/phase4m_fusion_trace"
PILOT="audits/phase4/phase4l_repair_pilot_e20_s42"
BEST="${PILOT}/training/checkpoints/best_accuracy.pth"
LAST="${PILOT}/training/checkpoints/last_checkpoint.pth"
LOG="${ROOT}/phase4m_console.txt"

mkdir -p "${ROOT}"

{
  echo "===== PHASE 4M FUSION-SCALE TRACE ====="
  date
  echo

  echo "===== STATIC SOURCE SEARCH ====="
  grep -RInE \
    'initial_scale|raw_scale|fusion_multiplier|0\.001|0\.064|initialization.lock|initialization_lock|load_state_dict' \
    scripts/train_rrl_p.py \
    src/rrlfer \
    2>/dev/null \
    | head -n 500 \
    || true

  echo
  echo "===== INITIALIZATION ARTIFACT SEARCH ====="
  find \
    . \
    -path './.git' -prune -o \
    \( -iname '*initialization*.json' \
       -o -iname '*initialization*.pth' \
       -o -iname '*init*lock*' \) \
    -print \
    | sort
} | tee "${LOG}"

python - <<'PY' 2>&1 | tee -a "${LOG}"
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch

from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)


def softplus(value: float) -> float:
    return float(
        torch.nn.functional.softplus(
            torch.tensor(value)
        ).item()
    )


def print_state_scale(
    checkpoint: Path,
) -> None:
    payload = torch.load(
        checkpoint,
        map_location="cpu",
    )

    print(f"\nCHECKPOINT: {checkpoint}")
    print(f"epoch: {payload.get('epoch')}")

    for state_name in (
        "student_state",
        "teacher_state",
        "model_state",
        "state_dict",
    ):
        state = payload.get(state_name)

        if not isinstance(state, Mapping):
            continue

        matches = [
            (key, value)
            for key, value in state.items()
            if (
                "fusion" in key.lower()
                and "raw_scale" in key.lower()
                and torch.is_tensor(value)
            )
        ]

        for key, value in matches:
            raw = float(value.detach().cpu().item())

            print(
                f"{state_name}.{key}: "
                f"raw={raw:.12f}, "
                f"scale={softplus(raw):.12f}"
            )


model, metadata = build_locked_rrl_poster(
    num_classes=7,
    device=torch.device("cpu"),
    crrf_enabled=True,
)

fresh_raw = float(
    model.fusion.raw_scale.detach().item()
)

fresh_scale = float(
    model.fusion.scale.detach().item()
)

print("===== FRESH MODEL =====")
print(f"raw_scale: {fresh_raw:.12f}")
print(f"scale:     {fresh_scale:.12f}")
print(
    "expected raw for scale=0.064:",
    math.log(math.expm1(0.064)),
)
print("factory metadata:", metadata)

checkpoint_root = Path(
    "audits/phase4/"
    "phase4l_repair_pilot_e20_s42/"
    "training/checkpoints"
)

for checkpoint in sorted(
    checkpoint_root.glob("*.pth")
):
    print_state_scale(checkpoint)

print("\n===== JSON SCALE FIELDS =====")

search_roots = [
    Path("audits/phase4/phase4l_repair_pilot_e20_s42"),
    Path("src/rrlfer"),
]

def walk(value: Any, prefix: str = ""):
    if isinstance(value, Mapping):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)

            if (
                "scale" in path.lower()
                or "initial" in path.lower()
            ) and isinstance(
                child,
                (int, float, str, bool),
            ):
                print(f"{path}: {child}")

            walk(child, path)

    elif isinstance(value, list):
        for index, child in enumerate(value):
            walk(child, f"{prefix}[{index}]")


for root in search_roots:
    if not root.exists():
        continue

    for path in root.rglob("*.json"):
        try:
            content = json.loads(
                path.read_text(encoding="utf-8")
            )
        except Exception:
            continue

        print(f"\nJSON: {path}")
        walk(content)
PY

echo \
  "===== EXTENDED POST-HOC SCALE SWEEP =====" \
  | tee -a "${LOG}"

python \
  scripts/audit/phase4k_scale_probe_audit.py \
  --best-checkpoint "${BEST}" \
  --last-checkpoint "${LAST}" \
  --output-dir "${ROOT}/extended_scale" \
  --device cuda:0 \
  --seed 42 \
  --probe-samples 512 \
  --probe-batch-size 16 \
  --eval-batch-size 128 \
  --multipliers 1 8 16 32 64 128 256 512 \
  2>&1 | tee -a "${LOG}"

echo "FINAL STATUS: PASS" | tee -a "${LOG}"
