#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/hifza/RRL_FER

source \
  /home/hifza/miniconda3/etc/profile.d/conda.sh

conda activate rrlfer

export PYTHONPATH=/home/hifza/RRL_FER/src:/home/hifza/RRL_FER
export CUDA_VISIBLE_DEVICES=1

ROOT="audits/phase4/phase4o_fusion_activation_e5_s42"
TRAIN="${ROOT}/training"
BEST_DIAG="${ROOT}/diagnostic_best"
LAST_DIAG="${ROOT}/diagnostic_last"
PHASE4J="${ROOT}/phase4j"
PHASE4K="${ROOT}/phase4k"

LOG="audits/phase4/phase4o_fusion_activation_console.txt"
EXIT_FILE="audits/phase4/phase4o_fusion_activation_exit_code.txt"
RUNNING="audits/phase4/phase4o_fusion_activation.RUNNING"
SUCCESS="audits/phase4/phase4o_fusion_activation.SUCCESS"
FAILED="audits/phase4/phase4o_fusion_activation.FAILED"

mkdir -p \
  "${ROOT}" \
  "${TRAIN}" \
  "${BEST_DIAG}" \
  "${LAST_DIAG}" \
  "${PHASE4J}" \
  "${PHASE4K}"

rm -f \
  "${SUCCESS}" \
  "${FAILED}" \
  "${RUNNING}"

touch "${RUNNING}"

finish() {
  status=$?

  printf '%s\n' "${status}" \
    > "${EXIT_FILE}"

  rm -f "${RUNNING}"

  {
    echo
    echo "===== WRAPPER FINISHED ====="
    date
    echo "Exit code: ${status}"
  } >> "${LOG}"

  if [ "${status}" -eq 0 ]; then
    touch "${SUCCESS}"
  else
    touch "${FAILED}"
  fi
}

trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

{
  echo "===== PHASE 4O FUSION ACTIVATION SMOKE ====="
  date
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  echo
  echo "Scientific status: ACTIVATION_SMOKE_NOT_FINAL"
} | tee "${LOG}"

echo \
  "===== RUNTIME CONFIGURATION GUARD =====" \
  | tee -a "${LOG}"

python - <<'PY' 2>&1 | tee -a "${LOG}"
import torch

from rrlfer.models.model_factory import (
    build_locked_rrl_poster,
)
from scripts.audit.phase4k_scale_probe_audit import (
    find_training_objective,
)

model, _ = build_locked_rrl_poster(
    num_classes=7,
    device=torch.device("cpu"),
    crrf_enabled=True,
)

scale = float(
    model.fusion.scale.detach().item()
)

_, objective = find_training_objective()

temperature = float(
    objective
    .usefulness_target_builder
    .usefulness_temperature
)

probe_scale = float(
    objective
    .counterfactual_probe
    .probe_scale
)

print(f"fusion_scale={scale:.12f}")
print(f"usefulness_temperature={temperature:.12f}")
print(f"probe_scale={probe_scale:.12f}")

if abs(scale - 0.128) > 1e-5:
    raise RuntimeError(
        f"Expected fusion scale 0.128, got {scale}"
    )

if abs(temperature - 0.001) > 1e-12:
    raise RuntimeError(
        "Unexpected usefulness temperature."
    )

if abs(probe_scale - 1.0) > 1e-12:
    raise RuntimeError(
        "Unexpected counterfactual probe scale."
    )

print("RUNTIME CONFIGURATION: PASS")
PY

echo \
  "===== STAGE 1/5: FIVE-EPOCH TRAINING =====" \
  | tee -a "${LOG}"

python scripts/train_rrl_p.py \
  --dataset rafdb \
  --seed 42 \
  --device cuda:0 \
  --output-dir "${TRAIN}" \
  --epochs 5 \
  --patience 5 \
  --batch-size 144 \
  --workers 4 \
  --log-interval 20 \
  2>&1 | tee -a "${LOG}"

BEST="${TRAIN}/checkpoints/best_accuracy.pth"
LAST="${TRAIN}/checkpoints/last_checkpoint.pth"

test -f "${BEST}"
test -f "${LAST}"

echo \
  "===== CHECKPOINT SCALE CONTRACT =====" \
  | tee -a "${LOG}"

python - "${BEST}" "${LAST}" <<'PY' \
  2>&1 | tee -a "${LOG}"
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

for name, checkpoint_path in zip(
    ("best", "last"),
    sys.argv[1:],
):
    path = Path(checkpoint_path)

    payload = torch.load(
        path,
        map_location="cpu",
    )

    for state_name in (
        "student_state",
        "teacher_state",
    ):
        state = payload[state_name]

        keys = [
            key
            for key in state
            if (
                "fusion" in key.lower()
                and "raw_scale" in key.lower()
            )
        ]

        if len(keys) != 1:
            raise RuntimeError(
                f"{name}/{state_name}: "
                f"unexpected fusion keys={keys}"
            )

        raw = state[
            keys[0]
        ].float()

        scale = float(
            F.softplus(raw).item()
        )

        print(
            f"{name}/{state_name}: "
            f"epoch={payload.get('epoch')} "
            f"raw={float(raw.item()):.12f} "
            f"scale={scale:.12f}"
        )
PY

run_diagnostic() {
  checkpoint="$1"
  output_dir="$2"
  title="$3"

  echo \
    "===== ${title} =====" \
    | tee -a "${LOG}"

  python \
    scripts/audit/phase4_unified_mechanistic_smoke.py \
    --dataset rafdb \
    --checkpoint "${checkpoint}" \
    --output-dir "${output_dir}" \
    --device cuda:0 \
    --seed 42 \
    --batch-size 8 \
    --workers 0 \
    --max-batches 16 \
    --severities 0.35 0.65 1.0 \
    --corruptions occlusion blur noise \
    --noise-std 1.0 \
    --blur-kernel-size 11 \
    --usefulness-temperature 0.001 \
    --profile-warmup 5 \
    --profile-iterations 20 \
    --diagnostic-stage pilot \
    2>&1 | tee -a "${LOG}"
}

run_diagnostic \
  "${BEST}" \
  "${BEST_DIAG}" \
  "STAGE 2/5: BEST MECHANISTIC DIAGNOSTIC"

run_diagnostic \
  "${LAST}" \
  "${LAST_DIAG}" \
  "STAGE 3/5: LAST MECHANISTIC DIAGNOSTIC"

echo \
  "===== STAGE 4/5: ENHANCED BRANCH AUDIT =====" \
  | tee -a "${LOG}"

python \
  scripts/audit/phase4j_enhanced_failure_audit.py \
  --best-checkpoint "${BEST}" \
  --last-checkpoint "${LAST}" \
  --output-dir "${PHASE4J}" \
  --device cuda:0 \
  --seed 42 \
  --train-samples 512 \
  --eval-samples 0 \
  --cf-batch-size 16 \
  --eval-batch-size 128 \
  2>&1 | tee -a "${LOG}"

echo \
  "===== STAGE 5/5: TRUE-PROBE/SCALE AUDIT =====" \
  | tee -a "${LOG}"

python \
  scripts/audit/phase4k_scale_probe_audit.py \
  --best-checkpoint "${BEST}" \
  --last-checkpoint "${LAST}" \
  --output-dir "${PHASE4K}" \
  --device cuda:0 \
  --seed 42 \
  --probe-samples 512 \
  --probe-batch-size 16 \
  --eval-batch-size 128 \
  --multipliers 0.25 0.5 1 2 4 \
  2>&1 | tee -a "${LOG}"

echo "FINAL STATUS: PASS" \
  | tee -a "${LOG}"
