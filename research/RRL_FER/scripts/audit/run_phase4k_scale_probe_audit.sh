#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/hifza/RRL_FER

source \
  /home/hifza/miniconda3/etc/profile.d/conda.sh

conda activate rrlfer

export PYTHONPATH=/home/hifza/RRL_FER/src:/home/hifza/RRL_FER
export CUDA_VISIBLE_DEVICES=1

ROOT="audits/phase4/phase4k_scale_probe_audit"
PILOT="audits/phase4/phase4g_i_rafdb_pilot_e30_s42"

BEST="${PILOT}/training/checkpoints/best_accuracy.pth"
LAST="${PILOT}/training/checkpoints/last_checkpoint.pth"

LOG="audits/phase4/phase4k_scale_probe_audit_console.txt"
EXIT_FILE="audits/phase4/phase4k_scale_probe_audit_exit_code.txt"
RUNNING="audits/phase4/phase4k_scale_probe_audit.RUNNING"
SUCCESS="audits/phase4/phase4k_scale_probe_audit.SUCCESS"
FAILED="audits/phase4/phase4k_scale_probe_audit.FAILED"

mkdir -p "${ROOT}"

rm -f \
  "${SUCCESS}" \
  "${FAILED}"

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
  echo "===== PHASE 4K SCALE/PROBE AUDIT ====="
  date
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  echo

  echo "===== FUSION SOURCE ====="
  sha256sum \
    src/rrlfer/models/crrf/fusion.py

  sed -n '1,280p' \
    src/rrlfer/models/crrf/fusion.py

  echo
  echo "===== COUNTERFACTUAL PROBE SOURCE ====="
  sha256sum \
    src/rrlfer/models/crrf/counterfactual_probe.py

  sed -n '1,380p' \
    src/rrlfer/models/crrf/counterfactual_probe.py
} | tee "${LOG}"

python \
  scripts/audit/phase4k_scale_probe_audit.py \
  --best-checkpoint "${BEST}" \
  --last-checkpoint "${LAST}" \
  --output-dir "${ROOT}" \
  --device cuda:0 \
  --seed 42 \
  --probe-samples 512 \
  --probe-batch-size 16 \
  --eval-batch-size 128 \
  --multipliers 1 4 16 64 256 1024 \
  2>&1 | tee -a "${LOG}"
