#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/hifza/RRL_FER

source \
  /home/hifza/miniconda3/etc/profile.d/conda.sh

conda activate rrlfer

export PYTHONPATH=/home/hifza/RRL_FER/src:/home/hifza/RRL_FER
export CUDA_VISIBLE_DEVICES=1

ROOT="audits/phase4/phase4j_enhanced_failure_audit"

LOG="audits/phase4/phase4j_enhanced_failure_audit_console.txt"
EXIT_FILE="audits/phase4/phase4j_enhanced_failure_audit_exit_code.txt"
RUNNING="audits/phase4/phase4j_enhanced_failure_audit.RUNNING"
SUCCESS="audits/phase4/phase4j_enhanced_failure_audit.SUCCESS"
FAILED="audits/phase4/phase4j_enhanced_failure_audit.FAILED"

PILOT_ROOT="audits/phase4/phase4g_i_rafdb_pilot_e30_s42"

BEST_CHECKPOINT="${PILOT_ROOT}/training/checkpoints/best_accuracy.pth"
LAST_CHECKPOINT="${PILOT_ROOT}/training/checkpoints/last_checkpoint.pth"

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
  echo "===== PHASE 4J ENHANCED AUDIT ====="
  date
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  echo

  echo "===== SOURCE CONTRACT ====="

  SOURCE_FILES=(
    src/rrlfer/models/crrf/counterfactual_probe.py
    src/rrlfer/models/crrf/reliability_targets.py
    src/rrlfer/models/crrf/training_objective.py
    src/rrlfer/training/sam_engine.py
  )

  for file in "${SOURCE_FILES[@]}"; do
    echo
    echo "------------------------------------------------------------"
    echo "FILE: ${file}"
    echo "------------------------------------------------------------"

    sha256sum "${file}"

    grep -nEi \
      'teacher|counterfactual|usefulness|reliability_override|ones_like|clamp_min|temperature|positive|detach' \
      "${file}" \
      || true
  done
} | tee \
  "${LOG}" \
  "${ROOT}/phase4j_source_contract.txt"

python \
  scripts/audit/phase4j_enhanced_failure_audit.py \
  --best-checkpoint "${BEST_CHECKPOINT}" \
  --last-checkpoint "${LAST_CHECKPOINT}" \
  --output-dir "${ROOT}" \
  --device cuda:0 \
  --seed 42 \
  --train-samples 512 \
  --eval-samples 0 \
  --cf-batch-size 16 \
  --eval-batch-size 128 \
  2>&1 | tee -a "${LOG}"
