#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/hifza/RRL_FER

source /home/hifza/miniconda3/etc/profile.d/conda.sh
conda activate rrlfer

export PYTHONPATH=/home/hifza/RRL_FER/src:/home/hifza/RRL_FER
export CUDA_VISIBLE_DEVICES=1

LOG="audits/phase3k_rafdb_tiny_overfit_console.txt"
EXIT_FILE="audits/phase3k_rafdb_tiny_overfit_exit_code.txt"
SUCCESS="audits/phase3k_rafdb_tiny_overfit.SUCCESS"
FAILED="audits/phase3k_rafdb_tiny_overfit.FAILED"
RUNNING="audits/phase3k_rafdb_tiny_overfit.RUNNING"

RUN_DIR="audits/phase3/phase3k_rafdb_tiny_overfit"
CHECKPOINT="${RUN_DIR}/checkpoints/last_checkpoint.pth"

mkdir -p "${RUN_DIR}"

rm -f "${SUCCESS}" "${FAILED}"
touch "${RUNNING}"

finish() {
  status=$?

  printf '%s\n' "${status}" > "${EXIT_FILE}"
  rm -f "${RUNNING}"

  {
    echo
    echo "===== WRAPPER FINISHED ====="
    date
    echo "Wrapper exit code: ${status}"
  } >> "${LOG}"

  if [ "${status}" -eq 0 ]; then
    touch "${SUCCESS}"
    rm -f "${FAILED}"
  else
    touch "${FAILED}"
    rm -f "${SUCCESS}"
  fi
}

trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

resume_arguments=()

if [ -f "${CHECKPOINT}" ]; then
  resume_arguments=(
    --resume "${CHECKPOINT}"
  )

  echo "Resuming from: ${CHECKPOINT}" \
    | tee -a "${LOG}"
else
  echo "No checkpoint found; starting from epoch 1." \
    | tee -a "${LOG}"
fi

{
  echo
  echo "===== PHASE 3K LAUNCH ====="
  date
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  echo "Host: $(hostname)"
  echo
} | tee -a "${LOG}"

python scripts/audit/phase3k_rafdb_tiny_overfit.py \
  --samples-per-class 2 \
  --epochs 60 \
  --seed 42 \
  --device cuda:0 \
  --lr 1e-4 \
  --required-accuracy 0.95 \
  "${resume_arguments[@]}" \
  2>&1 | tee -a "${LOG}"
