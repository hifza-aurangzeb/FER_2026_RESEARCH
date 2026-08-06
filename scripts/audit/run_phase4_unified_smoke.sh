#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/hifza/RRL_FER

source \
  /home/hifza/miniconda3/etc/profile.d/conda.sh

conda activate rrlfer

export PYTHONPATH=/home/hifza/RRL_FER/src:/home/hifza/RRL_FER
export CUDA_VISIBLE_DEVICES=1

OUTPUT_DIR="audits/phase4/phase4b_f_unified_smoke"
LOG="audits/phase4/phase4b_f_unified_smoke_console.txt"
EXIT_FILE="audits/phase4/phase4b_f_unified_smoke_exit_code.txt"
RUNNING="audits/phase4/phase4b_f_unified_smoke.RUNNING"
SUCCESS="audits/phase4/phase4b_f_unified_smoke.SUCCESS"
FAILED="audits/phase4/phase4b_f_unified_smoke.FAILED"

mkdir -p "${OUTPUT_DIR}"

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
  echo "===== PHASE 4B-F LAUNCH ====="
  date
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  echo
} | tee "${LOG}"

python \
  scripts/audit/phase4_unified_mechanistic_smoke.py \
  --dataset rafdb \
  --checkpoint \
    audits/phase3/phase3k_rafdb_tiny_overfit/checkpoints/best_accuracy.pth \
  --output-dir "${OUTPUT_DIR}" \
  --device cuda:0 \
  --seed 42 \
  --batch-size 4 \
  --workers 0 \
  --max-batches 2 \
  --severities 0.35 0.65 1.0 \
  --corruptions occlusion blur noise \
  --noise-std 1.0 \
  --blur-kernel-size 11 \
  --usefulness-temperature 0.05 \
  --profile-warmup 5 \
  --profile-iterations 20 \
  2>&1 | tee -a "${LOG}"
