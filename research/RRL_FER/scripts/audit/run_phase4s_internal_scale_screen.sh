#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/hifza/RRL_FER

source \
  /home/hifza/miniconda3/etc/profile.d/conda.sh

conda activate rrlfer

export PYTHONPATH=/home/hifza/RRL_FER/src:/home/hifza/RRL_FER
export CUDA_VISIBLE_DEVICES=1

BASE="audits/phase4/phase4s_internal_scale_screen"
ROOT="audits/phase4/phase4s_internal_scale_screen_e12_s42"

RUNNING="${BASE}.RUNNING"
SUCCESS="${BASE}.SUCCESS"
FAILED="${BASE}.FAILED"
EXIT_FILE="${BASE}_exit_code.txt"
CURRENT="${BASE}_current_scale.txt"

SPLIT_ROOT="audits/phase4/phase4r_internal_validation/rafdb_split_s20260806"
TRAIN_INDICES="${SPLIT_ROOT}/rafdb_subtrain_indices_s20260806.json"
VAL_INDICES="${SPLIT_ROOT}/rafdb_internal_val_indices_s20260806.json"

mkdir -p \
  "$(dirname "${BASE}")" \
  "${ROOT}"

rm -f \
  "${SUCCESS}" \
  "${FAILED}" \
  "${EXIT_FILE}" \
  "${CURRENT}"

touch "${RUNNING}"

finish() {
  code=$?

  rm -f "${RUNNING}"

  echo "${code}" > "${EXIT_FILE}"

  if [ "${code}" -eq 0 ]; then
    touch "${SUCCESS}"
  else
    touch "${FAILED}"
  fi

  exit "${code}"
}

trap finish EXIT

echo "===== PHASE 4S INTERNAL SCALE SCREEN ====="
date --iso-8601=seconds

echo
echo "===== SOURCE LOCK ====="
git rev-parse HEAD
git status --short

echo
echo "===== SPLIT HASH VERIFICATION ====="
(
  cd "${SPLIT_ROOT}"
  sha256sum -c \
    rafdb_internal_split_sha256.txt
)

echo
echo "===== TEST GATE ====="
python -m pytest -q \
  tests/unit \
  tests/integration \
  --disable-warnings \
  --maxfail=1

for SCALE in \
  0.064 \
  0.128 \
  0.256
do
  OUT="${ROOT}/gamma_${SCALE}"
  LOG="${ROOT}/gamma_${SCALE}.log"

  echo "${SCALE}" > "${CURRENT}"

  echo
  echo "=================================================="
  echo "START SCALE ${SCALE}"
  echo "=================================================="
  date --iso-8601=seconds

  if [ -e "${OUT}" ]; then
    echo "ERROR: output already exists: ${OUT}"
    echo "Refusing to overwrite evidence."
    exit 1
  fi

  python scripts/train_rrl_p.py \
    --dataset rafdb \
    --seed 42 \
    --device cuda:0 \
    --output-dir "${OUT}" \
    --epochs 12 \
    --patience 12 \
    --batch-size 144 \
    --workers 4 \
    --lr 3.5e-05 \
    --weight-decay 0.0 \
    --sam-rho 0.05 \
    --scheduler-gamma 0.98 \
    --ema-decay 0.99 \
    --lambda-availability 1.0 \
    --lambda-stability 1.0 \
    --lambda-usefulness 1.0 \
    --train-indices-file "${TRAIN_INDICES}" \
    --evaluation-split train \
    --evaluation-indices-file "${VAL_INDICES}" \
    --initial-residual-scale "${SCALE}" \
    --log-interval 20 \
    2>&1 | tee "${LOG}"

  echo
  echo "FINISHED SCALE ${SCALE}"
  date --iso-8601=seconds
done

rm -f "${CURRENT}"

echo
echo "===== AGGREGATION ====="

python \
  scripts/audit/phase4s_aggregate_scale_screen.py

echo
echo "===== PHASE 4S COMPLETE ====="
date --iso-8601=seconds
