#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/hifza/RRL_FER

source \
  /home/hifza/miniconda3/etc/profile.d/conda.sh

conda activate rrlfer

export PYTHONPATH=/home/hifza/RRL_FER/src:/home/hifza/RRL_FER
export CUDA_VISIBLE_DEVICES=1

BASE="audits/phase4/phase4t_matched_control"
ROOT="audits/phase4/phase4t_matched_control_e20_s42"

SPLIT_ROOT="audits/phase4/phase4r_internal_validation/rafdb_split_s20260806"
TRAIN_INDICES="${SPLIT_ROOT}/rafdb_subtrain_indices_s20260806.json"
VAL_INDICES="${SPLIT_ROOT}/rafdb_internal_val_indices_s20260806.json"

RUNNING="${BASE}.RUNNING"
SUCCESS="${BASE}.SUCCESS"
FAILED="${BASE}.FAILED"
EXIT_FILE="${BASE}_exit_code.txt"
CURRENT="${BASE}_current_variant.txt"

mkdir -p "${ROOT}"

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

echo "===== PHASE 4T MATCHED FUSION CONTROL ====="
date --iso-8601=seconds

echo
echo "===== SOURCE ====="
git rev-parse HEAD
git status --short

echo
echo "===== SPLIT LOCK ====="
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

echo
echo "===== INITIALIZATION PARITY ====="
python \
  scripts/audit/phase4t_initialization_parity.py

for VARIANT in \
  full_rrlp \
  fusion_disabled
do
  OUT="${ROOT}/${VARIANT}"
  LOG="${ROOT}/${VARIANT}.log"

  echo "${VARIANT}" > "${CURRENT}"

  if [ -e "${OUT}" ]; then
    echo "ERROR: refusing to overwrite ${OUT}"
    exit 1
  fi

  EXTRA=()

  if [ "${VARIANT}" = "fusion_disabled" ]; then
    EXTRA+=(
      --disable-classification-fusion
    )
  fi

  echo
  echo "=============================================="
  echo "START VARIANT ${VARIANT}"
  echo "=============================================="
  date --iso-8601=seconds

  python scripts/train_rrl_p.py \
    --dataset rafdb \
    --seed 42 \
    --device cuda:0 \
    --output-dir "${OUT}" \
    --epochs 20 \
    --patience 20 \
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
    --initial-residual-scale 0.128 \
    --log-interval 20 \
    "${EXTRA[@]}" \
    2>&1 | tee "${LOG}"

  echo
  echo "FINISHED VARIANT ${VARIANT}"
  date --iso-8601=seconds
done

rm -f "${CURRENT}"

python \
  scripts/audit/phase4t_aggregate_matched_control.py

echo
echo "===== PHASE 4T COMPLETE ====="
date --iso-8601=seconds
