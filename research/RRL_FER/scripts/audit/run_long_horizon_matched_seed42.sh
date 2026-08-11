#!/usr/bin/env bash
set -Eeuo pipefail

RRL_ROOT="/home/hifza/RRL_FER"
POSTER_ROOT="/home/hifza/POSTER_V2"

EXPERIMENT_ROOT="${RRL_ROOT}/audits/long_horizon/stage_l2_matched_seed42"

SPLIT_ROOT="${RRL_ROOT}/audits/phase4/phase4r_internal_validation/rafdb_split_s20260806"

TRAIN_INDICES="${SPLIT_ROOT}/rafdb_subtrain_indices_s20260806.json"
VAL_INDICES="${SPLIT_ROOT}/rafdb_internal_val_indices_s20260806.json"

RUNTIME_LOCK="${RRL_ROOT}/protocol_locks/posterv2_rafdb_internal_runtime_v1/active_runtime_sha256.txt"

POSTER_OUTPUT="${POSTER_ROOT}/results/posterv2_rafdb_internal_s42_e200_v1"
RRLP_OUTPUT="${EXPERIMENT_ROOT}/full_rrlp_s42_e200_v1"

POSTER_LOG="${EXPERIMENT_ROOT}/pure_posterv2_s42_e200.log"
RRLP_LOG="${EXPERIMENT_ROOT}/full_rrlp_s42_e200.log"

BASE="${RRL_ROOT}/audits/long_horizon/stage_l2_matched_seed42"

RUNNING="${BASE}.RUNNING"
SUCCESS="${BASE}.SUCCESS"
FAILED="${BASE}.FAILED"
EXIT_FILE="${BASE}_exit_code.txt"
CURRENT_STAGE="${BASE}_current_stage.txt"

mkdir -p "${EXPERIMENT_ROOT}"

rm -f \
  "${RUNNING}" \
  "${SUCCESS}" \
  "${FAILED}" \
  "${EXIT_FILE}" \
  "${CURRENT_STAGE}"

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
}

trap finish EXIT

source \
  /home/hifza/miniconda3/etc/profile.d/conda.sh

echo "===== MATCHED RAF-DB LONG-HORIZON SEED 42 ====="
date --iso-8601=seconds

echo
echo "===== LOCKED PROTOCOL ====="
echo "Subtrain:             10429"
echo "Internal validation:   1842"
echo "Official test used:       0"
echo "Seed:                    42"
echo "Epochs:                 200"
echo "Patience:               200"
echo "Batch size:             144"
echo "Learning rate:      3.5e-5"
echo "Weight decay:              0"
echo "SAM rho:                0.05"
echo "Scheduler gamma:        0.98"

echo
echo "===== POSTER++ ACTIVE RUNTIME VERIFICATION ====="

sha256sum -c "${RUNTIME_LOCK}"

echo
echo "===== SPLIT VERIFICATION ====="

(
  cd "${SPLIT_ROOT}"
  sha256sum -c \
    rafdb_internal_split_sha256.txt
)

echo
echo "===== RRL-FER TEST GATE ====="

cd "${RRL_ROOT}"
conda activate rrlfer

export PYTHONPATH="${RRL_ROOT}/src:${RRL_ROOT}"

python -m pytest -q \
  tests/unit \
  tests/integration \
  --disable-warnings \
  --maxfail=1

if [ -e "${POSTER_OUTPUT}" ]; then
  echo "Refusing to overwrite ${POSTER_OUTPUT}"
  exit 1
fi

if [ -e "${RRLP_OUTPUT}" ]; then
  echo "Refusing to overwrite ${RRLP_OUTPUT}"
  exit 1
fi

echo "pure_posterv2" > "${CURRENT_STAGE}"

echo
echo "============================================================"
echo "STAGE 1/2: PURE POSTER++ INTERNAL DEVELOPMENT CONTROL"
echo "============================================================"
date --iso-8601=seconds

cd "${POSTER_ROOT}"
conda activate posterv2

export CUDA_VISIBLE_DEVICES=1

python main_rafdb_internal_dev_control.py \
  --output-dir "${POSTER_OUTPUT}" \
  --epochs 200 \
  --patience 200 \
  --batch-size 144 \
  --workers 4 \
  --seed 42 \
  --lr 3.5e-5 \
  --weight-decay 0 \
  --scheduler-gamma 0.98 \
  --print-freq 20 \
  --train-indices-file "${TRAIN_INDICES}" \
  --evaluation-indices-file "${VAL_INDICES}" \
  2>&1 | tee "${POSTER_LOG}"

echo
echo "PURE POSTER++ COMPLETE"
date --iso-8601=seconds

echo "full_rrlp" > "${CURRENT_STAGE}"

echo
echo "============================================================"
echo "STAGE 2/2: FULL RRL-P"
echo "============================================================"
date --iso-8601=seconds

cd "${RRL_ROOT}"
conda activate rrlfer

export PYTHONPATH="${RRL_ROOT}/src:${RRL_ROOT}"
export CUDA_VISIBLE_DEVICES=1

python scripts/train_rrl_p.py \
  --dataset rafdb \
  --seed 42 \
  --device cuda:0 \
  --output-dir "${RRLP_OUTPUT}" \
  --epochs 200 \
  --patience 200 \
  --batch-size 144 \
  --workers 4 \
  --lr 3.5e-5 \
  --weight-decay 0 \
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
  2>&1 | tee "${RRLP_LOG}"

echo
echo "FULL RRL-P COMPLETE"
date --iso-8601=seconds

rm -f "${CURRENT_STAGE}"

echo
echo "===== MATCHED LONG-HORIZON RUN COMPLETE ====="
