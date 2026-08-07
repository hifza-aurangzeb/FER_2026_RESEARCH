#!/usr/bin/env bash
set -Eeuo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <seed> <physical_gpu_id>"
  exit 2
fi

SEED="$1"
GPU_ID="$2"

case "${SEED}" in
  43|44) ;;
  *)
    echo "ERROR: only seeds 43 or 44 are authorized here."
    exit 2
    ;;
esac

case "${GPU_ID}" in
  0|1) ;;
  *)
    echo "ERROR: GPU must be physical GPU 0 or 1."
    exit 2
    ;;
esac

RRL_ROOT="/home/hifza/RRL_FER"
POSTER_ROOT="/home/hifza/POSTER_V2"

SPLIT_ROOT="${RRL_ROOT}/audits/phase4/phase4r_internal_validation/rafdb_split_s20260806"

TRAIN_INDICES="${SPLIT_ROOT}/rafdb_subtrain_indices_s20260806.json"
VAL_INDICES="${SPLIT_ROOT}/rafdb_internal_val_indices_s20260806.json"

RUNTIME_LOCK="${RRL_ROOT}/protocol_locks/posterv2_rafdb_internal_runtime_v1/active_runtime_sha256.txt"

ROOT="${RRL_ROOT}/audits/long_horizon/stage_l2_matched_seed${SEED}"

POSTER_OUTPUT="${POSTER_ROOT}/results/posterv2_rafdb_internal_s${SEED}_e200_v1"
RRLP_OUTPUT="${ROOT}/full_rrlp_s${SEED}_e200_v1"

POSTER_LOG="${ROOT}/pure_posterv2_s${SEED}_e200.log"
RRLP_LOG="${ROOT}/full_rrlp_s${SEED}_e200.log"

BASE="${ROOT}/matched_seed${SEED}"

RUNNING="${BASE}.RUNNING"
SUCCESS="${BASE}.SUCCESS"
FAILED="${BASE}.FAILED"
EXIT_FILE="${BASE}_exit_code.txt"
CURRENT_STAGE="${BASE}_current_stage.txt"

mkdir -p "${ROOT}"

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

source /home/hifza/miniconda3/etc/profile.d/conda.sh

echo "============================================================"
echo "MATCHED RAF-DB LONG-HORIZON"
echo "Seed: ${SEED}"
echo "Physical GPU: ${GPU_ID}"
echo "============================================================"
date --iso-8601=seconds

echo
echo "===== LOCKED PROTOCOL ====="
echo "Subtrain:              10429"
echo "Internal validation:    1842"
echo "Official test used:        0"
echo "Seed:                  ${SEED}"
echo "Physical GPU:          ${GPU_ID}"
echo "Epochs:                  200"
echo "Patience:                200"
echo "Batch size:              144"
echo "LR:                   3.5e-5"
echo "Weight decay:               0"
echo "SAM rho:                 0.05"
echo "Scheduler gamma:         0.98"
echo "RRL residual scale:     0.128"

echo
echo "===== POSTER++ RUNTIME LOCK ====="

sha256sum -c "${RUNTIME_LOCK}"

echo
echo "===== INTERNAL SPLIT LOCK ====="

(
  cd "${SPLIT_ROOT}"
  sha256sum -c rafdb_internal_split_sha256.txt
)

echo
echo "===== SOURCE COMMITS ====="

echo -n "RRL-FER: "
git -C "${RRL_ROOT}" rev-parse HEAD

echo -n "POSTER++: "
git -C "${POSTER_ROOT}" rev-parse HEAD

if [ -e "${POSTER_OUTPUT}" ]; then
  echo "ERROR: refusing to overwrite:"
  echo "${POSTER_OUTPUT}"
  exit 1
fi

if [ -e "${RRLP_OUTPUT}" ]; then
  echo "ERROR: refusing to overwrite:"
  echo "${RRLP_OUTPUT}"
  exit 1
fi

# ============================================================
# STAGE 1: PURE POSTER++
# ============================================================

echo "pure_posterv2" > "${CURRENT_STAGE}"

echo
echo "============================================================"
echo "STAGE 1/2 — PURE POSTER++ — SEED ${SEED}"
echo "============================================================"
date --iso-8601=seconds

cd "${POSTER_ROOT}"
conda activate posterv2

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

python main_rafdb_internal_dev_control.py \
  --output-dir "${POSTER_OUTPUT}" \
  --epochs 200 \
  --patience 200 \
  --batch-size 144 \
  --workers 4 \
  --seed "${SEED}" \
  --lr 3.5e-5 \
  --weight-decay 0 \
  --scheduler-gamma 0.98 \
  --print-freq 20 \
  --train-indices-file "${TRAIN_INDICES}" \
  --evaluation-indices-file "${VAL_INDICES}" \
  2>&1 | tee "${POSTER_LOG}"

echo
echo "PURE POSTER++ SEED ${SEED}: COMPLETE"
date --iso-8601=seconds

# ============================================================
# STAGE 2: FULL RRL-P
# ============================================================

echo "full_rrlp" > "${CURRENT_STAGE}"

echo
echo "============================================================"
echo "STAGE 2/2 — FULL RRL-P — SEED ${SEED}"
echo "============================================================"
date --iso-8601=seconds

cd "${RRL_ROOT}"
conda activate rrlfer

export PYTHONPATH="${RRL_ROOT}/src:${RRL_ROOT}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

python scripts/train_rrl_p.py \
  --dataset rafdb \
  --seed "${SEED}" \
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
echo "FULL RRL-P SEED ${SEED}: COMPLETE"
date --iso-8601=seconds

rm -f "${CURRENT_STAGE}"

echo
echo "============================================================"
echo "MATCHED SEED ${SEED}: SUCCESS"
echo "============================================================"
