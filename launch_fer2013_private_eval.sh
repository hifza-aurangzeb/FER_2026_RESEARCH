#!/usr/bin/env bash

set -u
set -o pipefail

SEED="${1:?Usage: $0 <seed> <gpu_id>}"
GPU_ID="${2:?Usage: $0 <seed> <gpu_id>}"

cd "$HOME/POSTER_V2" || exit 1

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate posterv2

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

RUN_DIR="results/posterv2_fer2013_code_sam_seed${SEED}"
OUTPUT_ROOT="${RUN_DIR}/private_test"

if [ ! -f "${RUN_DIR}/TRAINING_COMPLETED" ]; then
    echo "ERROR: Training completion marker missing: ${RUN_DIR}"
    exit 80
fi

if [ -e "$OUTPUT_ROOT" ]; then
    echo "ERROR: Evaluation output already exists: $OUTPUT_ROOT"
    exit 81
fi

mkdir -p "$OUTPUT_ROOT"

for CHECKPOINT_NAME in best_accuracy best_macro_f1
do
    CHECKPOINT_PATH="${RUN_DIR}/checkpoints/${CHECKPOINT_NAME}.pth"
    OUTPUT_DIR="${OUTPUT_ROOT}/${CHECKPOINT_NAME}"
    LOG_FILE="${OUTPUT_ROOT}/${CHECKPOINT_NAME}.log"

    if [ ! -f "$CHECKPOINT_PATH" ]; then
        echo "ERROR: Missing checkpoint: $CHECKPOINT_PATH"
        exit 82
    fi

    echo "============================================================"
    echo "FER2013 seed ${SEED}: ${CHECKPOINT_NAME}"
    echo "GPU: ${GPU_ID}"
    echo "============================================================"

    MPLBACKEND=Agg \
    CUDA_VISIBLE_DEVICES="$GPU_ID" \
    PYTHONUNBUFFERED=1 \
    python evaluate_fer2013_private.py \
      --checkpoint "$CHECKPOINT_PATH" \
      --output-dir "$OUTPUT_DIR" \
      --batch-size 144 \
      --workers 4 \
      --seed "$SEED" \
      2>&1 | tee "$LOG_FILE"

    status=${PIPESTATUS[0]}

    if [ "$status" -ne 0 ]; then
        echo "$status" > "${OUTPUT_ROOT}/evaluation_exit_code.txt"
        touch "${OUTPUT_ROOT}/EVALUATION_FAILED"
        exit "$status"
    fi
done

echo "0" > "${OUTPUT_ROOT}/evaluation_exit_code.txt"
touch "${OUTPUT_ROOT}/HELDOUT_EVALUATION_COMPLETED"

echo "FER2013 SEED ${SEED} HELD-OUT EVALUATION COMPLETED"
