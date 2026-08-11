#!/usr/bin/env bash

set -u
set -o pipefail

SEED="${1:?Usage: $0 <seed> <physical_gpu_id>}"
GPU="${2:?Usage: $0 <seed> <physical_gpu_id>}"

cd "$HOME/POSTER_V2" || exit 1

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate posterv2

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

RUN_NAME="posterv2_affectnet7_locked_ir50fix_seed${SEED}"
OUTPUT_DIR="results/${RUN_NAME}"
LOG_FILE="logs/${RUN_NAME}.log"

mkdir -p logs results

if [ -e "$OUTPUT_DIR" ]; then
    echo "ERROR: Output directory already exists:"
    echo "$OUTPUT_DIR"
    echo "Refusing to overwrite the experiment."
    echo "TRAIN_EXIT_CODE=90"
    exec bash
fi

if [ -e "$LOG_FILE" ]; then
    echo "ERROR: Log file already exists:"
    echo "$LOG_FILE"
    echo "Refusing to overwrite the log."
    echo "TRAIN_EXIT_CODE=91"
    exec bash
fi

echo "============================================================"
echo "POSTER V2 AFFECTNET-7 FULL TRAINING"
echo "============================================================"
echo "Started: $(date)"
echo "Host: $(hostname)"
echo "Seed: $SEED"
echo "Physical GPU: $GPU"
echo "Batch size: 144"
echo "Epochs: 200"
echo "Patience: 15"
echo "Learning rate: 1e-6"
echo "Output: $OUTPUT_DIR"
echo "Log: $LOG_FILE"
echo "============================================================"

MPLBACKEND=Agg \
CUDA_VISIBLE_DEVICES="$GPU" \
PYTHONUNBUFFERED=1 \
python main_affectnet7_locked_full_eval.py \
  --output-dir "$OUTPUT_DIR" \
  --epochs 200 \
  --patience 15 \
  --batch-size 144 \
  --workers 4 \
  --seed "$SEED" \
  --lr 1e-6 \
  --print-freq 100 \
  2>&1 | tee "$LOG_FILE"

status=${PIPESTATUS[0]}

echo "============================================================" | tee -a "$LOG_FILE"
echo "Finished: $(date)" | tee -a "$LOG_FILE"
echo "TRAIN_EXIT_CODE=$status" | tee -a "$LOG_FILE"
echo "============================================================" | tee -a "$LOG_FILE"

mkdir -p "$OUTPUT_DIR"
echo "$status" > "$OUTPUT_DIR/train_exit_code.txt"

if [ "$status" -eq 0 ]; then
    touch "$OUTPUT_DIR/TRAINING_COMPLETED"
else
    touch "$OUTPUT_DIR/TRAINING_FAILED"
fi

exec bash
