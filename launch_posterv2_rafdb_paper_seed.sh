#!/usr/bin/env bash

set -u
set -o pipefail

SEED="${1:?Usage: $0 <seed> <gpu_id>}"
GPU_ID="${2:?Usage: $0 <seed> <gpu_id>}"

cd "$HOME/POSTER_V2" || exit 1

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate posterv2

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

RUN_NAME="posterv2_rafdb_paper_adam_seed${SEED}"
OUTPUT_DIR="results/${RUN_NAME}"
LOG_FILE="logs/${RUN_NAME}.log"

mkdir -p results logs

if [ -e "$OUTPUT_DIR" ]; then
    echo "ERROR: Output directory already exists: $OUTPUT_DIR"
    echo "Refusing to overwrite."
    exit 90
fi

if [ -e "$LOG_FILE" ]; then
    echo "ERROR: Log file already exists: $LOG_FILE"
    echo "Refusing to overwrite."
    exit 91
fi

echo "============================================================"
echo "POSTER V2 RAF-DB PAPER-FAITHFUL REPRODUCTION"
echo "============================================================"
echo "Started: $(date)"
echo "Host: $(hostname)"
echo "Seed: $SEED"
echo "Physical GPU: $GPU_ID"
echo "Optimizer: Adam"
echo "Learning rate: 3.5e-5"
echo "Weight decay: 1e-4"
echo "Batch size: 144"
echo "Epochs: 200"
echo "Scheduler: ExponentialLR gamma=0.98"
echo "Output: $OUTPUT_DIR"
echo "Log: $LOG_FILE"
echo "============================================================"

MPLBACKEND=Agg \
CUDA_VISIBLE_DEVICES="$GPU_ID" \
PYTHONUNBUFFERED=1 \
python main_rafdb_locked_full_eval.py \
  --output-dir "$OUTPUT_DIR" \
  --epochs 200 \
  --patience 200 \
  --batch-size 144 \
  --workers 4 \
  --seed "$SEED" \
  --lr 3.5e-5 \
  --weight-decay 1e-4 \
  --scheduler-gamma 0.98 \
  --print-freq 20 \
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
