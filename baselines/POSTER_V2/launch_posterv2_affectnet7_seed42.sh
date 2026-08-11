#!/usr/bin/env bash

set -o pipefail

cd "$HOME/POSTER_V2" || exit 1

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate posterv2

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

OUTPUT_DIR="results/posterv2_affectnet7_locked_ir50fix_seed42"
LOG_FILE="logs/posterv2_affectnet7_locked_ir50fix_seed42.log"

mkdir -p logs results

if [ -e "$OUTPUT_DIR" ]; then
    echo "ERROR: Output directory already exists:"
    echo "$OUTPUT_DIR"
    echo "Refusing to overwrite an existing experiment."
    exec bash
fi

echo "============================================================"
echo "POSTER V2 AFFECTNET-7 FULL TRAINING"
echo "============================================================"
echo "Started: $(date)"
echo "Host: $(hostname)"
echo "Output: $OUTPUT_DIR"
echo "Log: $LOG_FILE"
echo "GPU: CUDA_VISIBLE_DEVICES=0"
echo "Seed: 42"
echo "Batch size: 144"
echo "============================================================"

MPLBACKEND=Agg \
CUDA_VISIBLE_DEVICES=0 \
PYTHONUNBUFFERED=1 \
python main_affectnet7_locked_full_eval.py \
  --output-dir "$OUTPUT_DIR" \
  --epochs 200 \
  --patience 15 \
  --batch-size 144 \
  --workers 4 \
  --seed 42 \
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
