#!/usr/bin/env bash

set -u
set -o pipefail

cd "$HOME/POSTER_V2" || exit 1

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate posterv2

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

OUTPUT_DIR="results/posterv2_rafdb_code_sam_seed42"
LOG_FILE="logs/posterv2_rafdb_code_sam_seed42.log"

mkdir -p results logs

if [ -e "$OUTPUT_DIR" ] || [ -e "$LOG_FILE" ]; then
    echo "ERROR: Diagnostic output or log already exists."
    exit 90
fi

echo "============================================================"
echo "POSTER V2 RAF-DB RELEASED-CODE DIAGNOSTIC"
echo "============================================================"
echo "Started: $(date)"
echo "Seed: 42"
echo "Optimizer: SAM with Adam base"
echo "Learning rate: 3.5e-5"
echo "Weight decay: 0"
echo "Batch size: 144"
echo "Epochs: 200"
echo "============================================================"

MPLBACKEND=Agg \
CUDA_VISIBLE_DEVICES=0 \
PYTHONUNBUFFERED=1 \
python main_rafdb_official_code_full_eval.py \
  --output-dir "$OUTPUT_DIR" \
  --epochs 200 \
  --patience 200 \
  --batch-size 144 \
  --workers 4 \
  --seed 42 \
  --lr 3.5e-5 \
  --weight-decay 0 \
  --scheduler-gamma 0.98 \
  --print-freq 20 \
  2>&1 | tee "$LOG_FILE"

status=${PIPESTATUS[0]}

echo "TRAIN_EXIT_CODE=$status" | tee -a "$LOG_FILE"
echo "$status" > "$OUTPUT_DIR/train_exit_code.txt"

exec bash
