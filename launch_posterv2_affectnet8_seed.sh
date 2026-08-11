#!/usr/bin/env bash

set -u
set -o pipefail

SEED="${1:?Usage: $0 <seed> <gpu_id>}"
GPU_ID="${2:?Usage: $0 <seed> <gpu_id>}"

cd "$HOME/POSTER_V2" || exit 1

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate posterv2

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

RUN_NAME="posterv2_affectnet8_locked_ir50fix_seed${SEED}"
OUTPUT_DIR="results/${RUN_NAME}"
LOG_FILE="logs/${RUN_NAME}.log"

MANIFEST_ROOT="/home/hifza/Datasets/FER_locked/AffectNet"
IMAGE_ROOT="/home/hifza/Datasets/FER_RAW/AffectNet_raw/Manually_Annotated_Images"

mkdir -p results logs

if [ -e "$OUTPUT_DIR" ]; then
    echo "ERROR: Output directory already exists:"
    echo "$OUTPUT_DIR"
    exit 90
fi

if [ -e "$LOG_FILE" ]; then
    echo "ERROR: Log file already exists:"
    echo "$LOG_FILE"
    exit 91
fi

{
    echo "================================================================"
    echo "POSTER V2 AFFECTNET-8 LOCKED REPRODUCTION"
    echo "================================================================"
    echo "Started: $(date)"
    echo "Host: $(hostname)"
    echo "Seed: $SEED"
    echo "Physical GPU: $GPU_ID"
    echo "Training samples: 279,470"
    echo "Validation samples: 3,993"
    echo "Classes: 8"
    echo "Class order:"
    echo "  0 neutral"
    echo "  1 happy"
    echo "  2 sad"
    echo "  3 surprise"
    echo "  4 fear"
    echo "  5 disgust"
    echo "  6 angry"
    echo "  7 contempt"
    echo "Optimizer: SAM with Adam base"
    echo "Learning rate: 1e-6"
    echo "Effective weight decay: 0"
    echo "Batch size: 144"
    echo "Maximum epochs: 200"
    echo "Patience: 15"
    echo "Scheduler: ExponentialLR gamma=0.98"
    echo "Output: $OUTPUT_DIR"
    echo "Log: $LOG_FILE"
    echo "================================================================"
} | tee "$LOG_FILE"

MPLBACKEND=Agg \
CUDA_VISIBLE_DEVICES="$GPU_ID" \
PYTHONUNBUFFERED=1 \
python main_affectnet8_locked_full_eval.py \
  --manifest-root "$MANIFEST_ROOT" \
  --image-root "$IMAGE_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --epochs 200 \
  --patience 15 \
  --batch-size 144 \
  --workers 4 \
  --seed "$SEED" \
  --lr 1e-6 \
  --weight-decay 0 \
  --scheduler-gamma 0.98 \
  --print-freq 100 \
  2>&1 | tee -a "$LOG_FILE"

status=${PIPESTATUS[0]}

mkdir -p "$OUTPUT_DIR"

{
    echo "================================================================"
    echo "Finished: $(date)"
    echo "TRAIN_EXIT_CODE=$status"
    echo "================================================================"
} | tee -a "$LOG_FILE"

echo "$status" \
  > "$OUTPUT_DIR/train_exit_code.txt"

if [ "$status" -eq 0 ]; then
    touch "$OUTPUT_DIR/TRAINING_COMPLETED"
else
    touch "$OUTPUT_DIR/TRAINING_FAILED"
fi

exit "$status"
