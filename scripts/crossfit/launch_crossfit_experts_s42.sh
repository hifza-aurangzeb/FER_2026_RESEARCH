#!/usr/bin/env bash

set -u
set -o pipefail

cd /home/hifza/RRL_FER || exit 1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate rrlfer

export PYTHONPATH="/home/hifza/RRL_FER/src:/home/hifza/RRL_FER"

ROOT="/home/hifza/RRL_FER/audits/architecture_v11/crossfit_arbitration_s42"
FOLDS="$ROOT/folds"
EXPERTS="$ROOT/experts"

mkdir -p "$EXPERTS"

echo "===================================================================================================="
echo "RRL-FER CROSS-FITTED EXPERT GENERATION"
echo "===================================================================================================="
echo "GPU0: four genuine POSTER++ F00 fold experts, fixed e35"
echo "GPU1: four CRRF fold experts, fixed e82"
echo "OOF holdouts never used for training/monitoring/checkpoint selection"
echo "Official RAF-DB test: NO"
echo "Started: $(date -Is)"
echo "===================================================================================================="


run_global_worker() {

    for FOLD_ID in 1 2 3 4
    do
        FOLD_DIR="$FOLDS/fold_${FOLD_ID}"
        OUT="$EXPERTS/fold_${FOLD_ID}/global"

        if [ -e "$OUT/F00/history.jsonl" ]; then
            echo "[GLOBAL] Fold $FOLD_ID already exists. ABORT."
            return 1
        fi

        mkdir -p "$OUT"

        echo
        echo "================================================================================"
        echo "[GLOBAL] START fold=$FOLD_ID time=$(date -Is)"
        echo "================================================================================"

        CUDA_VISIBLE_DEVICES=0 \
        python -B \
          scripts/crossfit/train_crossfit_poster_fold.py \
          --fold-id "$FOLD_ID" \
          --train-indices-file "$FOLD_DIR/train_indices.json" \
          --monitor-indices-file "$FOLD_DIR/monitor_indices.json" \
          --holdout-indices-file "$FOLD_DIR/holdout_indices.json" \
          --output-root "$OUT" \
          --epochs 35 \
          --device cuda:0 \
          --workers 2 \
          --log-interval 20 \
          > "$EXPERTS/fold_${FOLD_ID}/global_console.txt" 2>&1

        STATUS=$?

        if [ "$STATUS" -ne 0 ]; then
            echo "[GLOBAL] FAIL fold=$FOLD_ID status=$STATUS"
            return "$STATUS"
        fi

        echo "[GLOBAL] COMPLETE fold=$FOLD_ID time=$(date -Is)"
    done

    return 0
}


run_crrf_worker() {

    for FOLD_ID in 1 2 3 4
    do
        FOLD_DIR="$FOLDS/fold_${FOLD_ID}"
        OUT="$EXPERTS/fold_${FOLD_ID}/crrf"

        if [ -e "$OUT/history.jsonl" ]; then
            echo "[CRRF] Fold $FOLD_ID already exists. ABORT."
            return 1
        fi

        mkdir -p "$OUT"

        echo
        echo "================================================================================"
        echo "[CRRF] START fold=$FOLD_ID time=$(date -Is)"
        echo "================================================================================"

        CUDA_VISIBLE_DEVICES=1 \
        python -B scripts/train_rrl_p.py \
          --dataset rafdb \
          --seed 42 \
          --device cuda:0 \
          --output-dir "$OUT" \
          --epochs 82 \
          --patience 1000 \
          --workers 2 \
          --train-indices-file "$FOLD_DIR/train_indices.json" \
          --evaluation-split train \
          --evaluation-indices-file "$FOLD_DIR/monitor_indices.json" \
          --disable-classification-fusion \
          --decision-rectifier \
          --initial-residual-scale 0.128 \
          --lambda-availability 1.0 \
          --lambda-stability 1.0 \
          --lambda-usefulness 1.0 \
          --lambda-regional 0.5 \
          --ema-decay 0.99 \
          --log-interval 20 \
          > "$EXPERTS/fold_${FOLD_ID}/crrf_console.txt" 2>&1

        STATUS=$?

        if [ "$STATUS" -ne 0 ]; then
            echo "[CRRF] FAIL fold=$FOLD_ID status=$STATUS"
            return "$STATUS"
        fi

        cp -a \
          "$OUT/history.jsonl" \
          "$OUT/monitor_history.jsonl"

        echo "[CRRF] COMPLETE fold=$FOLD_ID time=$(date -Is)"
    done

    return 0
}


run_global_worker &
PID_GLOBAL_WORKER=$!

run_crrf_worker &
PID_CRRF_WORKER=$!

echo "GLOBAL WORKER PID=$PID_GLOBAL_WORKER"
echo "CRRF   WORKER PID=$PID_CRRF_WORKER"

wait "$PID_GLOBAL_WORKER"
STATUS_GLOBAL=$?

wait "$PID_CRRF_WORKER"
STATUS_CRRF=$?

echo
echo "===================================================================================================="
echo "WORKER STATUS"
echo "===================================================================================================="
echo "GLOBAL=$STATUS_GLOBAL"
echo "CRRF=$STATUS_CRRF"

if [ "$STATUS_GLOBAL" -ne 0 ] || [ "$STATUS_CRRF" -ne 0 ]; then
    echo "CROSS-FIT EXPERT TRAINING FAILED."
    exit 1
fi

echo
echo "Running post-training integrity verification..."

python -B \
  scripts/crossfit/verify_crossfit_experts.py \
  > "$ROOT/expert_integrity_console.txt" 2>&1

VERIFY_STATUS=$?

cat "$ROOT/expert_integrity_console.txt"

if [ "$VERIFY_STATUS" -ne 0 ]; then
    echo "EXPERT INTEGRITY VERIFICATION FAILED."
    exit 1
fi

touch "$ROOT/CROSSFIT_EXPERTS_COMPLETE"

echo
echo "===================================================================================================="
echo "ALL CROSS-FIT EXPERT TRAINING COMPLETE"
echo "Finished: $(date -Is)"
echo "OOF evidence extraction has NOT yet been run."
echo "Arbiter training has NOT been run."
echo "Official RAF-DB test used: NO"
echo "===================================================================================================="
