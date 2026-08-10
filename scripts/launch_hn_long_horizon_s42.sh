#!/usr/bin/env bash

set -u
set -o pipefail

cd /home/hifza/RRL_FER || exit 1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate rrlfer

export PYTHONPATH="/home/hifza/RRL_FER/src:/home/hifza/RRL_FER"

ROOT="/home/hifza/RRL_FER/audits/architecture_v11/frozen_hn_long_horizon_s42_v1"

mkdir -p "$ROOT"

echo "===================================================================================================="
echo "FROZEN GLOBAL-HN LONG-HORIZON GATE — SEED 42"
echo "===================================================================================================="
echo "GPU 0 -> F00 genuine POSTER++"
echo "GPU 1 -> F01 POSTER++ + frozen Global-HN"
echo "Both arms are independent Python processes."
echo "Formal horizon: epoch 200"
echo "Official RAF-DB test: NO"
echo "Started: $(date -Is)"
echo "===================================================================================================="

CUDA_VISIBLE_DEVICES=0 \
python -B scripts/crrf_hn_long_horizon.py train \
  --arm F00 \
  --output-root "$ROOT" \
  --epochs 200 \
  --device cuda:0 \
  --workers 2 \
  --log-interval 20 \
  > "$ROOT/F00_console.txt" 2>&1 &

PID00=$!

echo "F00 PID=$PID00"

CUDA_VISIBLE_DEVICES=1 \
python -B scripts/crrf_hn_long_horizon.py train \
  --arm F01 \
  --output-root "$ROOT" \
  --epochs 200 \
  --device cuda:0 \
  --workers 2 \
  --log-interval 20 \
  > "$ROOT/F01_console.txt" 2>&1 &

PID01=$!

echo "F01 PID=$PID01"

echo "$PID00" > "$ROOT/F00.pid"
echo "$PID01" > "$ROOT/F01.pid"

FAIL=0

wait "$PID00"
STATUS00=$?

if [ "$STATUS00" -ne 0 ]; then
    echo "F00 FAILED with code $STATUS00"
    FAIL=1
else
    echo "F00 COMPLETE"
fi

wait "$PID01"
STATUS01=$?

if [ "$STATUS01" -ne 0 ]; then
    echo "F01 FAILED with code $STATUS01"
    FAIL=1
else
    echo "F01 COMPLETE"
fi

if [ "$FAIL" -ne 0 ]; then
    echo "At least one training arm failed. Formal evaluator will NOT run."
    exit 1
fi

echo
echo "Both 200-epoch arms completed."
echo "Starting preregistered formal evaluator..."

CUDA_VISIBLE_DEVICES=0 \
python -B scripts/audit/evaluate_hn_long_horizon.py \
  --output-root "$ROOT" \
  --device cuda:0 \
  > "$ROOT/formal_evaluator_console.txt" 2>&1

EVAL_STATUS=$?

if [ "$EVAL_STATUS" -ne 0 ]; then
    echo "FORMAL EVALUATOR FAILED with code $EVAL_STATUS"
    echo "See: $ROOT/formal_evaluator_console.txt"
    exit 1
fi

echo
echo "===================================================================================================="
echo "HN200 SUITE COMPLETE"
echo "Finished: $(date -Is)"
echo "Formal result:"
echo "$ROOT/hn200_formal_result.json"
echo "===================================================================================================="
