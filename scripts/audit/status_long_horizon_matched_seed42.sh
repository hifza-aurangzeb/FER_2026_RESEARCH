#!/usr/bin/env bash
set -u

RRL_ROOT="/home/hifza/RRL_FER"
POSTER_ROOT="/home/hifza/POSTER_V2"

BASE="${RRL_ROOT}/audits/long_horizon/stage_l2_matched_seed42"
ROOT="${BASE}"
SESSION="rrlfer_long_s42"

POSTER_LOG="${ROOT}/pure_posterv2_s42_e200.log"
RRLP_LOG="${ROOT}/full_rrlp_s42_e200.log"

echo "===== MATCHED LONG-HORIZON STATUS ====="

if [ -f "${BASE}.SUCCESS" ]; then
  echo "Status: SUCCESS"
elif [ -f "${BASE}.FAILED" ]; then
  echo "Status: FAILED"
elif [ -f "${BASE}.RUNNING" ]; then
  echo "Status: RUNNING"
else
  echo "Status: NOT STARTED"
fi

if [ -f "${BASE}_exit_code.txt" ]; then
  echo -n "Exit code: "
  cat "${BASE}_exit_code.txt"
fi

echo
echo "===== TMUX ====="

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "Session: ACTIVE"
else
  echo "Session: INACTIVE"
fi

echo
echo "===== CURRENT STAGE ====="

if [ -f "${BASE}_current_stage.txt" ]; then
  cat "${BASE}_current_stage.txt"
else
  echo "None"
fi

echo
echo "===== GPU 1 ====="

nvidia-smi \
  --query-gpu=index,memory.used,utilization.gpu,temperature.gpu,power.draw \
  --format=csv,noheader \
  -i 1

echo
echo "===== PURE POSTER++ LOG ====="

if [ -f "${POSTER_LOG}" ]; then
  tail -n 18 "${POSTER_LOG}"
else
  echo "Not started"
fi

echo
echo "===== FULL RRL-P LOG ====="

if [ -f "${RRLP_LOG}" ]; then
  tail -n 18 "${RRLP_LOG}"
else
  echo "Not started"
fi
