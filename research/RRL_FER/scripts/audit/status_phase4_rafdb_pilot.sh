#!/usr/bin/env bash
set -u

cd /home/hifza/RRL_FER

BASE="audits/phase4/phase4g_i_rafdb_pilot"
LOG="${BASE}_console.txt"

echo "===== PHASE 4G-I STATUS ====="

if [ -f "${BASE}.RUNNING" ]; then
  echo RUNNING
elif [ -f "${BASE}.SUCCESS" ]; then
  echo SUCCESS
elif [ -f "${BASE}.FAILED" ]; then
  echo FAILED
else
  echo NOT_STARTED
fi

if [ -f "${BASE}_exit_code.txt" ]; then
  echo -n "Exit code: "
  cat "${BASE}_exit_code.txt"
fi

echo
echo "===== TMUX ====="

if tmux has-session \
  -t rrlp_phase4_rafdb_pilot \
  2>/dev/null
then
  echo "Session active"
else
  echo "Session inactive"
fi

echo
echo "===== GPU 1 ====="

nvidia-smi \
  --query-gpu=index,memory.used,utilization.gpu,temperature.gpu,power.draw \
  --format=csv,noheader \
  -i 1 \
  2>/dev/null || true

echo
echo "===== LATEST OUTPUT ====="

tail -n 50 "${LOG}" \
  2>/dev/null || true
