#!/usr/bin/env bash
set -u

cd /home/hifza/RRL_FER

RUNNING="audits/phase4/phase4b_f_unified_smoke.RUNNING"
SUCCESS="audits/phase4/phase4b_f_unified_smoke.SUCCESS"
FAILED="audits/phase4/phase4b_f_unified_smoke.FAILED"
EXIT_FILE="audits/phase4/phase4b_f_unified_smoke_exit_code.txt"
LOG="audits/phase4/phase4b_f_unified_smoke_console.txt"

echo "===== PHASE 4 STATUS ====="

if [ -f "${RUNNING}" ]; then
  echo "RUNNING"
elif [ -f "${SUCCESS}" ]; then
  echo "SUCCESS"
elif [ -f "${FAILED}" ]; then
  echo "FAILED"
else
  echo "NOT STARTED"
fi

if [ -f "${EXIT_FILE}" ]; then
  echo "Exit code: $(cat "${EXIT_FILE}")"
fi

echo
echo "===== TMUX ====="

if tmux has-session \
  -t rrlp_phase4_unified \
  2>/dev/null
then
  echo "Session active"
else
  echo "Session inactive"
fi

echo
echo "===== GPU 1 ====="

nvidia-smi \
  --query-gpu=index,memory.used,utilization.gpu,temperature.gpu \
  --format=csv,noheader \
  -i 1 \
  2>/dev/null || true

echo
echo "===== LATEST OUTPUT ====="

tail -n 45 "${LOG}" \
  2>/dev/null || true
