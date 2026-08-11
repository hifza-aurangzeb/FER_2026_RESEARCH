#!/usr/bin/env bash
set -u

cd /home/hifza/RRL_FER

BASE="audits/phase4/phase4s_internal_scale_screen"
ROOT="audits/phase4/phase4s_internal_scale_screen_e12_s42"
SESSION="rrlp_phase4s"

echo "===== PHASE 4S STATUS ====="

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

if tmux has-session \
  -t "${SESSION}" \
  2>/dev/null
then
  echo "Session active: ${SESSION}"
else
  echo "Session inactive"
fi

echo
echo "===== CURRENT SCALE ====="

if [ -f "${BASE}_current_scale.txt" ]; then
  cat "${BASE}_current_scale.txt"
else
  echo "None"
fi

echo
echo "===== GPU 1 ====="

nvidia-smi \
  --query-gpu=index,memory.used,utilization.gpu,temperature.gpu,power.draw \
  --format=csv,noheader,nounits \
  -i 1

echo
echo "===== CANDIDATE OUTPUTS ====="

for SCALE in \
  0.064 \
  0.128 \
  0.256
do
  OUT="${ROOT}/gamma_${SCALE}"
  LOG="${ROOT}/gamma_${SCALE}.log"

  if [ -d "${OUT}" ]; then
    echo "gamma=${SCALE}: output present"
  else
    echo "gamma=${SCALE}: not started"
  fi

  if [ -f "${LOG}" ]; then
    echo "--- gamma=${SCALE} log tail ---"
    tail -n 8 "${LOG}"
  fi
done

echo
echo "===== AGGREGATE TABLE ====="

if [ -f "${ROOT}/phase4s_scale_screen.md" ]; then
  cat "${ROOT}/phase4s_scale_screen.md"
else
  echo "Not available yet."
fi
