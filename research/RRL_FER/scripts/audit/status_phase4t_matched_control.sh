#!/usr/bin/env bash
set -u

cd /home/hifza/RRL_FER

BASE="audits/phase4/phase4t_matched_control"
ROOT="audits/phase4/phase4t_matched_control_e20_s42"
SESSION="rrlp_phase4t"

echo "===== PHASE 4T STATUS ====="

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
  echo "Session active"
else
  echo "Session inactive"
fi

echo
echo "===== CURRENT VARIANT ====="

if [ -f "${BASE}_current_variant.txt" ]; then
  cat "${BASE}_current_variant.txt"
else
  echo "None"
fi

echo
echo "===== GPU 1 ====="

nvidia-smi \
  --query-gpu=index,memory.used,utilization.gpu,temperature.gpu,power.draw \
  --format=csv,noheader,nounits \
  -i 1

for VARIANT in \
  full_rrlp \
  fusion_disabled
do
  echo
  echo "===== ${VARIANT} ====="

  LOG="${ROOT}/${VARIANT}.log"

  if [ -f "${LOG}" ]; then
    tail -n 12 "${LOG}"
  else
    echo "Not started"
  fi
done

echo
echo "===== AGGREGATE ====="

if [ -f "${ROOT}/phase4t_matched_control.md" ]; then
  cat "${ROOT}/phase4t_matched_control.md"
else
  echo "Not available"
fi
