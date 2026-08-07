#!/usr/bin/env bash
set -u

RRL_ROOT="/home/hifza/RRL_FER"

for SEED in 43 44
do
  if [ "${SEED}" = "43" ]; then
    GPU="0"
    SESSION="rrlfer_long_s43_gpu0"
  else
    GPU="1"
    SESSION="rrlfer_long_s44_gpu1"
  fi

  ROOT="${RRL_ROOT}/audits/long_horizon/stage_l2_matched_seed${SEED}"
  BASE="${ROOT}/matched_seed${SEED}"

  POSTER_LOG="${ROOT}/pure_posterv2_s${SEED}_e200.log"
  RRLP_LOG="${ROOT}/full_rrlp_s${SEED}_e200.log"

  echo
  echo "================================================================"
  echo "SEED ${SEED} — PHYSICAL GPU ${GPU}"
  echo "================================================================"

  if [ -f "${BASE}.SUCCESS" ]; then
    echo "Status: SUCCESS"
  elif [ -f "${BASE}.FAILED" ]; then
    echo "Status: FAILED"
  elif [ -f "${BASE}.RUNNING" ]; then
    echo "Status: RUNNING"
  else
    echo "Status: NOT STARTED"
  fi

  if tmux has-session -t "${SESSION}" 2>/dev/null; then
    echo "tmux: ACTIVE"
  else
    echo "tmux: INACTIVE"
  fi

  if [ -f "${BASE}_current_stage.txt" ]; then
    echo -n "Stage: "
    cat "${BASE}_current_stage.txt"
  else
    echo "Stage: none"
  fi

  if [ -f "${BASE}_exit_code.txt" ]; then
    echo -n "Exit code: "
    cat "${BASE}_exit_code.txt"
  fi

  echo
  echo "GPU:"
  nvidia-smi \
    --query-gpu=index,memory.used,utilization.gpu,temperature.gpu,power.draw \
    --format=csv,noheader \
    -i "${GPU}"

  echo
  echo "POSTER++ tail:"
  if [ -f "${POSTER_LOG}" ]; then
    tail -n 10 "${POSTER_LOG}"
  else
    echo "Not started"
  fi

  echo
  echo "RRL-P tail:"
  if [ -f "${RRLP_LOG}" ]; then
    tail -n 10 "${RRLP_LOG}"
  else
    echo "Not started"
  fi
done
