#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "Usage: $0 DATASET PHYSICAL_GPU [OUTPUT_ROOT]"
  exit 2
fi

DATASET="$1"
GPU="$2"
OUTPUT_ROOT="${3:-/home/hifza/RRL_FER/results/rrl_p}"

PROJECT="/home/hifza/RRL_FER"
SESSION="rrlp_${DATASET}_s42_43_44"
RUN_ROOT="${OUTPUT_ROOT}/${DATASET}"
COMMAND_FILE="${RUN_ROOT}/launch_multiseed_command.sh"
LOG_FILE="${RUN_ROOT}/multiseed_console.log"

mkdir -p "${RUN_ROOT}"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "tmux session already exists: ${SESSION}"
  exit 1
fi

cat > "${COMMAND_FILE}" <<EOF
#!/usr/bin/env bash
set -euo pipefail

source /home/hifza/miniconda3/etc/profile.d/conda.sh
conda activate rrlfer

cd ${PROJECT}

export PYTHONPATH=${PROJECT}/src:${PROJECT}
export CUDA_VISIBLE_DEVICES=${GPU}

for SEED in 42 43 44; do
  echo "===== STARTING ${DATASET} SEED \${SEED} ====="

  python scripts/train_rrl_p.py \
    --dataset ${DATASET} \
    --seed \${SEED} \
    --device cuda:0 \
    --output-dir ${RUN_ROOT}/seed_\${SEED}

  echo "===== FINISHED ${DATASET} SEED \${SEED} ====="
done
EOF

chmod +x "${COMMAND_FILE}"

tmux new-session \
  -d \
  -s "${SESSION}" \
  "bash ${COMMAND_FILE} 2>&1 | tee ${LOG_FILE}"

echo "Started tmux session: ${SESSION}"
echo "Attach: tmux attach -t ${SESSION}"
echo "Monitor: tail -f ${LOG_FILE}"
echo "Detach safely: Ctrl-b then d"
