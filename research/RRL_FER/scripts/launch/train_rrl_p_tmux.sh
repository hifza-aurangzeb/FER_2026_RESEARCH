#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
  echo "Usage: $0 DATASET SEED PHYSICAL_GPU [OUTPUT_ROOT]"
  exit 2
fi

DATASET="$1"
SEED="$2"
GPU="$3"
OUTPUT_ROOT="${4:-/home/hifza/RRL_FER/results/rrl_p}"

PROJECT="/home/hifza/RRL_FER"
RUN_DIR="${OUTPUT_ROOT}/${DATASET}/seed_${SEED}"
SESSION="rrlp_${DATASET}_s${SEED}"
COMMAND_FILE="${RUN_DIR}/launch_command.sh"
LOG_FILE="${RUN_DIR}/training_console.log"

mkdir -p "${RUN_DIR}"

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

python scripts/train_rrl_p.py \
  --dataset ${DATASET} \
  --seed ${SEED} \
  --device cuda:0 \
  --output-dir ${RUN_DIR} \
  2>&1 | tee ${LOG_FILE}
EOF

chmod +x "${COMMAND_FILE}"

tmux new-session \
  -d \
  -s "${SESSION}" \
  "bash ${COMMAND_FILE}"

echo "Started tmux session: ${SESSION}"
echo "Run directory: ${RUN_DIR}"
echo "Attach: tmux attach -t ${SESSION}"
echo "Monitor: tail -f ${LOG_FILE}"
echo "Detach safely: Ctrl-b then d"
