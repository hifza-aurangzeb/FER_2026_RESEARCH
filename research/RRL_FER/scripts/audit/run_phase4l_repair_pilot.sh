#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/hifza/RRL_FER

source \
  /home/hifza/miniconda3/etc/profile.d/conda.sh

conda activate rrlfer

export PYTHONPATH=/home/hifza/RRL_FER/src:/home/hifza/RRL_FER
export CUDA_VISIBLE_DEVICES=1

ROOT="audits/phase4/phase4l_repair_pilot_e20_s42"
TRAIN="${ROOT}/training"
BEST_DIAG="${ROOT}/diagnostic_best"
LAST_DIAG="${ROOT}/diagnostic_last"
PHASE4J="${ROOT}/phase4j_failure_audit"
PHASE4K="${ROOT}/phase4k_scale_probe"

LOG="audits/phase4/phase4l_repair_pilot_console.txt"
EXIT_FILE="audits/phase4/phase4l_repair_pilot_exit_code.txt"
RUNNING="audits/phase4/phase4l_repair_pilot.RUNNING"
SUCCESS="audits/phase4/phase4l_repair_pilot.SUCCESS"
FAILED="audits/phase4/phase4l_repair_pilot.FAILED"

mkdir -p \
  "${ROOT}" \
  "${TRAIN}" \
  "${BEST_DIAG}" \
  "${LAST_DIAG}" \
  "${PHASE4J}" \
  "${PHASE4K}"

rm -f \
  "${SUCCESS}" \
  "${FAILED}"

touch "${RUNNING}"

finish() {
  status=$?

  printf '%s\n' "${status}" \
    > "${EXIT_FILE}"

  rm -f "${RUNNING}"

  {
    echo
    echo "===== WRAPPER FINISHED ====="
    date
    echo "Exit code: ${status}"
  } >> "${LOG}"

  if [ "${status}" -eq 0 ]; then
    touch "${SUCCESS}"
  else
    touch "${FAILED}"
  fi
}

trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

{
  echo "===== PHASE 4L MEASURED-SCALE REPAIR ====="
  date
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  echo
  echo "Repair:"
  echo "  usefulness_temperature = 0.001"
  echo "  fusion_initial_scale    = 0.064"
  echo "  counterfactual_probe    = 1.0 unchanged"
  echo
} | tee "${LOG}"

resume_arguments=()

if [ -f \
  "${TRAIN}/checkpoints/last_checkpoint.pth"
]; then
  resume_arguments=(
    --resume
    "${TRAIN}/checkpoints/last_checkpoint.pth"
  )

  echo \
    "[RESUME] ${TRAIN}/checkpoints/last_checkpoint.pth" \
    | tee -a "${LOG}"
fi

echo \
  "===== STAGE 1/6: REPAIRED RAF-DB TRAINING =====" \
  | tee -a "${LOG}"

python scripts/train_rrl_p.py \
  --dataset rafdb \
  --seed 42 \
  --device cuda:0 \
  --output-dir "${TRAIN}" \
  --epochs 20 \
  --patience 20 \
  --batch-size 144 \
  --workers 4 \
  --log-interval 20 \
  "${resume_arguments[@]}" \
  2>&1 | tee -a "${LOG}"

BEST="${TRAIN}/checkpoints/best_accuracy.pth"
LAST="${TRAIN}/checkpoints/last_checkpoint.pth"

test -f "${BEST}"
test -f "${LAST}"

echo \
  "===== STAGE 2/6: BEST CHECKPOINT EVALUATION =====" \
  | tee -a "${LOG}"

python scripts/evaluate_rrl_p.py \
  --dataset rafdb \
  --checkpoint "${BEST}" \
  --split test \
  --batch-size 144 \
  --workers 4 \
  --seed 42 \
  --device cuda:0 \
  --output "${ROOT}/best_evaluation.json" \
  2>&1 | tee -a "${LOG}"

run_unified() {
  checkpoint="$1"
  output="$2"
  stage="$3"

  echo \
    "===== ${stage} =====" \
    | tee -a "${LOG}"

  python \
    scripts/audit/phase4_unified_mechanistic_smoke.py \
    --dataset rafdb \
    --checkpoint "${checkpoint}" \
    --output-dir "${output}" \
    --device cuda:0 \
    --seed 42 \
    --batch-size 8 \
    --workers 0 \
    --max-batches 16 \
    --severities 0.35 0.65 1.0 \
    --corruptions occlusion blur noise \
    --noise-std 1.0 \
    --blur-kernel-size 11 \
    --usefulness-temperature 0.001 \
    --profile-warmup 5 \
    --profile-iterations 20 \
    --diagnostic-stage pilot \
    2>&1 | tee -a "${LOG}"
}

run_unified \
  "${BEST}" \
  "${BEST_DIAG}" \
  "STAGE 3/6: BEST MECHANISTIC DIAGNOSTIC"

run_unified \
  "${LAST}" \
  "${LAST_DIAG}" \
  "STAGE 4/6: LAST MECHANISTIC DIAGNOSTIC"

echo \
  "===== STAGE 5/6: ENHANCED FAILURE AUDIT =====" \
  | tee -a "${LOG}"

python \
  scripts/audit/phase4j_enhanced_failure_audit.py \
  --best-checkpoint "${BEST}" \
  --last-checkpoint "${LAST}" \
  --output-dir "${PHASE4J}" \
  --device cuda:0 \
  --seed 42 \
  --train-samples 512 \
  --eval-samples 0 \
  --cf-batch-size 16 \
  --eval-batch-size 128 \
  2>&1 | tee -a "${LOG}"

echo \
  "===== STAGE 6/6: TRUE-PROBE AND SCALE AUDIT =====" \
  | tee -a "${LOG}"

python \
  scripts/audit/phase4k_scale_probe_audit.py \
  --best-checkpoint "${BEST}" \
  --last-checkpoint "${LAST}" \
  --output-dir "${PHASE4K}" \
  --device cuda:0 \
  --seed 42 \
  --probe-samples 512 \
  --probe-batch-size 16 \
  --eval-batch-size 128 \
  --multipliers 0.25 0.5 1 2 4 8 \
  2>&1 | tee -a "${LOG}"

echo
echo "FINAL STATUS: PASS" \
  | tee -a "${LOG}"
