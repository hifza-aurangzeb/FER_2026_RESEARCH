#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/hifza/RRL_FER

source \
  /home/hifza/miniconda3/etc/profile.d/conda.sh

conda activate rrlfer

export PYTHONPATH=/home/hifza/RRL_FER/src:/home/hifza/RRL_FER
export CUDA_VISIBLE_DEVICES=1

ROOT="audits/phase4/phase4g_i_rafdb_pilot_e30_s42"
TRAIN_DIR="${ROOT}/training"
BEST_DIAGNOSTIC="${ROOT}/diagnostic_best_accuracy"
LAST_DIAGNOSTIC="${ROOT}/diagnostic_last"
EFFICIENCY_DIR="${ROOT}/efficiency"

LOG="audits/phase4/phase4g_i_rafdb_pilot_console.txt"
EXIT_FILE="audits/phase4/phase4g_i_rafdb_pilot_exit_code.txt"
RUNNING="audits/phase4/phase4g_i_rafdb_pilot.RUNNING"
SUCCESS="audits/phase4/phase4g_i_rafdb_pilot.SUCCESS"
FAILED="audits/phase4/phase4g_i_rafdb_pilot.FAILED"

mkdir -p \
  "${ROOT}" \
  "${TRAIN_DIR}" \
  "${BEST_DIAGNOSTIC}" \
  "${LAST_DIAGNOSTIC}" \
  "${EFFICIENCY_DIR}"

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
    rm -f "${FAILED}"
  else
    touch "${FAILED}"
    rm -f "${SUCCESS}"
  fi
}

trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

{
  echo "===== PHASE 4G-I RAF-DB PILOT ====="
  date
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  echo "Host: $(hostname)"
  echo
} | tee "${LOG}"

resume_arguments=()

if [ -f \
  "${TRAIN_DIR}/checkpoints/last_checkpoint.pth"
]; then
  resume_arguments=(
    --resume
    "${TRAIN_DIR}/checkpoints/last_checkpoint.pth"
  )

  echo \
    "[RESUME] ${TRAIN_DIR}/checkpoints/last_checkpoint.pth" \
    | tee -a "${LOG}"
fi

echo \
  "===== STAGE 1/6: 30-EPOCH RAF-DB TRAINING =====" \
  | tee -a "${LOG}"

python scripts/train_rrl_p.py \
  --dataset rafdb \
  --seed 42 \
  --device cuda:0 \
  --output-dir "${TRAIN_DIR}" \
  --epochs 30 \
  --patience 30 \
  --batch-size 144 \
  --workers 4 \
  --log-interval 20 \
  "${resume_arguments[@]}" \
  2>&1 | tee -a "${LOG}"

BEST_CHECKPOINT="${TRAIN_DIR}/checkpoints/best_accuracy.pth"
LAST_CHECKPOINT="${TRAIN_DIR}/checkpoints/last_checkpoint.pth"

test -f "${BEST_CHECKPOINT}"
test -f "${LAST_CHECKPOINT}"

echo \
  "===== STAGE 2/6: FULL RAF-DB EVALUATION =====" \
  | tee -a "${LOG}"

python scripts/evaluate_rrl_p.py \
  --dataset rafdb \
  --checkpoint "${BEST_CHECKPOINT}" \
  --split test \
  --batch-size 144 \
  --workers 4 \
  --seed 42 \
  --device cuda:0 \
  --output \
    "${ROOT}/best_accuracy_evaluation.json" \
  2>&1 | tee -a "${LOG}"

run_diagnostic() {
  checkpoint="$1"
  output_dir="$2"
  stage_name="$3"

  echo \
    "===== ${stage_name} =====" \
    | tee -a "${LOG}"

  python \
    scripts/audit/phase4_unified_mechanistic_smoke.py \
    --dataset rafdb \
    --checkpoint "${checkpoint}" \
    --output-dir "${output_dir}" \
    --device cuda:0 \
    --seed 42 \
    --batch-size 8 \
    --workers 0 \
    --max-batches 16 \
    --severities 0.35 0.65 1.0 \
    --corruptions occlusion blur noise \
    --noise-std 1.0 \
    --blur-kernel-size 11 \
    --usefulness-temperature 0.05 \
    --profile-warmup 10 \
    --profile-iterations 40 \
    --diagnostic-stage pilot \
    2>&1 | tee -a "${LOG}"
}

run_diagnostic \
  "${BEST_CHECKPOINT}" \
  "${BEST_DIAGNOSTIC}" \
  "STAGE 3/6: BEST-CHECKPOINT DIAGNOSTICS"

run_diagnostic \
  "${LAST_CHECKPOINT}" \
  "${LAST_DIAGNOSTIC}" \
  "STAGE 4/6: FINAL-CHECKPOINT DIAGNOSTICS"

echo \
  "===== STAGE 5/6: FAIR EFFICIENCY PROFILE =====" \
  | tee -a "${LOG}"

python \
  scripts/audit/phase4_efficiency_profile.py \
  --checkpoint "${BEST_CHECKPOINT}" \
  --output-dir "${EFFICIENCY_DIR}" \
  --device cuda:0 \
  --seed 42 \
  --batch-sizes 1 4 16 64 \
  --warmup 10 \
  --iterations 40 \
  2>&1 | tee -a "${LOG}"

echo \
  "===== STAGE 6/6: PILOT ADJUDICATION =====" \
  | tee -a "${LOG}"

python \
  scripts/audit/phase4_pilot_adjudicator.py \
  --best-diagnostic \
    "${BEST_DIAGNOSTIC}/phase4_unified_diagnostics.json" \
  --last-diagnostic \
    "${LAST_DIAGNOSTIC}/phase4_unified_diagnostics.json" \
  --evaluation \
    "${ROOT}/best_accuracy_evaluation.json" \
  --efficiency \
    "${EFFICIENCY_DIR}/efficiency_profile.json" \
  --output \
    "${ROOT}/pilot_adjudication.json" \
  2>&1 | tee -a "${LOG}"

echo
echo "FINAL STATUS: PASS" \
  | tee -a "${LOG}"

echo \
  "Adjudication: ${ROOT}/pilot_adjudication.json" \
  | tee -a "${LOG}"
