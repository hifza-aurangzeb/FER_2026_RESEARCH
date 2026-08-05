#!/usr/bin/env bash
set -uo pipefail

cd /home/hifza/RRL_FER

source \
  /home/hifza/miniconda3/etc/profile.d/conda.sh

conda activate rrlfer

export PYTHONPATH=/home/hifza/RRL_FER/src:/home/hifza/RRL_FER
export CUDA_VISIBLE_DEVICES=""

mkdir -p audits

echo "===== REQUIRED FILES ====="

required_files=(
  "src/rrlfer/data/__init__.py"
  "src/rrlfer/training/__init__.py"
  "src/rrlfer/training/recipes.py"
  "src/rrlfer/data/loader_factory.py"
  "src/rrlfer/training/metrics.py"
  "src/rrlfer/training/experiment.py"
  "scripts/train_rrl_p.py"
  "scripts/evaluate_rrl_p.py"
  "scripts/aggregate_rrl_p_results.py"
  "scripts/audit/phase3k_rafdb_tiny_overfit.py"
  "tests/unit/test_consolidated_training_stack.py"
)

for required_file in "${required_files[@]}"; do
  if [ ! -f "${required_file}" ]; then
    echo "[MISSING] ${required_file}"
    echo "1" \
      > audits/phase3_consolidated_training_stack_exit_code.txt
    touch audits/phase3_consolidated_training_stack.FAILED
    rm -f audits/phase3_consolidated_training_stack.SUCCESS
    exit 1
  fi

  echo "[FOUND] ${required_file}"
done

echo
echo "===== PYTHON COMPILATION ====="

python -m py_compile \
  "${required_files[@]}"

compile_status=$?

if [ "${compile_status}" -ne 0 ]; then
  echo "${compile_status}" \
    > audits/phase3_consolidated_training_stack_exit_code.txt

  touch \
    audits/phase3_consolidated_training_stack.FAILED

  rm -f \
    audits/phase3_consolidated_training_stack.SUCCESS

  echo \
    "Compilation failed with exit code ${compile_status}."

  exit "${compile_status}"
fi

echo "[PASS] Python compilation completed."
echo
echo "===== UNIT TESTS ====="

python -m unittest \
  tests.unit.test_consolidated_training_stack \
  tests.unit.test_posterv2_preprocessing \
  tests.unit.test_model_factory \
  -v \
  2>&1 | tee \
  audits/phase3_consolidated_training_stack_tests.txt

test_status=${PIPESTATUS[0]}

echo "${test_status}" \
  > audits/phase3_consolidated_training_stack_exit_code.txt

if [ "${test_status}" -eq 0 ]; then
  touch \
    audits/phase3_consolidated_training_stack.SUCCESS

  rm -f \
    audits/phase3_consolidated_training_stack.FAILED

  echo \
    "Consolidated RRL-P training stack tests passed."
else
  touch \
    audits/phase3_consolidated_training_stack.FAILED

  rm -f \
    audits/phase3_consolidated_training_stack.SUCCESS

  echo \
    "Consolidated stack failed with exit code ${test_status}."
fi

exit "${test_status}"
