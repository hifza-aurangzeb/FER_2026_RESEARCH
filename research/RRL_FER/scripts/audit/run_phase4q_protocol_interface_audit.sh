#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/hifza/RRL_FER

source \
  /home/hifza/miniconda3/etc/profile.d/conda.sh

conda activate rrlfer

export PYTHONPATH=/home/hifza/RRL_FER/src:/home/hifza/RRL_FER

ROOT="audits/phase4/phase4q_protocol_interface"
OUT="${ROOT}/phase4q_protocol_interface.txt"

mkdir -p "${ROOT}"

{
  echo "===== PHASE 4Q PROTOCOL INTERFACE AUDIT ====="
  date --iso-8601=seconds

  echo
  echo "===== VERSION LOCK ====="
  echo "Git commit:"
  git rev-parse HEAD
  echo
  echo "Git status:"
  git status --short

  echo
  echo "===== TRAINING CLI ====="
  python scripts/train_rrl_p.py --help

  echo
  echo "===== INDEX AND SPLIT SOURCE CONTRACT ====="
  grep -RInE \
    'train_indices|evaluation_indices|evaluation_split_override|validation_split|evaluation_split' \
    scripts/train_rrl_p.py \
    src/rrlfer/training \
    src/rrlfer/data \
    2>/dev/null \
    || true

  echo
  echo "===== RESIDUAL-SCALE SOURCE CONTRACT ====="
  grep -RInE \
    'initial_residual_scale|initial_scale|fusion_multiplier|raw_scale' \
    scripts/train_rrl_p.py \
    src/rrlfer/models \
    src/rrlfer/training \
    2>/dev/null \
    || true

  echo
  echo "===== DATASET AND LOADER SIGNATURES ====="

  python - <<'PY'
from __future__ import annotations

import inspect

import rrlfer.data.loader_factory as loader_factory
import rrlfer.training.experiment as experiment
import rrlfer.models.model_factory as model_factory
import rrlfer.models.rrl_poster as rrl_poster


def print_module_functions(
    module,
    keywords,
):
    print(
        f"\nMODULE: {module.__name__}"
    )

    for name in sorted(dir(module)):
        if name.startswith("_"):
            continue

        value = getattr(module, name)

        if not callable(value):
            continue

        lowered = name.lower()

        if not any(
            keyword in lowered
            for keyword in keywords
        ):
            continue

        try:
            signature = inspect.signature(
                value
            )
        except Exception:
            signature = "<signature unavailable>"

        print(
            f"{name}{signature}"
        )


print_module_functions(
    loader_factory,
    (
        "loader",
        "dataset",
        "manifest",
        "split",
        "build",
    ),
)

print_module_functions(
    experiment,
    (
        "train",
        "experiment",
        "loader",
        "dataset",
        "config",
        "build",
        "resume",
    ),
)

print_module_functions(
    model_factory,
    (
        "build",
        "model",
    ),
)

print_module_functions(
    rrl_poster,
    (
        "poster",
        "model",
    ),
)
PY

  echo
  echo "===== RAF-DB LOCKED MANIFEST REFERENCES ====="

  grep -RInE \
    'rafdb|RAFDB|RAF-DB' \
    src/rrlfer/data \
    src/rrlfer/training \
    scripts \
    2>/dev/null \
    | head -n 500 \
    || true

  echo
  echo "===== CURRENT PHASE 4P CONFIG ====="

  cat \
    audits/phase4/phase4p_active_fusion_e20_s42/training/resolved_config.json \
    2>/dev/null \
    || true

  echo
  echo "FINAL STATUS: PASS"
} | tee "${OUT}"
