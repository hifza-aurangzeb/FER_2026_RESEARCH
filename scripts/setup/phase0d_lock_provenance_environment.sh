#!/usr/bin/env bash
set -euo pipefail

PROJECT="/home/hifza/RRL_FER"
BASELINE="/home/hifza/POSTER_V2"
VENDOR="$PROJECT/third_party/posterv2_locked"
ENV_DIR="$PROJECT/environment"
AUDIT_DIR="$PROJECT/audits/phase0"

EXPECTED_ENV="rrlfer"

mkdir -p "$ENV_DIR" "$AUDIT_DIR"

echo "===== RRL-FER PHASE 0D ====="
echo "Date: $(date -Is)"
echo "Project: $PROJECT"
echo "Baseline: $BASELINE"
echo "Environment: ${CONDA_DEFAULT_ENV:-UNSET}"
echo

if [[ "${CONDA_DEFAULT_ENV:-}" != "$EXPECTED_ENV" ]]; then
    echo "ERROR: Activate the '$EXPECTED_ENV' environment first."
    echo "Current environment: ${CONDA_DEFAULT_ENV:-UNSET}"
    exit 1
fi

required_files=(
    "$VENDOR/models/PosterV2_7cls.py"
    "$VENDOR/models/PosterV2_8cls.py"
    "$VENDOR/models/ir50.py"
    "$VENDOR/models/mobilefacenet.py"
    "$VENDOR/models/vit_model.py"
    "$VENDOR/models/pretrained_loader.py"
    "$VENDOR/data_preprocessing/sam.py"
    "$VENDOR/evaluation/fer_metrics.py"
    "$PROJECT/assets/pretrained/ir50.pth"
    "$PROJECT/assets/pretrained/mobilefacenet_model_best.pth.tar"
)

echo "===== REQUIRED FILE CHECK ====="

for path in "${required_files[@]}"; do
    if [[ ! -f "$path" ]]; then
        echo "[MISSING] $path"
        exit 1
    fi
    echo "[FOUND]   $path"
done

echo
echo "===== BASELINE REVISION ====="

BASELINE_REVISION="$(
    git -C "$BASELINE" rev-parse HEAD 2>/dev/null \
    || printf '%s' 'unavailable'
)"

echo "$BASELINE_REVISION"
printf '%s\n' "$BASELINE_REVISION" \
    > "$VENDOR/BASELINE_GIT_REVISION.txt"

cat > "$VENDOR/SOURCE_MAP.tsv" <<EOF
destination	source
models/PosterV2_7cls.py	$BASELINE/baseline_lock/source_snapshot/final/PosterV2_7cls.py
models/PosterV2_8cls.py	$BASELINE/baseline_lock/source_snapshot/PosterV2_8cls.py
models/ir50.py	$BASELINE/models/ir50.py
models/mobilefacenet.py	$BASELINE/models/mobilefacenet.py
models/vit_model.py	$BASELINE/models/vit_model.py
models/pretrained_loader.py	$BASELINE/baseline_lock/source_snapshot/final/pretrained_loader.py
data_preprocessing/sam.py	$BASELINE/baseline_lock/source_snapshot/final/sam.py
datasets/	$BASELINE/datasets/
evaluation/fer_metrics.py	$BASELINE/evaluation/fer_metrics.py
training_reference/	$BASELINE controlled locked training entrypoints
EOF

cat > "$VENDOR/PROVENANCE.md" <<EOF
# POSTER++ Controlled Baseline Provenance

Baseline repository:

\`$BASELINE\`

Baseline Git revision:

\`$BASELINE_REVISION\`

RRL-FER repository:

\`$PROJECT\`

Imported on:

\`$(date -Is)\`

## Purpose

These files form an immutable reference snapshot of the corrected and
experimentally validated POSTER++ implementation used as the controlled
foundation for RRL-P.

They are not the active RRL-FER development package.

Active novel architecture code must be implemented under:

\`src/rrlfer/\`

RRL-FER must not import Python code directly from:

\`$BASELINE\`

## Verified corrections

The imported snapshot preserves:

- corrected IR50 checkpoint loading;
- zero missing active IR50 tensors;
- 100 percent active IR50 parameter coverage;
- released-code-compatible SAM implementation;
- locked manifest-based dataset pipelines;
- controlled evaluation metrics and training references.

## Preliminary runtime contract

The preserved runtime audit established:

- local POSTER++ parameters: 58,316,594;
- MobileFaceNet parameters: 1,007,248, frozen;
- fused scale 1: B x 28 x 28 x 64;
- fused scale 2: B x 14 x 14 x 128;
- fused scale 3: B x 7 x 7 x 256;
- transformer input: B x 147 x 768;
- transformer sequence with CLS: B x 148 x 768;
- final representation: B x 768;
- seven-class output: B x 7.
EOF

echo
echo "===== SOURCE CHECKSUM GENERATION ====="

find "$VENDOR" \
    -type f \
    ! -name "SHA256SUMS" \
    -print0 \
    | sort -z \
    | xargs -0 sha256sum \
    > "$VENDOR/SHA256SUMS"

sha256sum \
    "$PROJECT/assets/pretrained/ir50.pth" \
    "$PROJECT/assets/pretrained/mobilefacenet_model_best.pth.tar" \
    > "$PROJECT/assets/pretrained/SHA256SUMS"

echo "Generated:"
echo "  $VENDOR/SHA256SUMS"
echo "  $PROJECT/assets/pretrained/SHA256SUMS"

echo
echo "===== CONDA ENVIRONMENT LOCK ====="

conda env export \
    --name "$EXPECTED_ENV" \
    --no-builds \
    | sed '/^prefix:/d' \
    > "$ENV_DIR/environment.yml"

conda list \
    --name "$EXPECTED_ENV" \
    --explicit \
    > "$ENV_DIR/conda-explicit-lock.txt"

conda list \
    --name "$EXPECTED_ENV" \
    > "$ENV_DIR/conda-package-list.txt"

echo
echo "===== PIP ENVIRONMENT LOCK ====="

python -m pip freeze --all \
    > "$ENV_DIR/pip-freeze-lock.txt"

cp \
    "$ENV_DIR/pip-freeze-lock.txt" \
    "$ENV_DIR/requirements.txt"

python -m pip check \
    | tee "$ENV_DIR/pip-check.txt"

echo
echo "===== RUNTIME ENVIRONMENT AUDIT ====="

{
    echo "Date: $(date -Is)"
    echo "Host: $(hostname)"
    echo "Project: $PROJECT"
    echo "Environment: $CONDA_DEFAULT_ENV"
    echo "Python executable: $(command -v python)"
    echo
    python --version
    echo
    python - <<'PY'
import platform

import numpy
import timm
import torch
import torchvision

print("Platform:", platform.platform())
print("Python:", platform.python_version())
print("NumPy:", numpy.__version__)
print("PyTorch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("timm:", timm.__version__)
print("PyTorch compiled CUDA:", torch.version.cuda)
print("cuDNN:", torch.backends.cudnn.version())
PY
    echo
    echo "===== NVIDIA DRIVER INVENTORY ====="
    nvidia-smi \
        --query-gpu=index,name,driver_version,memory.total \
        --format=csv,noheader
} | tee "$ENV_DIR/environment_audit.txt"

echo
echo "===== CHECKSUM VERIFICATION ====="

(
    cd "$PROJECT"
    sha256sum --check \
        third_party/posterv2_locked/SHA256SUMS
)

(
    cd "$PROJECT"
    sha256sum --check \
        assets/pretrained/SHA256SUMS
)

echo
echo "===== IMMUTABILITY PERMISSIONS ====="

chmod -R a-w "$VENDOR"
chmod a-w \
    "$PROJECT/assets/pretrained/ir50.pth" \
    "$PROJECT/assets/pretrained/mobilefacenet_model_best.pth.tar" \
    "$PROJECT/assets/pretrained/SHA256SUMS"

echo "Vendored baseline snapshot is now read-only."
echo "Pretrained assets are now read-only."

cat > "$AUDIT_DIR/phase0d_summary.txt" <<EOF
RRL-FER Phase 0D completed successfully.

Date: $(date -Is)
Project: $PROJECT
Environment: $EXPECTED_ENV
Baseline revision: $BASELINE_REVISION

Artifacts:
- third_party/posterv2_locked/SOURCE_MAP.tsv
- third_party/posterv2_locked/PROVENANCE.md
- third_party/posterv2_locked/SHA256SUMS
- assets/pretrained/SHA256SUMS
- environment/environment.yml
- environment/conda-explicit-lock.txt
- environment/conda-package-list.txt
- environment/pip-freeze-lock.txt
- environment/requirements.txt
- environment/pip-check.txt
- environment/environment_audit.txt
EOF

echo
echo "===== FINAL STATUS ====="
echo "PASS"
echo "Summary: $AUDIT_DIR/phase0d_summary.txt"
