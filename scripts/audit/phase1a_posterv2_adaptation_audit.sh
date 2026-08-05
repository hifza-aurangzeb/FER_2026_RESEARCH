#!/usr/bin/env bash
set -euo pipefail

PROJECT="/home/hifza/RRL_FER"
VENDOR="$PROJECT/third_party/posterv2_locked"
AUDIT_DIR="$PROJECT/audits/phase1"
REPORT="$AUDIT_DIR/posterv2_adaptation_audit.txt"

mkdir -p "$AUDIT_DIR"

if [[ "${CONDA_DEFAULT_ENV:-}" != "rrlfer" ]]; then
    echo "ERROR: Activate the rrlfer environment first."
    exit 1
fi

cd "$PROJECT"

{
    echo "===== RRL-FER PHASE 1A STATIC ADAPTATION AUDIT ====="
    echo "DATE=$(date -Is)"
    echo "PROJECT=$PROJECT"
    echo "ENVIRONMENT=$CONDA_DEFAULT_ENV"
    echo "BRANCH=$(git branch --show-current)"
    echo "REVISION=$(git rev-parse HEAD)"
    echo

    echo "===== LOCK VERIFICATION ====="
    sha256sum --check third_party/posterv2_locked/SHA256SUMS
    echo

    echo "===== VENDORED PYTHON INVENTORY ====="
    find "$VENDOR" \
        -type f \
        -name '*.py' \
        -printf '%P\n' \
        | sort
    echo

    echo "===== IMPORT DEPENDENCY AUDIT ====="
    grep -RInE \
        '^[[:space:]]*(from|import)[[:space:]]+' \
        "$VENDOR/models" \
        "$VENDOR/data_preprocessing" \
        "$VENDOR/datasets" \
        "$VENDOR/evaluation" \
        "$VENDOR/training_reference" \
        || true
    echo

    echo "===== INTERNAL POSTERV2 IMPORTS ====="
    grep -RInE \
        'from[[:space:]]+(models|datasets|evaluation|data_preprocessing)|import[[:space:]]+(models|datasets|evaluation|data_preprocessing)' \
        "$VENDOR" \
        || true
    echo

    echo "===== HARD-CODED PATH AUDIT ====="
    grep -RInE \
        '/home/|/media/|[A-Za-z]:\\\\|models/pretrain|checkpoint/|results/|logs/|Datasets/' \
        "$VENDOR" \
        || true
    echo

    echo "===== CHECKPOINT AND WEIGHT-LOADING AUDIT ====="
    grep -RInE \
        'torch\.load|load_state_dict|state_dict|checkpoint|pretrain|map_location|strict=' \
        "$VENDOR/models" \
        "$VENDOR/training_reference" \
        || true
    echo

    echo "===== MODEL CLASSES AND FORWARD METHODS ====="
    grep -RInE \
        '^[[:space:]]*class[[:space:]]+|^[[:space:]]*def[[:space:]]+forward' \
        "$VENDOR/models" \
        || true
    echo

    echo "===== MODEL RETURN STATEMENTS ====="
    grep -RInE \
        '^[[:space:]]*return[[:space:]]+' \
        "$VENDOR/models" \
        || true
    echo

    echo "===== SEVEN-CLASS VS EIGHT-CLASS DIFF ====="
    diff -u \
        "$VENDOR/models/PosterV2_7cls.py" \
        "$VENDOR/models/PosterV2_8cls.py" \
        || true
    echo

    echo "===== MODEL SOURCE LINE COUNTS ====="
    wc -l \
        "$VENDOR/models/PosterV2_7cls.py" \
        "$VENDOR/models/PosterV2_8cls.py" \
        "$VENDOR/models/ir50.py" \
        "$VENDOR/models/mobilefacenet.py" \
        "$VENDOR/models/vit_model.py" \
        "$VENDOR/models/pretrained_loader.py"
    echo

    echo "===== CONFIGURATION-LIKE CONSTANTS ====="
    grep -RInE \
        'num_classes|img_size|window_size|num_heads|dims|embed_dim|batch_size|epochs|patience|rho|gamma|weight_decay|learning_rate|lr[[:space:]]*=' \
        "$VENDOR/models" \
        "$VENDOR/training_reference" \
        || true
    echo

    echo "===== FROZEN-PARAMETER LOGIC ====="
    grep -RInE \
        'requires_grad|eval\(\)|train\(\)|freeze|frozen' \
        "$VENDOR/models" \
        "$VENDOR/training_reference" \
        || true
    echo

    echo "===== DATASET ENTRYPOINT IMPORTS ====="
    for file in "$VENDOR"/training_reference/*.py; do
        echo
        echo "----- $(basename "$file") -----"
        grep -nE \
            'from |import |Dataset|DataLoader|manifest|num_classes|pyramid_trans_expr2|SAM|optimizer|scheduler' \
            "$file" \
            || true
    done
    echo

    echo "===== FULL POSTERV2 7-CLASS TOP-LEVEL STRUCTURE ====="
    grep -nE \
        '^[[:space:]]*(class|def)[[:space:]]+' \
        "$VENDOR/models/PosterV2_7cls.py" \
        || true
    echo

    echo "===== FULL VIT TOP-LEVEL STRUCTURE ====="
    grep -nE \
        '^[[:space:]]*(class|def)[[:space:]]+' \
        "$VENDOR/models/vit_model.py" \
        || true
    echo

    echo "===== FULL MOBILEFACENET TOP-LEVEL STRUCTURE ====="
    grep -nE \
        '^[[:space:]]*(class|def)[[:space:]]+' \
        "$VENDOR/models/mobilefacenet.py" \
        || true
    echo

    echo "===== FULL IR50 TOP-LEVEL STRUCTURE ====="
    grep -nE \
        '^[[:space:]]*(class|def)[[:space:]]+' \
        "$VENDOR/models/ir50.py" \
        || true
    echo

    echo "===== SHA256 SOURCE IDENTITIES ====="
    sha256sum "$VENDOR"/models/*.py
    echo

    echo "===== FINAL STATUS ====="
    echo "PASS"
} | tee "$REPORT"

echo
echo "Report written to:"
echo "$REPORT"
