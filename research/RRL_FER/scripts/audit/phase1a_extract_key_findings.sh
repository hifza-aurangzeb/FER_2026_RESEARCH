#!/usr/bin/env bash
set -euo pipefail

PROJECT="/home/hifza/RRL_FER"
VENDOR="$PROJECT/third_party/posterv2_locked"
REPORT="$PROJECT/audits/phase1/phase1a_key_findings.txt"

mkdir -p "$(dirname "$REPORT")"
cd "$PROJECT"

{
    echo "===== PHASE 1A KEY FINDINGS ====="
    echo "DATE=$(date -Is)"
    echo "BRANCH=$(git branch --show-current)"
    echo "REVISION=$(git rev-parse HEAD)"
    echo "ENVIRONMENT=${CONDA_DEFAULT_ENV:-UNSET}"
    echo

    echo "===== POSTERV2 7-CLASS IMPORTS ====="
    grep -nE \
        '^[[:space:]]*(from|import)[[:space:]]+' \
        "$VENDOR/models/PosterV2_7cls.py" \
        || true
    echo

    echo "===== POSTERV2 8-CLASS IMPORTS ====="
    grep -nE \
        '^[[:space:]]*(from|import)[[:space:]]+' \
        "$VENDOR/models/PosterV2_8cls.py" \
        || true
    echo

    echo "===== VIT MODEL IMPORTS ====="
    grep -nE \
        '^[[:space:]]*(from|import)[[:space:]]+' \
        "$VENDOR/models/vit_model.py" \
        || true
    echo

    echo "===== HARD-CODED MODEL PATHS ====="
    grep -RInE \
        '/home/|/media/|[A-Za-z]:\\\\|models/pretrain|checkpoint/' \
        "$VENDOR/models" \
        || true
    echo

    echo "===== WEIGHT-LOADING LINES ====="
    grep -RInE \
        'torch\.load|load_state_dict|load_ir50_pretrained|checkpoint|map_location' \
        "$VENDOR/models" \
        || true
    echo

    echo "===== MODEL CONSTRUCTOR AND FORWARD LOCATIONS ====="
    grep -nE \
        'class pyramid_trans_expr2|def __init__|def forward' \
        "$VENDOR/models/PosterV2_7cls.py" \
        || true
    echo

    echo "===== POSTERV2 7-CLASS CONSTRUCTOR AND FORWARD ====="
    sed -n '238,316p' \
        "$VENDOR/models/PosterV2_7cls.py"
    echo

    echo "===== POSTERV2 8-CLASS CONSTRUCTOR AND FORWARD ====="
    sed -n '238,316p' \
        "$VENDOR/models/PosterV2_8cls.py"
    echo

    echo "===== SEVEN-CLASS VS EIGHT-CLASS DIFF ====="
    diff -u \
        "$VENDOR/models/PosterV2_7cls.py" \
        "$VENDOR/models/PosterV2_8cls.py" \
        | sed -n '1,300p' \
        || true
    echo

    echo "===== VIT CLASSIFIER CONFIGURATION ====="
    grep -nE \
        'class VisionTransformer|num_classes|self\.head|ClassificationHead|forward_features|def forward' \
        "$VENDOR/models/vit_model.py" \
        || true
    echo

    echo "===== TRAINING MODEL CONSTRUCTION ====="
    grep -RInE \
        'pyramid_trans_expr2|PosterV2|num_classes|model[[:space:]]*=' \
        "$VENDOR/training_reference" \
        || true
    echo

    echo "===== MODULE ATTRIBUTE INVENTORY ====="

    python - <<'PY'
import ast
from pathlib import Path

root = Path(
    "/home/hifza/RRL_FER/third_party/posterv2_locked/models"
)

for filename in ("PosterV2_7cls.py", "PosterV2_8cls.py"):
    path = root / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))

    print(f"\n----- {filename} -----")

    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue

        print(f"class {node.name}")

        for item in node.body:
            if not isinstance(item, ast.FunctionDef):
                continue

            if item.name not in {"__init__", "forward"}:
                continue

            arguments = [argument.arg for argument in item.args.args]
            print(f"  {item.name}({', '.join(arguments)})")

            if item.name == "__init__":
                attributes = []

                for child in ast.walk(item):
                    if not isinstance(child, ast.Assign):
                        continue

                    for target in child.targets:
                        if (
                            isinstance(target, ast.Attribute)
                            and isinstance(target.value, ast.Name)
                            and target.value.id == "self"
                        ):
                            attributes.append(target.attr)

                for attribute in sorted(set(attributes)):
                    print(f"    self.{attribute}")
PY

    echo
    echo "===== FINAL STATUS ====="
    echo "PASS"

} | tee "$REPORT"

echo
echo "Report written to:"
echo "$REPORT"
