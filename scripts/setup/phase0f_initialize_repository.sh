#!/usr/bin/env bash
set -euo pipefail

PROJECT="/home/hifza/RRL_FER"
AUDIT_DIR="$PROJECT/audits/phase0"
FOUNDATION_TAG="rrlfer-foundation-v1"

mkdir -p "$AUDIT_DIR"

echo "===== RRL-FER PHASE 0F ====="
echo "Date: $(date -Is)"
echo "Project: $PROJECT"
echo "Environment: ${CONDA_DEFAULT_ENV:-UNSET}"
echo

if [[ "${CONDA_DEFAULT_ENV:-}" != "rrlfer" ]]; then
    echo "ERROR: Activate the rrlfer environment first."
    exit 1
fi

if [[ ! -f "$PROJECT/audits/phase0d_lock.SUCCESS" ]]; then
    echo "ERROR: Phase 0D success marker is missing."
    exit 1
fi

if [[ ! -f "$PROJECT/audits/phase0e_lock.SUCCESS" ]]; then
    echo "ERROR: Phase 0E success marker is missing."
    exit 1
fi

cd "$PROJECT"

echo "===== CREATING REPOSITORY METADATA ====="

cat > README.md <<'EOF'
# RRL-FER

Regional Reliability Learning for Ambiguous Facial Expression Recognition.

## Project purpose

RRL-FER is an independent research repository for designing, implementing,
validating, and evaluating regional reliability learning for facial expression
recognition.

The primary controlled model is:

- **RRL-P**: POSTER++ with the proposed CRRF mechanism.

The central reliability formulation is:

\[
\rho_r(x)=a_r(x)\,s_r(x)\,u_r(x)
\]

where:

- \(a_r\) is regional evidence availability;
- \(s_r\) is regional cross-view stability;
- \(u_r\) is regional counterfactual usefulness;
- \(\rho_r\) is final regional reliability.

## Repository separation

Active project:

`/home/hifza/RRL_FER`

Frozen POSTER++ baseline:

`/home/hifza/POSTER_V2`

The baseline repository is not modified by RRL-FER.

Required POSTER++ source files are preserved as an immutable reference under:

`third_party/posterv2_locked`

Active implementations belong under:

`src/rrlfer`

## Official environment

Conda environment:

`rrlfer`

Core versions:

- Python 3.9.25
- PyTorch 2.1.2+cu118
- torchvision 0.16.2+cu118
- timm 0.6.13
- NumPy 1.26.4
- CUDA runtime 11.8

Environment locks are stored under:

`environment/`

## Governing documents

Scientific requirements:

`docs/RRL_FER_RESEARCH_REQUIREMENTS_LOCK_v1.md`

Engineering requirements:

`docs/RRL_FER_ENGINEERING_REQUIREMENTS_LOCK_v1.md`

Controlled development plan:

`docs/RRL_FER_PHASE_PLAN_v1.md`

Decision register:

`docs/DECISION_REGISTER.md`

Change history:

`docs/CHANGELOG.md`

## Development order

1. Foundation and provenance locking
2. Independent POSTER++ baseline adaptation
3. Numerical baseline equivalence
4. MobileFaceNet landmark-output semantic audit
5. Regional representation
6. Availability learning
7. Stability learning
8. Counterfactual usefulness learning
9. Full CRRF composition
10. Controlled multi-seed experiments
11. Ablations, robustness, and calibration
12. Journal-readiness review

No full-scale novel-model training begins before baseline equivalence and
component diagnostics pass.
EOF

cat > .gitignore <<'EOF'
# Python
__pycache__/
*.py[cod]
*$py.class
.pytest_cache/
.mypy_cache/
.ruff_cache/
.coverage
coverage.xml
htmlcov/

# Environments
.venv/
venv/
env/
ENV/

# Editors
.idea/
.vscode/
*.swp
*.swo
*~

# Operating-system files
.DS_Store
Thumbs.db

# Runtime artifacts
runs/logs/*
runs/checkpoints/*
runs/results/*
!runs/logs/.gitkeep
!runs/checkpoints/.gitkeep
!runs/results/.gitkeep

# Model and training binaries
*.pth
*.pth.tar
*.pt
*.ckpt
*.onnx

# Preserve pretrained checksums, but not binary weights
!assets/pretrained/SHA256SUMS

# Temporary files
*.tmp
*.temp
*.bak
*.log
nohup.out

# Generated plots and local reports
artifacts/
outputs/

# Dataset content must remain external
data/
datasets_raw/
EOF

cat > .gitattributes <<'EOF'
* text=auto eol=lf

*.sh text eol=lf
*.py text eol=lf
*.md text eol=lf
*.txt text eol=lf
*.tsv text eol=lf
*.csv text eol=lf
*.yml text eol=lf
*.yaml text eol=lf
*.json text eol=lf

*.pth binary
*.pt binary
*.ckpt binary
*.tar binary
*.gz binary
*.zip binary
EOF

cat > pyproject.toml <<'EOF'
[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "rrlfer"
version = "0.1.0.dev0"
description = "Regional Reliability Learning for Ambiguous Facial Expression Recognition"
requires-python = ">=3.9,<3.10"
authors = [
    {name = "RRL-FER Research Team"}
]
readme = "README.md"

[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
addopts = "-ra"

[tool.coverage.run]
source = ["rrlfer"]
branch = true
EOF

cat > src/rrlfer/version.py <<'EOF'
"""RRL-FER package version."""

__version__ = "0.1.0.dev0"
EOF

cat > src/rrlfer/__init__.py <<'EOF'
"""RRL-FER research package."""

from .version import __version__

__all__ = ["__version__"]
EOF

touch \
    runs/logs/.gitkeep \
    runs/checkpoints/.gitkeep \
    runs/results/.gitkeep

echo "Repository metadata created."

echo
echo "===== LOCK VERIFICATION ====="

sha256sum --check docs/LOCKED_REQUIREMENTS_SHA256SUMS
sha256sum --check third_party/posterv2_locked/SHA256SUMS
sha256sum --check assets/pretrained/SHA256SUMS

echo
echo "===== PYTHON PACKAGE IMPORT CHECK ====="

PYTHONPATH="$PROJECT/src" python - <<'PY'
import rrlfer

print("rrlfer version:", rrlfer.__version__)
print("rrlfer module:", rrlfer.__file__)
PY

echo
echo "===== GIT INITIALIZATION ====="

if [[ ! -d .git ]]; then
    git init
fi

git branch -M main

if [[ -z "$(git config user.name || true)" ]]; then
    echo "ERROR: Git user.name is not configured."
    echo "Configure it before rerunning Phase 0F."
    exit 1
fi

if [[ -z "$(git config user.email || true)" ]]; then
    echo "ERROR: Git user.email is not configured."
    echo "Configure it before rerunning Phase 0F."
    exit 1
fi

echo "Git user:  $(git config user.name)"
echo "Git email: $(git config user.email)"

echo
echo "===== STAGING FILES ====="

git add -A

echo
echo "===== STAGED LARGE-FILE AUDIT ====="

large_file_failure=0

while IFS= read -r -d '' path; do
    [[ -f "$path" ]] || continue

    size_bytes="$(stat -c '%s' "$path")"

    if (( size_bytes > 50000000 )); then
        echo "[ERROR] Staged file exceeds 50 MB:"
        echo "        $path"
        echo "        $size_bytes bytes"
        large_file_failure=1
    elif (( size_bytes > 10000000 )); then
        echo "[REVIEW] Staged file exceeds 10 MB:"
        echo "         $path"
        echo "         $size_bytes bytes"
    fi
done < <(git diff --cached --name-only -z)

if [[ "$large_file_failure" -ne 0 ]]; then
    echo "ERROR: Unexpected large staged files detected."
    exit 1
fi

echo "No staged file exceeds the 50 MB safety limit."

echo
echo "===== STAGED FILE SUMMARY ====="

git status --short
echo
git diff --cached --stat

echo
echo "===== FOUNDATION COMMIT ====="

if git diff --cached --quiet; then
    echo "No staged changes require a commit."
else
    git commit -m "Initialize locked RRL-FER research foundation"
fi

echo
echo "===== FOUNDATION TAG ====="

if git rev-parse "$FOUNDATION_TAG" >/dev/null 2>&1; then
    echo "Tag already exists: $FOUNDATION_TAG"
else
    git tag -a \
        "$FOUNDATION_TAG" \
        -m "Locked RRL-FER foundation: environment, provenance, and requirements"
fi

echo
echo "===== FINAL REPOSITORY CHECK ====="

git status --short
git log --oneline --decorate -1
git tag --list "$FOUNDATION_TAG"

cat > "$AUDIT_DIR/phase0f_summary.txt" <<EOF
RRL-FER Phase 0F completed successfully.

Date: $(date -Is)
Project: $PROJECT
Environment: rrlfer
Commit: $(git rev-parse HEAD)
Tag: $FOUNDATION_TAG

Created:
- README.md
- .gitignore
- .gitattributes
- pyproject.toml
- src/rrlfer/version.py

Verified:
- locked research requirements
- locked engineering requirements
- immutable POSTER++ source checksums
- pretrained-weight checksums
- RRL-FER package import
- Git foundation commit
EOF

echo
echo "===== FINAL STATUS ====="
echo "PASS"
echo "Commit: $(git rev-parse HEAD)"
echo "Tag: $FOUNDATION_TAG"
echo "Summary: $AUDIT_DIR/phase0f_summary.txt"
