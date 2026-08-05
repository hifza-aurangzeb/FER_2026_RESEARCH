#!/usr/bin/env bash
set -euo pipefail

PROJECT="/home/hifza/RRL_FER"
BASELINE="/home/hifza/POSTER_V2"

V1="$PROJECT/third_party/posterv2_locked"
V2="$PROJECT/third_party/posterv2_locked_v2"

SOURCE_VIT8="$BASELINE/models/vit_model_8.py"

AUDIT_DIR="$PROJECT/audits/phase1"
CORRECTION_NOTE="$AUDIT_DIR/phase1a2_dependency_closure_correction.md"

mkdir -p "$AUDIT_DIR"

echo "===== RRL-FER PHASE 1A.3 ====="
echo "Date: $(date -Is)"
echo "Project: $PROJECT"
echo "Environment: ${CONDA_DEFAULT_ENV:-UNSET}"
echo

if [[ "${CONDA_DEFAULT_ENV:-}" != "rrlfer" ]]; then
    echo "ERROR: Activate the rrlfer environment first."
    exit 1
fi

if [[ ! -d "$V1" ]]; then
    echo "ERROR: Locked POSTER++ v1 snapshot is missing:"
    echo "$V1"
    exit 1
fi

if [[ ! -f "$SOURCE_VIT8" ]]; then
    echo "ERROR: Required 8-class dependency is missing:"
    echo "$SOURCE_VIT8"
    exit 1
fi

if ! git -C "$BASELINE" ls-files \
    --error-unmatch models/vit_model_8.py \
    >/dev/null 2>&1
then
    echo "ERROR: models/vit_model_8.py is not tracked by the baseline repository."
    exit 1
fi

if ! git -C "$BASELINE" diff --quiet -- models/vit_model_8.py; then
    echo "ERROR: models/vit_model_8.py differs from the baseline Git revision."
    echo "Do not create the corrected snapshot from an uncommitted source."
    git -C "$BASELINE" diff -- models/vit_model_8.py
    exit 1
fi

echo "===== SOURCE PROVENANCE ====="
echo "Baseline revision: $(git -C "$BASELINE" rev-parse HEAD)"
echo "Source file:       $SOURCE_VIT8"
sha256sum "$SOURCE_VIT8"
echo

if [[ -e "$V2" ]]; then
    echo "ERROR: Corrected snapshot already exists:"
    echo "$V2"
    echo "No files were changed."
    exit 1
fi

echo "===== CREATING VERSIONED SNAPSHOT ====="

cp -a "$V1" "$V2"

# The copied v1 tree is read-only. Only the new v2 copy is unlocked.
chmod -R u+w "$V2"

rm -f "$V2/SHA256SUMS"

cp "$SOURCE_VIT8" "$V2/models/vit_model_8.py"

cat >> "$V2/SOURCE_MAP.tsv" <<EOF
models/vit_model_8.py	$SOURCE_VIT8
EOF

cat > "$V2/PROVENANCE.md" <<EOF
# POSTER++ Controlled Baseline Provenance v2

Status: IMMUTABLE AFTER CREATION

Baseline repository:

\`$BASELINE\`

Baseline Git revision:

\`$(git -C "$BASELINE" rev-parse HEAD)\`

RRL-FER repository:

\`$PROJECT\`

Created:

\`$(date -Is)\`

## Relationship to v1

This snapshot is a provenance-corrected successor to:

\`third_party/posterv2_locked\`

The v1 snapshot remains unchanged.

The v2 snapshot adds:

\`models/vit_model_8.py\`

This file is required because:

\`models/PosterV2_8cls.py\`

contains the relative import:

\`from .vit_model_8 import VisionTransformer, PatchEmbed\`

## Scope

The v2 snapshot contains the dependency-complete controlled source reference
for both:

- POSTER++ seven-class;
- POSTER++ eight-class.

The active RRL-FER implementation must still be developed under:

\`src/rrlfer/\`

The vendored snapshot is a provenance reference and must not contain novel
architecture modifications.

## Omitted original model file

\`models/matrix.py\` is not included because no active seven-class or
eight-class POSTER++ model import depends on it.

It may be added only if a later source audit establishes a runtime dependency.
EOF

printf '%s\n' "$(git -C "$BASELINE" rev-parse HEAD)" \
    > "$V2/BASELINE_GIT_REVISION.txt"

echo "===== GENERATING V2 CHECKSUMS ====="

(
    cd "$V2"

    find . \
        -type f \
        ! -name SHA256SUMS \
        -print0 \
        | sort -z \
        | xargs -0 sha256sum \
        > SHA256SUMS

    sha256sum --check SHA256SUMS
)

echo
echo "===== INVALIDATING FALSE-POSITIVE AUDIT STATUS ====="

rm -f "$PROJECT/audits/phase1a2_dependency_closure.SUCCESS"
touch "$PROJECT/audits/phase1a2_dependency_closure.INVALIDATED"

cat > "$CORRECTION_NOTE" <<'EOF'
# Phase 1A.2 Dependency-Closure Audit Correction

The original Phase 1A.2 audit reported PASS incorrectly.

## Cause

The import resolver checked absolute internal roots such as `models` but did
not resolve package-relative imports.

Therefore it failed to classify:

`from .vit_model_8 import VisionTransformer, PatchEmbed`

as a missing dependency.

## Correct interpretation

- `PosterV2_7cls.py` requires `vit_model.py`.
- `PosterV2_8cls.py` requires `vit_model_8.py`.
- The original locked v1 snapshot is complete for the seven-class model.
- The original locked v1 snapshot is incomplete for exact eight-class source
  reproduction.
- `matrix.py` is not currently an active dependency.

The original report and logs are preserved as audit evidence, but its SUCCESS
marker has been replaced by an INVALIDATED marker.
EOF

if ! grep -q \
    "POSTER++ provenance snapshot v2" \
    "$PROJECT/docs/CHANGELOG.md"
then
    cat >> "$PROJECT/docs/CHANGELOG.md" <<'EOF'

## 2026-08-05: POSTER++ provenance snapshot v2

- Identified a false positive in the first dependency-closure audit.
- Confirmed that `PosterV2_8cls.py` imports `vit_model_8.py`.
- Preserved the original immutable POSTER++ snapshot v1 unchanged.
- Created dependency-complete POSTER++ snapshot v2.
- Added an explicit audit correction record.
EOF
fi

echo
echo "===== LOCKING V2 SNAPSHOT ====="

chmod -R a-w "$V2"

echo "Snapshot v2 is now read-only."

cat > "$AUDIT_DIR/phase1a3_snapshot_v2_summary.txt" <<EOF
RRL-FER Phase 1A.3 completed successfully.

Date: $(date -Is)
Baseline revision: $(git -C "$BASELINE" rev-parse HEAD)

Original snapshot:
$V1

Corrected snapshot:
$V2

Added dependency:
models/vit_model_8.py

Original snapshot v1 was not modified.
EOF

echo
echo "===== FINAL STATUS ====="
echo "PASS"
echo "Corrected snapshot: $V2"
echo "Summary: $AUDIT_DIR/phase1a3_snapshot_v2_summary.txt"
