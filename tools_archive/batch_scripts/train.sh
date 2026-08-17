#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON="${PYTHON:-python}"
INPUT="${1:-data/box}"
EPOCHS="${EPOCHS:-10000}"

echo "Processing ${INPUT}"
"${PYTHON}" scripts/train_sdf.py \
    --epoch "${EPOCHS}" \
    --inputpath "${INPUT}" \
    --useedge 0 \
    --ellipse 1 \
    --usesign 0 \
    --sdfjudge 1 \
    --usenegative 1 \
    --injectlayer 3 \
    --keyopt 1

# External comparison methods from the private experiment environment are
# intentionally not invoked here. Configure and run them separately.