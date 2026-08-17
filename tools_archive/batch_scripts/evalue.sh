#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON="${PYTHON:-python}"
INPUT="${1:?Usage: evalue.sh DATASET_ROOT}"

echo "Processing ${INPUT}"
"${PYTHON}" tools_archive/evaluation/cal_all.py --root "${INPUT}"

