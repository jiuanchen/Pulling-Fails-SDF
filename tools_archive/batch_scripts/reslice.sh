#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON="${PYTHON:-python}"
INPUT="${1:?Usage: reslice.sh DATASET_ROOT [METHOD ...]}"
shift
METHODS=("$@")

echo "Processing ${INPUT}"
if ((${#METHODS[@]})); then
    "${PYTHON}" tools_archive/mycmd_tools/result2slice_meta_all.py \
        --root "${INPUT}" \
        --whitelist "${METHODS[@]}"
else
    "${PYTHON}" tools_archive/mycmd_tools/result2slice_meta_all.py \
        --root "${INPUT}" \
        --whitelist sdf_e_io_j_n_full
fi