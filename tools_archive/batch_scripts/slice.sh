
#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON="${PYTHON:-python}"
INPUT="${1:-data/box}"

echo "Processing ${INPUT}"
"${PYTHON}" scripts/slice_mesh.py --inputpath "${INPUT}"
"${PYTHON}" scripts/reconstruct_points.py --inputpath "${INPUT}"
"${PYTHON}" scripts/downsample_cfps.py \
    --in_path "${INPUT}/slice2pointclouds/full.ply" \
    --out "${INPUT}/slice2pointclouds/full_fa.ply"

# This archived wrapper mirrors the original Mycmd/slice.sh workflow.