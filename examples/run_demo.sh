#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON="${PYTHON:-python}"
CASE_DIR="${1:-data/demo_case}"
MESH_PATH="${2:-${CASE_DIR}/object.stl}"
EPOCHS="${EPOCHS:-2000}"
IMAGE_SHORT_PIXELS="${IMAGE_SHORT_PIXELS:-128}"
SLICE_INTERVAL="${SLICE_INTERVAL:-8}"
CFPS_TARGET="${CFPS_TARGET:-256}"
VAL_FREQ="${VAL_FREQ:-1000}"
MESH_RESOLUTION="${MESH_RESOLUTION:-256}"

if [[ ! -f "${MESH_PATH}" ]]; then
    if [[ "${MESH_PATH}" != "${CASE_DIR}/object.stl" ]]; then
        echo "Mesh file not found: ${MESH_PATH}" >&2
        exit 1
    fi
    echo "[0/4] Generate demo mesh: ${MESH_PATH}"
    "${PYTHON}" examples/create_demo.py --output "${MESH_PATH}"
fi

echo "[1/4] Slice mesh: ${MESH_PATH}"
"${PYTHON}" scripts/slice_mesh.py \
    --inputpath "${MESH_PATH}" \
    --image_short_pixels "${IMAGE_SHORT_PIXELS}"

echo "[2/4] Reconstruct point clouds: ${CASE_DIR}"
"${PYTHON}" scripts/reconstruct_points.py \
    --inputpath "${CASE_DIR}" \
    --interval "${SLICE_INTERVAL}" \
    --jitter 0

echo "[3/4] Downsample key points"
"${PYTHON}" scripts/downsample_cfps.py \
    --in_path "${CASE_DIR}/slice2pointclouds/full.ply" \
    --target "${CFPS_TARGET}" \
    --out "${CASE_DIR}/slice2pointclouds/full_fa.ply"

echo "[4/4] Train SDF"
"${PYTHON}" scripts/train_sdf.py \
    --inputpath "${CASE_DIR}" \
    --epoch "${EPOCHS}" \
    --val_freq "${VAL_FREQ}" \
    --mesh_resolution "${MESH_RESOLUTION}" \
    --useedge 0 \
    --ellipse 1 \
    --usesign 0 \
    --sdfjudge 1 \
    --usenegative 1 \
    --injectlayer 3 \
    --keyopt 1

echo "Done."
