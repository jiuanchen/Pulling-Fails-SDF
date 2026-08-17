#!/usr/bin/env bash
set -euo pipefail

EXTERNAL_METHODS_DIR="${EXTERNAL_METHODS_DIR:?Set EXTERNAL_METHODS_DIR first}"

STEIK="${EXTERNAL_METHODS_DIR}/StEik-main/surface_reconstruction/scripts/steik_vertebrae.sh"
DIGS="${EXTERNAL_METHODS_DIR}/DiGS-main/surface_reconstruction/scripts/digs_vertebrae.sh"

bash "${STEIK}"
bash "${DIGS}"

echo "All comparison tasks completed."
