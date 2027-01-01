#!/usr/bin/env bash
# Fetches the NASA C-MAPSS Turbofan Engine Degradation Simulation dataset.
#
# The canonical NASA host (ti.arc.nasa.gov / data.nasa.gov) is occasionally
# unreachable from sandboxed / firewalled environments, so this script tries
# a well-known GitHub mirror of the same raw files first and falls back to
# the NASA data.gov distribution.
#
# Usage: bash scripts/download_data.sh
set -euo pipefail

DATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

if [ -f "train_FD001.txt" ]; then
  echo "Data already present in $DATA_DIR - nothing to do."
  exit 0
fi

echo "Attempting GitHub mirror (edwardzjl/CMAPSSData)..."
if git clone --depth 1 https://github.com/edwardzjl/CMAPSSData.git _tmp_cmapss 2>/dev/null; then
  mv _tmp_cmapss/*.txt "$DATA_DIR"/
  rm -rf _tmp_cmapss
  echo "Done. Files:"
  ls -1 "$DATA_DIR"
  exit 0
fi

echo "GitHub mirror failed; trying the official NASA / data.gov distribution..."
curl -L -o CMAPSSData.zip "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
unzip -o CMAPSSData.zip -d "$DATA_DIR"
rm -f CMAPSSData.zip
echo "Done. Files:"
ls -1 "$DATA_DIR"
