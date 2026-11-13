#!/bin/bash
# Download the SimNIBS 4 example dataset and put ernie's head model (charm output) in data/m2m_ernie.
# The comparison uses final_tissues.nii.gz (tissue labels), T1.nii.gz and toMNI/ (MNI <-> subject warps).
# Dataset page: https://simnibs.github.io/simnibs/build/html/dataset.html
set -euo pipefail
cd "$(dirname "$0")/.."
URL=https://github.com/simnibs/example-dataset/releases/latest/download/simnibs4_examples.zip
mkdir -p data
if [ -f data/m2m_ernie/final_tissues.nii.gz ]; then echo "data/m2m_ernie already present"; exit 0; fi
tmp=$(mktemp -d data/.download.XXXXXX)   # inside data/: the archive is ~1.1 GB
trap 'rm -rf "$tmp"' EXIT
curl -L --fail -o "$tmp/examples.zip" "$URL"
unzip -q "$tmp/examples.zip" -d "$tmp/x"
src=$(find "$tmp/x" -type d -name m2m_ernie | head -1)
[ -n "$src" ] || { echo "m2m_ernie not found in the archive" >&2; exit 1; }
mkdir -p data/m2m_ernie/toMNI
cp "$src/final_tissues.nii.gz" "$src/T1.nii.gz" data/m2m_ernie/
cp "$src"/toMNI/Conform2MNI_nonl.nii.gz "$src"/toMNI/MNI2Conform_nonl.nii.gz data/m2m_ernie/toMNI/
echo "ernie head model in data/m2m_ernie"
