#!/bin/bash
# k-Wave MATLAB runs of the comparison (after scripts/run_lifuwarp.sh has made work/standin_ernie/).
# Needs the corrected MATLAB script (not included, see matlab/README.md) copied to
# matlab/kwave_example_Connectome1007_fixed.m; it writes matlab/out_Connectome1007_<tag>/p_rms.mat.
#   KWAVE_TOOLBOX=/path/to/k-Wave scripts/run_kwave.sh
# 0.2 mm is not run: it needs ~30 GB of GPU memory.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
: "${KWAVE_TOOLBOX:?set KWAVE_TOOLBOX to the k-Wave toolbox folder (with binaries/)}"
TMP=${KWAVE_TMP:-$ROOT/work/kwave_tmp}   # large temporary HDF5 files
[ -f matlab/kwave_example_Connectome1007_fixed.m ] || { echo "matlab/kwave_example_Connectome1007_fixed.m missing (see matlab/README.md)" >&2; exit 1; }
mkdir -p work/logs "$TMP"
COMMON="'code_PATH','$KWAVE_TOOLBOX','work','$TMP','data_file','$ROOT/work/standin_ernie/poro.mat','td_z_index',243"
cd matlab
for dx in 0.35 0.25; do
    echo "=== k-Wave dx $dx $(date)"
    matlab -batch "cfg = struct('tag','ernie_dx$dx','dx',$dx,$COMMON); kwave_example_Connectome1007_fixed" \
        > "$ROOT/work/logs/kwave_dx$dx.txt" 2>&1
done
