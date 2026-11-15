#!/bin/bash
# k-Wave MATLAB runs of the comparison (after scripts/run_fuswarp.sh has made work/standin_ernie/).
# Needs the corrected MATLAB script (not included, see benchmarks/matlab/README.md) copied to
# benchmarks/matlab/kwave_example_Connectome1007_fixed.m; it writes benchmarks/matlab/out_Connectome1007_<tag>/p_rms.mat.
#   KWAVE_TOOLBOX=/path/to/k-Wave scripts/run_kwave.sh
# 0.2 mm is not run: it needs ~30 GB of GPU memory.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
: "${KWAVE_TOOLBOX:?set KWAVE_TOOLBOX to the k-Wave toolbox folder (with binaries/)}"
TMP=${KWAVE_TMP:-$ROOT/work/kwave_tmp}   # large temporary HDF5 files
[ -f benchmarks/matlab/kwave_example_Connectome1007_fixed.m ] || { echo "benchmarks/matlab/kwave_example_Connectome1007_fixed.m missing (see benchmarks/matlab/README.md)" >&2; exit 1; }
mkdir -p work/logs "$TMP"
COMMON="'code_PATH','$KWAVE_TOOLBOX','work','$TMP','data_file','$ROOT/work/standin_ernie/poro.mat','td_z_index',243"
cd benchmarks/matlab
for dx in 0.35 0.25; do
    echo "=== k-Wave dx $dx $(date)"
    matlab -batch "cfg = struct('tag','ernie_dx$dx','dx',$dx,$COMMON); kwave_example_Connectome1007_fixed" \
        > "$ROOT/work/logs/kwave_dx$dx.txt" 2>&1
done
# the original absorption law, alpha_power 1.1 with alpha_mode 'no_dispersion' (the script sets the option for any
# alpha_power other than 2), same time step as above:
#   ernie_y1.1_dx*    CUDA binary: ignores the option, so the dispersion term is applied
#   ernie_y1.1nd_dx0.35  MATLAB's own solver on the GPU (gpuArray): honours the option (no dispersion); about 4x
#                        slower, so 0.35 mm only (75 min on an RTX 4090; 0.25 mm would take about 3.5 h)
for v in "ernie_y1.1_dx0.35 cuda 0.35" "ernie_y1.1_dx0.25 cuda 0.25" "ernie_y1.1nd_dx0.35 matlab-gpu 0.35"; do
    set -- $v
    echo "=== k-Wave $1 $(date)"
    matlab -batch "cfg = struct('tag','$1','dx',$3,'alpha_power',1.1,'solver','$2',$COMMON); kwave_example_Connectome1007_fixed" \
        > "$ROOT/work/logs/kwave_$1.txt" 2>&1
done
