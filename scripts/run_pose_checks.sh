#!/bin/bash
# Check runs of the pose optimisation at 0.25 mm, after pose_ernie.py (scripts/run_fuswarp.sh): FUSWarp and the
# corrected MATLAB script on the head re-sliced at each optimised pose.  k-Wave runs the head only: its free field
# is that of the initial placement (same grid and bowl in a homogeneous medium, from scripts/run_kwave.sh).
#   KWAVE_TOOLBOX=/path/to/k-Wave PYTHON=python scripts/run_pose_checks.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY=${PYTHON:-python}
: "${KWAVE_TOOLBOX:?set KWAVE_TOOLBOX to the k-Wave toolbox folder (with binaries/)}"
TMP=${KWAVE_TMP:-$ROOT/work/kwave_tmp}
mkdir -p work/logs "$TMP"
for k in local glob; do
    echo "=== FUSWarp $k $(date)"
    "$PY" benchmarks/warp_ernie.py 0.25 --pose $k > "work/logs/warp_${k}_dx0.25.txt" 2>&1
done
cd benchmarks/matlab
for k in local glob; do
    echo "=== k-Wave $k $(date)"
    matlab -batch "cfg = struct('tag','ernie_${k}_dx0.25','dx',0.25,'run_water',false,'code_PATH','$KWAVE_TOOLBOX','work','$TMP','data_file','$ROOT/work/standin_ernie_$k/poro.mat','td_z_index',243); kwave_example_Connectome1007_fixed" \
        > "$ROOT/work/logs/kwave_${k}_dx0.25.txt" 2>&1
done
