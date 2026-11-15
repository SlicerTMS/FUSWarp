#!/bin/bash
# mSOUND runs of the comparison (after scripts/run_fuswarp.sh has made work/standin_ernie*/ and the pose frames).
# Needs MATLAB and the mSOUND toolbox (scripts/download_msound.sh, or MSOUND_PATH=/path/to/mSOUND).
# mSOUND runs on the CPU; run one at a time (the run times are part of the comparison).
#   PYTHON=python scripts/run_msound.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
mkdir -p work/logs
step() { local log=$1; shift; echo "=== $log $(date)"; "$PY" "$@" > "work/logs/$log.txt" 2>&1; }
# the comparison grids, then finer and coarser grids (convergence of mSOUND itself)
for dx in 0.35 0.25 0.2 0.5 0.15 0.125; do
    step msound_dx$dx benchmarks/msound_ernie.py $dx
done
# mSOUND options at 0.25 mm: without the MMDM correction; with first-order reflections
step msound_dx0.25_nocorr benchmarks/msound_ernie.py 0.25 --no-correction
step msound_dx0.25_r1     benchmarks/msound_ernie.py 0.25 --reflect 1
# the optimised poses of pose_ernie.py
for k in local glob; do
    step msound_${k}_dx0.25 benchmarks/msound_ernie.py 0.25 --pose $k
done
# plane waves through the on-axis skull profile against the exact 1D solution
step msound_layer_test benchmarks/msound_layer_test.py
