#!/bin/bash
# Python side of the comparison: ernie input, exact free field, FUSWarp runs, pose optimisation.
# Run the FUSWarp runs one at a time with the GPU to itself (their run times are part of the comparison).
#   PYTHON=python scripts/run_fuswarp.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
mkdir -p work/logs
step() { local log=$1; shift; echo "=== $log $(date)"; "$PY" "$@" > "work/logs/$log.txt" 2>&1; }
step setup     benchmarks/ernie_setup.py
step exact     benchmarks/exact_ernie.py 0.35 0.25 0.2
for dx in 0.35 0.25 0.2; do
    step warp_dx$dx benchmarks/warp_ernie.py $dx
done
# pose optimisation: extended head volume, reciprocal run, search, head re-sliced at the optimised poses
step pose      benchmarks/pose_ernie.py volume recip optimise frame unbounded
echo "done; next: scripts/run_kwave.sh (MATLAB), scripts/run_pose_checks.sh, scripts/run_msound.sh, scripts/make_results.sh"
