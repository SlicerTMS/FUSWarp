#!/bin/bash
# Python side of the comparison: ernie input, exact free field, LIFUWarp runs, pose optimisation.
# Run the LIFUWarp runs one at a time with the GPU to itself (their run times are part of the comparison).
#   PYTHON=python scripts/run_lifuwarp.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
mkdir -p work/logs
step() { local log=$1; shift; echo "=== $log $(date)"; "$PY" "$@" > "work/logs/$log.txt" 2>&1; }
step setup     comparison/ernie_setup.py
step exact     comparison/exact_ernie.py 0.35 0.25 0.2
for dx in 0.35 0.25 0.2; do
    step warp_dx$dx comparison/warp_ernie.py $dx
done
# pose optimisation: extended head volume, reciprocal run, search, head re-sliced at the optimised poses
step pose      comparison/pose_ernie.py volume recip optimise frame unbounded
echo "done; next: scripts/run_kwave.sh (MATLAB), scripts/run_pose_checks.sh, scripts/make_results.sh"
