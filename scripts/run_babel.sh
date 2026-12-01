#!/bin/bash
# BabelViscoFDTD runs of the comparison (after scripts/run_fuswarp.sh has made work/standin_ernie*/ and the pose frames).
# BabelViscoFDTD (BabelBrain's solver, BSD-3) is not part of this repository: install it with CuPy in its own
# environment and point BABEL_PYTHON at that Python, e.g.
#   python -m venv babel && babel/bin/pip install BabelViscoFDTD cupy-cuda12x setuptools
#   BABEL_PYTHON=$PWD/babel/bin/python scripts/run_babel.sh
# CuPy compiles the kernels at run time and needs the CUDA headers (CUDA_PATH; or pip install nvidia-cuda-runtime-cu12
# and point CUDA_PATH at a folder whose include/ is its headers).  Run one job at a time on the GPU (the run times are
# part of the comparison).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
: "${BABEL_PYTHON:?set BABEL_PYTHON to a Python with BabelViscoFDTD and CuPy}"
mkdir -p work/logs
step() { local log=$1; shift; echo "=== $log $(date)"; "$@" > "work/logs/$log.txt" 2>&1; }
# speed and absorption in homogeneous brain and bone
step babel_check "$BABEL_PYTHON" benchmarks/babel_check.py
# the comparison grids
for dx in 0.35 0.25 0.2; do
    step babel_dx$dx "$PY" benchmarks/babel_ernie.py $dx
done
# the optimised poses of pose_ernie.py
for k in local glob; do
    step babel_${k}_dx0.25 "$PY" benchmarks/babel_ernie.py 0.25 --pose $k
done
