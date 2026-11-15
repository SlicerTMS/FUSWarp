#!/bin/bash
# Summaries, figures and the report from the runs: benchmarks/results/ernie_summary.json, benchmarks/results/pose/summary.json,
# benchmarks/results/figures/*.png, benchmarks/results/kwave_vs_fuswarp_report.pdf
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
"$PY" benchmarks/analyze_ernie.py
"$PY" benchmarks/pose_ernie.py analyze
"$PY" benchmarks/fig_ernie.py
"$PY" benchmarks/fig_pose.py
"$PY" benchmarks/report/build_report.py
