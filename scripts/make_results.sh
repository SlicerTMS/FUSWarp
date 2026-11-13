#!/bin/bash
# Summaries, figures and the report from the runs: results/ernie_summary.json, results/pose/summary.json,
# results/figures/*.png, results/kwave_vs_lifuwarp_report.pdf
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
"$PY" comparison/analyze_ernie.py
"$PY" comparison/pose_ernie.py analyze
"$PY" comparison/fig_ernie.py
"$PY" comparison/fig_pose.py
"$PY" report/build_report.py
