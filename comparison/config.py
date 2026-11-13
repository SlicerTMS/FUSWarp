"""Paths shared by the comparison scripts.  Override with environment variables:

    ERNIE_M2M   SimNIBS head model of ernie (charm output)         default: data/m2m_ernie
    KWL_WORK    large intermediate outputs (not kept in git)       default: work/
    KWAVE_OUT   folder holding the MATLAB script's outputs          default: matlab/
                (the script writes out_Connectome1007_<tag>/p_rms.mat next to itself)
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M2M = Path(os.environ.get("ERNIE_M2M", ROOT / "data" / "m2m_ernie"))
WORK = Path(os.environ.get("KWL_WORK", ROOT / "work"))
KWAVE_OUT = Path(os.environ.get("KWAVE_OUT", ROOT / "matlab"))
RESULTS = ROOT / "results"  # small results kept in git: summaries and figures
FIGS = RESULTS / "figures"

STANDIN = WORK / "standin_ernie"  # ernie porosity volume in the beam frame of the initial placement (ernie_setup.py)
WARP_OUT = WORK / "out_ernie_warp"  # LIFUWarp runs (warp_ernie.py)
EXACT_OUT = WORK / "out_ernie_exact"  # exact free field (exact_ernie.py)
POSE_OUT = WORK / "out_ernie_pose"  # pose optimisation (pose_ernie.py)
SUMMARY = RESULTS / "ernie_summary.json"  # analyze_ernie.py
POSE_RESULTS = RESULTS / "pose"  # pose.json, summary.json, unbounded.json (pose_ernie.py)


def standin(key: str | None = None) -> Path:
    """Porosity volume + setup.json for the initial placement (key None) or an optimised pose ('local', 'glob')."""
    return WORK / ("standin_ernie" if key in (None, "script") else f"standin_ernie_{key}")


def kwave_file(tag: str) -> Path:
    """p_rms.mat (MATLAB v7.3 / HDF5) written by the corrected k-Wave script for cfg.tag = tag."""
    return KWAVE_OUT / f"out_Connectome1007_{tag}" / "p_rms.mat"
