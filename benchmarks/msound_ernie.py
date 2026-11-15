"""mSOUND (frequency-specific mixed-domain method, FSMDM) on the grid and medium of the corrected k-Wave script.

mSOUND marches a single-frequency field plane by plane along one axis (one-way, with optional reflections).
The bowl itself therefore cannot be placed in the grid: the march starts from a source plane in front of it.

  source plane  the exact free field of the bowl (exact_ernie.py: the free-space Green's function integrated over
                the cap, in the coupling medium) on the grid plane z_s, the last grid plane >= 2 mm in front of the
                bowl rim.  The head lies wholly below this plane (its highest tissue is ~9 mm lower), and all of the
                bowl lies above it, so this plane holds the complete forward-going field: an exact source.
  march         from z_s towards -z (the beam direction) to the bottom of the grid, on the script's x/y/z grid
                (same crop, same porosity interpolation as k-Wave and FUSWarp: warp_ernie.script_grid).
  medium        the script's linear maps of sound speed, density and absorption.  Absorption is a power law with
                y = 2 and the k-Wave coefficient rescaled to y = 2 (same absorption at 650 kHz, no dispersion),
                exactly as in the corrected k-Wave runs.
  water run     the same march through homogeneous brain values (the calibration of every run).

mSOUND uses the exp(+i w t) convention, so the exact field (exp(-i w t)) is conjugated.  The toolbox itself (GPL-3)
is not part of this repository: scripts/download_msound.sh fetches it into ext/mSOUND (or set MSOUND_PATH).

    python benchmarks/msound_ernie.py 0.25 [--reflect 0] [--no-correction] [--tag name] [--pose local]
    -> work/out_ernie_msound/msound_<tag>.npz  (p_rms, p_rms_water, axes [mm] for z <= z_s, apex, times)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
import time

import h5py
import numpy as np

import exact_ernie as EX
import warp_ernie as WE
from config import BENCH, MSOUND_OUT as OUTD, MSOUND_PATH, TMP

FREQ = WE.FREQ
Y_POW = 2.0
RIM_DEPTH = WE.ROC - math.sqrt(WE.ROC**2 - (WE.AP / 2) ** 2)  # 6.04 mm


def source_plane(axes, apex, z_s):
    """Exact free field of the bowl on the grid plane z = z_s (complex, exp(-i w t)), on the x/y grid."""
    X, Y = np.meshgrid(axes[0] - apex[0], axes[1] - apex[1], indexing="ij")
    R = np.hypot(X, Y)
    rho, inv = np.unique(np.round(R, 9), return_inverse=True)
    rz = np.stack([rho, np.full_like(rho, z_s)], -1)
    p = EX.exact(rz, h=0.1, z_apex=apex[2])
    return p[inv].reshape(R.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dx", type=float)
    ap.add_argument("--reflect", type=int, default=0, help="mSOUND reflection_order")
    ap.add_argument("--no-correction", action="store_true", help="plain FSMDM (without the MMDM correction)")
    ap.add_argument("--no-water", action="store_true")
    ap.add_argument("--pose", choices=("local", "glob"), default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    corr = not a.no_correction
    tag = a.tag or (f"{a.pose}_" if a.pose else "") + f"dx{a.dx:g}" + ("" if a.reflect == 0 else f"_r{a.reflect}") + \
        ("" if corr else "_nocorr")
    t0 = time.time()
    axes, apex, P = WE.script_grid(a.dx, a.pose)
    chk = WE.check_against_kwave(a.dx, axes, P, a.pose)
    zs = axes[2]
    k_s = int(np.flatnonzero(zs <= apex[2] - RIM_DEPTH - EX.RIM_GAP + 1e-9)[-1])
    z_s = float(zs[k_s])
    if (P[:, :, k_s:] < 0.999).any():
        raise SystemExit(f"tissue above the source plane z = {z_s} mm")
    t1 = time.time()
    src = source_plane(axes, apex, z_s)
    t_src = time.time() - t1
    print(f"mSOUND {tag}: apex {apex} mm, source plane z = {z_s:.2f} mm (index {k_s}), "
          f"{len(zs[:k_s + 1])} planes, exact source {t_src:.1f} s", flush=True)
    poro = np.ascontiguousarray(P[:, :, k_s::-1])  # march order: z_s, z_s - dx, ..., zs[0]
    OUTD.mkdir(parents=True, exist_ok=True)
    tmp_root = TMP
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        fin, fout = os.path.join(td, "in.h5"), os.path.join(td, "out.mat")
        src = np.conj(src)  # mSOUND: exp(+i w t)
        with h5py.File(fin, "w") as h:  # plain HDF5 (MATLAB h5read reverses the axis order, hence .T)
            h["poro"] = poro.astype(np.float32).T
            h["src_re"], h["src_im"] = src.real.T, src.imag.T
            for k, v in dict(dx=a.dx * 1e-3, freq=FREQ, c=WE.C, rho=WE.RHO,
                             ca=np.array(WE.ALPHA) * (FREQ / 1e6) ** 1.1 / (FREQ / 1e6) ** Y_POW, cb=Y_POW,
                             reflection_order=a.reflect, correction=float(corr),
                             run_water=float(not a.no_water)).items():
                h[k] = np.atleast_1d(np.asarray(v, float))
        t_setup = time.time() - t0
        cmd = (f"addpath('{MSOUND_PATH}'); addpath('{BENCH / 'matlab'}'); "
               f"msound_ernie('{fin}', '{fout}')")
        print("matlab -batch", cmd, flush=True)
        subprocess.run([shutil.which("matlab") or "matlab", "-batch", cmd], check=True)
        with h5py.File(fout, "r") as h:
            p = np.array(h["p_head"]).T
            t_head = float(np.array(h["t_head"]).ravel()[0])
            pw = np.array(h["p_water"]).T if not a.no_water else None
            t_water = float(np.array(h["t_water"]).ravel()[0]) if not a.no_water else float("nan")
    p = np.ascontiguousarray(p[:, :, ::-1])  # back to increasing z: zs[0] .. z_s
    out = dict(p_rms=p, xs=axes[0], ys=axes[1], zs=zs[: k_s + 1], apex=apex, t_head=t_head, t_water=t_water,
               t_source=t_src, t_setup=t_setup, dx=a.dx, z_source=z_s, reflection_order=a.reflect,
               correction=corr, check=json.dumps(chk))
    if pw is not None:
        out["p_rms_water"] = np.ascontiguousarray(pw[:, :, ::-1])
    np.savez(OUTD / f"msound_{tag}.npz", **out)
    msg = f"; head/water peak {p.max() / out['p_rms_water'].max():.3f}" if pw is not None else ""
    print(f"saved {OUTD / f'msound_{tag}.npz'}: head {t_head:.1f} s, water {t_water:.1f} s{msg}")


if __name__ == "__main__":
    main()
