"""BabelViscoFDTD (the FDTD solver of BabelBrain) on the grid, medium and source plane of the comparison.

BabelViscoFDTD solves the viscoelastic equations (velocity-stress, 4th-order staggered grid in space, 2nd order in
time, one relaxation mechanism for the absorption).  BabelBrain drives it from a plane: the Rayleigh field of the
transducer on one grid plane in front of the skin, applied as a particle-velocity source.  Here:

  source plane  the exact free field of the bowl (exact_ernie.py) on the plane of Vz next to the grid plane z_s, the
                last grid plane >= 2 mm in front of the bowl rim (as for mSOUND: all tissue lies below it, the whole
                bowl above it).  A velocity source adds a force on that plane, whose forward wave has the pressure of
                the drive (times a constant), so driving it with the exact pressure reproduces the exact field.
  domain        the script's x/y/z grid from z_s down (warp_ernie.script_grid, as for k-Wave, FUSWarp and mSOUND),
                padded with 12 PML cells on every side and 2 cells between the PML and the source plane; z is flipped
                so the beam runs along +z, as in BabelBrain.
  medium        fluid (shear speed 0, as in the script); the script's linear maps of sound speed and density and its
                absorption at 650 kHz [Np/m] (as for FUSWarp), with porosity quantised to steps of 0.001 (material
                labels; at most 1 m/s of sound speed).
  water run     the same domain and time step with brain values everywhere (the calibration of every run).

The solver runs in its own Python environment (BABEL_PYTHON, with BabelViscoFDTD and CuPy; see babel_run.py).

    python benchmarks/babel_ernie.py 0.25 [--pose local] [--tag name]
    -> work/out_ernie_babel/babel_<tag>.npz  (p_rms, p_rms_water, axes [mm] for z <= z_s, apex, times)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

import exact_ernie as EX
import warp_ernie as WE
from config import BABEL_OUT as OUTD, BABEL_PYTHON, BENCH, TMP
from msound_ernie import RIM_DEPTH, source_plane

FREQ = WE.FREQ
NPML, GAP = 12, 2
ALPHA_CFL = 0.5  # BabelBrain's RunCases value
RAMP, SETTLE, LOCK = 4, 4, 4  # cycles: BabelBrain's ramp; settling and RMS window as for FUSWarp
NLAB = 1000  # porosity steps


def media(P):
    """Material labels (porosity quantised to 1/NLAB) and the property table [rho, cL, cS, aL, aS]."""
    lab = np.round((1.0 - P) * NLAB).astype(np.uint16)
    p = 1.0 - np.arange(int(lab.max()) + 1) / NLAB
    c = WE.C[0] * p + WE.C[1] * (1 - p)
    rho = WE.RHO[0] * p + WE.RHO[1] * (1 - p)
    a = (WE.ALPHA[0] * p + WE.ALPHA[1] * (1 - p)) * (FREQ / 1e6) ** 1.1 * 100 / WE.DB_PER_NP
    z = np.zeros_like(p)
    return lab, np.stack([rho, c, z, a, z], -1)


def run_babel(inp, label):
    TMP.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TMP) as td:
        fin, fout = os.path.join(td, "in.npz"), os.path.join(td, "out.npz")
        np.savez(fin, **inp)
        env = dict(os.environ)
        subprocess.run([BABEL_PYTHON, str(BENCH / "babel_run.py"), fin, fout], check=True, env=env)
        r = dict(np.load(fout))
    print(f"  [{label}] {r['p_rms'].shape} nt {int(r['nt'])} ({int(r['ppp'])} steps/period) "
          f"call {float(r['t_call']):.1f} s (kernel {float(r['t_kernel']):.1f} s)", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dx", type=float, nargs="?")
    ap.add_argument("--pose", choices=("local", "glob"), default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-water", action="store_true")
    a = ap.parse_args()
    tag = a.tag or (f"{a.pose}_" if a.pose else "") + f"dx{a.dx:g}"
    t0 = time.time()
    axes, apex, P = WE.script_grid(a.dx, a.pose)
    chk = WE.check_against_kwave(a.dx, axes, P, a.pose)
    zs = axes[2]
    k_s = int(np.flatnonzero(zs <= apex[2] - RIM_DEPTH - EX.RIM_GAP + 1e-9)[-1])
    z_s = float(zs[k_s])
    if (P[:, :, k_s:] < 0.999).any():
        raise SystemExit(f"tissue above the source plane z = {z_s} mm")
    # Vz of the source plane sits half a cell beyond the pressure plane z_s, in the beam direction (-z here)
    t1 = time.time()
    src = source_plane(axes, apex, z_s - a.dx / 2)
    t_src = time.time() - t1
    nx, ny = len(axes[0]), len(axes[1])
    lab_g, props = media(P[:, :, : k_s + 1])
    top = NPML + GAP
    shape = (nx + 2 * NPML, ny + 2 * NPML, top + k_s + 1 + NPML)
    lab = np.zeros(shape, np.uint16)
    lab[NPML:NPML + nx, NPML:NPML + ny, top:top + k_s + 1] = lab_g[:, :, ::-1]  # beam along +z
    srcp = np.zeros(shape[:2], np.complex64)
    srcp[NPML:NPML + nx, NPML:NPML + ny] = src  # babel_run drives |P| cos(w t - arg P) = Re(P exp(-i w t))
    diag = float(np.linalg.norm(np.array(shape) * a.dx * 1e-3))
    t_end = 1.15 * diag / WE.C[0] + (RAMP + SETTLE + LOCK) / FREQ
    t_setup = time.time() - t0
    print(f"BabelViscoFDTD {tag}: apex {apex} mm, source plane z = {z_s:.2f} mm, domain {shape} "
          f"({math.prod(shape) / 1e6:.1f} M cells), {props.shape[0]} materials, exact source {t_src:.1f} s",
          flush=True)
    base = dict(src=srcp, k_src=top, dx=a.dx * 1e-3, freq=FREQ, t_end=t_end, ramp=RAMP, lock=LOCK, npml=NPML,
                alpha_cfl=ALPHA_CFL, gpu=os.environ.get("BABEL_GPU", ""))
    head = run_babel(dict(base, labels=lab, props=props), "head")

    def crop(p):
        return np.ascontiguousarray(p[NPML:NPML + nx, NPML:NPML + ny, top:top + k_s + 1][:, :, ::-1])

    out = dict(p_rms=crop(head["p_rms"]), xs=axes[0], ys=axes[1], zs=zs[: k_s + 1], apex=apex,
               t_head=float(head["t_call"]), t_head_kernel=float(head["t_kernel"]), nt=int(head["nt"]),
               dt=float(head["dt"]), cells_sim=math.prod(shape), shape_sim=np.array(shape), t_source=t_src,
               t_setup=t_setup, dx=a.dx, z_source=z_s, n_materials=props.shape[0], check=json.dumps(chk))
    if not a.no_water:
        water = run_babel(dict(base, labels=np.zeros_like(lab), props=props[:1], dt=float(head["dt"])), "water")
        out.update(p_rms_water=crop(water["p_rms"]), t_water=float(water["t_call"]),
                   t_water_kernel=float(water["t_kernel"]))
    OUTD.mkdir(parents=True, exist_ok=True)
    np.savez(OUTD / f"babel_{tag}.npz", **out)
    msg = f"; head/water peak {out['p_rms'].max() / out['p_rms_water'].max():.3f}" if not a.no_water else ""
    print(f"saved {OUTD / f'babel_{tag}.npz'}{msg}")


if __name__ == "__main__":
    sys.exit(main())
