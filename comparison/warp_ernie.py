"""LIFUWarp on exactly the grid, medium and bowl of the corrected k-Wave MATLAB script with the ernie input.

The grid, the porosity interpolation, the bowl apex (snapped to the grid like TD_position) and the x/y crop
(bowl +- 20 mm) are reproduced from the script; for dx where a k-Wave run exists they are checked against its
p_rms.mat.  Medium: the script's linear maps; absorption at 650 kHz = the script's alpha (dB/(MHz^1.1 cm)) * 0.65^1.1
(LIFUWarp applies absorption at the drive frequency, so no power law and no dispersion term).  The bowl is the
nominal R = 80 mm, 61 mm aperture cap sampled on its surface (lifuwarp.ct_head.bowl_source), apex at the snapped
grid point, facing -z.  Head run + water run (homogeneous brain values) with the same time step, as in the script.

    python comparison/warp_ernie.py 0.25 [--cfl 0.45] [--settle 4] [--tag name]
    python comparison/warp_ernie.py 0.25 --pose local       (head re-sliced at an optimised pose, pose_ernie.py)
    -> work/out_ernie_warp/warp_<tag>.npz  (p_rms, p_rms_water [Pa per unit drive / sqrt 2], axes [mm], apex, times)
"""
from __future__ import annotations

import argparse
import json
import math
import time

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.io import loadmat

from lifuwarp.ct_head import bowl_source
from lifuwarp.fdtd_warp import Drive, WarpAcousticSolver
from lifuwarp.geometry import Grid, SourceGeometry

from config import WARP_OUT as OUTD, kwave_file, standin

FREQ = 650e3
ROC, AP = 80.0, 61.0
C = (1546.3, 3514.9)
RHO = (1046.0, 1908.0)
ALPHA = (0.5909, 4.7385)  # dB/(MHz^1.1 cm)
DB_PER_NP = 20.0 / math.log(10.0)
NPML = 10
RAMP, LOCKIN = 2.0, 4.0


def mround(v):
    return np.floor(np.asarray(v) + 0.5).astype(int)


def colon(a, b, h):
    return a + h * np.arange(int(math.floor((b - a) / h + 1e-9)) + 1)


def script_grid(dx, pose=None):
    """Cropped axes [mm], apex [mm] and porosity on the script's grid with spacing dx (mm)."""
    poro = loadmat(standin(pose) / "poro.mat")["poro"]
    setup = json.loads((standin(pose) / "setup.json").read_text())
    ax = [np.arange(1, n + 1, dtype=float) - n // 2 for n in poro.shape]
    full = [colon(a[0], a[-1], dx) for a in ax]
    apex = np.array(setup["apex_vol_mm"])
    td = mround((apex - np.array([f[0] for f in full])) / dx)  # 0-based TD_position
    half = mround(AP / dx) // 2  # makeBowl diameter apDiamgrid + 1 points
    pad = mround(20 / dx)
    sl = []
    for d in range(2):
        sl.append(slice(max(td[d] - half - pad, 0), min(td[d] + half + pad, len(full[d]) - 1) + 1))
    sl.append(slice(0, len(full[2])))
    axes = [full[d][sl[d]] for d in range(3)]
    apex_g = np.array([full[d][td[d]] for d in range(3)])
    f = RegularGridInterpolator(ax, poro, method="linear")
    P = np.empty([len(a) for a in axes], np.float32)
    X, Y = np.meshgrid(axes[0], axes[1], indexing="ij")
    for k, zk in enumerate(axes[2]):
        P[:, :, k] = f(np.stack([X.ravel(), Y.ravel(), np.full(X.size, zk)], -1)).reshape(X.shape)
    return axes, apex_g, np.clip(P, 0, 1)


def check_against_kwave(dx, axes, P, pose=None):
    """If the k-Wave run on this grid exists, check that the axes and the interpolated porosity are identical."""
    tag = f"ernie_dx{dx:g}" if pose in (None, "script") else f"ernie_{pose}_dx{dx:g}"
    f = kwave_file(tag)
    if not f.exists():
        return None
    with h5py.File(f, "r") as h:
        kx, ky, kz = (np.array(h[k]).ravel() for k in ("xs", "ys", "zs"))
        kp = np.array(h["poro_int"]).T
    same = all(len(a) == len(b) and np.allclose(a, b) for a, b in zip(axes, (kx, ky, kz)))
    dp = float(np.abs(kp - P).max()) if same else float("nan")
    print(f"grid check vs k-Wave {tag}: axes equal {same}, max |poro diff| {dp:.2e}")
    if not same or dp > 1e-5:
        raise SystemExit("grid differs from the k-Wave run")
    return dict(tag=tag, max_poro_diff=dp)


def source(dx, apex_mm):
    s = bowl_source(ROC * 1e-3, AP * 1e-3, dx * 1e-3)
    flip = np.array([1.0, -1.0, -1.0])  # 180 deg about x: the bowl faces -z
    return SourceGeometry(points=s.points * flip + apex_mm * 1e-3, weights=s.weights, element_index=s.element_index,
                          areas=s.areas, normals=s.normals * flip, centers=apex_mm[None] * 1e-3)


def run(grid, c, rho, alpha, src, cfl, settle, label, dt=None):
    g = grid
    t_end = 1.15 * float(np.linalg.norm(g.extent)) / float(np.min(c)) + (RAMP + settle + LOCKIN) / FREQ
    t0 = time.time()
    s = WarpAcousticSolver(g, c, rho, alpha, sources=src, freq=FREQ, cfl=cfl, dt=dt, t_end=t_end, npml=NPML)
    r = s.simulate(Drive(delays=np.zeros(1), amplitudes=np.ones(1), ramp_cycles=RAMP), record_pmax=False,
                   record_field_amplitude=True, window=s.default_window(LOCKIN))
    t = time.time() - t0
    print(f"  [{label}] grid {g.shape} ({math.prod(g.shape) / 1e6:.1f} M cells) nt={s.nt} "
          f"({1 / (FREQ * s.dt):.1f} steps/period) {t:.1f} s", flush=True)
    return (np.abs(r.field_amplitude) / math.sqrt(2)).astype(np.float32), t, s.nt, s.dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dx", type=float)
    ap.add_argument("--cfl", type=float, default=0.45)
    ap.add_argument("--settle", type=float, default=4.0)
    ap.add_argument("--pose", choices=("local", "glob"), default=None, help="optimised pose (pose_ernie.py)")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    tag = a.tag or (f"{a.pose}_" if a.pose else "") + f"dx{a.dx:g}" + ("" if a.cfl == 0.45 else f"_cfl{a.cfl:g}") + \
        ("" if a.settle == 4.0 else f"_settle{a.settle:g}")
    t0 = time.time()
    axes, apex, P = script_grid(a.dx, a.pose)
    chk = check_against_kwave(a.dx, axes, P, a.pose)
    t_setup = time.time() - t0
    grid = Grid(tuple(len(x) for x in axes), a.dx * 1e-3, np.array([x[0] for x in axes]) * 1e-3)
    c = C[0] * P + C[1] * (1 - P)
    rho = RHO[0] * P + RHO[1] * (1 - P)
    alpha = (ALPHA[0] * P + ALPHA[1] * (1 - P)) * (FREQ / 1e6) ** 1.1 * 100 / DB_PER_NP  # Np/m at 650 kHz
    src = source(a.dx, apex)
    print(f"Warp {tag}: apex {apex} mm, {len(src.points)} source points")
    p, t_h, nt, dt = run(grid, c, rho, alpha, src, a.cfl, a.settle, "head")
    alpha_w = ALPHA[0] * (FREQ / 1e6) ** 1.1 * 100 / DB_PER_NP
    pw, t_w, _, _ = run(grid, np.full(grid.shape, C[0], np.float32), np.full(grid.shape, RHO[0], np.float32),
                        np.full(grid.shape, alpha_w, np.float32), src, a.cfl, a.settle, "water", dt=dt)  # same dt as the head
    OUTD.mkdir(parents=True, exist_ok=True)
    np.savez(OUTD / f"warp_{tag}.npz", p_rms=p, p_rms_water=pw, xs=axes[0], ys=axes[1], zs=axes[2], apex=apex,
             t_head=t_h, t_water=t_w, t_setup=t_setup, nt=nt, dt=dt, cfl=a.cfl, settle=a.settle, dx=a.dx,
             check=json.dumps(chk))
    print(f"saved {OUTD / f'warp_{tag}.npz'}; head/water peak {p.max() / pw.max():.3f}")


if __name__ == "__main__":
    main()
