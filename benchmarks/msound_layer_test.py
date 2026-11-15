"""Plane-wave check of mSOUND through the skull profile on the beam axis, against the exact 1D solution.

The profile is the ernie porosity along the beam axis (through the bowl apex, linear interpolation of the 1 mm
volume, as in the script), between 5 mm above and 5 mm below the bone; the medium is the script's linear maps.
A plane wave (amplitude 1 at the top plane) crosses it, at normal incidence and at angles up to 25 deg in the
brain values (the layers are flat, so the problem stays one-dimensional at every angle).

  exact   d/dz (1/rho dp/dz) + (k^2 - kx^2)/rho p = 0 with k = w/c + i alpha and kx = k_0 sin(theta), solved by
          transfer matrices on 1 um sub-layers (converged), radiation condition below; |p| at the bottom plane
  mSOUND  Forward3D_fund on an nx x 4 x Nz grid, source exp(i kx x) (periodic: nx dx = one wavelength in x), no
          lateral layer, with and without the MMDM correction; dz = 0.5 ... 0.05 mm at normal incidence, 0.25 and
          0.1 mm at the oblique angles

    python benchmarks/msound_layer_test.py     -> benchmarks/results/msound_layer_test.json
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.io import loadmat

import warp_ernie as WE
from config import BENCH, MSOUND_PATH, RESULTS, TMP, standin

FREQ = WE.FREQ
W = 2 * math.pi * FREQ
DB_PER_NP = 20 / math.log(10)
DZS = (0.5, 0.35, 0.25, 0.2, 0.15, 0.1, 0.05)
ANGLES = (5.0, 10.0, 15.0, 20.0, 25.0)
DZ_OBLIQUE = (0.25, 0.1)


def profile():
    """Porosity along the beam axis: function of depth below the top plane [mm], and the depth range."""
    poro = loadmat(standin() / "poro.mat")["poro"]
    setup = json.loads((standin() / "setup.json").read_text())
    ax = [np.arange(1, n + 1, dtype=float) - n // 2 for n in poro.shape]
    f = RegularGridInterpolator(ax, poro, method="linear")
    apex = np.array(setup["apex_vol_mm"])
    z = np.arange(ax[2][0], ax[2][-1], 0.01)
    p = np.clip(f(np.stack([np.full_like(z, apex[0]), np.full_like(z, apex[1]), z], -1)), 0, 1)
    bone = np.flatnonzero(p < 0.999)
    z_top, z_bot = z[bone[-1]] + 5.0, z[bone[0]] - 5.0  # the beam travels towards -z
    return (lambda d: np.clip(f(np.stack([np.full_like(d, apex[0]), np.full_like(d, apex[1]), z_top - d], -1)), 0, 1)), \
        z_top - z_bot


def medium(P):
    c = WE.C[0] * P + WE.C[1] * (1 - P)
    rho = WE.RHO[0] * P + WE.RHO[1] * (1 - P)
    alpha = (WE.ALPHA[0] * P + WE.ALPHA[1] * (1 - P)) * (FREQ / 1e6) ** 1.1 * 100 / DB_PER_NP  # Np/m
    return c, rho, alpha


def exact(prof, L, kx=0.0, h=1e-3):
    """|p| at depth L for unit incident amplitude at depth 0 (transfer matrices of (p, v_z) across sub-layers);
    kx [1/m] is the conserved lateral wavenumber."""
    d = (np.arange(int(round(L / h))) + 0.5) * h
    c, rho, alpha = medium(prof(d))
    k = np.sqrt((W / c + 1j * alpha) ** 2 - kx**2 + 0j)
    Z = rho * W / k  # plane-wave impedance p / v
    kh = k * h * 1e-3
    M = np.eye(2, dtype=complex)  # (p, v)(top) = M (p, v)(bottom)
    for kk, zz, ch, sh in zip(k, Z, np.cos(kh), np.sin(kh)):
        M = M @ np.array([[ch, -1j * zz * sh], [-1j * sh / zz, ch]])
    # bottom: outgoing wave only, p = T, v = T / Z_b; top: p = 1 + R, v = (1 - R) / Z_t
    Zt, Zb = Z[0], Z[-1]
    a = M @ np.array([1.0, 1.0 / Zb])  # (p, v) at the top per unit T
    T = 2.0 / (a[0] + Zt * a[1])
    return float(abs(T))


def kx_grid(theta, dz):
    """Periodic grid for the angle: nx dx = one lateral wavelength (nx >= 4); returns nx and the realised kx [1/m]."""
    if theta == 0:
        return 4, 0.0
    nx = max(4, int(round(WE.C[0] / FREQ / math.sin(math.radians(theta)) / (dz * 1e-3))))
    return nx, 2 * math.pi / (nx * dz * 1e-3)


def run_msound(prof, L, dz, corr, theta=0.0):
    n = int(round(L / dz))
    nx, kx = kx_grid(theta, dz)
    P = prof(np.arange(n + 1) * dz).astype(np.float32)
    with tempfile.TemporaryDirectory(dir=TMP) as td:
        fin, fout = os.path.join(td, "in.h5"), os.path.join(td, "out.h5")
        with h5py.File(fin, "w") as h:
            h["poro"] = P
            for k, v in dict(dx=dz * 1e-3, freq=FREQ, c=WE.C, rho=WE.RHO,
                             ca=np.array(WE.ALPHA) * (FREQ / 1e6) ** 1.1 / (FREQ / 1e6) ** 2, cb=2.0,
                             correction=float(corr), nx=nx, kx=kx).items():
                h[k] = np.atleast_1d(np.asarray(v, float))
        cmd = f"addpath('{MSOUND_PATH}'); addpath('{BENCH / 'matlab'}'); msound_layer('{fin}', '{fout}')"
        subprocess.run([shutil.which("matlab") or "matlab", "-batch", cmd], check=True, capture_output=True)
        with h5py.File(fout, "r") as h:
            return float(np.array(h["p_end"]).ravel()[0]), kx


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    prof, L = profile()
    ex = exact(prof, L)
    ex2 = exact(prof, L, h=0.5e-3)
    pmin = float(prof(np.linspace(0, L, 3001)).min())
    print(f"profile: {L:.1f} mm, min porosity {pmin:.3f}; exact |p| at the bottom {ex:.5f} (h 0.5 um: {ex2:.5f})")
    out = dict(depth_mm=L, min_porosity=pmin, exact=ex, exact_h05um=ex2, normal={}, oblique=[])
    for corr in (True, False):
        key = "correction" if corr else "no_correction"
        out["normal"][key] = {}
        for dz in DZS:
            v, _ = run_msound(prof, L, dz, corr)
            out["normal"][key][f"{dz:g}"] = v / ex
            print(f"mSOUND {key:13s} dz {dz:4.2f} mm: |p| {v:.5f}  ratio to exact {v / ex:.4f}", flush=True)
    for theta in ANGLES:
        for dz in DZ_OBLIQUE:
            r = dict(theta_nominal=theta, dz=dz)
            for corr in (True, False):
                v, kx = run_msound(prof, L, dz, corr, theta)
                e = exact(prof, L, kx)
                r.update(theta=math.degrees(math.asin(kx * WE.C[0] / W)), exact=e)
                r["correction" if corr else "no_correction"] = v / e
            out["oblique"].append(r)
            print(f"theta {r['theta']:5.2f} deg dz {dz:4.2f}: exact {r['exact']:.4f}  mSOUND / exact "
                  f"{r['correction']:.4f} (correction) {r['no_correction']:.4f} (no correction)", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "msound_layer_test.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
