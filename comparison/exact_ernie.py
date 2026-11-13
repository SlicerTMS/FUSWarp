"""Exact free field of the script's bowl in its coupling medium (homogeneous brain values), for each solver grid.

Both solvers drive the bowl as a surface of uniform monopole (mass) source strength: k-Wave's additive pressure source
on the makeBowl voxels and LIFUWarp's surface-sampled source term.  In a homogeneous medium the exact field of such a
surface is the free-space Green's function integrated over the cap (no baffle, no approximation):

    p(r) = A * sum_s dS_s exp(i k |r - r_s|) / |r - r_s|,     k = w / c + i alpha     (alpha at 650 kHz, Np/m)

with the nominal cap (R = 80 mm, 61 mm aperture).  The field is axisymmetric, so it is evaluated at the grid's own
(rho, z) values in the y-z plane through the apex (rho = j dx; the apex is snapped to a grid point as in the script,
e.g. (0.35, 0.35, 58.10) mm at 0.35 mm), points >= 2 mm in front of the
bowl rim.  Cap quadrature: lifuwarp.ct_head.bowl_points at h = 0.1 mm (checked against 0.2 mm).

    python comparison/exact_ernie.py 0.35 0.25 0.2      -> work/out_ernie_exact/exact_dx<dx>.npz  (rho, z [mm], p up to A)
    python comparison/exact_ernie.py                    (quadrature check only)
"""
from __future__ import annotations

import math
import sys
from multiprocessing import Pool

import numpy as np

from config import EXACT_OUT as OUTD
from lifuwarp.ct_head import bowl_points

FREQ, C0 = 650e3, 1546.3
ALPHA = 0.5909 * (FREQ / 1e6) ** 1.1 * 100 / (20 / math.log(10))  # Np/m
K = 2 * math.pi * FREQ / C0 * 1e-3 + 1j * ALPHA * 1e-3  # per mm
ROC, AP = 80.0, 61.0
Z_APEX = 58.0
RIM_GAP = 2.0
_S = {}


def _init(h, z_apex):
    pts, area = bowl_points(ROC, AP, h)
    pts = pts * np.array([1.0, 1.0, -1.0]) + np.array([0.0, 0.0, z_apex])  # faces -z
    _S["p"], _S["a"] = pts, area


def _field(chunk):
    p, a = _S["p"], _S["a"]
    out = np.empty(len(chunk), complex)
    for i, (rho, z) in enumerate(chunk):
        d = np.sqrt((p[:, 0] - rho) ** 2 + p[:, 1] ** 2 + (p[:, 2] - z) ** 2)
        out[i] = np.sum(a * np.exp(1j * K * d) / d)
    return out


def exact(rz, h=0.1, nproc=16, z_apex=Z_APEX):
    chunks = np.array_split(rz, max(1, len(rz) // 200))
    with Pool(nproc, initializer=_init, initargs=(h, z_apex)) as pool:
        return np.concatenate(pool.map(_field, chunks))


def grid_rz(dx):
    import warp_ernie as we  # same axes as the script / LIFUWarp

    poro_shape = (128, 128, 128)
    ax = [np.arange(1, n + 1, dtype=float) - n // 2 for n in poro_shape]
    zs = we.colon(ax[2][0], ax[2][-1], dx)
    ys = we.colon(ax[1][0], ax[1][-1], dx)
    j_apex = int(we.mround((0.5 - ys[0]) / dx))
    nrho = min(j_apex, len(ys) - 1 - j_apex) + 1
    half = we.mround(AP / dx) // 2 + we.mround(20 / dx)
    rho = dx * np.arange(min(nrho, half + 1))
    z_apex = zs[int(we.mround((Z_APEX - zs[0]) / dx))]
    z = zs[zs <= z_apex - (ROC - math.sqrt(ROC**2 - (AP / 2) ** 2)) - RIM_GAP]
    return rho, z, z_apex


def main():
    OUTD.mkdir(parents=True, exist_ok=True)
    for dx in map(float, sys.argv[1:]):
        rho, z, z_apex = grid_rz(dx)
        R, Zz = np.meshgrid(rho, z, indexing="ij")
        rz = np.stack([R.ravel(), Zz.ravel()], -1)
        p = exact(rz, z_apex=z_apex).reshape(R.shape)
        np.savez(OUTD / f"exact_dx{dx:g}.npz", rho=rho, z=z, p=p, z_apex=z_apex)
        print(f"dx {dx}: {R.size} points, peak |p| at rho {R.ravel()[np.argmax(abs(p))]:.2f} z "
              f"{Zz.ravel()[np.argmax(abs(p))]:.2f} mm", flush=True)
    if "--check" in sys.argv[0:1] or len(sys.argv) == 1:
        rz = np.array([[0.0, z0] for z0 in np.arange(-60, 50, 2.0)] + [[r, -22.0] for r in np.arange(0, 20, 0.5)])
        a, b = exact(rz, 0.1), exact(rz, 0.2)
        print("quadrature check h 0.2 vs 0.1 mm: max rel diff", float(np.max(abs(a - b)) / np.max(abs(a))))


if __name__ == "__main__":
    main()
