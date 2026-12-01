"""Run BabelViscoFDTD (the solver of BabelBrain) on an input prepared by babel_ernie.py.

Runs in a Python environment that has BabelViscoFDTD and CuPy (it needs nothing else from this repository):

    $BABEL_PYTHON benchmarks/babel_run.py in.npz out.npz

Input (npz): labels (uint16, x/y/z with the beam along +z), props (n x 5: density, compressional speed, shear speed,
compressional and shear absorption [Np/m] at the drive frequency), src (complex exact field on the source plane, the
plane of Vz at index k_src), k_src, dx [m], freq, t_end [s], ramp, lock (cycles), npml, alpha_cfl, water (0/1).
The solver settings follow BabelBrain (TranscranialModeling/babel_integration): particle-velocity source on one plane
(TypeSource 0), shifted-cosine ramp, PML of 12 cells with reflection limit 1e-5, AlphaCFL 0.5 and the time step
rounded to a whole number of steps per period (multiple of 5), single precision, Q-factor (dispersion) correction on.
QCorrection is 1: BabelBrain multiplies the Q of its CT-derived bone by 3, which belongs to its CT calibration; here the
absorption is prescribed, and QCorrection 1 reproduces it (homogeneous-medium check in babel_ernie.py --check).

Phase: the source plane is driven with Vz += |P| cos(w t - arg P) per cell.  To keep SourceFunctions small, arg P is
quantised to N_PHASE bins (one source function each, 0.1 degree apart) and |P| is the Oz weight of each cell.
"""
from __future__ import annotations

import sys
import time

import numpy as np

N_PHASE = 3600


def babel_ppp(ppp):
    """BabelBrain's rounding of the number of steps per period (babel_integration_base.py).

    Reproduced from BabelBrain, Copyright (c) 2022 Samuel Pichardo, BSD 3-Clause License (full text in NOTICE).
    """
    ppp = int(np.ceil(ppp))
    special = {31: 32, 34: 35, 23: 24, 71: 72, 74: 75, 79: 80, 47: 48}
    if ppp in special:
        return special[ppp]
    return ppp if ppp % 5 == 0 else (ppp // 5 + 1) * 5


class Tee:
    """Copy stdout, to pick up the solver's own timing line."""

    def __init__(self, s):
        self.s, self.buf = s, []

    def write(self, x):
        self.buf.append(x)
        return self.s.write(x)

    def flush(self):
        self.s.flush()


def main(fin, fout):
    from BabelViscoFDTD.PropagationModel import PropagationModel

    z = np.load(fin)
    lab = z["labels"].astype(np.uint32)
    props = np.asarray(z["props"], np.float64)
    f, h = float(z["freq"]), float(z["dx"])
    npml, ks, cfl = int(z["npml"]), int(z["k_src"]), float(z["alpha_cfl"])
    src = z["src"]
    pm = PropagationModel()
    if "dt" in z.files and float(z["dt"]) > 0:
        dt = float(z["dt"])
        ppp = int(round(1 / (f * dt)))
    else:
        _, dt0 = pm.StaggeredFDTD_3D_with_relaxation(lab, props, f, lab * 0, np.zeros((1, 4)), h, 1e-6, lab * 0,
                                                     AlphaCFL=cfl, CheckOnlyParams=True, TypeSource=2)
        ppp = babel_ppp(1 / (f * dt0))
        dt = 1 / (f * ppp)
    ncyc = int(np.ceil(float(z["t_end"]) * f))
    nt = ncyc * ppp
    nlock = int(z["lock"]) * ppp
    # source: phase bins x time
    t = np.arange(nt + 1) * dt
    nr = int(round(float(z["ramp"]) * ppp))
    env = np.ones_like(t)
    env[:nr] = 0.5 * (1 - np.cos(np.pi * np.arange(nr) / nr))
    phase = np.mod(np.angle(src), 2 * np.pi)
    b = np.round(phase / (2 * np.pi) * N_PHASE).astype(np.int64) % N_PHASE
    used = np.unique(b[np.abs(src) > 0])
    sid = np.zeros(src.shape, np.uint32)
    remap = np.zeros(N_PHASE, np.int64)
    remap[used] = np.arange(1, len(used) + 1)
    on = np.abs(src) > 0
    sid[on] = remap[b[on]]
    ph = used * 2 * np.pi / N_PHASE
    sf = (np.cos(2 * np.pi * f * t[None, :] - ph[:, None]) * env[None, :]).astype(np.float32)
    smap = np.zeros(lab.shape, np.uint32)
    smap[:, :, ks] = sid
    Oz = np.zeros(lab.shape, np.float32)
    Oz[:, :, ks] = np.abs(src).astype(np.float32)
    Ox = np.zeros(lab.shape, np.float32)
    Oy = np.zeros(lab.shape, np.float32)
    sens = np.zeros(lab.shape, np.uint32)
    sens[lab.shape[0] // 2, lab.shape[1] // 2, lab.shape[2] // 2] = 1
    tee = Tee(sys.stdout)
    sys.stdout = tee
    t0 = time.time()
    try:
        _, _, rms, _ = pm.StaggeredFDTD_3D_with_relaxation(
            lab, props, f, smap, sf, h, (nt - 0.5) * dt, sens, Ox=Ox, Oy=Oy, Oz=Oz, NDelta=npml,
            ReflectionLimit=1e-5, AlphaCFL=cfl, DT=dt, COMPUTING_BACKEND=1, USE_SINGLE=True, TypeSource=0,
            SelRMSorPeak=1, SelMapsRMSPeakList=["Pressure"], SelMapsSensorsList=["Pressure"], SensorSubSampling=1,
            SensorStart=nt - nlock, DefaultGPUDeviceName=str(z["gpu"]) if "gpu" in z.files else "",
            QfactorCorrection=True, QCorrection=1.0)
    finally:
        sys.stdout = tee.s
    t_call = time.time() - t0
    t_kernel = float("nan")
    for line in "".join(tee.buf).splitlines():
        if "Time to run low level" in line:
            t_kernel = float(line.split("=")[-1])
    np.savez(fout, p_rms=rms["Pressure"].astype(np.float32), dt=dt, nt=nt, ppp=ppp, t_call=t_call,
             t_kernel=t_kernel, n_phase_bins=len(used))
    print(f"BabelViscoFDTD: {lab.shape} ({lab.size / 1e6:.1f} M cells), nt {nt} ({ppp} steps/period), "
          f"call {t_call:.1f} s, kernel {t_kernel:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
