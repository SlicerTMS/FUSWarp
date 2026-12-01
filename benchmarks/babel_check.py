"""BabelViscoFDTD in homogeneous brain and compact bone (fluid, shear 0) at 650 kHz and 0.25 mm: does it reproduce
the prescribed sound speed and absorption?  Point stress source at the centre of a 44 mm cube, pressure traces along a
line, lock-in over the last 4 periods; |p| r and the phase along the line give the absorption and the phase speed.
QCorrection 1 (the prescribed absorption) and 3 (BabelBrain's factor for its CT-derived bone).

    $BABEL_PYTHON benchmarks/babel_check.py      -> benchmarks/results/babel_check.json
"""
from __future__ import annotations

import json

import numpy as np

from babel_run import babel_ppp
from config import RESULTS

F = 650e3
CASES = [  # name, c [m/s], rho [kg/m^3], absorption at 650 kHz [Np/m], QCorrection
    ("brain", 1546.3, 1046.0, 4.2355, 1.0),
    ("bone", 3514.9, 1908.0, 33.965, 1.0),
    ("bone", 3514.9, 1908.0, 33.965, 3.0),
    ("bone, lossless", 3514.9, 1908.0, 0.0, 1.0),
]


def check(c, rho, alpha, qc, h=0.25e-3, n=176):
    from BabelViscoFDTD.PropagationModel import PropagationModel
    pm = PropagationModel()
    mat = np.zeros((n, n, n), np.uint32)
    props = np.array([[rho, c, 0.0, alpha, 0.0]])
    _, dt0 = pm.StaggeredFDTD_3D_with_relaxation(mat, props, F, mat * 0, np.zeros((1, 4)), h, 1e-6, mat * 0,
                                                 AlphaCFL=0.5, CheckOnlyParams=True, QCorrection=qc, TypeSource=2)
    ppp = babel_ppp(1 / (F * dt0))
    dt = 1 / (F * ppp)
    nt = (int(np.ceil(n * h * 0.6 / c * F)) + 6) * ppp
    i0 = n // 2
    src = mat * 0
    src[i0, i0, i0] = 1
    t = np.arange(nt + 1) * dt
    env = 0.5 * (1 - np.cos(np.pi * np.minimum(t * F / 2, 1.0)))
    sens = mat * 0
    sens[i0 + 4: n - 14, i0, i0] = 1
    nlock = 4 * ppp
    S, _, _, IP = pm.StaggeredFDTD_3D_with_relaxation(
        mat, props, F, src, (np.sin(2 * np.pi * F * t) * env)[None], h, (nt - 0.5) * dt, sens, NDelta=12,
        ReflectionLimit=1e-5, AlphaCFL=0.5, DT=dt, COMPUTING_BACKEND=1, USE_SINGLE=True, TypeSource=2,
        SelRMSorPeak=1, SelMapsRMSPeakList=["Pressure"], SelMapsSensorsList=["Pressure"], SensorSubSampling=1,
        SensorStart=nt - nlock, DefaultGPUDeviceName="", QfactorCorrection=True, QCorrection=qc, SILENT=1)
    ii = np.unravel_index(IP["IndexSensorMap"] - 1, mat.shape, order="F")[0]
    o = np.argsort(ii)
    tr, ii, tt = S["Pressure"][o][:, -nlock:], ii[o], S["time"][-nlock:]
    z = (tr * np.exp(-2j * np.pi * F * tt)[None]).mean(1)
    r = (ii - i0) * h
    sel = (r > 3e-3) & (r < (n / 2 - 16) * h)
    a = -np.polyfit(r[sel], np.log(np.abs(z[sel]) * r[sel]), 1)[0]
    k = abs(np.polyfit(r[sel], np.unwrap(np.angle(z[sel])), 1)[0])
    return dict(steps_per_period=ppp, alpha_Np_m=float(a), phase_speed=float(2 * np.pi * F / k))


def main():
    out = []
    for name, c, rho, alpha, qc in CASES:
        r = check(c, rho, alpha, qc)
        r.update(medium=name, c=c, rho=rho, alpha_nominal_Np_m=alpha, QCorrection=qc)
        out.append(r)
        print(f"{name:15s} QCorrection {qc:g}: {r['phase_speed']:.1f} m/s (nominal {c}), "
              f"{r['alpha_Np_m']:.3f} Np/m (nominal {alpha})", flush=True)
    (RESULTS / "babel_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
