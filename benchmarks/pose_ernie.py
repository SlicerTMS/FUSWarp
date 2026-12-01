"""Pose optimisation of the script's bowl (R 80 mm, 61 mm aperture, 650 kHz) for the left VIM on ernie, with FUSWarp.

A single element has no phases to steer, so the free parameters are its pose: two tilts, two sideways shifts and the gel standoff.  One FUSWarp run with a
point source at the target gives the complex field G everywhere in a box that holds every candidate bowl pose; by
reciprocity the target pressure for any pose is

    p_target(pose) = sum_i w_i G(q_i(pose)) / C_SIN          (q_i: bowl surface samples, w_i = dA_i / dx^2)

(source and target both have the script's brain values, so there is no impedance factor).  The pose maximises the
target pressure with the bowl kept >= 1 mm outside the scalp.  Everything is in the script's volume frame
(work/standin_ernie/setup.json: mm, beam along -z, the script's bowl apex at (0.5, 0.5, 58), VIM at (0.5, 0.5, -22)).
"script" below is the initial placement (the bowl as placed by ernie_setup.py).

Stages (large outputs in work/out_ernie_pose/, results in benchmarks/results/pose/):
    volume    1 mm porosity + head signed distance on a box larger than standin_ernie/poro.mat (same method)
    recip     the reciprocal FUSWarp run (0.25 mm, CFL 0.45)                         -> recip_dx0.25.npy
    optimise  tilt scan + L-BFGS-B from the initial placement and the best scan points -> pose.json
    frame     the head re-sliced in each optimised bowl's frame for the script        -> work/standin_ernie_{local,glob}/
    unbounded the global optimum re-optimised without the tilt limit                  -> unbounded.json
Then the check runs at each optimised pose (scripts/run_pose_checks.sh: warp_ernie.py 0.25 --pose local|glob and the
MATLAB script with cfg.data_file = work/standin_ernie_<pose>/poro.mat), and `python pose_ernie.py analyze`.

    python benchmarks/pose_ernie.py volume recip optimise frame unbounded
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import RegularGridInterpolator
from scipy.io import savemat
from scipy.optimize import minimize

from config import BABEL_OUT, M2M, MSOUND_OUT, POSE_OUT as OUT, POSE_RESULTS as RES, STANDIN, WARP_OUT, kwave_file, standin

SETUP = json.loads((STANDIN / "setup.json").read_text())
F = np.array(SETUP["frame_columns"])
APEX_S, APEX_V = np.array(SETUP["apex_subject_mm"]), np.array(SETUP["apex_vol_mm"])
TGT_V, TGT_S = np.array(SETUP["target_vol_mm"]), np.array(SETUP["target_subject_mm"])
ROC, AP, FREQ = 80.0, 61.0, 650e3
C, RHO, ALPHA = (1546.3, 3514.9), (1046.0, 1908.0), (0.5909, 4.7385)
DB_PER_NP = 20.0 / math.log(10.0)
PORO = {4: (C[1] - 2800.0) / (C[1] - C[0]), 7: (C[1] - 2800.0) / (C[1] - C[0]), 8: (C[1] - 2300.0) / (C[1] - C[0])}
SUB = 4
DX = 0.25
CFL, NPML, RAMP, SETTLE, LOCKIN = 0.45, 10, 2.0, 4.0, 4.0
GAP_MM = 1.0
# 1 mm volume box (script frame, integer mm as standin_ernie/poro.mat: x = (1:128) - 64)
VOL_AX = [np.arange(-82.0, 83.0), np.arange(-82.0, 83.0), np.arange(-40.0, 93.0)]
# reciprocal box [mm]: target, every bowl pose within BOUNDS, PML margin
BOX = [(-72.0, 72.0), (-72.0, 72.0), (-34.0, 84.0)]
BOUNDS = np.array([[-25, 25], [-25, 25], [-10, 10], [-10, 10], [0, 15]], float)  # a, b [deg]; u, v, s [mm]
NAMES = ("tilt_a_deg", "tilt_b_deg", "shift_u_mm", "shift_v_mm", "standoff_mm")


def to_subject(p, apex_s=APEX_S, Fm=F):
    return apex_s + (np.asarray(p) - APEX_V) @ Fm.T


def porosity_volume(axes, apex_s=APEX_S, Fm=F, head=None):
    """1 mm porosity on integer-mm axes of a script frame: mean of 4 x 4 x 4 nearest-label samples (ernie_setup.py)."""
    from fuswarp.head import SimNIBSHead

    head = head or SimNIBSHead(M2M)
    x, y, z = axes
    off = (np.arange(SUB) + 0.5) / SUB - 0.5
    poro = np.zeros([len(a) for a in axes], np.float64)
    inside = np.zeros(poro.shape, bool)
    for k, zk in enumerate(z):
        X, Y, Z = np.meshgrid(x, y, zk + off, indexing="ij")
        p = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
        p = (p[:, None, None, :] + np.stack(np.meshgrid(off, off, [0.0], indexing="ij"), -1).reshape(1, -1, 1, 3)
             ).reshape(-1, 3)
        lab = head.label_at(to_subject(p, apex_s, Fm))
        val = np.ones(len(lab))
        for L, v in PORO.items():
            val[lab == L] = v
        poro[:, :, k] = val.reshape(len(x), len(y), SUB ** 3).mean(-1)
        Xc, Yc = np.meshgrid(x, y, indexing="ij")
        inside[:, :, k] = head.label_at(to_subject(np.stack([Xc.ravel(), Yc.ravel(), np.full(Xc.size, zk)], -1),
                                                   apex_s, Fm)).reshape(Xc.shape) > 0
    return poro, inside


# ---------------------------------------------------------------------------------------------- stages
def stage_volume():
    from scipy.io import loadmat

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    poro, inside = porosity_volume(VOL_AX)
    filled = ndi.binary_fill_holes(inside)
    sdf = (ndi.distance_transform_edt(~filled) - ndi.distance_transform_edt(filled)).astype(np.float32)
    ref = loadmat(STANDIN / "poro.mat")["poro"]  # x = (1:128) - 64 = -63..64
    lo = [max(-63.0, a[0]) for a in VOL_AX]
    hi = [min(64.0, a[-1]) for a in VOL_AX]
    s_new = tuple(slice(int(l - a[0]), int(h - a[0]) + 1) for l, h, a in zip(lo, hi, VOL_AX))
    s_ref = tuple(slice(int(l + 63), int(h + 63) + 1) for l, h in zip(lo, hi))
    d = float(np.abs(poro[s_new] - ref[s_ref]).max())
    print(f"volume {poro.shape}, {time.time() - t0:.0f} s; max |poro - standin_ernie/poro.mat| on the overlap {d:.2e}")
    np.savez_compressed(OUT / "volume.npz", poro=poro.astype(np.float32), sdf=sdf, x=VOL_AX[0], y=VOL_AX[1],
                        z=VOL_AX[2], check=d)


def recip_grid():
    from fuswarp.geometry import Grid

    n = [int(round((b - a) / DX)) + 1 for a, b in BOX]
    return Grid(tuple(n), DX * 1e-3, np.array([a for a, _ in BOX]) * 1e-3)


def medium(grid, poro_vol, ax):
    f = RegularGridInterpolator(ax, poro_vol, method="linear", bounds_error=False, fill_value=1.0)
    axes = [a * 1e3 for a in grid.axes]
    P = np.empty(grid.shape, np.float32)
    X, Y = np.meshgrid(axes[0], axes[1], indexing="ij")
    for k, zk in enumerate(axes[2]):
        P[:, :, k] = f(np.stack([X.ravel(), Y.ravel(), np.full(X.size, zk)], -1)).reshape(X.shape)
    P = np.clip(P, 0, 1)
    c = (C[0] * P + C[1] * (1 - P)).astype(np.float32)
    rho = (RHO[0] * P + RHO[1] * (1 - P)).astype(np.float32)
    alpha = ((ALPHA[0] * P + ALPHA[1] * (1 - P)) * (FREQ / 1e6) ** 1.1 * 100 / DB_PER_NP).astype(np.float32)
    return c, rho, alpha


def stage_recip():
    from fuswarp.fdtd_warp import Drive, WarpAcousticSolver
    from fuswarp.reciprocity import _point_source

    v = np.load(OUT / "volume.npz")
    g = recip_grid()
    t0 = time.time()
    c, rho, alpha = medium(g, v["poro"], [v["x"], v["y"], v["z"]])
    t_med = time.time() - t0
    tgt = TGT_V * 1e-3
    corners = np.array([[x, y, z] for x in g.axes[0][[0, -1]] for y in g.axes[1][[0, -1]] for z in g.axes[2][[0, -1]]])
    t_end = 1.15 * float(np.linalg.norm(corners - tgt, axis=1).max()) / float(c.min()) + (RAMP + SETTLE + LOCKIN) / FREQ
    t0 = time.time()
    s = WarpAcousticSolver(g, c, rho, alpha, freq=FREQ, cfl=CFL, t_end=t_end, npml=NPML)
    r = s.simulate(Drive(np.zeros(1), np.ones(1), ramp_cycles=RAMP), sources=_point_source(tgt), record_pmax=False,
                   record_field_amplitude=True, window=s.default_window(LOCKIN))
    t_run = time.time() - t0
    G = r.field_amplitude.astype(np.complex64)
    print(f"reciprocal run: grid {g.shape} ({math.prod(g.shape) / 1e6:.0f} M cells), nt {s.nt}, {t_run:.0f} s "
          f"(medium {t_med:.0f} s)", flush=True)
    np.save(OUT / f"recip_dx{DX:g}.npy", G)
    (OUT / "recip.json").write_text(json.dumps(dict(shape=g.shape, dx_mm=DX, origin_mm=(g.origin * 1e3).tolist(),
                                                    nt=s.nt, dt=s.dt, t_run_s=t_run, t_medium_s=t_med, cfl=CFL)))


# ---------------------------------------------------------------------------------------------- pose model
def rot(a_deg, b_deg):
    a, b = math.radians(a_deg), math.radians(b_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    return Rx @ Ry


FLIP = np.diag([1.0, -1.0, -1.0])  # bowl_points face +z; the script's bowl faces -z


class PoseModel:
    """x = (tilt a, tilt b [deg], shift u, v [mm], extra standoff s [mm]) in the script frame.

    Tilts rotate the bowl about the volume x and y axes with its axis kept through the target; u, v shift the apex
    along the rotated x and y; the apex sits D = d_min + s from the target along the axis, d_min being the closest
    approach with >= 1 mm between the bowl and the scalp."""

    def __init__(self, G, info, vol):
        self.G = G
        self.origin = np.array(info["origin_mm"])
        self.dx = info["dx_mm"]
        self.pts, area = __import__("fuswarp.ct_head", fromlist=["bowl_points"]).bowl_points(ROC, AP, self.dx)
        self.w = area / self.dx ** 2
        self.coarse, _ = __import__("fuswarp.ct_head", fromlist=["bowl_points"]).bowl_points(ROC, AP, 2.0)
        self.sdf, self.vorigin = vol["sdf"], np.array([vol["x"][0], vol["y"][0], vol["z"][0]])
        self._coef = None
        self.n_eval = 0

    def frame(self, x, D):
        Rr = rot(x[0], x[1])
        Rb = Rr @ FLIP
        n = Rb[:, 2]
        apex = TGT_V - D * n + x[2] * Rr[:, 0] + x[3] * Rr[:, 1]
        return apex, Rb, Rr

    def clearance(self, x, D):
        apex, Rb, _ = self.frame(x, D)
        q = self.coarse @ Rb.T + apex
        return float(ndi.map_coordinates(self.sdf, (q - self.vorigin).T, order=1, mode="nearest").min())

    def d_min(self, x):
        lo, hi = ROC - 40.0, ROC + 60.0
        if self.clearance(x, lo) >= GAP_MM:
            return lo
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            if self.clearance(x, mid) >= GAP_MM:
                hi = mid
            else:
                lo = mid
        return hi

    def pose(self, x):
        D = self.d_min(x) + x[4]
        apex, Rb, Rr = self.frame(x, D)
        return apex, Rb, Rr, D

    def p_target(self, x):
        """Complex target pressure per unit drive (the forward runs' convention)."""
        self.n_eval += 1
        apex, Rb, _, _ = self.pose(x)
        idx = (self.pts @ Rb.T + apex - self.origin) / self.dx
        if self._coef is None:
            self._coef = tuple(ndi.spline_filter(np.ascontiguousarray(part), order=3, output=np.float32)
                               for part in (self.G.real, self.G.imag))
        shp = np.array(self._coef[0].shape)
        if not np.all((idx >= 1) & (idx <= shp - 3)):
            return complex("nan")
        c = np.ascontiguousarray(idx.T)
        val = ndi.map_coordinates(self._coef[0], c, order=3, prefilter=False) + \
            1j * ndi.map_coordinates(self._coef[1], c, order=3, prefilter=False)
        from fuswarp.reciprocity import C_SIN

        return complex(np.sum(self.w * val) / C_SIN)

    def describe(self, x):
        apex, Rb, Rr, D = self.pose(x)
        n = Rb[:, 2]
        gf = apex + ROC * n
        rel = TGT_V - gf
        along = float(rel @ n)
        return dict(zip(NAMES, map(float, x)), apex_vol_mm=apex.tolist(), axis_vol=n.tolist(), apex_to_target_mm=D,
                    target_beyond_geometric_focus_mm=along,
                    target_off_axis_mm=float(np.linalg.norm(rel - along * n)),
                    gel_gap_min_mm=self.clearance(x, D), axis_subject=(F @ n).tolist(),
                    apex_subject_mm=to_subject(apex).tolist(),
                    axis_change_deg=float(math.degrees(math.acos(np.clip(-n[2], -1, 1)))),
                    apex_move_mm=float(np.linalg.norm(apex - APEX_V)))


def load_model():
    info = json.loads((OUT / "recip.json").read_text())
    G = np.load(OUT / f"recip_dx{DX:g}.npy", mmap_mode="r")
    return PoseModel(np.asarray(G), info, np.load(OUT / "volume.npz")), info


def free_field_peak():
    """FUSWarp free-field focal peak amplitude per unit drive at 0.25 mm (warp_ernie water run, p_rms * sqrt 2)."""
    z = np.load(WARP_OUT / f"warp_dx{DX:g}.npz")
    return float(z["p_rms_water"].max()) * math.sqrt(2)


def stage_optimise():
    m, info = load_model()
    pff = free_field_peak()
    t0 = time.time()

    def J(x):
        x = np.asarray(x, float)
        if np.any(x < BOUNDS[:, 0] - 1e-9) or np.any(x > BOUNDS[:, 1] + 1e-9):
            return 1e3
        p = m.p_target(x)
        return 1e3 if not np.isfinite(abs(p)) else -abs(p) / pff

    def grad(x, h=0.05):
        g = np.zeros(5)
        for i in range(5):
            e = np.zeros(5)
            e[i] = h
            lo, hi = np.clip(x - e, BOUNDS[:, 0], BOUNDS[:, 1]), np.clip(x + e, BOUNDS[:, 0], BOUNDS[:, 1])
            g[i] = (J(hi) - J(lo)) / (hi[i] - lo[i])
        return g

    def run(x0):
        path = [np.array(x0, float)]
        r = minimize(lambda x: J(x), x0, jac=grad, method="L-BFGS-B", bounds=BOUNDS,
                     callback=lambda xk: path.append(np.array(xk)), options=dict(maxiter=80, ftol=1e-10, gtol=1e-7))
        return r, np.array(path)

    d0 = m.d_min(np.zeros(5))
    s0 = ROC - d0  # the script's pose: apex 80 mm from the target
    x_script = np.array([0, 0, 0, 0, s0])
    f_script = -J(x_script)
    print(f"script pose: d_min {d0:.2f} mm -> standoff {s0:.2f} mm, gap {m.clearance(x_script, ROC):.2f} mm, "
          f"target {f_script:.4f} x free field", flush=True)
    if s0 < 0 or s0 > BOUNDS[4, 1]:
        raise SystemExit("script pose outside the standoff bounds")
    scan = []
    for a in np.arange(-25, 25.1, 2.5):
        for b in np.arange(-25, 25.1, 2.5):
            x = np.array([a, b, 0, 0, 0.0])
            scan.append((J(x), x))
    scan.sort(key=lambda t: t[0])
    runs = []
    r, path = run(x_script)
    runs.append(dict(start="script pose", x0=x_script.tolist(), x=r.x.tolist(), f=-float(r.fun), nit=int(r.nit),
                     path=path.tolist(), path_f=[-J(p) for p in path]))
    for fval, x0 in scan[:4]:
        r, path = run(x0)
        runs.append(dict(start=f"tilt scan ({x0[0]:g}, {x0[1]:g})", x0=x0.tolist(), x=r.x.tolist(), f=-float(r.fun),
                         nit=int(r.nit), path=path.tolist(), path_f=[-J(p) for p in path]))
    best = max(runs, key=lambda q: q["f"])
    t_opt = time.time() - t0
    x_opt = np.array(best["x"])
    x_loc = np.array(runs[0]["x"])  # gradient ascent from the script's pose (the planned placement)
    res = dict(free_field_peak_per_unit_drive=pff, script=dict(x=x_script.tolist(), f=f_script, **m.describe(x_script)),
               local=dict(x=x_loc.tolist(), f=runs[0]["f"], start=runs[0]["start"], **m.describe(x_loc)),
               glob=dict(x=x_opt.tolist(), f=best["f"], start=best["start"], **m.describe(x_opt)), runs=runs,
               scan=[[float(v), *map(float, x[:2])] for v, x in scan], optimiser_s=t_opt, n_eval=m.n_eval,
               recip=info)
    for q in runs:
        print(f"  from {q['start']}: {q['f']:.4f} in {q['nit']} iterations, x = {np.round(q['x'], 2)}")
    print(f"optimum {best['f']:.4f} x free field (script pose {f_script:.4f}), {t_opt:.0f} s, {m.n_eval} evaluations")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "pose.json").write_text(json.dumps(res, indent=1))


def stage_frame():
    """The head in each optimised bowl's own script frame (bowl at the script's place, beam along -z):
    standin_ernie_local (gradient ascent from the script's pose) and standin_ernie_glob (best of the tilt-scan starts)."""
    res = json.loads((RES / "pose.json").read_text())
    ax = [np.arange(1, 129, dtype=float) - 64] * 3
    for key in ("local", "glob"):
        o = res[key]
        apex_s = to_subject(np.array(o["apex_vol_mm"]))
        Fn = F @ rot(*o["x"][:2])
        poro, _ = porosity_volume(ax, apex_s, Fn)
        d = standin(key)
        d.mkdir(parents=True, exist_ok=True)
        savemat(d / "poro.mat", {"poro": poro}, do_compression=True)
        info = dict(SETUP)
        info.update(apex_subject_mm=apex_s.tolist(), frame_columns=Fn.tolist(),
                    target_vol_mm=(APEX_V + (TGT_S - apex_s) @ Fn).tolist(), pose=o["x"],
                    note=f"optimised pose '{key}' (pose_ernie.py)")
        (d / "setup.json").write_text(json.dumps(info, indent=1))
        print(f"{key}: target in the bowl frame", np.round(info["target_vol_mm"], 2), "mm")


def stage_unbounded():
    """Re-optimise the global optimum with the tilt limit lifted (Nelder-Mead, tilts within +-40 deg)."""
    m, _ = load_model()
    res = json.loads((RES / "pose.json").read_text())
    pff = res["free_field_peak_per_unit_drive"]
    xg = np.array(res["glob"]["x"])

    def J(x):
        if x[4] < 0 or x[4] > 15 or np.any(np.abs(x[2:4]) > 10) or np.any(np.abs(x[:2]) > 40):
            return 1e3
        p = abs(m.p_target(np.asarray(x, float))) / pff
        return 1e3 if not np.isfinite(p) else -p

    r = minimize(J, xg, method="Nelder-Mead", options=dict(maxfev=600, xatol=0.05, fatol=1e-6))
    out = dict(x=r.x.tolist(), f=-float(r.fun), f_bounded=res["glob"]["f"], **m.describe(r.x))
    print(f"without the tilt limit: {np.round(r.x, 2)} -> {out['f']:.4f} (bounded {res['glob']['f']:.4f})")
    (RES / "unbounded.json").write_text(json.dumps(out, indent=1))


POSES = ("script", "local", "glob")
KW_TAG = {"script": "ernie_dx0.25", "local": "ernie_local_dx0.25", "glob": "ernie_glob_dx0.25"}
WP_TAG = {"script": "dx0.25", "local": "local_dx0.25", "glob": "glob_dx0.25"}  # also the mSOUND, BabelViscoFDTD tags
SOLVERS = ("wp", "kw", "ms", "bb")
R_FOCAL = 20.0


def load_run(pose, solver):
    """p_rms [Pa per drive] on the script grid of the head re-sliced for this pose; pw = water run (k-Wave: the script
    pose's, identical grid and bowl).  mSOUND and BabelViscoFDTD fields stop at their source plane (2 mm in front of the bowl rim); they
    are padded with NaN above it, so every solver has the k-Wave grid."""
    import h5py

    if solver == "kw":
        f = kwave_file(KW_TAG[pose])
        if not f.exists():
            return None
        with h5py.File(f, "r") as h:
            d = dict(p=np.array(h["p_rms"]).T, xs=np.array(h["xs"]).ravel(), ys=np.array(h["ys"]).ravel(),
                     zs=np.array(h["zs"]).ravel(), t_head=float(np.array(h["t_head"]).ravel()[0]))
        with h5py.File(kwave_file(KW_TAG["script"]), "r") as h:
            d["pw"] = np.array(h["p_rms_water"]).T
        d["solver"] = "k-Wave MATLAB"
    elif solver in ("ms", "bb"):
        f = MSOUND_OUT / f"msound_{WP_TAG[pose]}.npz" if solver == "ms" else BABEL_OUT / f"babel_{WP_TAG[pose]}.npz"
        if not f.exists():
            return None
        z = np.load(f)
        zs = np.load(WARP_OUT / f"warp_{WP_TAG[pose]}.npz")["zs"]  # the full script grid
        assert np.allclose(zs[: len(z["zs"])], z["zs"])
        pad = lambda a: np.concatenate([a, np.full(a.shape[:2] + (len(zs) - a.shape[2],), np.nan, a.dtype)], 2)  # noqa: E731
        d = dict(p=pad(z["p_rms"]), pw=pad(z["p_rms_water"]), xs=z["xs"], ys=z["ys"], zs=zs, t_head=float(z["t_head"]),
                 solver="mSOUND" if solver == "ms" else "BabelViscoFDTD")
    else:
        f = WARP_OUT / f"warp_{WP_TAG[pose]}.npz"
        if not f.exists():
            return None
        z = np.load(f)
        d = dict(p=z["p_rms"], pw=z["p_rms_water"], xs=z["xs"], ys=z["ys"], zs=z["zs"], t_head=float(z["t_head"]),
                 solver="FUSWarp")
    d["dx"] = float(d["xs"][1] - d["xs"][0])
    st = json.loads((standin(pose) / "setup.json").read_text())
    d["target"] = np.array(st["target_vol_mm"])
    d["F"], d["apex_s"] = np.array(st["frame_columns"]), np.array(st["apex_subject_mm"])
    d["apex"] = np.array(SETUP["apex_vol_mm"])
    d["gfocus"] = d["apex"] - np.array([0, 0, ROC])
    d["free"] = float(np.nanmax(d["pw"]))
    return d


def _idx(d, pts):
    o = np.array([d["xs"][0], d["ys"][0], d["zs"][0]])
    return ((np.atleast_2d(pts) - o) / d["dx"]).T


def metrics(d):
    xs, ys, zs = d["xs"], d["ys"], d["zs"]
    T = d["target"]
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij", sparse=True)
    near = (X - T[0]) ** 2 + (Y - T[1]) ** 2 + (Z - T[2]) ** 2 <= R_FOCAL ** 2
    sub = np.where(near, np.nan_to_num(d["p"]), 0)
    i = np.unravel_index(np.argmax(sub), sub.shape)
    peak = np.array([xs[i[0]], ys[i[1]], zs[i[2]]])
    w = np.where(sub >= 0.5 * sub[i], sub, 0).astype(np.float64)
    cen = np.array([(w * C).sum() / w.sum() for C in np.meshgrid(xs, ys, zs, indexing="ij", sparse=True)])
    tgt = float(ndi.map_coordinates(d["p"], _idx(d, T), order=1)[0])
    rel = lambda v: (d["F"] @ (v - T)).tolist()  # noqa: E731  subject-space offset from the target [mm]
    return dict(target=tgt / d["free"], focal=float(sub[i]) / d["free"], peak_to_target_mm=float(np.linalg.norm(peak - T)),
                centroid_to_target_mm=float(np.linalg.norm(cen - T)), centroid_offset_subject_mm=rel(cen),
                peak_offset_subject_mm=rel(peak), t_head=d["t_head"], free_field=d["free"])


def stage_analyze():
    res = json.loads((RES / "pose.json").read_text())
    out = {}
    for pose in POSES:
        runs = {s: load_run(pose, s) for s in SOLVERS}
        m = {s: metrics(d) for s, d in runs.items() if d is not None}
        if "kw" in m:  # same grid, same bowl: compare calibrated fields in the k-Wave focal region
            a = runs["kw"]["p"] / runs["kw"]["free"]
            T = runs["kw"]["target"]
            xs, ys, zs = runs["kw"]["xs"], runs["kw"]["ys"], runs["kw"]["zs"]
            X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij", sparse=True)
            near = (X - T[0]) ** 2 + (Y - T[1]) ** 2 + (Z - T[2]) ** 2 <= R_FOCAL ** 2
            reg = near & (a >= 0.5 * np.where(near, a, 0).max())
            for s_, key in (("wp", "focal_region_diff"), ("ms", "ms_focal_region_diff"),
                            ("bb", "bb_focal_region_diff")):
                if s_ in m:
                    b = runs[s_]["p"] / runs[s_]["free"]
                    m[key] = float(np.linalg.norm(b[reg] - a[reg]) / np.linalg.norm(a[reg]))
        m["recip"] = res[pose]["f"]
        m["pose"] = {k: v for k, v in res[pose].items() if k not in ("f",)}
        out[pose] = m
        print(pose, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k != "pose"}))
    out["recip_run"] = res["recip"]
    out["optimiser_s"] = res["optimiser_s"]
    out["n_eval"] = res["n_eval"]
    (RES / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    for st in sys.argv[1:]:
        globals()[f"stage_{st}"]()
