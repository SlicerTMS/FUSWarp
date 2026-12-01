"""Numbers of the comparison (ernie head): k-Wave MATLAB, FUSWarp, mSOUND and BabelViscoFDTD at 0.35, 0.25 and 0.2 mm,
exact free field.

    python benchmarks/analyze_ernie.py      -> benchmarks/results/ernie_summary.json

Definitions (all on each run's own grid):
  focal       maximum p_rms within 20 mm of the geometric focus (= the VIM target, 80 mm below the apex)
  free field  the same maximum of the run's water field (same grid, bowl and time step)
  ratio       focal / free field (the calibrated focal pressure); target = p_rms at the VIM target / free field
  water vs exact   y-z plane through the apex, >= 2 mm in front of the bowl rim, both sides of the axis:
              shape error = || s p - p_exact || / || p_exact || with the best scale s, over the plane and over the
              exact focal region (above half its peak); axial peak position against the exact one
  head fields  each run's head field / its own free-field peak, compared with the reference (k-Wave 0.25 mm) on the
              script's 0.5 mm lattice (cubic-spline interpolation) in the intracranial beam region (z <= 15 mm,
              within 30 mm of the axis, porosity 1) and in the focal region (above half the reference peak), at the
              same positions relative to each run's bowl apex
  free field (exact)  focus of the exact free field at 0.2 mm: peak shift from the geometric focus towards the bowl,
              -6 dB width across and length along the axis
"""
from __future__ import annotations

import json
import h5py
import numpy as np
from scipy.ndimage import map_coordinates

from config import BABEL_OUT, EXACT_OUT, MSOUND_OUT, STANDIN, SUMMARY, WARP_OUT, kwave_file
from warp_ernie import mround, script_grid

SETUP = json.loads((STANDIN / "setup.json").read_text())
TARGET = np.array(SETUP["target_vol_mm"])  # = geometric focus
R_FOCAL = 20.0
GRIDS = ("0.35", "0.25", "0.2")
KW = {f"kw{g}": f"ernie_dx{g}" for g in GRIDS}  # k-Wave MATLAB, cfg.tag (kw0.2 needs ~30 GB of GPU memory)
WP = {f"wp{g}": f"dx{g}" for g in GRIDS}  # FUSWarp, warp_ernie.py tag
MS_GRIDS = ("0.5", "0.35", "0.25", "0.2", "0.15", "0.125")  # mSOUND is cheap: also its convergence
MS = {f"ms{g}": f"dx{g}" for g in MS_GRIDS}  # mSOUND, msound_ernie.py tag
MS.update({"ms0.25_nocorr": "dx0.25_nocorr", "ms0.25_r1": "dx0.25_r1"})  # without the MMDM correction; reflections
BB = {f"bb{g}": f"dx{g}" for g in GRIDS}  # BabelViscoFDTD (BabelBrain's solver), babel_ernie.py tag
# k-Wave MATLAB with the original absorption law, alpha_power 1.1 with alpha_mode 'no_dispersion' (the corrected runs
# above use alpha_power 2, which has no dispersion term in any solver):
#   kwd = CUDA binary, which ignores the option and applies the dispersion term ("without")
#   kwn = MATLAB's own solver (gpuArray), which honours it ("on"); 0.35 mm only (about 4x the binary's time; the
#         0.25 mm run would take about 3.5 h)
KWV = {"kwd0.35": "ernie_y1.1_dx0.35", "kwd0.25": "ernie_y1.1_dx0.25", "kwn0.35": "ernie_y1.1nd_dx0.35"}
REF = "kw0.25"  # reference run


def load(key):
    if key in KW or key in KWV:
        f = kwave_file(KW.get(key) or KWV[key])
        if not f.exists():
            return None
        with h5py.File(f, "r") as h:
            d = dict(p=np.array(h["p_rms"]).T, poro=np.array(h["poro_int"]).T.astype(np.float32))
            d.update({k: np.array(h[k]).ravel() for k in ("xs", "ys", "zs")})
            d["t_head"] = float(np.array(h["t_head"] if "t_head" in h else h["t_run"]).ravel()[0])
            if "p_rms_water" in h and h["p_rms_water"].ndim == 3:
                d["pw"] = np.array(h["p_rms_water"]).T
                d["t_water"] = float(np.array(h["t_water"]).ravel()[0])
            d["Nt"] = int(np.array(h["Nt"]).ravel()[0])
            d["dt"] = float(np.array(h["dt"]).ravel()[0])
        d["solver"] = "k-Wave MATLAB"
        if key in KWV:
            d["variant"] = "y1.1, dispersion (CUDA binary)" if key.startswith("kwd") else \
                "y1.1, no_dispersion (MATLAB solver)"
    elif key in MS:
        f = MSOUND_OUT / f"msound_{MS[key]}.npz"
        if not f.exists():
            return None
        z = np.load(f)  # z axis ends at the source plane (z_source), 2 mm in front of the bowl rim
        d = dict(p=z["p_rms"], pw=z["p_rms_water"], xs=z["xs"], ys=z["ys"], zs=z["zs"], t_head=float(z["t_head"]),
                 t_water=float(z["t_water"]), t_source=float(z["t_source"]), Nt=None, dt=None, solver="mSOUND",
                 apex_saved=z["apex"])
    elif key in BB:
        f = BABEL_OUT / f"babel_{BB[key]}.npz"
        if not f.exists():
            return None
        z = np.load(f)  # z axis ends at the source plane (z_source), as for mSOUND
        d = dict(p=z["p_rms"], pw=z["p_rms_water"], xs=z["xs"], ys=z["ys"], zs=z["zs"], t_head=float(z["t_head"]),
                 t_water=float(z["t_water"]), t_source=float(z["t_source"]), Nt=int(z["nt"]), dt=float(z["dt"]),
                 solver="BabelViscoFDTD", apex_saved=z["apex"], cells_sim=int(z["cells_sim"]),
                 t_kernel=float(z["t_head_kernel"]) + float(z["t_water_kernel"]), n_materials=int(z["n_materials"]))
    else:
        f = WARP_OUT / f"warp_{WP[key]}.npz"
        if not f.exists():
            return None
        z = np.load(f)
        d = dict(p=z["p_rms"], pw=z["p_rms_water"], xs=z["xs"], ys=z["ys"], zs=z["zs"], t_head=float(z["t_head"]),
                 t_water=float(z["t_water"]), Nt=int(z["nt"]), dt=float(z["dt"]), solver="FUSWarp",
                 apex_saved=z["apex"])
    d["dx"] = float(d["xs"][1] - d["xs"][0])
    d["apex"] = snapped_apex(d["dx"])
    if "apex_saved" in d:
        assert np.allclose(d["apex"], d["apex_saved"]), (d["apex"], d["apex_saved"])
    return d


def snapped_apex(dx):
    """Bowl apex snapped to the grid as in the script (MATLAB round; e.g. 0.6 mm, not 0.4, at dx = 0.2)."""
    o = -63.0  # first point of the script's full x, y and z axes for the 128^3 ernie volume
    return o + mround((np.array(SETUP["apex_vol_mm"]) - o) / dx) * dx


def lattice():
    """The script's 0.5 mm grid (axes, interpolated porosity, apex): the common lattice of the field comparison."""
    axes, apex, P = script_grid(0.5)
    assert np.allclose(apex, snapped_apex(0.5))
    return dict(xs=axes[0], ys=axes[1], zs=axes[2], poro=P, apex=apex, dx=0.5)


def idx(d, pts):
    o = np.array([d["xs"][0], d["ys"][0], d["zs"][0]])
    return ((np.atleast_2d(pts) - o) / d["dx"]).T


def focal(d, p):
    xs, ys, zs = d["xs"], d["ys"], d["zs"]
    sel = [np.flatnonzero(abs(v - TARGET[i]) <= R_FOCAL) for i, v in enumerate((xs, ys, zs))]
    sub = p[np.ix_(*sel)]
    X, Y, Z = np.meshgrid(xs[sel[0]], ys[sel[1]], zs[sel[2]], indexing="ij")
    sub = np.where((X - TARGET[0]) ** 2 + (Y - TARGET[1]) ** 2 + (Z - TARGET[2]) ** 2 <= R_FOCAL**2, sub, 0)
    i = np.unravel_index(np.argmax(sub), sub.shape)
    return float(sub[i]), [float(X[i]), float(Y[i]), float(Z[i])]


def focal_centroid(d, p):
    """Pressure-weighted centroid of the -6 dB focal region (p >= half the focal peak, within R_FOCAL) [mm]."""
    xs, ys, zs = d["xs"], d["ys"], d["zs"]
    sel = [np.flatnonzero(abs(v - TARGET[i]) <= R_FOCAL) for i, v in enumerate((xs, ys, zs))]
    sub = p[np.ix_(*sel)].astype(np.float64)
    X, Y, Z = np.meshgrid(xs[sel[0]], ys[sel[1]], zs[sel[2]], indexing="ij")
    sub = np.where((X - TARGET[0]) ** 2 + (Y - TARGET[1]) ** 2 + (Z - TARGET[2]) ** 2 <= R_FOCAL**2, sub, 0)
    w = np.where(sub >= 0.5 * sub.max(), sub, 0)
    return [float((w * C).sum() / w.sum()) for C in (X, Y, Z)]


def at(d, p, pts, order=1):
    return map_coordinates(p, idx(d, pts), order=order, mode="nearest")


def water_vs_exact(d):
    f = EXACT_OUT / f"exact_dx{d['dx']:.3g}.npz"
    if "pw" not in d or not f.exists():
        return None
    e = np.load(f)
    ex = np.abs(e["p"])  # (rho, z)
    i0 = int(np.argmin(abs(d["xs"] - d["apex"][0])))
    j0 = int(np.argmin(abs(d["ys"] - d["apex"][1])))
    kz = np.searchsorted(d["zs"], e["z"][0] - 1e-6) + np.arange(len(e["z"]))
    assert np.allclose(d["zs"][kz], e["z"]), "z mismatch"
    nr = len(e["rho"])
    plane = d["pw"][i0]
    sims = [plane[j0 + np.arange(nr)][:, kz], plane[j0 - np.arange(nr)][:, kz]]
    out = {}
    for name, sl in (("plane", np.ones_like(ex, bool)), ("focal", ex >= 0.5 * ex.max())):
        a = np.concatenate([s[sl] for s in sims])
        b = np.concatenate([ex[sl]] * 2)
        s = a @ b / (a @ a)
        out[f"{name}_err"] = float(np.linalg.norm(s * a - b) / np.linalg.norm(b))
    zpk_ex = float(e["z"][np.argmax(ex[0])])
    zpk = float(e["z"][np.argmax(sims[0][0])])
    out.update(axial_peak_z_exact=zpk_ex, axial_peak_z=zpk, axial_peak_shift_mm=zpk - zpk_ex)
    return out


def region_points(ref):
    xs, ys, zs = ref["xs"], ref["ys"], ref["zs"]
    X, Y, Z = np.meshgrid(xs, ys, zs[zs <= 15.0], indexing="ij")
    m = ((X - ref["apex"][0]) ** 2 + (Y - ref["apex"][1]) ** 2 <= 30.0**2) & \
        (ref["poro"][:, :, : Z.shape[2]] >= 0.999)
    return np.stack([X[m], Y[m], Z[m]], -1)


def sample_cal(d, pts, apex0):
    """Head field / own free-field focal peak at pts (cubic spline on the bounding box).

    pts are given relative to the bowl apex apex0 and moved with this run's apex (the apex snaps to the nearest
    grid point, so it sits up to 0.15 mm apart between grids): every run is sampled at the same points relative
    to its bowl.
    """
    pts = pts + (d["apex"] - apex0)
    lo = np.floor(idx(d, pts.min(0)).ravel()).astype(int) - 3
    hi = np.ceil(idx(d, pts.max(0)).ravel()).astype(int) + 4
    lo, hi = np.maximum(lo, 0), np.minimum(hi, d["p"].shape)
    sub = d["p"][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float64)
    ii = idx(d, pts) - lo[:, None]
    return map_coordinates(sub, ii, order=3, mode="nearest") / d["water_focal"]


def free_field_focus(dx=0.2):
    """Exact free field of the bowl (coupling medium): peak shift from the geometric focus towards the bowl, and the
    -6 dB (half-pressure) width across and length along the axis, in mm."""
    e = np.load(EXACT_OUT / f"exact_dx{dx:g}.npz")
    r, z, p = e["rho"], e["z"], np.abs(e["p"])
    i, k = np.unravel_index(np.argmax(p), p.shape)
    ax = p[0] / p[0].max()
    lo = hi = k
    while lo > 0 and ax[lo - 1] >= 0.5:
        lo -= 1
    while hi < len(ax) - 1 and ax[hi + 1] >= 0.5:
        hi += 1
    lat = p[:, k] / p[:, k].max()
    j = int(np.argmax(lat < 0.5)) - 1
    half_w = r[j] + (0.5 - lat[j]) * (r[j + 1] - r[j]) / (lat[j + 1] - lat[j])
    return dict(dx=dx, shift=float(z[k] - (float(e["z_apex"]) - 80.0)), width=float(2 * half_w),
                length=float(z[hi] - z[lo]))


def kwave_media(freq=650e3):
    """Phase speed and absorption at the drive frequency that k-Wave's absorbing equation actually produces in
    brain and compact bone (plane-wave roots of its dispersion relation, Treeby & Cox 2010):
        -w^2/c0^2 = -k^2 - tau (-i w) k^y - eta k^(y+1),  tau = -2 a0 c0^(y-1),  eta = 2 a0 c0^y tan(pi y / 2)
    (eta = 0 with 'no_dispersion'); a0 from the script's coefficient [dB/(MHz^y cm)], rescaled for y = 2 so that the
    absorption at 650 kHz is unchanged."""
    from scipy.optimize import fsolve
    import warp_ernie as WE
    w = 2 * np.pi * freq
    out = {}
    for key, y, disp in (("y2", 2.0, False), ("y1.1_no_dispersion", 1.1, False), ("y1.1_dispersion", 1.1, True)):
        out[key] = {}
        for name, c0, a in zip(("brain", "bone"), WE.C, WE.ALPHA):
            a_db = a * (freq / 1e6) ** 1.1 / (freq / 1e6) ** y
            a0 = 100 * a_db * (1e-6 / (2 * np.pi)) ** y / (20 * np.log10(np.e))  # Np / ((rad/s)^y m)
            tau = -2 * a0 * c0 ** (y - 1)
            eta = 2 * a0 * c0**y * np.tan(np.pi * y / 2) if disp else 0.0

            def F(v):
                k = v[0] + 1j * v[1]
                r = -w**2 / c0**2 + k**2 - tau * (-1j * w) * k**y - eta * k ** (y + 1)
                return [r.real / 1e6, r.imag / 1e6]
            kr, ki = fsolve(F, [w / c0, a0 * w**y], xtol=1e-12)
            out[key][name] = dict(c0=float(c0), phase_speed=float(w / kr), alpha_Np_m=float(ki),
                                  alpha_nominal_Np_m=float(a0 * w**y))
    return out


def main():
    data = {k: load(k) for k in list(KW) + list(KWV) + list(WP) + list(MS) + list(BB)}
    data = {k: v for k, v in data.items() if v is not None}
    print("runs:", list(data))
    s = {"target_vol_mm": TARGET.tolist(), "setup": SETUP, "reference": REF, "runs": {}}
    for k, d in data.items():
        pk, loc = focal(d, d["p"])
        r = dict(solver=d["solver"], variant=d.get("variant"), dx=d["dx"], apex=d["apex"].tolist(), focal_centroid_mm=focal_centroid(d, d["p"]),
                 cells_M=d["p"].size / 1e6, shape=list(d["p"].shape), t_head=d["t_head"],
                 focal=pk, focal_loc_mm=loc, target=float(at(d, d["p"], TARGET)[0]),
                 global_max=float(d["p"].max()))
        if d["dt"] is not None:  # time-domain solvers
            r.update(Nt=d["Nt"], dt_ns=d["dt"] * 1e9, steps_per_period=1 / (650e3 * d["dt"]))
        if "t_source" in d:  # mSOUND: exact source plane (computed once per grid, not part of the solver time)
            r["t_source"] = d["t_source"]
        if "cells_sim" in d:  # BabelViscoFDTD: the simulated domain (from the source plane down, with its PML)
            r.update(cells_M=d["cells_sim"] / 1e6, cells_field_M=d["p"].size / 1e6, t_kernel=d["t_kernel"],
                     n_materials=d["n_materials"])
        if "pw" in d:
            pw, wloc = focal(d, d["pw"])
            d["water_focal"] = pw
            r.update(t_water=d["t_water"], water_focal=pw, water_focal_loc_mm=wloc, ratio=pk / pw,
                     target_ratio=r["target"] / pw, water_vs_exact=water_vs_exact(d))
        s["runs"][k] = r
    # focal position against the reference: centroid relative to the bowl apex
    if REF in s["runs"]:
        c0 = np.subtract(s["runs"][REF]["focal_centroid_mm"], s["runs"][REF]["apex"])
        for k, r in s["runs"].items():
            r[f"centroid_shift_vs_{REF}_mm"] = float(np.linalg.norm(np.subtract(r["focal_centroid_mm"], r["apex"]) - c0))
    # head field differences against the reference, on the 0.5 mm lattice
    if REF in data:
        lat = lattice()
        pts = region_points(lat)
        cal = {k: sample_cal(d, pts, lat["apex"]) for k, d in data.items() if "water_focal" in d}
        b = cal[REF]
        foc = b >= 0.5 * b.max()
        s["field_diff"] = {REF: {k: dict(region=float(np.linalg.norm(a - b) / np.linalg.norm(b)),
                                         focal=float(np.linalg.norm((a - b)[foc]) / np.linalg.norm(b[foc])))
                                 for k, a in cal.items() if k != REF}}
        s["n_region_points"] = len(pts)
        # the 0.35 mm absorption variants also against the corrected run on their own grid
        if "kw0.35" in cal:
            b = cal["kw0.35"]
            foc = b >= 0.5 * b.max()
            s["field_diff"]["kw0.35"] = {k: dict(region=float(np.linalg.norm(cal[k] - b) / np.linalg.norm(b)),
                                                 focal=float(np.linalg.norm((cal[k] - b)[foc]) / np.linalg.norm(b[foc])))
                                         for k in ("kwd0.35", "kwn0.35") if k in cal}
    s["kwave_media_650kHz"] = kwave_media()
    if (EXACT_OUT / "exact_dx0.2.npz").exists():
        s["free_field_exact"] = free_field_focus(0.2)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(s, indent=1))
    for k, r in s["runs"].items():
        w = r.get("water_vs_exact") or {}
        print(f"{k:8s} dx {r['dx']:.2f} {r['cells_M']:6.1f}M Nt {r.get('Nt') or 0:6d} t {r['t_head']:7.1f}+"
              f"{r.get('t_water', float('nan')):7.1f}s focal {r['focal'] / 1e3 if r['solver'] == 'k-Wave MATLAB' else r['focal']:8.2f} "
              f"at z {r['focal_loc_mm'][2]:6.2f} ratio {r.get('ratio', float('nan')):.4f} tgt {r.get('target_ratio', float('nan')):.4f} "
              f"| water-exact plane {w.get('plane_err', float('nan')):.4f} focal {w.get('focal_err', float('nan')):.4f} "
              f"axial shift {w.get('axial_peak_shift_mm', float('nan')):+.2f}")
    for ref, dd in s.get("field_diff", {}).items():
        print("vs", ref, {k: (round(v["region"], 4), round(v["focal"], 4)) for k, v in dd.items()})


if __name__ == "__main__":
    main()
