"""Figures of the comparison (ernie head) -> benchmarks/results/figures/*.png  (run analyze_ernie.py first).

    python benchmarks/fig_ernie.py
"""
from __future__ import annotations

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402

import analyze_ernie as A  # noqa: E402
from config import EXACT_OUT, FIGS, M2M, RESULTS, SUMMARY  # noqa: E402

S = json.loads(SUMMARY.read_text())
SET = S["setup"]
F = np.array(SET["frame_columns"])
APEX_S, APEX_V = np.array(SET["apex_subject_mm"]), np.array(SET["apex_vol_mm"])
TGT = np.array(SET["target_vol_mm"])
TGT_S = np.array(SET["target_subject_mm"])
ROC, AP = 80.0, 61.0
KW_C, WP_C, MS_C, EX_C = "#1f5fa8", "#d1495b", "#7b3fa0", "#222222"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
                     "figure.dpi": 100})

_T1 = {}


def _t1():
    if not _T1:
        im = nib.load(M2M / "T1.nii.gz")
        _T1["d"], _T1["inv"] = np.asarray(im.dataobj, np.float32), np.linalg.inv(im.affine)
        lab = nib.load(M2M / "final_tissues.nii.gz")
        _T1["lab"], _T1["linv"] = np.asarray(lab.dataobj).squeeze(), np.linalg.inv(lab.affine)
    return _T1


# ---------------------------------------------------------------------------------------------- anatomy planes
# All brain images are drawn in ernie's scanner (RAS) space, neurological convention: coronal planes are viewed
# from the front with the subject's left on the left and superior at the top; axial planes from above with anterior
# at the top.  The simulation grid is the beam frame of the MATLAB script (beam along -z); fields are resampled
# onto these planes with s = APEX_S + (p - APEX_V) F^T  <=>  p = APEX_V + (s - APEX_S) F.
COR_X, COR_Z = (-105.0, 95.0), (-55.0, 100.0)  # coronal window (whole head width)
AX_Y = (-95.0, 95.0)  # axial window, anterior-posterior
FLD_X, FLD_Z = (-100.0, 45.0), (-38.0, 62.0)  # coronal window for the field figures


def subject_plane(axis, value, ra, rb, h=0.25):
    """Points (na, nb, 3) on the plane subject[axis] = value; a = subject x, b = z (coronal) or y (axial)."""
    a = np.arange(ra[0], ra[1] + 1e-6, h)
    b = np.arange(rb[0], rb[1] + 1e-6, h)
    Aa, Bb = np.meshgrid(a, b, indexing="ij")
    s = np.empty(Aa.shape + (3,))
    s[..., 0], s[..., axis] = Aa, value
    s[..., 2 if axis == 1 else 1] = Bb
    return a, b, s


def to_vol(s):
    return APEX_V + (np.asarray(s) - APEX_S) @ F


def to_subj(p):
    return APEX_S + (np.asarray(p) - APEX_V) @ F.T


def anat(s):
    """T1 and bone mask (labels 4, 7, 8) at subject points s (..., 3)."""
    t = _t1()
    q = s.reshape(-1, 3)
    t1 = map_coordinates(t["d"], (q @ t["inv"][:3, :3].T + t["inv"][:3, 3]).T, order=1)
    ijk = np.rint(q @ t["linv"][:3, :3].T + t["linv"][:3, 3]).astype(int)
    ok = np.all((ijk >= 0) & (ijk < t["lab"].shape), 1)
    lab = np.zeros(len(q), int)
    lab[ok] = t["lab"][ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
    return t1.reshape(s.shape[:-1]), np.isin(lab, (4, 7, 8)).reshape(s.shape[:-1])


def field_on(d, p, s, apex0=None):
    """Field p of run d at subject points s (NaN outside the run's grid).  With apex0, the points move with the
    run's bowl apex (it snaps to a grid point, so it differs by up to 0.15 mm between grids)."""
    v = to_vol(s.reshape(-1, 3))
    if apex0 is not None:
        v = v + (d["apex"] - apex0)
    out = map_coordinates(p.astype(np.float64), A.idx(d, v), order=1, mode="constant", cval=np.nan)
    return out.reshape(s.shape[:-1])


def orient(ax, axis):
    import matplotlib.patheffects as pe

    kw = dict(transform=ax.transAxes, color="white", fontsize=8, fontweight="bold", ha="center", va="center",
              zorder=10, path_effects=[pe.withStroke(linewidth=1.8, foreground="black")])
    ax.text(0.04, 0.93, "L", **kw)
    ax.text(0.96, 0.93, "R", **kw)
    ax.text(0.5, 0.96, "S" if axis == 1 else "A", **kw)
    ax.text(0.5, 0.04, "I" if axis == 1 else "P", **kw)
    ax.set_xlabel("x (left → right) [mm]")
    ax.set_ylabel("z (inferior → superior) [mm]" if axis == 1 else "y (posterior → anterior) [mm]")


def draw_bowl(ax, axis, beam=True, lw=2.2):
    """Bowl (and the cone to the focus) projected onto a coronal (axis 1) or axial (axis 2) plane.  The bowl's
    cross-section is taken in the beam-frame plane closest to the view plane."""
    j = 1 if axis == 1 else 0  # beam-frame y is ~superior, beam-frame x ~anterior
    th = np.linspace(-math.asin(AP / 2 / ROC), math.asin(AP / 2 / ROC), 100)
    p = np.tile(APEX_V, (th.size, 1))
    p[:, j] += ROC * np.sin(th)
    p[:, 2] -= ROC * (1 - np.cos(th))
    s = to_subj(p)
    k = 2 if axis == 1 else 1
    ax.plot(s[:, 0], s[:, k], color="#ffcc33", lw=lw)
    if beam:
        for e in (s[0], s[-1]):
            ax.plot([e[0], TGT_S[0]], [e[k], TGT_S[k]], color="#ffcc33", lw=0.7, ls="--")


def anat_panel(ax, axis, value, ra, rb, bone_fill=True):
    a, b, s = subject_plane(axis, value, ra, rb)
    t1, bone = anat(s)
    ext = [a[0], a[-1], b[0], b[-1]]
    ax.imshow(t1.T, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=np.percentile(t1, 99.5))
    if bone_fill:
        rgba = np.zeros(bone.T.shape + (4,))
        rgba[bone.T] = (0.35, 0.7, 1.0, 0.55)
        ax.imshow(rgba, origin="lower", extent=ext)
    ax.set_xlim(*ra)
    ax.set_ylim(*rb)
    ax.set_aspect("equal")
    return a, b, s, bone


def field_panel(ax, d, p, norm, y_cor, title, vmax=1.0, apex0=None, contour=True):
    """Field / norm over T1 on the coronal plane y = y_cor (subject space), skull outline in light blue."""
    a, b, s, bone = anat_panel(ax, 1, y_cor, FLD_X, FLD_Z, bone_fill=False)
    pl = field_on(d, p, s, apex0) / norm
    rgba = plt.get_cmap("inferno")(np.clip(np.nan_to_num(pl) / vmax, 0, 1))
    rgba[..., 3] = np.clip((np.nan_to_num(pl) / vmax - 0.03) / 0.22, 0, 1) * 0.92  # transparent below 3 %
    ax.imshow(np.transpose(rgba, (1, 0, 2)), origin="lower", extent=[a[0], a[-1], b[0], b[-1]])
    ax.contour(a, b, bone.T.astype(float), [0.5], colors="#9ad0ff", linewidths=0.5)
    if contour and np.isfinite(pl).any():
        ax.contour(a, b, np.nan_to_num(pl).T, [0.5 * np.nanmax(pl)], colors="cyan", linewidths=0.7)
    ax.plot(TGT_S[0], TGT_S[2], "+", color="#3dff6e", ms=8, mew=1.4)
    draw_bowl(ax, 1, beam=False, lw=1.6)
    ax.set_title(title, fontsize=8.5)
    orient(ax, 1)
    return pl


def focal_y(d, p):
    """Subject-space y of the run's -6 dB focal centroid (the coronal plane shown in the field figures)."""
    return float(to_subj(np.array(A.focal_centroid(d, p)))[1])


def fig_setup():
    f, axs = plt.subplots(1, 2, figsize=(7.4, 3.9), constrained_layout=True,
                          gridspec_kw=dict(width_ratios=[COR_Z[1] - COR_Z[0], AX_Y[1] - AX_Y[0]]))
    for ax, axis, val, rb, name in ((axs[0], 1, TGT_S[1], COR_Z, f"(a) coronal, y = {TGT_S[1]:.0f} mm (through the target)"),
                                    (axs[1], 2, TGT_S[2], AX_Y, f"(b) axial, z = {TGT_S[2]:.0f} mm (through the target)")):
        anat_panel(ax, axis, val, COR_X, rb)
        draw_bowl(ax, axis)
        k = 2 if axis == 1 else 1
        ax.plot(TGT_S[0], TGT_S[k], "+", color="#3dff6e", ms=10, mew=1.8)
        ax.annotate("left VIM\n(geometric focus)", (TGT_S[0], TGT_S[k]), xytext=(14, 14 if axis == 1 else -24),
                    textcoords="offset points", color="#3dff6e", fontsize=7)
        ax.set_title(name, fontsize=8.5)
        orient(ax, axis)
    axs[0].text(92, -52, "bowl: R 80 mm, 61 mm\naperture, 650 kHz", color="#ffcc33", fontsize=6.8, va="bottom",
                ha="right")
    axs[0].text(-102, -52, "blue: skull", color="#9ad0ff", fontsize=6.8, va="bottom")
    f.savefig(FIGS / "fig1_setup.png", dpi=200)
    plt.close(f)


GRIDS = ("0.35", "0.25", "0.2")
ROWS = (("kw", "k-Wave MATLAB"), ("wp", "FUSWarp"), ("ms", "mSOUND"))
NOT_RUN = {"kw0.2": "not run: needs ~30 GB\nof GPU memory\n(RTX 4090: 24 GB)"}
FINE = ("kw0.35", "kw0.25", "kw0.2", "wp0.35", "wp0.25", "wp0.2", "ms0.35", "ms0.25", "ms0.2")
STY = {"kw0.35": dict(color=KW_C, ls="--"), "kw0.25": dict(color=KW_C, ls="-"), "wp0.35": dict(color=WP_C, ls="--"),
       "wp0.25": dict(color=WP_C, ls="-."), "wp0.2": dict(color=WP_C, ls="-"), "ms0.35": dict(color=MS_C, ls="--"),
       "ms0.25": dict(color=MS_C, ls="-."), "ms0.2": dict(color=MS_C, ls="-")}
SOLVERS = (("k-Wave MATLAB", KW_C, "o"), ("FUSWarp", WP_C, "s"), ("mSOUND", MS_C, "^"))


def beam_profile(ax, data, ref, zz):
    """p_rms / free-field peak along the beam through the reference's focal peak, every fine-grid run."""
    a = data[ref]
    pk, loc = A.focal(a, a["p"])
    for k, sty in STY.items():
        if k not in data:
            continue
        d = data[k]
        pts = np.stack([np.full(zz.size, loc[0]), np.full(zz.size, loc[1]), zz], -1) + (d["apex"] - a["apex"])
        ax.plot(a["apex"][2] - zz, map_coordinates(d["p"], A.idx(d, pts), order=3) / d["water_focal"], lw=1,
                label=f"{d['solver'].replace(' MATLAB', '')} {d['dx']:g} mm" + (" (ref.)" if k == ref else ""), **sty)
    i = int(np.argmin(abs(a["xs"] - loc[0])))
    j = int(np.argmin(abs(a["ys"] - loc[1])))
    ax2 = ax.twinx()
    ax2.fill_between(a["apex"][2] - a["zs"], 0, 1 - a["poro"][i, j], color="0.85", lw=0)
    ax2.set_ylim(0, 3)
    ax2.set_yticks([])
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.axvline(a["apex"][2] - TGT[2], color="#2a9d55", lw=0.6)
    ax.set_xlim(a["apex"][2] - zz[-1], a["apex"][2] - zz[0])
    ax.set_xlabel("depth from the bowl apex along the beam [mm] (green: VIM target; grey: bone fraction)")
    ax.set_ylabel("p_rms ÷ free-field peak")


def _tsec(r):
    t = r["t_head"] + r["t_water"]
    return f"{t:,.0f} s" if t >= 10 else f"{t:.1f} s"


def fig_variants(data, ref="kw0.25"):
    """Calibrated head fields of k-Wave MATLAB, FUSWarp and mSOUND at 0.35, 0.25 and 0.2 mm on the coronal plane
    through the reference's focus, and the profile along the beam."""
    a = data[ref]
    yc = focal_y(a, a["p"])
    f = plt.figure(figsize=(7.4, 9.0), constrained_layout=True)
    gs = f.add_gridspec(4, 3, height_ratios=[1, 1, 1, 1.0])
    n = 0
    for r, (pre, solver) in enumerate(ROWS):
        for c, g in enumerate(GRIDS):
            k = pre + g
            ax = f.add_subplot(gs[r, c])
            lab = "abcdefghi"[n]
            n += 1
            if k not in data:
                anat_panel(ax, 1, yc, FLD_X, FLD_Z, bone_fill=False)
                ax.imshow(np.zeros((1, 1, 4)) + (0, 0, 0, 0.55), extent=[*FLD_X, *FLD_Z])
                ax.set_xlim(*FLD_X)
                ax.set_ylim(*FLD_Z)
                ax.text(0.5, 0.5, NOT_RUN.get(k, "not run"), transform=ax.transAxes, ha="center", va="center",
                        color="white", fontsize=7)
                ax.set_title(f"({lab}) {solver} {g} mm\n\n", fontsize=8)
                orient(ax, 1)
            else:
                d = data[k]
                field_panel(ax, d, d["p"], d["water_focal"], yc,
                            f"({lab}) {solver} {g} mm" + (" (reference)" if k == ref else "")
                            + f"\nfocal ÷ free field {A.focal(d, d['p'])[0] / d['water_focal']:.3f}"
                            + f"\ntime {_tsec(S['runs'][k])} (head + water{', CPU' if pre == 'ms' else ''})",
                            vmax=0.85,
                            apex0=a["apex"])
                ax.title.set_fontsize(8)
            if c:
                ax.set_ylabel("")
            if r < len(ROWS) - 1:
                ax.set_xlabel("")
    sm = plt.cm.ScalarMappable(cmap="inferno", norm=plt.Normalize(0, 0.85))
    f.colorbar(sm, ax=f.axes, shrink=0.55, label="p_rms ÷ free-field focal peak", location="right")
    ax = f.add_subplot(gs[3, :])
    beam_profile(ax, data, ref, np.arange(-55, 40, 0.05))
    ax.set_title("(j) along the beam through the focal peak of (b)")
    ax.legend(loc="upper left", frameon=False, fontsize=6.0, ncol=1, handlelength=2.2, labelspacing=0.25)
    f.savefig(FIGS / "fig3_head_fields.png", dpi=200)
    plt.close(f)


def exact_and_sim(d):
    e = np.load(EXACT_OUT / f"exact_dx{d['dx']:.3g}.npz")
    i0 = int(np.argmin(abs(d["xs"] - d["apex"][0])))
    j0 = int(np.argmin(abs(d["ys"] - d["apex"][1])))
    kz = np.searchsorted(d["zs"], e["z"][0] - 1e-6) + np.arange(len(e["z"]))
    nr = len(e["rho"])
    sim = d["pw"][i0][j0 + np.arange(nr)][:, kz]
    return e["rho"], e["z"], np.abs(e["p"]), sim


def fig_freefield(data, runs):
    f, axs = plt.subplots(2, 2, figsize=(7.4, 5.6), constrained_layout=True)
    ax = axs[0, 0]
    shown = [(k, STY[k]["color"], STY[k]["ls"]) for k in STY]
    r, z, ex, _ = exact_and_sim(data["kw0.25"])
    ax.plot(z, ex[0] / ex.max(), color=EX_C, lw=2.2, alpha=0.35, label="exact")
    for k, c, ls in shown:
        if k in data:
            r, z, ex, sim = exact_and_sim(data[k])
            ax.plot(z, sim[0] / sim.max(), color=c, ls=ls, lw=1, label=f"{data[k]['solver']} {data[k]['dx']:g} mm")
    ax.set_xlim(-62, 45)
    ax.set_xlabel("z [mm] (on the axis)")
    ax.set_ylabel("p ÷ own peak")
    ax.set_title("(a) free field along the axis")
    ax.axvline(TGT[2], color="#2a9d55", lw=0.6)
    ax = axs[0, 1]
    r, z, ex, _ = exact_and_sim(data["kw0.25"])
    kz = int(np.argmax(ex[0]))
    ax.plot(r, ex[:, kz] / ex.max(), color=EX_C, lw=2.2, alpha=0.35, label="exact")
    for k, c, ls in shown:
        if k in data:
            r, z, ex, sim = exact_and_sim(data[k])
            kk = int(np.argmin(abs(z - z[np.argmax(ex[0])])))
            ax.plot(r, sim[:, kk] / sim.max(), color=c, ls=ls, lw=1)
    ax.set_xlim(0, 12)
    ax.set_xlabel("distance from the axis [mm], in the exact focal plane")
    ax.set_title("(b) free field across the focus")
    h, l = axs[0, 0].get_legend_handles_labels()
    ax.legend(h, l, frameon=False, loc="upper right")
    for n, (key, lab) in enumerate((("focal_err", "(c) shape error in the focal region"),
                                    ("axial_peak_shift_mm", "(d) axial focus position − exact"))):
        ax = axs[1, n]
        for solver, c, mk in SOLVERS:
            ks = [k for k in FINE
                  if k in runs and runs[k]["solver"] == solver and runs[k].get("water_vs_exact")]
            dxs = [runs[k]["dx"] for k in ks]
            v = [runs[k]["water_vs_exact"][key] * (100 if key == "focal_err" else 1) for k in ks]
            ax.plot(dxs, v, marker=mk, color=c, label=solver)
        ax.set_xlabel("grid spacing dx [mm]")
        ax.set_title(lab)
        ax.invert_xaxis()
        if key == "focal_err":
            ax.set_ylabel("relative L2 [%]")
            ax.set_ylim(0, None)
        else:
            ax.axhline(0, color="0.6", lw=0.6)
            ax.set_ylabel("mm (+ = towards the bowl)")
        ax.legend(frameon=False)
    f.savefig(FIGS / "fig2_free_field.png", dpi=200)
    plt.close(f)


def fig_cost(runs, ref_key, fd_ref):
    ref = runs[ref_key]
    lab = f"k-Wave MATLAB {ref['dx']:g} mm"
    f, axs = plt.subplots(1, 3, figsize=(7.4, 2.9), constrained_layout=True)
    keys = {"k-Wave MATLAB": ("kw0.35", "kw0.25", "kw0.2"), "FUSWarp": ("wp0.35", "wp0.25", "wp0.2"),
            "mSOUND": tuple(f"ms{g}" for g in A.MS_GRIDS)}
    for solver, c, mk in SOLVERS:
        ks = [k for k in keys[solver] if k in runs and "ratio" in runs[k]]
        dx = [runs[k]["dx"] for k in ks]
        t = [runs[k]["t_head"] + runs[k]["t_water"] for k in ks]
        axs[0].plot(dx, [runs[k]["ratio"] for k in ks], marker=mk, color=c, label=solver + (" (CPU)" if solver == "mSOUND" else ""))
        for ax, vals in ((axs[1], [100 * fd_ref.get(k, {}).get("focal", np.nan) for k in ks]),
                         (axs[2], [runs[k][f"centroid_shift_vs_{ref_key}_mm"] for k in ks])):
            pts = [(ti, v, di) for ti, v, di in zip(t, vals, dx) if np.isfinite(v) and v > 0]
            ax.plot([q[0] for q in pts], [q[1] for q in pts], marker=mk, color=c, label=solver)
            for ti, v, di in pts:
                ax.annotate(f"{di:g}", (ti, v), textcoords="offset points", xytext=(4, 3), fontsize=6.5, color=c)
    axs[0].axhline(ref["ratio"], color="0.5", lw=0.7, ls="--")
    axs[0].invert_xaxis()
    axs[0].set_xlabel("dx [mm]")
    axs[0].set_title("(a) focal pressure ÷ free field")
    axs[0].legend(frameon=False, fontsize=6.8)
    for ax, tt, yl in ((axs[1], "(b) focal-region field error", "% vs " + lab),
                       (axs[2], "(c) focal position error", "mm vs " + lab)):
        ax.set_xscale("log")
        ax.set_ylim(0, None)
        ax.set_xlabel("run time, head + water [s]")
        ax.set_ylabel(yl)
        ax.set_title(tt)
        ax.set_xlim(8, 6000)
        tr = ref["t_head"] + ref["t_water"]
        ax.axvline(tr, color=KW_C, lw=0.7, ls=":")
        ax.text(tr * 0.92, 0.5, "reference run", rotation=90, transform=ax.get_xaxis_transform(), ha="right",
                va="bottom", fontsize=6.5, color=KW_C)
    f.savefig(FIGS / "fig5_cost.png", dpi=200)
    plt.close(f)


KWV_STY = {"kw{g}": ("α-power 2 (corrected script)", KW_C, "-"),
           "kwd{g}": ("α-power 1.1, CUDA binary: dispersion applied", "#e08a00", "--"),
           "kwn{g}": ("α-power 1.1, MATLAB solver: 'no_dispersion' on", "#2a9d55", "-.")}


def fig_kwave_dispersion(data, g="0.35", ref="kw0.35"):
    """k-Wave MATLAB with alpha_power 2 against the original alpha_power 1.1 with the dispersion term (CUDA binary,
    which ignores 'no_dispersion') and without it (MATLAB solver, which honours it): beam profile through the head and
    free field along the axis."""
    if not all(k.format(g=g) in data for k in KWV_STY):
        return
    a = data[ref]
    pk, loc = A.focal(a, a["p"])
    zz = np.arange(-55, 40, 0.05)
    f, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), constrained_layout=True)
    ax = axs[0]
    for kf, (lab, c, ls) in KWV_STY.items():
        d = data[kf.format(g=g)]
        pts = np.stack([np.full(zz.size, loc[0]), np.full(zz.size, loc[1]), zz], -1) + (d["apex"] - a["apex"])
        ax.plot(a["apex"][2] - zz, map_coordinates(d["p"], A.idx(d, pts), order=3) / d["water_focal"], ls, color=c,
                lw=1, label=lab)
    if f"wp{g}" in data:
        d = data[f"wp{g}"]
        pts = np.stack([np.full(zz.size, loc[0]), np.full(zz.size, loc[1]), zz], -1) + (d["apex"] - a["apex"])
        ax.plot(a["apex"][2] - zz, map_coordinates(d["p"], A.idx(d, pts), order=3) / d["water_focal"], ":", color=WP_C,
                lw=1, label="FUSWarp")
    ax.axvline(a["apex"][2] - TGT[2], color="#2a9d55", lw=0.6)
    ax.set_xlim(a["apex"][2] - zz[-1], a["apex"][2] - zz[0])
    ax.set_xlabel("depth from the bowl apex along the beam [mm]")
    ax.set_ylabel("p_rms ÷ free-field peak")
    ax.set_title(f"(a) through the head, {g} mm, along the beam")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)  # room for the legend above the curves
    ax.legend(frameon=False, fontsize=6.3, loc="upper left")
    ax = axs[1]
    r, z, ex, _ = exact_and_sim(a)
    ax.plot(z, ex[0] / ex.max(), color=EX_C, lw=2.2, alpha=0.35, label="exact")
    for kf, (lab, c, ls) in KWV_STY.items():
        r, z, ex, sim = exact_and_sim(data[kf.format(g=g)])
        ax.plot(z, sim[0] / sim.max(), ls, color=c, lw=1)
    ax.set_xlim(-45, 10)
    ax.axvline(TGT[2], color="#2a9d55", lw=0.6)
    ax.set_xlabel("z [mm] (on the axis)")
    ax.set_ylabel("p ÷ own peak")
    ax.set_title(f"(b) free field along the axis, {g} mm")
    ax.legend(frameon=False, fontsize=6.5)
    f.savefig(FIGS / "fig4_kwave_dispersion.png", dpi=200)
    plt.close(f)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    runs = S["runs"]
    data = {k: A.load(k) for k in runs}
    for k, d in data.items():
        if "water_focal" in runs[k]:
            d["water_focal"] = runs[k]["water_focal"]
    fig_setup()
    fig_variants(data)
    fig_freefield(data, runs)
    fig_kwave_dispersion(data)
    fig_cost(runs, "kw0.25", S.get("field_diff", {}).get("kw0.25", {}))
    print("figures in", FIGS)


if __name__ == "__main__":
    main()
