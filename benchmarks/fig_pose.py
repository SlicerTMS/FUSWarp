"""Figure of the pose-optimisation example (pose_ernie.py) -> benchmarks/results/figures/fig5_pose_fields.png

    python benchmarks/fig_pose.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import fig_ernie as FE  # noqa: E402
import pose_ernie as PE  # noqa: E402

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5})


def panel(ax, d, axis, value, ra, rb, title, vmax=0.85):
    FE.F, FE.APEX_S = d["F"], d["apex_s"]  # this run's frame (fig_ernie looks them up at call time)
    a, b, s, bone = FE.anat_panel(ax, axis, value, ra, rb, bone_fill=False)
    pl = FE.field_on(d, d["p"], s) / d["free"]
    rgba = plt.get_cmap("inferno")(np.clip(np.nan_to_num(pl) / vmax, 0, 1))
    rgba[..., 3] = np.clip((np.nan_to_num(pl) / vmax - 0.03) / 0.22, 0, 1) * 0.92
    ax.imshow(np.transpose(rgba, (1, 0, 2)), origin="lower", extent=[a[0], a[-1], b[0], b[-1]])
    ax.contour(a, b, bone.T.astype(float), [0.5], colors="#9ad0ff", linewidths=0.5)
    if np.isfinite(pl).any():
        ax.contour(a, b, np.nan_to_num(pl).T, [0.5 * np.nanmax(pl)], colors="cyan", linewidths=0.7)
    k = 2 if axis == 1 else 1
    ax.plot(FE.TGT_S[0], FE.TGT_S[k], "+", color="#3dff6e", ms=8, mew=1.4)
    FE.draw_bowl(ax, axis, beam=True, lw=1.6)
    ax.set_title(title, fontsize=7.5)
    FE.orient(ax, axis)
    FE.F, FE.APEX_S = np.array(FE.SET["frame_columns"]), np.array(FE.SET["apex_subject_mm"])


def fig_fields():
    """Coronal planes through the VIM: FUSWarp, k-Wave MATLAB, mSOUND and BabelViscoFDTD (columns) run at the same
    pose."""
    S = json.loads((PE.RES / "summary.json").read_text())
    COR = ((-105.0, 45.0), (-40.0, 62.0))
    titles = {
        ("script", "wp"): "FUSWarp,\ninitial placement",
        ("script", "kw"): "k-Wave MATLAB,\ninitial placement",
        ("script", "ms"): "mSOUND,\ninitial placement",
        ("script", "bb"): "BabelViscoFDTD,\ninitial placement",
        ("local", "wp"): "FUSWarp,\nlocal optimum",
        ("local", "kw"): "k-Wave at the\nFUSWarp local optimum",
        ("local", "ms"): "mSOUND at the\nFUSWarp local optimum",
        ("local", "bb"): "BabelViscoFDTD at the\nFUSWarp local optimum",
        ("glob", "wp"): "FUSWarp,\nglobal optimum",
        ("glob", "kw"): "k-Wave at the\nFUSWarp global optimum",
        ("glob", "ms"): "mSOUND at the\nFUSWarp global optimum",
        ("glob", "bb"): "BabelViscoFDTD at the\nFUSWarp global optimum",
    }
    cols = ("wp", "kw", "ms", "bb")
    f, axs = plt.subplots(3, len(cols), figsize=(7.4, 5.4), constrained_layout=True)
    for r, pose in enumerate(PE.POSES):
        for c, s in enumerate(cols):
            ax = axs[r, c]
            d = PE.load_run(pose, s)
            lab = "abcdefghijkl"[len(cols) * r + c]
            t = titles[(pose, s)]
            if d is None or s not in S[pose]:
                ax.text(0.5, 0.5, "not run yet", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(f"({lab}) {t}", fontsize=8)
                continue
            sep = "\n"
            panel(ax, d, 1, FE.TGT_S[1], *COR, f"({lab}) {t}:{sep}VIM {S[pose][s]['target']:.2f}")
            ax.title.set_fontsize(7)
            if c:
                ax.set_ylabel("")
            if r < 2:
                ax.set_xlabel("")
    sm = plt.cm.ScalarMappable(cmap="inferno", norm=plt.Normalize(0, 0.85))
    f.colorbar(sm, ax=axs, shrink=0.4, label="p_rms ÷ free-field focal peak", location="right")
    f.savefig(FE.FIGS / "fig5_pose_fields.png", dpi=200)
    plt.close(f)


if __name__ == "__main__":
    fig_fields()
    print("figures in", FE.FIGS)
