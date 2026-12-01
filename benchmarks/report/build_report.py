"""The report: k-Wave (MATLAB, corrected script) versus FUSWarp on the ernie head, with mSOUND and BabelViscoFDTD --
accuracy and speed on the same problem at 0.35, 0.25 and 0.2 mm, and a FUSWarp pose optimisation checked with k-Wave
and mSOUND.  Reads only benchmarks/results/.

    python benchmarks/report/build_report.py      -> benchmarks/results/kwave_vs_fuswarp_report.pdf
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer

import style as BR
from style import BOX, BUL, CAP, H1, H2, SUB, TITLE, P, bullets, fig, keybox, table

RES = Path(__file__).resolve().parents[1] / "results"
FIG = RES / "figures"
OUT_PDF = RES / "kwave_vs_fuswarp_report.pdf"
S = json.loads((RES / "ernie_summary.json").read_text())
R = S["runs"]
SET = S["setup"]
REF = "kw0.25"
FD = S["field_diff"][REF]
GRIDS = ("0.35", "0.25", "0.2")
SOLVER = {"kw": "k-Wave MATLAB", "wp": "FUSWarp", "ms": "mSOUND", "bb": "BabelViscoFDTD"}
MS_GRIDS = ("0.5", "0.35", "0.25", "0.2", "0.15", "0.125")
# GPU memory of the run that does not fit on the 24 GB RTX 4090: MATLAB k-Wave took 15.5 GB at 0.25 mm (binary log),
# all of it the grid, which scales as dx^-3
MEM = {"kw0.2": 30}
BD = S["kwave_media_650kHz"]["y1.1_dispersion"]["bone"]  # compact bone under k-Wave's dispersion term
WPS = [k for k in ("wp0.35", "wp0.25", "wp0.2") if k in R]


def pct(a, b):
    return 100 * (a / b - 1)


def fmt_t(t):
    return f"{t:,.0f} s" if t >= 10 else f"{t:.1f} s"


def tot(k):
    return R[k]["t_head"] + R[k].get("t_water", 0.0)


def name(k):
    return f"{SOLVER[k[:2]]} {k[2:]} mm" + (" (CPU)" if k.startswith("ms") else "")


def pos(k):
    return R[k][f"centroid_shift_vs_{REF}_mm"]


def wve(k, f):
    return R[k]["water_vs_exact"][f]


def grid_table(header, cells, widths, font=7.6):
    """Rows grouped by grid (0.35, 0.25, 0.2 mm), MATLAB / FUSWarp / mSOUND in each; runs that were not made get
    one spanning cell saying why."""
    rows, extra = [header], []
    for g in GRIDS:
        for pre in ("kw", "wp", "ms", "bb"):
            k = pre + g
            if k in R:
                rows.append([name(k)] + cells(k))
            else:
                rows.append([name(k), f"<font color='#777777'><i>not run: needs ≈ {MEM[k]} GB of GPU memory "
                                      f"(RTX 4090: 24 GB)</i></font>"] + [""] * (len(header) - 2))
                extra.append(("SPAN", (1, len(rows) - 1), (-1, len(rows) - 1)))
        if g != GRIDS[-1]:
            extra.append(("LINEBELOW", (0, len(rows) - 1), (-1, len(rows) - 1), 0.5, BR.colors.HexColor("#999999")))
    return table(rows, widths, font=font, extra=extra)


def on_page(c, doc):
    c.saveState()
    c.setFont("DV", 7.5)
    c.setFillColor(BR.colors.HexColor("#777777"))
    c.drawString(0.75 * inch, 0.5 * inch, "k-Wave (MATLAB) versus FUSWarp Comparison")
    c.drawRightString(letter[0] - 0.75 * inch, 0.5 * inch, f"{doc.page}")
    c.restoreState()


POSE_DIR = RES / "pose"


def beam_angles(n):
    """Elevation (+ up) and azimuth (+ anterior) of a subject-space beam direction (left to right), degrees."""
    n = np.asarray(n, float)
    return math.degrees(math.asin(n[2])), math.degrees(math.atan2(n[1], n[0]))


def deg(v):
    return f"{v:.0f}°".replace("-", "−")


def pose_section():
    """Section 5: FUSWarp pose optimisation of the script's bowl for the VIM, checked with the MATLAB script."""
    PS = json.loads((POSE_DIR / "summary.json").read_text())
    PR = json.loads((POSE_DIR / "pose.json").read_text())
    UB = json.loads((POSE_DIR / "unbounded.json").read_text())
    sc, lo, gl = PS["script"], PS["local"], PS["glob"]
    rr = PS["recip_run"]
    t_search = rr["t_run_s"] + PS["optimiser_s"]
    t_kw = lo["kw"]["t_head"]
    e0, a0 = beam_angles(PR["script"]["axis_subject"])
    e1, a1 = beam_angles(PR["local"]["axis_subject"])
    e2, a2 = beam_angles(PR["glob"]["axis_subject"])
    out = [P("5  Optimisation example: bowl pose for the VIM", H1), P(
        "<b>Initial placement</b> is the bowl as placed for Sections 1–4: geometric focus on the VIM, beam through the "
        "left temporal window (mostly left to right, 10° upwards and 7° backwards), and the bowl moved back along the "
        f"beam until at least 1 mm of gel clears the scalp (apex 80 mm from the VIM, minimum gel gap "
        f"{PR['script']['gel_gap_min_mm']:.1f} mm). The target is the centre of the left VIM, MNI (−14, −18, 0), "
        "treated as a point. Through this window the initial placement misses the VIM. Its focus lands "
        f"{sc['kw']['centroid_to_target_mm']:.0f} mm from the target, which receives only "
        f"{sc['kw']['target']:.3f} of the free-field focal pressure (k-Wave, 0.25 mm). A single element has no phases "
        "to steer, so the only controls are its pose: two tilts, two sideways shifts and the gel standoff. As in part 2 "
        "of the FUSWarp report (pose optimisation on a patient CT), FUSWarp searched for the pose that maximises the "
        "pressure at the VIM with at least 1 mm of gel between bowl and scalp, and the MATLAB script checked the result.")]
    out += bullets([
        f"<b>Objective by reciprocity.</b> One FUSWarp run with a point source at the VIM (0.25 mm, "
        f"{np.prod(rr['shape']) / 1e6:.0f} M cells covering every candidate pose, {rr['t_run_s']:.0f} s on the RTX 4090) "
        "gives the VIM pressure for any bowl pose as a sum of that field over the bowl surface, so each pose costs "
        f"milliseconds. At the initial placement it predicts {sc['recip']:.4f} of the free-field peak; the forward FUSWarp "
        f"run gives {sc['wp']['target']:.4f}.",
        "<b>Search.</b> L-BFGS over the five pose parameters (tilts within ±25°, shifts within ±10 mm, standoff 0–15 mm "
        "beyond the 1 mm gel limit), started at the initial placement. To look further afield, a tilt scan in 2.5° steps and "
        f"L-BFGS from its four best points. {PS['n_eval']:,} pose evaluations, {PS['optimiser_s']:.0f} s in all.",
        "<b>Check.</b> At each optimised pose the head was re-sliced in the bowl's own frame, so the corrected MATLAB "
        "script runs unchanged (bowl at its usual place, beam along −z). k-Wave, FUSWarp, mSOUND and BabelViscoFDTD forward runs at "
        "0.25 mm; the free field is that of the initial placement (same grid and bowl in a homogeneous medium).",
    ])

    out.append(fig(FIG / "fig5_pose_fields.png",
                   f"<b>Figure {FN_POSE}.</b> Calibrated fields on the coronal plane through the VIM (green +) at the initial "
                   "placement (top), the local optimum found from it (middle) and the best position of the global search "
                   "(bottom). Columns: FUSWarp; MATLAB k-Wave run at the same position, i.e. at the positions FUSWarp "
                   "found, as an independent check; mSOUND and BabelViscoFDTD at the same positions (they start 2 mm in "
                   "front of the bowl rim, so they show no field around the bowl). Yellow: the bowl and its focusing "
                   "cone, projected. Titles: pressure at the VIM ÷ free-field peak.", maxh=5.6 * inch))
    kr = [q["kw"]["target"] / q["wp"]["target"] for q in (sc, lo, gl)]
    mv = np.array(PR["glob"]["apex_subject_mm"]) - np.array(PR["script"]["apex_subject_mm"])
    out += bullets([
        f"<b>From the initial placement, gradient ascent stops at a local optimum.</b> A {PR['local']['axis_change_deg']:.1f}° "
        f"turn and an {PR['local']['apex_move_mm']:.0f} mm move raise the VIM pressure {lo['kw']['target'] / sc['kw']['target']:.1f}× "
        f"in k-Wave ({sc['kw']['target']:.3f} → {lo['kw']['target']:.3f}), but they do it by placing the VIM on the deep "
        f"tail of a stronger, still misplaced focus: its centroid is {lo['kw']['centroid_to_target_mm']:.0f} mm from the "
        f"target (Figure {FN_POSE}e, f). The objective rewards pressure at the VIM wherever the focus is, and from this start the "
        "nearest maximum is of that kind. As on the patient CT in part 2 of the FUSWarp report, a coarse scan of the "
        "tilts is needed before the gradient search.",
        f"<b>The global search puts the focus on the VIM.</b> Turning the beam {PR['glob']['axis_change_deg']:.0f}° (from "
        f"{deg(e0)} to {deg(e2)} elevation and {deg(a0)} to {deg(a2)} azimuth; apex {PR['glob']['apex_move_mm']:.0f} mm "
        f"away: {abs(mv[1]):.0f} mm {'anterior' if mv[1] > 0 else 'posterior'} and {abs(mv[2]):.0f} mm "
        f"{'superior' if mv[2] > 0 else 'inferior'}) centres the focus {gl['kw']['centroid_to_target_mm']:.1f} mm from the VIM, "
        f"and the VIM pressure becomes {gl['kw']['target']:.3f} of the free field in k-Wave, "
        f"{gl['kw']['target'] / sc['kw']['target']:.1f}× the initial placement (Figure {FN_POSE}i, j). At this pose the focus lands "
        "where the geometric focus is aimed (the VIM is "
        f"{PR['glob']['target_beyond_geometric_focus_mm']:.1f} mm beyond it and {PR['glob']['target_off_axis_mm']:.1f} mm "
        f"off the axis), whereas at the initial placement the head displaces it by {sc['kw']['centroid_to_target_mm']:.0f} mm. "
        f"The search stopped on its ±25° tilt limit, but with the limit lifted the optimum moves only to "
        f"{abs(UB['tilt_b_deg']):.0f}° and is {100 * (UB['f'] / UB['f_bounded'] - 1):.1f} % higher, so the limit costs "
        "nothing. Whether the bowl can sit there (ear, temporal muscle, hair) is a clinical question the model "
        "does not answer.",
        f"<b>k-Wave confirms the search.</b> At all three poses k-Wave ÷ FUSWarp at the VIM is "
        f"{min(kr):.2f}–{max(kr):.2f}, and the calibrated fields differ by "
        f"{100 * min(q['focal_region_diff'] for q in (sc, lo, gl)):.1f}–{100 * max(q['focal_region_diff'] for q in (sc, lo, gl)):.1f} % "
        "in the k-Wave focal region, the agreement of Section 3 at this grid. The reciprocity objective matches the "
        f"forward FUSWarp runs within {100 * max(abs(q['recip'] / q['wp']['target'] - 1) for q in (sc, lo, gl)):.1f} %.",
        "<b>mSOUND at the same poses</b> ranks them in the same order, but its VIM pressures are "
        f"{sc['ms']['target']:.3f}, {lo['ms']['target']:.3f} and {gl['ms']['target']:.3f} against k-Wave's "
        f"{sc['kw']['target']:.3f}, {lo['kw']['target']:.3f} and {gl['kw']['target']:.3f} "
        f"({sc['ms']['target'] / sc['kw']['target']:.1f}×, {lo['ms']['target'] / lo['kw']['target']:.2f}× and "
        f"{gl['ms']['target'] / gl['kw']['target']:.2f}×). Planned with mSOUND, the initial placement would look "
        f"{sc['ms']['target'] / sc['kw']['target']:.1f}× better than it is, so the gain of the optimised pose would "
        f"appear as {gl['ms']['target'] / sc['ms']['target']:.1f}× instead of {gl['kw']['target'] / sc['kw']['target']:.1f}×, "
        f"and at the optimised pose it puts the focus centroid {gl['ms']['centroid_to_target_mm']:.1f} mm from the VIM "
        f"(k-Wave {gl['kw']['centroid_to_target_mm']:.1f} mm). Its focal-region field differs from k-Wave's by "
        f"{100 * min(q['ms_focal_region_diff'] for q in (sc, lo, gl)):.0f}–{100 * max(q['ms_focal_region_diff'] for q in (sc, lo, gl)):.0f} %.",
        *([f"<b>BabelViscoFDTD at the same poses agrees with k-Wave.</b> Its VIM pressures are "
           f"{sc['bb']['target']:.3f}, {lo['bb']['target']:.3f} and {gl['bb']['target']:.3f} (k-Wave "
           f"{sc['kw']['target']:.3f}, {lo['kw']['target']:.3f} and {gl['kw']['target']:.3f}), and its calibrated "
           f"fields differ from k-Wave's by {100 * min(q['bb_focal_region_diff'] for q in (sc, lo, gl)):.1f}–"
           f"{100 * max(q['bb_focal_region_diff'] for q in (sc, lo, gl)):.1f} % in the k-Wave focal region, so "
           f"it confirms the optimised pose and its gain ({gl['bb']['target'] / sc['bb']['target']:.1f}×; k-Wave "
           f"{gl['kw']['target'] / sc['kw']['target']:.1f}×)."]
          if all("bb" in q for q in (sc, lo, gl)) else []),
        f"<b>Cost.</b> FUSWarp's whole search (reciprocal run {rr['t_run_s']:.0f} s + optimiser {PS['optimiser_s']:.0f} s, "
        f"{t_search / 60:.0f} min) took less time than one k-Wave head run at 0.25 mm ({t_kw / 60:.0f} min). A k-Wave "
        "grid search over the five parameters with 5 values each would need 3,125 such runs, about "
        f"{3125 * t_kw / 86400:.0f} days on this GPU.",
    ])
    out[:2] = [KeepTogether(out[:2])]  # heading with its first paragraph
    return out


def pose_summary():
    PS = json.loads((POSE_DIR / "summary.json").read_text())
    PR = json.loads((POSE_DIR / "pose.json").read_text())
    sc, lo, gl = PS["script"], PS["local"], PS["glob"]
    return (f"<b>Pose optimisation.</b> The initial placement (geometric focus on the VIM) gives the VIM only {sc['kw']['target']:.3f} of the "
            f"free-field pressure; its focus lands {sc['kw']['centroid_to_target_mm']:.0f} mm away. FUSWarp's reciprocity "
            f"search ({(PS['recip_run']['t_run_s'] + PS['optimiser_s']) / 60:.0f} min) finds a pose, the beam turned "
            f"{PR['glob']['axis_change_deg']:.0f}°, that centres the focus on the VIM and raises its pressure to "
            f"{gl['kw']['target']:.3f} ({gl['kw']['target'] / sc['kw']['target']:.1f}×) in MATLAB k-Wave run at that pose. "
            f"A purely local search from the initial placement reaches only {lo['kw']['target'] / sc['kw']['target']:.1f}×.")


def pose_conclusion():
    PS = json.loads((POSE_DIR / "summary.json").read_text())
    sc, lo, gl = PS["script"], PS["local"], PS["glob"]
    return ("FUSWarp is fast enough for treatment planning: one reciprocal run and a few minutes of search find a "
            f"bowl pose that puts the focus on the VIM and raises its pressure {gl['kw']['target'] / sc['kw']['target']:.1f}×, "
            "confirmed by MATLAB k-Wave at that pose. The search needs a coarse global scan; gradient ascent from the "
            "initial placement alone stops at a local optimum.")


def free_field_focus():
    """Exact free field of the bowl at 0.2 mm (analyze_ernie.py): peak shift from the geometric focus towards the
    bowl, -6 dB width across and length along the axis, in mm."""
    return S["free_field_exact"]


# numbers of the speed table and the last two figures
TN_SPEED = 6
FN_COST, FN_POSE = 4, 5


BBS = [k for k in ("bb0.35", "bb0.25", "bb0.2") if k in R]  # BabelViscoFDTD runs
BB_CHECK = {(c["medium"], c["QCorrection"]): c for c in json.loads((RES / "babel_check.json").read_text())}


def lst(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def grids(keys):
    return lst([R[k]["dx"].__format__("g") for k in keys]) + " mm"


def conv():
    v = [R[k]["ratio"] for k in ("kw0.35", "kw0.25", "wp0.35", "wp0.25", "wp0.2", *BBS)]
    return min(v), max(v)


def bb_summary():
    b = R["bb0.25"]
    return (f"<b>BabelViscoFDTD</b> (the GPU finite-difference solver of BabelBrain, given the same fluid medium and an "
            f"exact source plane) agrees with k-Wave: {b['ratio']:.3f} of the free field at 0.25 mm, with a "
            f"{100 * FD['bb0.25']['focal']:.1f} % focal-region error and the focus within {pos('bb0.25'):.2f} mm. It "
            f"takes {tot('bb0.25'):,.0f} s at 0.25 mm: {tot('kw0.25') / tot('bb0.25'):.1f}× less than k-Wave and "
            f"{tot('bb0.25') / tot('wp0.25'):.0f}× more than FUSWarp on the same grid.")


def build():
    k35, ref, w35, w25, w2 = R["kw0.35"], R[REF], R["wp0.35"], R["wp0.25"], R["wp0.2"]
    ms25 = R["ms0.25"]
    lo, hi = conv()
    fs = []

    # ------------------------------------------------------------------------------------------ title + summary
    fs += [Spacer(1, 0.2 * inch),
           P("k-Wave (MATLAB) versus FUSWarp Comparison", TITLE),
           P("Accuracy and speed on the same grid, medium and transducer, with mSOUND and BabelViscoFDTD (BabelBrain)<br/>"
             "as further solvers, and a FUSWarp pose optimisation checked with the other three", SUB),
           P("<b>Lipeng Ning, Michael Young, Steve Pieper</b>", SUB), P("November 2026", SUB), Spacer(1, 0.16 * inch)]
    summary = [
        "<b>Compared on 0.35, 0.25 and 0.2 mm grids.</b> FUSWarp, mSOUND and BabelViscoFDTD ran on all three, MATLAB k-Wave on 0.35 and "
        "0.25 mm. MATLAB k-Wave at 0.2 mm needs about 30 GB of GPU memory, more than the 24 GB available, so it was "
        "not run.",
        f"<b>In water</b>, against the exact solution, MATLAB k-Wave's focal-region error is "
        f"{100 * wve('kw0.35', 'focal_err'):.2f} % and {100 * wve('kw0.25', 'focal_err'):.2f} % at 0.35 and 0.25 mm; "
        f"FUSWarp's is {100 * wve('wp0.35', 'focal_err'):.1f} %, {100 * wve('wp0.25', 'focal_err'):.1f} % and "
        f"{100 * wve('wp0.2', 'focal_err'):.2f} % at 0.35, 0.25 and 0.2 mm.",
        f"<b>Through the head</b>, against MATLAB k-Wave at 0.25 mm, all runs give {lo:.3f}–{hi:.3f} of the free-field "
        f"peak. MATLAB k-Wave at 0.35 mm and FUSWarp at 0.25 mm are equally close to the reference "
        f"({100 * FD['kw0.35']['focal']:.1f} % focal-region error each; focus within {pos('wp0.25'):.2f} mm). "
        f"FUSWarp at 0.35 mm is not converged ({100 * FD['wp0.35']['focal']:.1f} %, focus {pos('wp0.35'):.1f} mm "
        f"off); at 0.2 mm it is {100 * FD['wp0.2']['focal']:.1f} %.",
        f"<b>mSOUND</b> (one-way frequency-domain marching, on the CPU) takes {tot('ms0.25'):.0f} s at 0.25 mm and is "
        f"exact in water, but through the skull it overestimates the focal pressure: {ms25['ratio']:.3f} of the free "
        f"field at 0.25 mm ({pct(ms25['ratio'], ref['ratio']):+.0f} %), rising to {R['ms0.125']['ratio']:.3f} as its "
        f"grid is refined to 0.125 mm, with a {100 * FD['ms0.25']['focal']:.0f} % focal-region error.",
        f"<b>FUSWarp is {tot('kw0.35') / tot('wp0.35'):.0f}× and {tot('kw0.25') / tot('wp0.25'):.0f}× faster</b> "
        f"than MATLAB k-Wave on the same 0.35 and 0.25 mm grids. At equal accuracy (FUSWarp 0.25 mm against "
        f"MATLAB 0.35 mm) it takes {tot('wp0.25'):.0f} s against {tot('kw0.35'):,.0f} s, "
        f"{tot('kw0.35') / tot('wp0.25'):.0f}× faster.",
        *([bb_summary()] if "bb0.25" in R else []),
        pose_summary(),
    ]
    fs.append(keybox([P("<b>Summary</b>", BOX),
                      *[Paragraph(t, BR.ParagraphStyle("kb", parent=BUL, fontSize=9, leading=12.6), bulletText="•")
                        for t in summary]]))
    fs.append(Spacer(1, 0.12 * inch))

    # ------------------------------------------------------------------------------------------ 1 set-up
    fs.append(P("1  Question and set-up", H1))
    fs.append(P(
        "Four solvers solve the same problem: a 650 kHz focused bowl (80 mm focal length, 61 mm aperture) "
        "aimed through the left temporal bone at the left VIM of the SimNIBS example subject <b>ernie</b>. "
        "(1) <b>k-Wave MATLAB</b>: the MATLAB script <i>kwave_example_Connectome1007.m</i> from Bastien Guerin's lab "
        "(k-Wave 1.4 toolbox) with its "
        "recording of p_rms corrected (Table 3). (2) <b>FUSWarp</b>, developed based on Steve Pieper's TMSWarp. (3) <b>mSOUND</b> (Gu and Jing), an open-source "
        "MATLAB toolbox that marches the field at one frequency through the head along the beam. (4) "
        "<b>BabelViscoFDTD</b> (Pichardo), the GPU finite-difference solver of the BabelBrain planning software "
        "(Pichardo, IEEE TUFFC 2023), "
        "called from Python with BabelBrain's settings. All four use the script's grid, medium and bowl position; only "
        "the solver set-up differs (Table 3). Each run had the RTX 4090 (k-Wave, FUSWarp, BabelViscoFDTD) or the CPU "
        "(mSOUND) to itself."))
    tb = SET["porosity"]
    fs += bullets([
        "<b>Head.</b> ernie's tissue labels (charm, 1 mm) turned into the 1 mm porosity volume the script reads, in a "
        "frame aligned with the beam (<i>ernie_setup.py</i>). Each voxel is the mean of 4 × 4 × 4 label samples, so bone "
        "edges have partial volume as a CT-derived porosity would.",
        f"<b>Target and beam.</b> Left VIM, MNI (−14, −18, 0), at the bowl's geometric focus, {SET['apex_to_target_mm']:.0f} mm "
        f"from the bowl apex and {SET['target_below_scalp_mm']:.0f} mm below the scalp. The beam runs mostly left to "
        f"right, tilted 10° upwards and 7° backwards. Mean bone path over the aperture: {SET['mean_bone_path_mm']:.1f} mm.",
        "<b>Transducer.</b> The script's single-element focused bowl (Table 1): a spherical cap of 80 mm radius and "
        "61 mm aperture, driven at 650 kHz as a continuous wave. The whole cap moves in phase with uniform strength; "
        "how each solver puts it on the grid is in Table 3.",
        "<b>Medium.</b> The script's linear maps between its brain and bone values (Table 2). Bone porosities were "
        "chosen to give the ITRUSST speeds (compact 2800 m/s, spongy 2300 m/s). Scalp and coupling medium get the "
        "brain values, as in the script.",
        "<b>Grids.</b> The script's grid region, cropped to 20 mm around the bowl laterally, PML outside, at "
        f"0.35, 0.25 and 0.2 mm: {k35['cells_M']:.0f}, {ref['cells_M']:.0f} and {w2['cells_M']:.0f} M cells, "
        f"{2.379 / 0.35:.1f}, {2.379 / 0.25:.1f} and {2.379 / 0.2:.1f} points per wavelength in brain. Which runs "
        "fit on the GPU: Section 2.",
    ])
    ff = free_field_focus()
    lam = 1546.3 / 650e3 * 1e3
    cap_h = 80 - math.sqrt(80 ** 2 - 30.5 ** 2)
    zc = 1046 * 1546.3
    w_rms, h_rms = ref["water_focal"], ref["focal"]
    rows = [["Property", "Value"],
            ["Type", "single-element spherically focused bowl (spherical cap), continuous wave"],
            ["Frequency", f"650 kHz; wavelength {lam:.2f} mm in brain and coupling medium (1546 m/s)"],
            ["Radius of curvature (geometric focal length)", "80 mm"],
            ["Aperture diameter", f"61 mm; F-number {80 / 61:.2f}; cap depth {cap_h:.1f} mm; radiating area "
                                  f"{2 * math.pi * 80 * cap_h / 100:.1f} cm²"],
            ["Placement", f"over the left temporal bone, apex {SET['apex_to_target_mm']:.0f} mm from the left VIM, "
                          "geometric focus on the VIM"],
            ["Free-field focus (exact, coupling medium)", f"peak {abs(ff['shift']):.1f} mm in front of the geometric "
             f"focus (towards the bowl); −6 dB focal zone {ff['width']:.1f} mm wide and {ff['length']:.0f} mm long; "
             f"focal gain of an ideal bowl kh = {2 * math.pi / lam * cap_h:.0f}"],
            ["Drive in the script", "p0 = 60 kPa, the amplitude of k-Wave's additive pressure source on the bowl "
             "voxels (not a surface pressure)"],
            ["Focal pressure at that drive (MATLAB k-Wave 0.25 mm)",
             f"free field {w_rms / 1e3:.0f} kPa rms ({w_rms * math.sqrt(2) / 1e3:.0f} kPa peak, I<sub>SPPA</sub> "
             f"{w_rms ** 2 / zc / 1e4:.1f} W/cm²); through the skull {h_rms / 1e3:.0f} kPa rms "
             f"({h_rms * math.sqrt(2) / 1e3:.0f} kPa peak, I<sub>SPPA</sub> {h_rms ** 2 / zc / 1e4:.1f} W/cm², MI "
             f"{h_rms * math.sqrt(2) / 1e6 / math.sqrt(0.65):.2f})"]]
    fs.append(KeepTogether([P("<b>Table 1.</b> Transducer. The results below are given relative to the free-field "
                              "focal pressure, so they do not depend on the drive; the pressures in the last row scale "
                              "with p0 (intensities with p0²).", CAP),
                            table(rows, [0.3, 0.7], font=7.8)]))
    fs.append(Spacer(1, 6))
    a_cmp = 0.5909 * tb["7"] + 4.7385 * (1 - tb["7"])
    a_spg = 0.5909 * tb["8"] + 4.7385 * (1 - tb["8"])
    rows = [["Tissue", "Porosity", "Speed (m/s)", "Density (kg/m³)", "Absorption at 650 kHz (dB/cm)"],
            ["Brain, scalp, coupling medium", "1", "1546", "1046", f"{0.5909 * 0.65 ** 1.1:.2f}"],
            ["Spongy bone (diploë)", f"{tb['8']:.3f}", "2300", f"{1046 * tb['8'] + 1908 * (1 - tb['8']):.0f}",
             f"{a_spg * 0.65 ** 1.1:.2f}"],
            ["Compact bone", f"{tb['7']:.3f}", "2800", f"{1046 * tb['7'] + 1908 * (1 - tb['7']):.0f}",
             f"{a_cmp * 0.65 ** 1.1:.2f}"]]
    fs.append(KeepTogether([P("<b>Table 2.</b> Acoustic properties from the script's maps, c = 1546 ψ + 3515 (1 − ψ), "
                              "ρ = 1046 ψ + 1908 (1 − ψ), α = [0.59 ψ + 4.74 (1 − ψ)] f<super>1.1</super> "
                              "dB/(cm MHz<super>1.1</super>) for porosity ψ.", CAP),
                            table(rows, [0.32, 0.12, 0.13, 0.16, 0.27])]))
    fs.append(Spacer(1, 6))
    fs.append(fig(FIG / "fig1_setup.png",
                  "<b>Figure 1.</b> ernie's T1 image in scanner space, (a) coronal and (b) axial, both through the "
                  "target, in neurological convention (subject's left on the left). Skull in blue, the left VIM target "
                  "at the geometric focus in green, and the bowl with its focusing cone in yellow (projected onto each "
                  "plane).", maxh=3.5 * inch))

    # ------------------------------------------------------------------------------------------ 2 implementations
    fs.append(KeepTogether([P("2  The solvers", H1), *bullets([
        "<b>mSOUND is a one-way method.</b> Its frequency-specific mixed-domain method (FSMDM) steps the 650 kHz "
        "field from plane to plane along the beam: a step in the wavenumber domain for the reference medium, plus a "
        "correction for the local medium in the spatial domain. Waves travelling back towards the bowl are left out, "
        "or added afterwards as reflections of a chosen order. The MMDM correction for strongly heterogeneous media "
        "adjusts the phase speed to the local medium and multiplies the field by the normal-incidence transmission "
        "coefficient at every step. It needs no time steps and no settling, so one run takes seconds to minutes on "
        "the CPU. mSOUND has no GPU version.",
        "<b>mSOUND starts from a plane, not the bowl.</b> The march cannot pass the bowl, so it starts on the grid "
        "plane 2 mm in front of the bowl rim, with the exact free field of the bowl there (the same integral as the "
        "exact solution of Section 3). The whole bowl lies behind this plane and all the bone in front of it (the "
        "nearest bone is 7 mm further on; scalp and coupling medium share the brain values), so the plane carries the "
        "bowl's complete field: the source is exact.",
        "<b>BabelViscoFDTD solves the viscoelastic equations.</b> Velocity and stress on a staggered grid, 4th order "
        "in space and 2nd in time like FUSWarp, with shear waves and one relaxation mechanism for the absorption, "
        "fitted at 650 kHz with the phase speed corrected to its nominal value. The script's medium is a fluid, so the "
        "shear speed is 0 everywhere (BabelBrain itself gives bone a shear speed). The porosity is quantised in steps "
        f"of 0.001 into {R['bb0.25']['n_materials']} material labels (at most 1 m/s of sound speed). BabelBrain's other settings are kept: "
        "a PML of 12 cells, AlphaCFL 0.5 with the time step rounded to a whole number of steps per period, single "
        "precision. BabelBrain multiplies the Q of its CT-derived bone by 3, part of its CT calibration; here the "
        "absorption is prescribed, and with factor 1 BabelViscoFDTD reproduces it: in homogeneous compact bone "
        f"{BB_CHECK[('bone', 1.0)]['phase_speed']:.0f} m/s and {BB_CHECK[('bone', 1.0)]['alpha_Np_m']:.1f} Np/m "
        f"(nominal 3515 m/s, {BB_CHECK[('bone', 1.0)]['alpha_nominal_Np_m']:.1f} Np/m), in brain "
        f"{BB_CHECK[('brain', 1.0)]['phase_speed']:.0f} m/s and {BB_CHECK[('brain', 1.0)]['alpha_Np_m']:.2f} Np/m "
        f"(1546 m/s, {BB_CHECK[('brain', 1.0)]['alpha_nominal_Np_m']:.2f}); factor 3 would give bone "
        f"{BB_CHECK[('bone', 3.0)]['alpha_Np_m']:.1f} Np/m.",
        "<b>BabelViscoFDTD starts from a plane, as in BabelBrain.</b> BabelBrain computes the transducer's Rayleigh "
        "field on a plane in front of the head and applies it there as a particle-velocity source. Here the plane is "
        "mSOUND's, with the exact free field. A velocity source adds a force on the plane, and the forward wave of a "
        "force sheet carries the pressure it is driven with, so the field in front of the plane is exact up to the "
        "grid. The domain runs from the source plane (2 cells and the PML behind it) to the bottom of the script's "
        f"grid, with 12 PML cells on every side: {lst([format(R[k]['cells_M'], '.0f') for k in BBS])} M cells at "
        f"{grids(BBS)}.",
        "<b>'no_dispersion' is ignored.</b> The k-Wave toolbox writes only alpha_coeff and alpha_power to the binary's "
        "input file, so the binary always adds the dispersion term 1/c(ω) = 1/c<sub>0</sub> + α/ω · tan(πy/2). At "
        f"α-power 1.1 k-Wave's equation then gives compact bone {BD['phase_speed']:.0f} instead of {BD['c0']:.0f} m/s "
        "at 650 kHz (roots of its plane-wave dispersion relation). At α-power 2 the term is zero, which is "
        "why the corrected script uses it, with the coefficient rescaled so that the absorption "
        "at 650 kHz is unchanged. α-power 2 needs a small time step to stay stable. MATLAB's own solver "
        "(kspaceFirstOrder3D on gpuArray, without 'SaveToDisk') does honour 'no_dispersion'.",
        "<b>GPU memory.</b> k-Wave's pseudospectral method needs FFT workspaces and k-space operators on top of the "
        f"fields: MATLAB k-Wave took 15.5 GB for {ref['cells_M']:.0f} M cells at 0.25 mm, so 0.2 mm would need about "
        f"{MEM['kw0.2']} GB, more than the 24 GB of the RTX 4090. FUSWarp keeps only the fields, the medium and two "
        "lock-in sums per cell and computes the drive signal at each step, so it fits at 0.2 mm. BabelViscoFDTD, "
        f"with its 15 viscoelastic fields, used about 17 GB at 0.2 mm ({R['bb0.2']['cells_M']:.0f} M cells; "
        "nvidia-smi during the run), so it fits too.",
    ])]))

    fs.append(Spacer(1, 4))
    fs.append(KeepTogether([P(
        "<b>Table 3.</b> Set-up of each solver. Rows marked * change the result.", CAP), table([
        ["", "k-Wave MATLAB (corrected script)", "FUSWarp", "mSOUND", "BabelViscoFDTD"],
        ["Front end → solver", "k-Wave 1.4 toolbox, 'SaveToDisk' → kspaceFirstOrder-CUDA v1.3 (k-space "
         "pseudospectral)", "own solver: 4th-order staggered FDTD, 2nd-order leapfrog (NVIDIA Warp)",
         "mSOUND v01 toolbox: Forward3D_fund (FSMDM) with the MMDM correction and the edge absorbing layer; "
         "MATLAB on the CPU", "BabelViscoFDTD 1.2.6 (Python, CUDA via CuPy): viscoelastic 4th-order staggered "
         "FDTD, 2nd order in time; shear speed 0"],
        ["Source *", "voxelised bowl (makeBowl): grid points within half a cell of the cap, one shared signal",
         "cap sampled at dx/2 and spread to the neighbouring grid points; signal computed at each step",
         "exact free field of the cap on the plane 2 mm in front of the rim",
         "the same exact plane, as a particle-velocity source (BabelBrain's way)"],
        ["Absorption", "α-power 2 with α(650 kHz) unchanged", "damping 2αc at 650 kHz",
         "α-power 2 with α(650 kHz) unchanged (no dispersion)",
         "one relaxation mechanism fitted at 650 kHz; phase speed corrected"],
        ["Time step", "200 steps per period",
         f"CFL 0.45 ({w35['steps_per_period']:.0f}–{w2['steps_per_period']:.0f} steps per period, 0.35–0.2 mm)",
         "none (single frequency); march step dz = dx",
         f"AlphaCFL 0.5, rounded to whole steps per period "
         f"({lst([format(R[k]['steps_per_period'], '.0f') for k in BBS])} at {grids(BBS)})"],
        ["Output *", "3-cycle ramp, p_rms over the last 10 of 30 + 10 periods after one grid crossing",
         "2-cycle ramp, lock-in amplitude ÷ √2 over the last 4 of 10 periods after one crossing",
         "complex amplitude ÷ √2; no reflections (order 0)",
         "4-cycle ramp (as BabelBrain), p_rms over the last 4 of 12 periods after one crossing"],
        ["Calibration", "water run, same grid", "water run, same grid and time step", "water run, same grid",
         "water run, same grid and time step"],
    ], [0.1, 0.24, 0.22, 0.22, 0.22], font=6.8)]))

    # ------------------------------------------------------------------------------------------ 3 accuracy
    fs.append(P("3  Accuracy", H1))
    fs.append(P(
        "Accuracy is measured two ways. <b>In water</b> (homogeneous coupling medium), against the exact field of the "
        "bowl: the free-space Green's function integrated over the cap (<i>exact_ernie.py</i>), compared in the plane "
        "through the axis after the best overall scale. <b>Through the head</b> there is no exact solution, so each "
        f"calibrated field (head ÷ its own free-field focal peak) is compared with MATLAB k-Wave at {ref['dx']:g} mm, "
        "the finest k-Wave run. Fields are sampled on a common 0.5 mm lattice at the same positions relative to each run's "
        "bowl, in the focal region (above half the reference peak) and the intracranial beam region."))
    t3 = grid_table(["Run", "Points per wavelength", "Field error, whole plane", "Field error, focal region",
                     "Axial focus − exact"],
                    lambda k: [f"{2.379 / R[k]['dx']:.1f}", f"{100 * wve(k, 'plane_err'):.2f} %",
                               f"{100 * wve(k, 'focal_err'):.2f} %", f"{wve(k, 'axial_peak_shift_mm'):+.2f} mm"],
                    [0.25, 0.15, 0.2, 0.2, 0.2], font=7.8)
    fs.append(KeepTogether([P("In water, against the exact solution", H2), P(
        "<b>Table 4.</b> Free field against the exact solution. Field error = relative L2 after the best scale; "
        "focal region = above half the exact peak.", CAP), t3]))
    fs.append(Spacer(1, 6))
    fs.append(fig(FIG / "fig2_free_field.png",
                  "<b>Figure 2.</b> Free field. (a) Along the axis and (b) across the focus, each curve divided by its "
                  "own peak; exact solution in grey. (c) Shape error in the focal region and (d) axial position of "
                  "the focus, against grid spacing.", maxh=4.3 * inch))
    fs += bullets([
        f"<b>MATLAB k-Wave</b> is close to exact in the focal region ({100 * wve('kw0.35', 'focal_err'):.2f} % at "
        f"0.35 mm, {100 * wve('kw0.25', 'focal_err'):.2f} % at 0.25 mm): the k-space method has no phase-speed error "
        "in a homogeneous medium. Its voxelised bowl is a staircase, which adds ripple near the transducer: "
        f"{100 * wve('kw0.35', 'plane_err'):.1f} % and {100 * wve('kw0.25', 'plane_err'):.1f} % over the whole plane.",
        f"<b>FUSWarp</b> has a phase-speed error that falls with the grid: focal-region error "
        f"{100 * wve('wp0.35', 'focal_err'):.1f} %, {100 * wve('wp0.25', 'focal_err'):.1f} % and "
        f"{100 * wve('wp0.2', 'focal_err'):.2f} % at 0.35, 0.25 and 0.2 mm, with the axial focus within "
        f"{max(abs(wve(k, 'axial_peak_shift_mm')) for k in WPS):.2f} mm of the exact one. Its smoother bowl gives a "
        f"lower whole-plane error than MATLAB k-Wave from 0.25 mm ({100 * wve('wp0.25', 'plane_err'):.1f} % and "
        f"{100 * wve('wp0.2', 'plane_err'):.2f} %).",
        f"<b>mSOUND</b> is exact in water by construction ({100 * wve('ms0.25', 'focal_err'):.2f} % focal-region "
        "error): its source plane is the exact field, and in a homogeneous medium its wavenumber-domain step is exact. "
        f"The whole-plane error ({100 * wve('ms0.25', 'plane_err'):.1f} %) is the weak field at wide angles near the "
        "source plane, which the toolbox filters out. In water, mSOUND checks only the set-up; its accuracy shows "
        "in the head.",
        f"<b>BabelViscoFDTD</b> starts from the same exact plane, so its error in water is that of its grid: "
        f"{lst([format(100 * wve(k, 'focal_err'), '.1f') for k in BBS])} % in the focal region at {grids(BBS)}, "
        "close to FUSWarp's, as expected of two 4th-order staggered schemes, with the axial focus within "
        f"{max(abs(wve(k, 'axial_peak_shift_mm')) for k in BBS):.2f} mm of the exact one.",
    ])

    t4 = grid_table(["Run", "Focal ÷ free field", "vs ref.", "Field error, focal region", "Field error, beam region",
                     "Focal position error", "Solver time, head + water"],
                    lambda k: [f"{R[k]['ratio']:.3f}"] + (["ref.", "–", "–", "–"] if k == REF else [
                        f"{pct(R[k]['ratio'], ref['ratio']):+.1f} %", f"{100 * FD[k]['focal']:.1f} %",
                        f"{100 * FD[k]['region']:.1f} %", f"{pos(k):.2f} mm"]) + [fmt_t(tot(k))],
                    [0.22, 0.12, 0.09, 0.14, 0.14, 0.13, 0.16])
    fs.append(KeepTogether([P("Through the head", H2), P(
        f"<b>Table 5.</b> Calibrated head fields (head ÷ own free-field focal peak). Reference: MATLAB k-Wave "
        f"{ref['dx']:g} mm, the finest k-Wave run. Field errors are relative L2; focal position error = distance "
        "between the centroids of the −6 dB focal regions. Solver time: k-Wave, FUSWarp and BabelViscoFDTD on the RTX 4090, mSOUND "
        f"on the CPU (16 cores); details in Table {TN_SPEED}.", CAP), t4]))
    fs += bullets([
        f"<b>MATLAB k-Wave at 0.35 mm</b> is within {abs(pct(k35['ratio'], ref['ratio'])):.1f} % of the 0.25 mm "
        f"focal pressure, with a {100 * FD['kw0.35']['focal']:.1f} % focal-region error and the focus "
        f"{pos('kw0.35'):.2f} mm away: on this head, k-Wave is converged to about 1 % at 0.35 mm.",
        f"<b>FUSWarp at 0.35 mm</b> (6.8 points per wavelength) is not yet converged: its focal pressure is close "
        f"({pct(w35['ratio'], ref['ratio']):+.1f} %) because the head and water runs share the same phase error, but "
        f"its field differs by {100 * FD['wp0.35']['focal']:.1f} % in the focal region and its focus is "
        f"{pos('wp0.35'):.2f} mm towards the bowl (Figure 3m). The calibrated focal pressure alone is therefore not a "
        "sufficient accuracy check.",
        f"<b>FUSWarp at 0.25 and 0.2 mm</b> matches the reference as closely as MATLAB k-Wave at 0.35 mm: "
        f"{100 * FD['wp0.25']['focal']:.1f} % and {100 * FD['wp0.2']['focal']:.1f} % focal-region error, focus within "
        f"{pos('wp0.25'):.2f} and {pos('wp0.2'):.2f} mm, focal pressure {pct(w25['ratio'], ref['ratio']):+.1f} % and "
        f"{pct(w2['ratio'], ref['ratio']):+.1f} %.",
    ])
    fs += bullets([
        f"<b>BabelViscoFDTD converges like FUSWarp.</b> Its focal-region error is "
        f"{lst([format(100 * FD[k]['focal'], '.1f') for k in BBS])} % at {grids(BBS)}, with the focus within "
        f"{lst([format(pos(k), '.2f') for k in BBS])} mm and the focal pressure "
        f"{lst([format(pct(R[k]['ratio'], ref['ratio']), '+.1f') for k in BBS])} % from the reference. Given the "
        "script's fluid medium, the solver of BabelBrain agrees with k-Wave at least as closely as FUSWarp does.",
        f"<b>Converged, k-Wave, FUSWarp and BabelViscoFDTD agree.</b> The focal pressure is {lo:.3f}–{hi:.3f} of the "
        "free field in every k-Wave, FUSWarp and BabelViscoFDTD run, and their profiles along the beam overlap from the skull to beyond the "
        f"focus (Figure 3{'abcdefghijklm'[3 * 4]}).",
        f"<b>mSOUND overestimates the field through the skull.</b> Its focal pressure is {ms25['ratio']:.3f} of the free "
        f"field at 0.25 mm ({pct(ms25['ratio'], ref['ratio']):+.0f} %), its focal-region field differs by "
        f"{100 * FD['ms0.25']['focal']:.0f} %, and its focus extends deeper: the pressure at the VIM, on the deep tail "
        f"of the focus, is {ms25['target_ratio']:.3f} of the free field against {ref['target_ratio']:.3f} in k-Wave "
        f"({ms25['target_ratio'] / ref['target_ratio']:.1f}×). It does place the focus centroid near k-Wave's "
        f"({pos('ms0.25'):.1f} mm away), so it captures most of the focal shift. Refining its grid moves it further "
        f"from k-Wave and FUSWarp, not closer ({R['ms0.125']['ratio']:.3f} at 0.125 mm; Figure {FN_COST}a).",
        f"<b>The focus misses the target.</b> Through this window the focus lands "
        f"{abs(ref['focal_centroid_mm'][2] - SET['target_vol_mm'][2]):.0f} mm short of the VIM and "
        f"{((ref['focal_centroid_mm'][0] - 0.5) ** 2 + (ref['focal_centroid_mm'][1] - 0.5) ** 2) ** 0.5:.0f} mm to the "
        "side, in every run. Aiming the geometric focus at the target is not enough here.",
    ])

    fs.append(Spacer(1, 6))
    fs.append(fig(FIG / "fig3_head_fields.png",
                  "<b>Figure 3.</b> Calibrated head fields of MATLAB k-Wave (first row), FUSWarp (second), mSOUND "
                  "(third) and BabelViscoFDTD (fourth) at 0.35, 0.25 and 0.2 mm, on the coronal plane through the "
                  "focus of (b) (neurological convention; skull outline light blue, half-maximum contour cyan, VIM "
                  "target green, bowl yellow). MATLAB k-Wave at 0.2 mm (c) was not run. mSOUND and BabelViscoFDTD have "
                  "no field behind their source plane, 2 mm in front of the bowl rim. Panel titles: focal pressure ÷ "
                  "free-field peak and solver time (head + water runs; RTX 4090, mSOUND on the CPU). (m) Profile along "
                  "the beam through the focal peak of (b).",
                  maxh=8.4 * inch))

    # ------------------------------------------------------------------------------------------ 4 speed
    t5 = grid_table(["Run", "Cells", "Steps per period", "Steps or planes (head)", "Solver time, head + water",
                     "Focal-region error"],
                    lambda k: [f"{R[k]['cells_M']:.0f} M"] + (
                        ["–", f"{R[k]['shape'][2]:,} planes"] if k.startswith("ms") else
                        [f"{R[k]['steps_per_period']:.0f}", f"{R[k]['Nt']:,}"]) +
                              [f"{fmt_t(R[k]['t_head'])} + {fmt_t(R[k]['t_water'])} = {fmt_t(tot(k))}",
                               "ref." if k == REF else f"{100 * FD[k]['focal']:.1f} %"],
                    [0.25, 0.08, 0.1, 0.14, 0.27, 0.16])
    t_src = [R[f"ms{g}"]["t_source"] for g in GRIDS]
    fs.append(KeepTogether([P("4  Speed", H1), P(
        f"<b>Table {TN_SPEED}.</b> Run times: k-Wave and FUSWarp on the RTX 4090 (the solver binary's own time for k-Wave, the "
        "solver call for FUSWarp; writing MATLAB's input file adds 10–60 s), mSOUND on the CPU (16 cores; the "
        f"Forward3D_fund calls), BabelViscoFDTD on the RTX 4090 (the solver call, including its set-up of the "
        f"material matrices; the GPU kernels alone take {100 * min(1 - R[k]['t_kernel'] / tot(k) for k in BBS):.0f}–"
        f"{100 * max(1 - R[k]['t_kernel'] / tot(k) for k in BBS):.0f} % less). The cells of mSOUND and BabelViscoFDTD "
        "are those of their domains, from the source plane down (BabelViscoFDTD's with its PML). Their exact source "
        f"plane takes another {min(t_src):.0f}–{max(t_src):.0f} s (Python, 16 processes), not counted.", CAP), t5]))
    fs.append(Spacer(1, 6))
    fs.append(fig(FIG / "fig4_cost.png",
                  f"<b>Figure {FN_COST}.</b> (a) Calibrated focal pressure against grid spacing (dashed: reference; mSOUND also "
                  "at 0.5, 0.15 and 0.125 mm). (b) Focal-region field error and (c) focal position error against the "
                  f"MATLAB k-Wave {ref['dx']:g} mm reference, against solver time (head + water; mSOUND on the CPU); "
                  "labels give dx in mm.", maxh=3.2 * inch))
    ps = lambda r: r["cells_M"] * r["Nt"] / r["t_head"] / 1e3  # noqa: E731  G cell-steps per second
    fs += bullets([
        f"<b>FUSWarp is {ps(w25) / ps(ref):.0f}× faster per cell-step</b> ({ps(w25):.1f} against "
        f"{ps(ref):.1f} G cells/s at 0.25 mm): finite differences touch only neighbouring cells, while k-Wave "
        f"needs FFTs over the whole grid. It also takes fewer steps ({w35['steps_per_period']:.0f}–"
        f"{w2['steps_per_period']:.0f} per period against 200). On the same grid it is "
        f"{tot('kw0.35') / tot('wp0.35'):.0f}× faster at 0.35 mm and {tot('kw0.25') / tot('wp0.25'):.0f}× at 0.25 mm.",
        f"<b>At equal accuracy</b>, FUSWarp at 0.25 mm ({tot('wp0.25'):.0f} s; {100 * FD['wp0.25']['focal']:.1f} % "
        f"field error, {pct(w25['ratio'], ref['ratio']):+.1f} % focal pressure) is "
        f"{tot('kw0.35') / tot('wp0.25'):.0f}× faster than MATLAB k-Wave at 0.35 mm ({tot('kw0.35'):,.0f} s; "
        f"{100 * FD['kw0.35']['focal']:.1f} %, {pct(k35['ratio'], ref['ratio']):+.1f} %). FUSWarp at 0.2 mm "
        f"({tot('wp0.2'):.0f} s) is slightly more accurate still and {tot('kw0.35') / tot('wp0.2'):.0f}× faster.",
        f"<b>mSOUND is as fast as FUSWarp on a CPU</b> ({tot('ms0.25'):.0f} s at 0.25 mm against FUSWarp's "
        f"{tot('wp0.25'):.0f} s on the GPU): one frequency, one pass through the grid, no settling. But its field "
        f"error does not fall with the grid ({100 * FD['ms0.35']['focal']:.0f}, {100 * FD['ms0.25']['focal']:.0f} and "
        f"{100 * FD['ms0.2']['focal']:.0f} % at 0.35, 0.25 and 0.2 mm; Figure {FN_COST}b), so no grid makes it as accurate "
        "as the time-domain solvers on this head.",
        f"<b>BabelViscoFDTD is {tot('bb0.25') / tot('wp0.25'):.0f}× slower than FUSWarp on the same grid</b> "
        f"({tot('bb0.25'):,.0f} against {tot('wp0.25'):.0f} s at 0.25 mm) but {tot('kw0.25') / tot('bb0.25'):.1f}× "
        f"faster than MATLAB k-Wave. It takes twice FUSWarp's steps ({R['bb0.25']['steps_per_period']:.0f} against "
        f"{w25['steps_per_period']:.0f} per period at 0.25 mm: BabelBrain runs it at half its stability limit) "
        f"and runs {ps(R['bb0.25']):.1f} G cells/s against FUSWarp's {ps(w25):.1f}: the viscoelastic scheme updates "
        "15 fields per cell (six stresses, six memory variables of the absorption, three velocities), FUSWarp's "
        "acoustic scheme six (three velocities and a pressure split in three for its PML).",
    ])
    fs += pose_section()
    fs.append(Spacer(1, 4))
    fs.append(keybox([P(
        "<b>Conclusions.</b> (1) On a 24 GB GPU, MATLAB k-Wave runs up to 0.25 mm on this head, FUSWarp and "
        "BabelViscoFDTD up to 0.2 mm. (2) MATLAB k-Wave is "
        f"converged to about 1 % at 0.35 mm. FUSWarp needs about 0.25 mm for the same accuracy and then agrees with "
        f"k-Wave ({lo:.3f}–{hi:.3f} of the free field in every run); at that accuracy it is "
        f"{tot('kw0.35') / tot('wp0.25'):.0f}× faster, and on the same grid {tot('kw0.25') / tot('wp0.25'):.0f}–"
        f"{tot('kw0.35') / tot('wp0.35'):.0f}× faster. (3) Judge accuracy on the field and the focal position, not "
        f"on the calibrated focal pressure alone. (4) mSOUND is fast on a CPU and exact in water, but it "
        f"overestimates the focal pressure through this skull by {pct(ms25['ratio'], ref['ratio']):.0f}–"
        f"{pct(R['ms0.125']['ratio'], ref['ratio']):.0f} % and the VIM pressure "
        f"{ms25['target_ratio'] / ref['target_ratio']:.0f}×, and refining the grid does not fix it. "
        f"(5) BabelViscoFDTD, the solver of BabelBrain, agrees with k-Wave as closely as FUSWarp when given the same "
        f"fluid medium ({100 * FD['bb0.25']['focal']:.1f} % focal-region error at 0.25 mm), at "
        f"{tot('bb0.25') / tot('wp0.25'):.0f}× FUSWarp's run time on the same grid. "
        + f"(6) {pose_conclusion()}", BOX)]))

    # ------------------------------------------------------------------------------------------ appendix
    fs.append(Spacer(1, 10))
    fs.append(KeepTogether([P("Appendix: hardware, software and files", H1), P(
        "One workstation: NVIDIA GeForce RTX 4090 (24 GB), Intel Xeon W-3335 (16 cores), 502 GB RAM; one run at a "
        "time. MATLAB R2024a with k-Wave 1.4 (github.com/ucl-bug/k-wave), which launches kspaceFirstOrder-CUDA v1.3, and with mSOUND v01 "
        "(github.com/m-SOUND/mSOUND, GPL-3, used unchanged) on the CPU. BabelViscoFDTD 1.2.6 "
        "(github.com/ProteusMRIgHIFU/BabelViscoFDTD, BSD-3, used unchanged) with CuPy 13.6. FUSWarp on NVIDIA Warp "
        "1.18.0, Python 3.12; FUSWarp is developed based on TMSWarp by Steve Pieper (github.com/pieper/TMSWarp, "
        "Apache-2.0). Brain images: ernie's T1 in scanner coordinates, neurological convention; "
        "simulated fields are resampled from the beam-aligned grid onto the scanner-space planes.")]))
    fs.append(KeepTogether([P("Code (repository FUSWarp)", H2), *bullets([
        "<i>src/fuswarp</i>: the FUSWarp solver package. <i>benchmarks/ernie_setup.py</i>: ernie porosity volume, "
        "placement and beam frame. <i>benchmarks/warp_ernie.py</i>: FUSWarp on the script's grid, medium and bowl; "
        "<i>benchmarks/exact_ernie.py</i>: exact free field.",
        "<i>scripts/run_kwave.sh</i>, <i>scripts/run_fuswarp.sh</i>: the MATLAB and FUSWarp runs; "
        "<i>benchmarks/analyze_ernie.py</i> → <i>benchmarks/results/ernie_summary.json</i>; <i>benchmarks/fig_ernie.py</i> → "
        f"Figures 1–{FN_COST}; <i>benchmarks/report/build_report.py</i>: this document.",
        "<i>benchmarks/pose_ernie.py</i>: pose optimisation (extended head volume, reciprocal run, L-BFGS, head re-sliced "
        "at the optimised poses); <i>scripts/run_pose_checks.sh</i>: the FUSWarp and MATLAB check runs; "
        f"<i>benchmarks/fig_pose.py</i> → Figure {FN_POSE}.",
        "<i>benchmarks/msound_ernie.py</i> with <i>benchmarks/matlab/msound_ernie.m</i>: mSOUND on the script's grid and medium "
        "from the exact source plane; <i>scripts/download_msound.sh</i>, <i>scripts/run_msound.sh</i>: toolbox and runs.",
        "<i>benchmarks/babel_ernie.py</i> with <i>benchmarks/babel_run.py</i>: BabelViscoFDTD on the script's grid and "
        "medium from the exact source plane; <i>benchmarks/babel_check.py</i>: speed and absorption in homogeneous "
        "brain and bone; <i>scripts/run_babel.sh</i>: the runs.",
        "The corrected MATLAB script is not included. It is based on the k-Wave simulation script of Bastien Guerin's "
        "lab; the changes are listed in <i>benchmarks/matlab/README.md</i>.",
    ])]))
    doc = SimpleDocTemplate(str(OUT_PDF), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.75 * inch,
                            title="k-Wave (MATLAB) versus FUSWarp Comparison", author="Lipeng Ning, Michael Young, Steve Pieper")
    doc.build(fs, onFirstPage=on_page, onLaterPages=on_page)
    print("wrote", OUT_PDF)


if __name__ == "__main__":
    build()
