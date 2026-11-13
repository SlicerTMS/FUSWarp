"""Head scenes from a CT volume (single-element focused transducer, e.g. BrainSonix BX-Pulsar).

Built for ``data/mgh/fused_t1like_mrirange_uint8.nii.gz``: a CT/T1-like fused head image already
resampled to the MNI152 1 mm grid and stored as uint8 (soft tissue in a T1-like range ~30-115,
CT bone 116-255, saturated at 255).  Hounsfield units are not available, so bone is mapped with a
porosity model on the windowed intensity (Aubry et al., JASA 2003):

    psi   = clip((I - I_bone) / (255 - I_bone), 0, 1)        bone volume fraction
    c     = c_w + (c_b - c_w) psi
    rho   = rho_w + (rho_b - rho_w) psi
    alpha = a_cort + (a_trab - a_cort) (1 - psi)^0.5          [dB/cm at the drive frequency]

Soft tissues reuse the ITRUSST values of :mod:`lifuwarp.head` with attenuation scaled
linearly with frequency.  Coordinates are scanner (here MNI) millimetres.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage as ndi

from .geometry import Grid, SourceGeometry
from .head import BONE, DB_PER_NP, INTRACRANIAL, TISSUES, HeadScene, Placement, frame_from_axis

LABEL_IMPLANT = 11  # bright (bone-like) objects inside the skull: shunt catheter, calcifications


@dataclass
class BoneModel:
    i_bone: float = 116.0  # first uint8 value of the bone window
    i_max: float = 255.0
    c_b: float = 3100.0
    rho_b: float = 2200.0
    c_w: float = 1500.0
    rho_w: float = 1000.0
    a_cort_db_cm_mhz: float = 9.5  # ITRUSST cortical bone 4.74 dB/cm at 500 kHz, linear in f
    a_trab_db_cm_mhz: float = 16.0  # ITRUSST-like trabecular (head.py: 6.4 dB/cm at 400 kHz)
    psi_exp: float = 0.5

    psi_diploe: float = 0.3  # floor for diploe voxels (between the tables, below the bone window)

    def properties(self, intensity, freq, psi_min=0.0):
        psi = np.clip((np.asarray(intensity, np.float32) - self.i_bone) / (self.i_max - self.i_bone), 0.0, 1.0)
        psi = np.maximum(psi, psi_min)
        c = self.c_w + (self.c_b - self.c_w) * psi
        rho = self.rho_w + (self.rho_b - self.rho_w) * psi
        fm = freq / 1e6
        a_db = (self.a_cort_db_cm_mhz + (self.a_trab_db_cm_mhz - self.a_cort_db_cm_mhz) * (1 - psi) ** self.psi_exp) * fm
        return c, rho, a_db * 100.0 / DB_PER_NP


class CTHead:
    """Segmentation + acoustic-property lookup for a windowed uint8 CT."""

    def __init__(self, path, *, bone: BoneModel | None = None, csf_max: float = 50.0, diploe_close: int = 2,
                 scalp_max_mm: float = 14.0):
        import nibabel as nib

        im = nib.load(str(path))
        self.img = np.asarray(im.dataobj).squeeze().astype(np.float32)
        self.affine = im.affine
        self.affine_inv = np.linalg.inv(im.affine)
        self.bone = bone or BoneModel()
        self.labels = self._segment(csf_max, diploe_close, scalp_max_mm)

    def _segment(self, csf_max, diploe_close, scalp_max_mm):
        """0 water/air, 5 scalp, 7 skull (bone window), 8 diploe, 3 CSF, 2 brain, 11 implant.

        Scalp = soft tissue reachable from the outside air without crossing bone and within
        ``scalp_max_mm`` of the air (the skull has partial-volume gaps, so a plain hole fill leaks).
        """
        img = self.img
        cube = ndi.generate_binary_structure(3, 1)
        head = ndi.binary_fill_holes(img > 0)
        lab, n = ndi.label(head)
        if n > 1:
            head = lab == (np.argmax(ndi.sum(head, lab, range(1, n + 1))) + 1)
        bright = head & (img >= self.bone.i_bone)
        lab, n = ndi.label(bright)
        skull = lab == (np.argmax(ndi.sum(bright, lab, range(1, n + 1))) + 1)
        pad = diploe_close + 1
        diploe = ndi.binary_closing(np.pad(skull, pad), cube, iterations=diploe_close)[pad:-pad, pad:-pad, pad:-pad]
        diploe &= head & ~bright
        bone = skull | diploe
        depth = ndi.distance_transform_edt(head)
        allowed = ~head | (head & ~ndi.binary_dilation(bone) & (depth <= scalp_max_mm))
        outer = ndi.binary_propagation(~head, mask=allowed)
        intracranial = head & ~bone & ~outer
        labels = np.zeros(img.shape, np.int16)
        labels[head] = 5
        labels[intracranial & (img < csf_max)] = 3
        labels[intracranial & (img >= csf_max)] = 2
        labels[skull] = 7
        labels[diploe] = 8
        labels[bright & ~skull] = LABEL_IMPLANT
        labels[head & (img == 0)] = 0  # internal air (sinuses) -> coupling water
        self.n_scalp_vox = int((head & outer).sum())
        return labels

    # SimNIBSHead-compatible API (the volume is already in MNI space) ----------------
    def _ijk(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 3)
        return pts @ self.affine_inv[:3, :3].T + self.affine_inv[:3, 3]

    def mni_to_subject(self, pts):
        return np.asarray(pts, float).reshape(-1, 3)

    def subject_to_mni(self, pts):
        return np.asarray(pts, float).reshape(-1, 3)

    def label_at(self, pts_subj) -> np.ndarray:
        ijk = np.rint(self._ijk(pts_subj)).astype(int)
        ok = np.all((ijk >= 0) & (ijk < np.array(self.labels.shape)), axis=1)
        out = np.zeros(len(ijk), np.int16)
        out[ok] = self.labels[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        return out

    def intensity_at(self, pts_subj) -> np.ndarray:
        return ndi.map_coordinates(self.img, self._ijk(pts_subj).T, order=1, mode="constant", cval=0.0)

    def acoustic(self, pts_subj, freq, tissues=None):
        """(c, rho, alpha[Np/m], labels) at points; bone and implants use the intensity model."""
        tissues = TISSUES if tissues is None else tissues
        lab = self.label_at(pts_subj)
        lut = np.zeros((max(max(tissues), LABEL_IMPLANT) + 1, 3), np.float32)
        for k, (_, c, r, a) in tissues.items():
            lut[k] = (c, r, a * (freq / 400e3) * 100.0 / DB_PER_NP)  # ITRUSST table is at 400 kHz
        c, rho, alpha = (lut[lab, i].copy() for i in range(3))
        hard = np.isin(lab, BONE + (LABEL_IMPLANT,))
        if hard.any():
            psi_min = np.where(lab[hard] == 8, self.bone.psi_diploe, 0.0)
            cb, rb, ab = self.bone.properties(self.intensity_at(np.asarray(pts_subj).reshape(-1, 3)[hard]), freq, psi_min)
            c[hard], rho[hard], alpha[hard] = cb, rb, ab
        return c, rho, alpha, lab


# --------------------------------------------------------------------------- bowl transducer


def bowl_points(roc_mm, aperture_mm, h_mm):
    """Equal-area-ish samples (tx frame, mm) of a spherical cap facing +z with its focus at (0,0,roc)."""
    R, a = roc_mm, aperture_mm / 2
    tmax = math.asin(a / R)
    nt = max(1, int(math.ceil(R * tmax / h_mm)))
    edges = np.linspace(0.0, tmax, nt + 1)
    pts, area = [], []
    for t0, t1 in zip(edges[:-1], edges[1:]):
        tm = 0.5 * (t0 + t1)
        ring_area = 2 * math.pi * R**2 * (math.cos(t0) - math.cos(t1))
        n = max(1, int(math.ceil(2 * math.pi * R * math.sin(tm) / h_mm)))
        ph = (np.arange(n) + 0.5) / n * 2 * math.pi
        pts.append(np.stack([R * math.sin(tm) * np.cos(ph), R * math.sin(tm) * np.sin(ph),
                             np.full(n, R - R * math.cos(tm))], -1))
        area.append(np.full(n, ring_area / n))
    return np.concatenate(pts), np.concatenate(area)


def bowl_source(roc_m, aperture_m, dx, oversample=2.0) -> SourceGeometry:
    pts, area = bowl_points(roc_m * 1e3, aperture_m * 1e3, dx * 1e3 / oversample)
    pts, area = pts * 1e-3, area * 1e-6
    return SourceGeometry(points=pts, weights=area / dx**2, element_index=np.zeros(len(pts), np.int32),
                          areas=np.array([area.sum()]), normals=np.array([[0.0, 0.0, 1.0]]),
                          centers=np.zeros((1, 3)))


@dataclass
class BowlPlacement(Placement):
    roc_mm: float = 0.0
    focus_offset_mm: float = 0.0  # >0: geometric focus lies this much short of the target


def place_bowl(head: CTHead, target_mm, direction, *, roc_mm, aperture_mm, gap_mm=1.0, step_mm=0.25):
    """Bowl apex on the ray target + t*direction; focus on the target unless the bowl would hit the head."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    target_mm = np.asarray(target_mm, float)
    R = frame_from_axis(-d)
    loc, _ = bowl_points(roc_mm, aperture_mm, 2.0)
    front = np.linspace(0.0, gap_mm, 5)
    dist = roc_mm
    for _ in range(200):
        center = target_mm + dist * d
        pts = loc @ R.T + center
        probe = (pts[:, None, :] - front[None, :, None] * d[None, None, :]).reshape(-1, 3)
        if not np.any(head.label_at(probe)):
            break
        dist += 0.5
    center = target_mm + dist * d
    rays, _ = bowl_points(roc_mm, aperture_mm, 6.0)
    rays = rays @ R.T + center
    focus = center - roc_mm * d
    bone = []
    for p in rays:
        seg = focus - p
        L = np.linalg.norm(seg)
        s = np.arange(0.0, L, step_mm)
        bone.append(np.isin(head.label_at(p + s[:, None] * seg / L), BONE).sum() * step_mm)
    t = np.arange(0.0, 160.0, step_mm)
    labs = head.label_at(target_mm + t[:, None] * d)
    scalp = float(t[np.flatnonzero(labs)[-1]]) if labs.any() else 0.0
    return BowlPlacement(center_mm=center, R=R, depth_mm=float(dist), skull_mm=float(np.mean(bone)),
                         scalp_mm=scalp, roc_mm=float(roc_mm), focus_offset_mm=float(dist - roc_mm))


def choose_bowl_placement(head, target_mm, *, phi_center_deg, roc_mm, aperture_mm, thetas=range(55, 126, 5),
                          dphi=range(-40, 41, 5), offset_weight=0.5, **kw):
    """Grid search over directions near ``phi_center`` (0 = +x/right, 180 = -x/left).

    Minimises mean bone path + ``offset_weight`` * focal shortfall (mm).
    """
    from .head import _direction

    cands = []
    for th in thetas:
        for dp in dphi:
            p = place_bowl(head, target_mm, _direction(th, phi_center_deg + dp), roc_mm=roc_mm,
                           aperture_mm=aperture_mm, **kw)
            p.theta_deg, p.phi_deg = float(th), float(phi_center_deg + dp)
            cands.append(p)
    return min(cands, key=lambda p: p.skull_mm + offset_weight * p.focus_offset_mm), cands


def build_ct_scene(head: CTHead, placement: BowlPlacement, target_mm, *, freq, dx_mm=0.3, lateral_mm=70.0,
                   behind_mm=2.0, beyond_mm=20.0, roi_radius_mm=2.0, guard_mm=2.0, water=False) -> HeadScene:
    """Grid in the transducer frame (bowl apex at the origin, axis +z); ``water=True`` gives the free field."""
    z1 = max(placement.roc_mm, placement.depth_mm) + beyond_mm
    nxy = int(round(lateral_mm / dx_mm)) + 1
    nz = int(round((z1 + behind_mm) / dx_mm)) + 1
    origin_mm = np.array([-(nxy - 1) * dx_mm / 2, -(nxy - 1) * dx_mm / 2, -behind_mm])
    grid = Grid((nxy, nxy, nz), dx_mm * 1e-3, origin_mm * 1e-3)
    ax = [origin_mm[i] + np.arange(n) * dx_mm for i, n in enumerate(grid.shape)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    p_tx = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
    del X, Y, Z
    if water:
        n = p_tx.shape[0]
        c, rho, alpha, labels = (np.full(n, 1500.0, np.float32), np.full(n, 1000.0, np.float32),
                                 np.zeros(n, np.float32), np.zeros(n, np.int16))
    else:
        c, rho, alpha, labels = head.acoustic(placement.tx_to_subject(p_tx), freq)
    c, rho, alpha, labels = (a.reshape(grid.shape) for a in (c, rho, alpha, labels))
    tc = placement.subject_to_tx(target_mm)[0]
    r = np.linalg.norm(p_tx - tc, axis=1).reshape(grid.shape)
    del p_tx
    intra = np.isin(labels, INTRACRANIAL)
    roi = (r <= roi_radius_mm) & (intra if not water else True)
    guard = (~roi) & (r <= roi_radius_mm + guard_mm)
    outside = intra & ~roi & ~guard
    info = dict(target_mm=list(map(float, target_mm)), target_tx_mm=tc.tolist(), dx_mm=dx_mm, water=water,
                bone_model=asdict(head.bone), n_roi=int(roi.sum()))
    return HeadScene(grid, c, rho, alpha, labels, roi, guard, outside, tc * 1e-3, placement, info)
