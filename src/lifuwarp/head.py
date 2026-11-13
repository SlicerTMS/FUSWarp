"""Realistic head scenes from a SimNIBS ``m2m_*`` folder (charm segmentation + MNI warps).

The simulation grid is attached to the transducer: the array lies in the plane
``z = 0`` of the *transducer frame* and faces +z towards the target, which sits on
the axis at ``(0, 0, depth)``.  Subject (scanner) coordinates in mm follow from

    p_subj = center_mm + R @ p_tx_mm

Tissue properties follow the ITRUSST benchmark materials (Aubry et al., JASA 2022)
with attenuation given directly at 400 kHz; air outside the head is replaced with
water (coupling gel / water bath), as is usual for transcranial simulations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from .geometry import Grid

DB_PER_NP = 20.0 / math.log(10.0)

# charm label -> (sound speed m/s, density kg/m^3, attenuation dB/cm at 400 kHz)
TISSUES = {
    0: ("water (air -> coupling)", 1500.0, 1000.0, 0.0),
    1: ("white matter", 1560.0, 1040.0, 0.25),
    2: ("gray matter", 1560.0, 1040.0, 0.25),
    3: ("csf", 1505.0, 1007.0, 0.0),
    4: ("bone", 2800.0, 1850.0, 3.2),
    5: ("scalp", 1610.0, 1090.0, 0.3),
    6: ("eye", 1500.0, 1000.0, 0.0),
    7: ("compact bone", 2800.0, 1850.0, 3.2),
    8: ("spongy bone", 2300.0, 1700.0, 6.4),
    9: ("blood", 1580.0, 1050.0, 0.08),
    10: ("muscle", 1590.0, 1090.0, 0.4),
}
INTRACRANIAL = (1, 2, 3, 9)
BONE = (4, 7, 8)


def frame_from_axis(z_axis) -> np.ndarray:
    """Rotation whose third column is ``z_axis`` (unit); x/y chosen deterministically."""
    z = np.asarray(z_axis, float)
    z = z / np.linalg.norm(z)
    ref = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


class SimNIBSHead:
    """Label map and MNI warps of a SimNIBS ``m2m`` folder (coordinates in mm)."""

    def __init__(self, m2m_dir):
        import nibabel as nib

        m = Path(m2m_dir)
        im = nib.load(m / "final_tissues.nii.gz")
        self.labels = np.asarray(im.dataobj).squeeze().astype(np.int16)
        self.affine = im.affine
        self.affine_inv = np.linalg.inv(im.affine)
        c2m = nib.load(m / "toMNI" / "Conform2MNI_nonl.nii.gz")  # subject grid -> MNI coordinates
        self._c2m = np.asarray(c2m.dataobj, np.float32)
        self._c2m_inv = np.linalg.inv(c2m.affine)
        m2c = nib.load(m / "toMNI" / "MNI2Conform_nonl.nii.gz")  # MNI grid -> subject coordinates
        self._m2c = np.asarray(m2c.dataobj, np.float32)
        self._m2c_inv = np.linalg.inv(m2c.affine)

    @staticmethod
    def _apply(aff, pts):
        pts = np.asarray(pts, float).reshape(-1, 3)
        return pts @ aff[:3, :3].T + aff[:3, 3]

    def mni_to_subject(self, pts_mni) -> np.ndarray:
        ijk = self._apply(self._m2c_inv, pts_mni).T
        return np.stack([map_coordinates(self._m2c[..., c], ijk, order=1, mode="nearest") for c in range(3)], -1)

    def subject_to_mni(self, pts_subj) -> np.ndarray:
        ijk = self._apply(self._c2m_inv, pts_subj).T
        return np.stack([map_coordinates(self._c2m[..., c], ijk, order=1, mode="nearest") for c in range(3)], -1)

    def label_at(self, pts_subj) -> np.ndarray:
        """Nearest-neighbour label lookup (0 outside the volume)."""
        ijk = np.rint(self._apply(self.affine_inv, pts_subj)).astype(int)
        ok = np.all((ijk >= 0) & (ijk < np.array(self.labels.shape)), axis=1)
        out = np.zeros(len(ijk), np.int16)
        out[ok] = self.labels[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        return out


# --------------------------------------------------------------------------- placement


@dataclass
class Placement:
    center_mm: np.ndarray  # array centre, subject coordinates
    R: np.ndarray  # columns: transducer x, y, z (z towards the target)
    depth_mm: float  # array plane to target
    skull_mm: float  # mean bone path length over the aperture
    scalp_mm: float  # target to scalp along the axis
    theta_deg: float = 0.0
    phi_deg: float = 0.0

    def tx_to_subject(self, p_tx_mm) -> np.ndarray:
        return np.asarray(p_tx_mm, float).reshape(-1, 3) @ self.R.T + self.center_mm

    def subject_to_tx(self, p_subj_mm) -> np.ndarray:
        return (np.asarray(p_subj_mm, float).reshape(-1, 3) - self.center_mm) @ self.R


def _direction(theta_deg, phi_deg):
    th, ph = np.radians(theta_deg), np.radians(phi_deg)
    return np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])


def evaluate_direction(head: SimNIBSHead, target_mm, direction, *, aperture_mm=40.0, standoff_mm=4.0, n_side=7,
                       step_mm=0.25) -> Placement:
    """Place a flat aperture on the scalp along ``direction`` (target -> outside) facing the target."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    t = np.arange(0.0, 160.0, step_mm)
    labs = head.label_at(target_mm + t[:, None] * d)
    scalp = float(t[np.flatnonzero(labs)[-1]])
    R = frame_from_axis(-d)
    # the plane must clear the scalp over the whole aperture: push it out until no tissue lies in front
    u = (np.arange(n_side) - (n_side - 1) / 2) / (n_side - 1) * aperture_mm
    uu, vv = np.meshgrid(u, u, indexing="ij")
    loc = np.stack([uu.ravel(), vv.ravel(), np.zeros(uu.size)], -1)
    dist = scalp + standoff_mm
    for _ in range(80):
        center = target_mm + dist * d
        pts = loc @ R.T + center
        front = pts[:, None, :] + np.linspace(0, -standoff_mm, 9)[None, :, None] * (-d)[None, None, :]
        if not np.any(head.label_at(front.reshape(-1, 3))):
            break
        dist += 1.0
    center = target_mm + dist * d
    pts = loc @ R.T + center
    bone = []
    for p in pts:
        seg = target_mm - p
        L = np.linalg.norm(seg)
        s = np.arange(0.0, L, step_mm)
        bone.append(np.isin(head.label_at(p + s[:, None] * seg / L), BONE).sum() * step_mm)
    return Placement(center_mm=center, R=R, depth_mm=float(dist), skull_mm=float(np.mean(bone)), scalp_mm=scalp)


def choose_placement(head: SimNIBSHead, target_mm, *, thetas=range(40, 111, 5), phis=None, mm_depth_per_mm_skull=5.0,
                     **kw) -> tuple[Placement, list[Placement]]:
    """Grid search over directions (polar angle from +z, azimuth from +x).

    Minimises ``depth + mm_depth_per_mm_skull * skull``: thin bone loses less energy and
    aberrates less, a short focal distance gives a smaller focus.
    """
    phis = np.arange(135, 226, 7.5) if phis is None else phis
    cands = []
    for th in thetas:
        for ph in phis:
            p = evaluate_direction(head, np.asarray(target_mm, float), _direction(th, ph), **kw)
            p.theta_deg, p.phi_deg = float(th), float(ph)
            cands.append(p)
    return min(cands, key=lambda p: p.depth_mm + mm_depth_per_mm_skull * p.skull_mm), cands


# --------------------------------------------------------------------------- scene


@dataclass
class HeadScene:
    grid: Grid  # transducer frame, metres
    c: np.ndarray
    rho: np.ndarray
    alpha: np.ndarray  # Np/m at the drive frequency
    labels: np.ndarray
    roi: np.ndarray  # bool masks on the grid
    guard: np.ndarray
    outside: np.ndarray
    target_m: np.ndarray  # ROI centre, transducer frame
    placement: Placement
    info: dict = field(default_factory=dict)

    @property
    def intracranial(self) -> np.ndarray:
        return np.isin(self.labels, INTRACRANIAL)

    def indices(self, mask) -> np.ndarray:
        return np.argwhere(mask)

    def points(self, mask) -> np.ndarray:
        return self.grid.origin + np.argwhere(mask) * self.grid.dx


def mni_ellipsoid_mask(head: SimNIBSHead, pts_subj_mm, center_mni, semi_axes_mm) -> np.ndarray:
    q = (head.subject_to_mni(pts_subj_mm) - np.asarray(center_mni)) / np.asarray(semi_axes_mm)
    return np.sum(q**2, axis=1) <= 1.0


def build_scene(
    head: SimNIBSHead,
    placement: Placement,
    *,
    roi_center_mni,
    roi_semi_axes_mm,
    dx_mm: float = 0.55,
    lateral_mm: float = 46.0,
    behind_mm: float = 3.0,
    beyond_target_mm: float = 12.0,
    guard_mm: float = 2.0,
    tissues: dict | None = None,
) -> HeadScene:
    tissues = TISSUES if tissues is None else tissues
    z1 = placement.depth_mm + beyond_target_mm
    nxy = int(round(lateral_mm / dx_mm)) + 1
    nz = int(round((z1 + behind_mm) / dx_mm)) + 1
    origin_mm = np.array([-(nxy - 1) * dx_mm / 2, -(nxy - 1) * dx_mm / 2, -behind_mm])
    grid = Grid((nxy, nxy, nz), dx_mm * 1e-3, origin_mm * 1e-3)
    ii, jj, kk = np.meshgrid(*[np.arange(n) for n in grid.shape], indexing="ij")
    p_tx = origin_mm + np.stack([ii, jj, kk], -1).reshape(-1, 3) * dx_mm
    p_subj = placement.tx_to_subject(p_tx)
    labels = head.label_at(p_subj).reshape(grid.shape)
    lut = np.zeros((max(tissues) + 1, 3), np.float32)
    for k, (_, c, r, a) in tissues.items():
        lut[k] = (c, r, a * 100.0 / DB_PER_NP)
    lab = np.clip(labels, 0, len(lut) - 1)
    c, rho, alpha = (lut[lab, i] for i in range(3))

    # ROI: MNI ellipsoid tested only near the target (cheap), restricted to intracranial voxels
    roi_center_subj = head.mni_to_subject(roi_center_mni)[0]
    tc = placement.subject_to_tx(roi_center_subj)[0]
    reach = max(roi_semi_axes_mm) * 2.0 + 4.0
    near = np.linalg.norm(p_tx - tc, axis=1) <= reach
    roi = np.zeros(p_tx.shape[0], bool)
    roi[near] = mni_ellipsoid_mask(head, p_subj[near], roi_center_mni, roi_semi_axes_mm)
    roi = roi.reshape(grid.shape) & np.isin(labels, INTRACRANIAL)
    dist = distance_transform_edt(~roi) * dx_mm
    guard = (~roi) & (dist <= guard_mm)
    outside = np.isin(labels, INTRACRANIAL) & ~roi & ~guard
    target_m = (p_tx[roi.ravel()].mean(0) if roi.any() else tc) * 1e-3
    info = dict(roi_center_mni=list(map(float, roi_center_mni)), roi_semi_axes_mm=list(map(float, roi_semi_axes_mm)),
                roi_center_subject_mm=roi_center_subj.tolist(), dx_mm=dx_mm, guard_mm=guard_mm,
                n_roi=int(roi.sum()), n_guard=int(guard.sum()), n_outside=int(outside.sum()))
    return HeadScene(grid, c, rho, alpha, labels, roi, guard, outside, target_m, placement, info)
