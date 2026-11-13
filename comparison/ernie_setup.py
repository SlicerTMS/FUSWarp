"""Ernie (SimNIBS example head) input for the k-Wave MATLAB script and LIFUWarp -> work/standin_ernie/.

The MATLAB script reads a 1 mm porosity volume "poro" (1 = brain/coupling values, 0 = the script's bone values) and
places its R = 80 mm, 61 mm aperture bowl at the (x, y) centre and z index td_z_index of its 0.5 mm grid, firing
towards -z.  This builds that volume from the ernie head in a frame whose -z axis is the beam axis:

* Target: left VIM, MNI (-14, -18, 0).  Beam direction BEAM_DIR (through the left temporal window: mostly left to
  right, 10 deg upwards and 7 deg backwards).
  The bowl is moved back along the axis until it clears the scalp by >= 1 mm (lifuwarp.ct_head.place_bowl).
* Porosity from the charm labels, chosen so that the script's linear maps give the ITRUSST bone speeds: compact bone 2800 m/s -> porosity 0.363, spongy bone 2300 m/s -> 0.617; everything else 1 (the script
  gives all soft tissue and the coupling medium its brain values).  Each 1 mm voxel is the mean of 4 x 4 x 4
  nearest-label samples (partial volume), as a CT-derived porosity would be.
* Script grid: x = (1:Nx) - floor(Nx/2) [mm] (fixed script); the apex sits at x = y = c05 (0.5 mm), z = 58 mm.

    python comparison/ernie_setup.py      -> poro.mat (1 mm porosity), planes.npz (T1 / labels), setup.json
"""
from __future__ import annotations

import json
import math

import nibabel as nib
import numpy as np
from scipy.io import savemat
from scipy.ndimage import map_coordinates

from config import M2M, STANDIN as OUT
from lifuwarp.ct_head import place_bowl
from lifuwarp.head import SimNIBSHead

VIM_MNI = (-14.0, -18.0, 0.0)
# unit vector from the target towards the transducer, subject (scanner RAS) space
BEAM_DIR = (-0.9763825861650424, 0.12854320606946856, -0.17364817766693033)
ROC, AP = 80.0, 61.0
C_BRAIN, C_BONE = 1546.3, 3514.9
PORO = {4: (C_BONE - 2800.0) / (C_BONE - C_BRAIN), 7: (C_BONE - 2800.0) / (C_BONE - C_BRAIN),
        8: (C_BONE - 2300.0) / (C_BONE - C_BRAIN)}
N = (128, 128, 128)  # 1 mm volume
TD_Z_INDEX = 243  # apex z index on the 0.5 mm grid -> z = 58 mm
SUB = 4  # subsamples per mm and axis


def mround(v):
    return math.floor(v + 0.5)  # MATLAB round for positive values


def script_axes():
    return [np.arange(1, n + 1, dtype=float) - n // 2 for n in N]


def apex_mm():
    x, y, z = script_axes()
    c05 = lambda v: v[0] + (mround(len(np.arange(v[0], v[-1] + 0.25, 0.5)) / 2) - 1) * 0.5  # noqa: E731
    return np.array([c05(x), c05(y), z[0] + (TD_Z_INDEX - 1) * 0.5])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    head = SimNIBSHead(M2M)
    target = head.mni_to_subject(VIM_MNI)[0]
    d = np.asarray(BEAM_DIR)  # from the target towards the transducer
    pl = place_bowl(head, target, d, roc_mm=ROC, aperture_mm=AP)
    R = pl.R  # columns: transducer x, y, z (z towards the target)
    F = np.stack([R[:, 0], -R[:, 1], -R[:, 2]], 1)  # script frame: beam along -z
    apex_s = pl.center_mm
    a = apex_mm()

    def to_subject(pts_vol):  # script volume coordinates [mm] -> subject [mm]
        return apex_s + (pts_vol - a) @ F.T

    x, y, z = script_axes()
    off = (np.arange(SUB) + 0.5) / SUB - 0.5
    poro = np.zeros(N, np.float64)
    for k, zk in enumerate(z):  # slice by slice (128 x 128 x 64 samples)
        X, Y, Z = np.meshgrid(x, y, zk + off, indexing="ij")
        p = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
        p = (p[:, None, None, :] + np.stack(np.meshgrid(off, off, [0.0], indexing="ij"), -1).reshape(1, -1, 1, 3)
             ).reshape(-1, 3)
        lab = head.label_at(to_subject(p))
        val = np.ones(len(lab))
        for L, v in PORO.items():
            val[lab == L] = v
        poro[:, :, k] = val.reshape(len(x), len(y), SUB * SUB * SUB).mean(-1)
    savemat(OUT / "poro.mat", {"poro": poro}, do_compression=True)

    tgt_vol = a + (target - apex_s) @ F
    # T1 and labels on the two planes through the beam axis, 0.25 mm, for figures
    t1 = nib.load(M2M / "T1.nii.gz")
    t1d, t1inv = np.asarray(t1.dataobj, np.float32), np.linalg.inv(t1.affine)
    h = 0.25
    u = np.arange(x[0], x[-1] + h / 2, h)
    w = np.arange(z[0], z[-1] + h / 2, h)
    planes = {}
    for name, (A, B) in {"yz": (1, 2), "xz": (0, 2)}.items():
        U, W = np.meshgrid(u, w, indexing="ij")
        p = np.tile(a, (U.size, 1))
        p[:, A], p[:, B] = U.ravel(), W.ravel()
        s = to_subject(p)
        ijk = (s @ t1inv[:3, :3].T + t1inv[:3, 3]).T
        planes[f"t1_{name}"] = map_coordinates(t1d, ijk, order=1, mode="constant").reshape(U.shape).astype(np.float32)
        planes[f"lab_{name}"] = head.label_at(s).reshape(U.shape).astype(np.int16)
    np.savez_compressed(OUT / "planes.npz", u=u, w=w, **planes)

    info = dict(target_subject_mm=target.tolist(), target_vol_mm=tgt_vol.tolist(), apex_subject_mm=apex_s.tolist(),
                apex_vol_mm=a.tolist(), frame_columns=F.tolist(), apex_to_target_mm=pl.depth_mm,
                focus_beyond_target_mm=pl.focus_offset_mm, mean_bone_path_mm=pl.skull_mm,
                target_below_scalp_mm=pl.scalp_mm, td_z_index=TD_Z_INDEX, shape=list(N), porosity=PORO,
                bone_fraction_max=float(1 - poro.min()))
    (OUT / "setup.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
