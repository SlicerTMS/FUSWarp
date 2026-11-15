"""Region-of-interest objectives and metrics for selective focusing.

Intensity of the steady-state field with complex amplitude ``A`` (``p = Re(A e^{iwt})``)
is ``I = |A|^2 / (2 Z)``.  The selectivity objective is

    J = log( mean_out I ) - log( mean_roi I )

i.e. minus the log of the ROI-to-outside mean-intensity ratio.  It is invariant to the
overall drive scale (the voltage is set afterwards to reach the prescribed ROI pressure,
as OpenLIFU's ``Solution.scale`` does), so it measures selectivity only.

Because the field is linear in the complex element drives ``c`` (``A = H c``), the
exact maximiser of the ratio for a fixed transducer pose is the top generalised
eigenvector of ``(H_roi^H W_roi H_roi, H_out^H W_out H_out)``.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh


def log_ratio_objective(n_roi: int, Z, out_weight: float = 1.0):
    """Objective over probes ordered ``[roi (n_roi); outside (rest)]`` with impedances ``Z``.

    Returns ``f(A) -> (J, dJ/dRe(A) + i dJ/dIm(A))`` for ``WarpAcousticSolver.value_and_grad``.
    """
    Z = np.asarray(Z, np.float64)
    zr, zo = Z[:n_roi], Z[n_roi:]

    def f(A):
        A = np.asarray(A, np.complex128)
        ar, ao = A[:n_roi], A[n_roi:]
        Sr = np.mean(np.abs(ar) ** 2 / (2 * zr))
        So = np.mean(np.abs(ao) ** 2 / (2 * zo))
        J = out_weight * np.log(So) - np.log(Sr)
        g = np.empty_like(A)
        g[:n_roi] = -(ar / zr) / (len(ar) * Sr)
        g[n_roi:] = out_weight * (ao / zo) / (len(ao) * So)
        return float(J), g

    return f


def gram(H: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """``H^H diag(1 / (2 Z N)) H``: mean intensity as a Hermitian form in the drives."""
    w = 1.0 / (2.0 * np.asarray(Z, np.float64) * H.shape[0])
    return (H.conj().T * w) @ H


def max_ratio_weights(G_roi: np.ndarray, G_out: np.ndarray, reg: float = 1e-9) -> tuple[np.ndarray, float]:
    """Complex drives maximising ``c^H G_roi c / c^H G_out c`` (max |c_e| = 1) and the ratio."""
    n = G_out.shape[0]
    B = G_out + reg * np.trace(G_out).real / n * np.eye(n)
    vals, vecs = eigh(G_roi, B)
    c = vecs[:, -1]
    c = c / np.abs(c).max()
    ratio = float((c.conj() @ G_roi @ c).real / (c.conj() @ G_out @ c).real)
    return c, ratio


def intensity(A, Z) -> np.ndarray:
    return np.abs(A) ** 2 / (2 * np.asarray(Z))


def region_metrics(A_field: np.ndarray, Z: np.ndarray, roi: np.ndarray, outside: np.ndarray,
                   intracranial: np.ndarray, bone: np.ndarray | None = None, dx: float | None = None,
                   target_index=None) -> dict:
    """Selectivity metrics of a complex field on the grid (any overall scale)."""
    I = intensity(A_field, Z)
    Ir, Io = I[roi], I[outside]
    m = {
        "mean_roi": float(Ir.mean()),
        "mean_out": float(Io.mean()),
        "ratio_mean": float(Ir.mean() / Io.mean()),  # objective (higher = more selective)
        "J": float(np.log(Io.mean()) - np.log(Ir.mean())),
        "peak_out_over_mean_roi": float(Io.max() / Ir.mean()),
        "p99_out_over_mean_roi": float(np.percentile(Io, 99) / Ir.mean()),
        "roi_coverage_50": float(np.mean(Ir >= 0.5 * I[intracranial].max())),
        "roi_uniformity": float(Ir.min() / Ir.max()),
    }
    # half-maximum focal volume in the brain: fraction of it inside the ROI
    hot = intracranial & (I >= 0.5 * I[intracranial].max())
    m["hm_volume_mm3"] = float(hot.sum() * (dx * 1e3) ** 3) if dx else float(hot.sum())
    m["hm_fraction_in_roi"] = float((hot & roi).sum() / max(hot.sum(), 1))
    peak = np.unravel_index(np.argmax(np.where(intracranial, I, 0)), I.shape)
    m["peak_index"] = [int(v) for v in peak]
    if target_index is not None and dx:
        m["peak_offset_mm"] = float(np.linalg.norm((np.array(peak) - np.asarray(target_index)) * dx * 1e3))
    if bone is not None and bone.any():
        m["peak_bone_over_mean_roi"] = float(I[bone].max() / Ir.mean())
    return m
