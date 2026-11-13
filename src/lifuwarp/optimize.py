"""Gradient-based optimisation of stimulation parameters with the differentiable Warp solver (method 2).

Parameters are rescaled so that L-BFGS sees O(1) quantities: delays in drive
periods, amplitudes as-is (bounded to [0, 1]), translations in mm and rotations
in degrees.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .fdtd_warp import Drive, WarpAcousticSolver

POSE_SCALE = np.array([1e-3, 1e-3, 1e-3, np.pi / 180, np.pi / 180, np.pi / 180])


@dataclass
class OptimizationResult:
    drive: Drive
    J: float
    A: np.ndarray
    history: list = field(default_factory=list)
    n_evaluations: int = 0
    message: str = ""


def optimize_drive(
    solver: WarpAcousticSolver,
    objective,
    probes: np.ndarray,
    drive0: Drive,
    *,
    optimize: tuple[str, ...] = ("delays",),
    pose_mask: np.ndarray | None = None,
    pose_bounds_mm_deg=None,
    window: tuple[float, float] | None = None,
    maxiter: int = 20,
    wrap_delays: bool = False,
    pose_penalty=None,
    callback=None,
    verbose: bool = False,
) -> OptimizationResult:
    """Minimise ``objective(A)`` over the selected drive parameters with L-BFGS-B.

    ``optimize`` is any subset of ``("delays", "amplitudes", "pose")``; ``pose_mask``
    (6 booleans) selects which pose components are free.  ``pose_bounds_mm_deg`` is one
    ``(lo, hi)`` pair for every pose component or a (6, 2) array.  ``wrap_delays`` maps the
    delays into one drive period before each simulation (same steady state, short transients).
    ``pose_penalty(pose) -> (P, dP/dpose)`` (pose in m / rad) is added to the objective, e.g. to keep
    the transducer outside the head.  ``callback(eval_index, J, drive, A)`` is called after every evaluation.
    """
    ne = len(drive0.delays)
    freq = solver.freq
    pose_mask = np.ones(6, bool) if pose_mask is None else np.asarray(pose_mask, bool)
    blocks, x0, bounds = [], [], []
    if "delays" in optimize:
        blocks.append(("delays", ne))
        x0.append(np.asarray(drive0.delays) * freq)
        bounds += [(None, None)] * ne
    if "amplitudes" in optimize:
        blocks.append(("amplitudes", ne))
        x0.append(np.asarray(drive0.amplitudes, float))
        bounds += [(0.0, 1.0)] * ne
    if "pose" in optimize:
        k = int(pose_mask.sum())
        blocks.append(("pose", k))
        x0.append((np.asarray(drive0.pose, float) / POSE_SCALE)[pose_mask])
        if pose_bounds_mm_deg is None:
            bounds += [(None, None)] * k
        else:
            pb = np.asarray(pose_bounds_mm_deg, float)
            pb = np.broadcast_to(pb, (6, 2)) if pb.shape == (2,) else pb
            bounds += [tuple(b) for b in pb[pose_mask]]
    x0 = np.concatenate(x0)

    def unpack(x):
        d = Drive(delays=np.array(drive0.delays, float), amplitudes=np.array(drive0.amplitudes, float),
                  pose=np.array(drive0.pose, float), burst=drive0.burst, ramp_cycles=drive0.ramp_cycles)
        i = 0
        for name, n in blocks:
            v = x[i:i + n]
            if name == "delays":
                d.delays = v / freq
                if wrap_delays:
                    d.delays = np.mod(d.delays, 1.0 / freq)
            elif name == "amplitudes":
                d.amplitudes = v.copy()
            else:
                p = d.pose.copy()
                p[pose_mask] = v * POSE_SCALE[pose_mask]
                d.pose = p
            i += n
        return d

    hist = []

    def fun(x):
        d = unpack(x)
        J, A, g = solver.value_and_grad(objective, d, probes, window=window, wrt=tuple(n for n, _ in blocks))
        if pose_penalty is not None and "pose" in g:
            P, dP = pose_penalty(np.asarray(d.pose, float))
            J += P
            g["pose"] = g["pose"] + dP
        gx = []
        for name, _ in blocks:
            if name == "delays":
                gx.append(g["delays"] / freq)
            elif name == "amplitudes":
                gx.append(g["amplitudes"])
            else:
                gx.append((g["pose"] * POSE_SCALE)[pose_mask])
        hist.append((J, A.copy()))
        if callback is not None:
            callback(len(hist), J, d, A)
        if verbose:
            print(f"  eval {len(hist):3d}  J = {J:.6g}")
        return J, np.concatenate(gx)

    res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": maxiter, "maxfun": 3 * maxiter, "ftol": 1e-7, "gtol": 1e-9})
    best = int(np.argmin([h[0] for h in hist]))
    drive = unpack(res.x)
    return OptimizationResult(drive=drive, J=float(res.fun), A=hist[best][1] if hist else None, history=[h[0] for h in hist],
                              n_evaluations=len(hist), message=str(res.message))


def penalized_focus_objective(target: int, avoid: list[int], max_ratio: float, weight: float = 10.0):
    """J = -|A_t|^2 + weight * sum_k relu(|A_k|^2 - max_ratio^2 |A_t|^2)."""

    def f(A):
        At = A[target]
        J = -abs(At) ** 2
        g = np.zeros_like(A)
        g[target] = -2 * At
        for k in avoid:
            v = abs(A[k]) ** 2 - max_ratio**2 * abs(At) ** 2
            if v > 0:
                J += weight * v
                g[k] += weight * 2 * A[k]
                g[target] += -weight * max_ratio**2 * 2 * At
        return J, g

    return f
