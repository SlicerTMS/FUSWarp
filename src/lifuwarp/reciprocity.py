"""Reciprocity-based beamforming for OpenLIFU (method 1).

A point source placed at a control point ``x_k`` and recorded on the transducer
surface gives, by acoustic reciprocity, the transfer coefficient from every
element to ``x_k`` -- one simulation per control point instead of one per
element.  With ``H[k, e]`` (complex, per unit element drive) the field at the
control points for complex drives ``c_e`` is ``A = H @ c``.

* ``TimeReversal`` (an OpenLIFU ``DelayMethod``): phase conjugation of the
  target row, ``c_e = exp(-i arg H[t, e])``.  This is the exact maximiser of the
  focal pressure for equal-amplitude elements, and corrects skull aberration with a
  single simulation.
* ``optimize_constrained_focus``: maximise the focal pressure subject to
  ``|A_k| <= max_ratio * |A_target|`` at avoidance points and ``|c_e| <= 1``
  (SLSQP on the real/imaginary parts).  Returns OpenLIFU delays + apodizations.

Conventions: element ``e`` driven by ``a_e sin(w (t - tau_e))`` has complex drive
``c_e = -i a_e exp(-i w tau_e)``; complex amplitudes satisfy ``p(t) = Re(A exp(i w t))``.

The reciprocal (point-source) run uses the same additive source as the forward
run, whose strength scales with the local impedance, so
``G(target <- element) = G(element <- target) * Z_target / Z_element``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

import numpy as np

from .fdtd_warp import Drive, WarpAcousticSolver
from .geometry import Grid, SourceGeometry

C_SIN = -1j  # complex amplitude of sin(w t)


# --------------------------------------------------------------------------- conventions


def drive_to_complex(delays, amplitudes, freq: float) -> np.ndarray:
    w = 2 * np.pi * freq
    return C_SIN * np.asarray(amplitudes) * np.exp(-1j * w * np.asarray(delays))


def complex_to_drive(cw, freq: float, ref_delays=None) -> tuple[np.ndarray, np.ndarray]:
    """Complex element drives -> (delays >= 0, apodization in [0, 1]).

    Phase only defines the delay modulo one period; the period is chosen closest to
    ``ref_delays`` (e.g. geometric delays) so that the burst envelopes still overlap.
    """
    cw = np.asarray(cw, dtype=np.complex128)
    w = 2 * np.pi * freq
    T = 1.0 / freq
    amp = np.abs(cw)
    tau = -np.angle(cw / C_SIN) / w
    if ref_delays is not None:
        ref = np.asarray(ref_delays, dtype=np.float64)
        tau = ref + ((tau - ref + T / 2) % T - T / 2)
    tau = tau - tau.min()
    apod = amp / amp.max() if amp.max() > 0 else amp
    return tau, apod


# --------------------------------------------------------------------------- media


@dataclass
class Medium:
    grid: Grid
    c: np.ndarray
    rho: np.ndarray
    alpha: np.ndarray | None = None  # Np/m at the drive frequency

    def impedance_at(self, pts) -> np.ndarray:
        g = np.clip(np.rint(self.grid.world_to_index(np.asarray(pts).reshape(-1, 3))).astype(int), 0,
                    np.array(self.grid.shape) - 1)
        return (self.rho * self.c)[g[:, 0], g[:, 1], g[:, 2]]


def _point_source(x) -> SourceGeometry:
    return SourceGeometry(points=np.asarray(x, float).reshape(1, 3), weights=np.ones(1),
                          element_index=np.zeros(1, np.int32), areas=np.ones(1),
                          normals=np.array([[0.0, 0.0, 1.0]]), centers=np.asarray(x, float).reshape(1, 3))


def _element_sum(values, src: SourceGeometry) -> np.ndarray:
    return np.bincount(src.element_index, weights=values.real, minlength=src.n_elements) + 1j * np.bincount(
        src.element_index, weights=values.imag, minlength=src.n_elements)


def _sim_duration(points, src: SourceGeometry, c_min: float, freq: float, ramp: float, n_lockin: float, settle: float = 3.0):
    d = max(np.linalg.norm(src.points[None, :, :] - np.asarray(points).reshape(-1, 1, 3), axis=-1).max(), 1e-3)
    return 1.15 * d / c_min + (ramp + settle + n_lockin) / freq


# --------------------------------------------------------------------------- transfer matrices


def rayleigh_transfer(points, src: SourceGeometry, freq: float, c: float = 1500.0, alpha: float = 0.0) -> np.ndarray:
    """Homogeneous-medium reference: H[k, e] = sum_j i k dA_j exp(-(i k + alpha) r) / (2 pi r)."""
    k = 2 * np.pi * freq / c
    counts = np.bincount(src.element_index, minlength=src.n_elements)
    dA = src.areas[src.element_index] / counts[src.element_index]
    pts = np.asarray(points).reshape(-1, 3)
    H = np.zeros((len(pts), src.n_elements), complex)
    for i, x in enumerate(pts):
        r = np.linalg.norm(src.points - x, axis=1)
        H[i] = _element_sum(1j * k * dA * np.exp(-(1j * k + alpha) * r) / (2 * np.pi * r), src)
    return H


def reciprocal_transfer_warp(
    medium: Medium,
    src: SourceGeometry,
    points,
    freq: float,
    *,
    n_lockin: float = 4.0,
    ramp_cycles: float = 2.0,
    cfl: float = 0.3,
    npml: int = 12,
    device: str | None = None,
) -> np.ndarray:
    """H[k, e] from one Warp point-source simulation per control point."""
    pts = np.asarray(points, float).reshape(-1, 3)
    t_end = _sim_duration(pts, src, float(medium.c.min()), freq, ramp_cycles, n_lockin)
    solver = WarpAcousticSolver(medium.grid, medium.c, medium.rho, medium.alpha, freq=freq, cfl=cfl,
                                t_end=t_end, npml=npml, device=device)
    window = solver.default_window(n_lockin)
    Z_src = medium.impedance_at(src.points)
    H = np.zeros((len(pts), src.n_elements), complex)
    for i, x in enumerate(pts):
        res = solver.simulate(Drive(delays=np.zeros(1), amplitudes=np.ones(1), ramp_cycles=ramp_cycles),
                              sources=_point_source(x), probes=src.points, window=window, record_pmax=False)
        Zk = medium.impedance_at(x)[0]
        H[i] = _element_sum(src.weights * res.probe_amplitude / C_SIN * Zk / Z_src, src)
    return H


def reciprocal_transfer_kwave(
    arr,
    params,
    points,
    freq: float,
    *,
    n_lockin: float = 4.0,
    ramp_cycles: float = 2.0,
    cfl: float = 0.3,
    gpu: bool = False,
    transform: np.ndarray | None = None,
) -> np.ndarray:
    """H[k, e] from one k-Wave point-source simulation per control point (OpenLIFU grid and transducer)."""
    from copy import deepcopy

    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.kspaceFirstOrder3D import kspaceFirstOrder3D
    from kwave.options.simulation_execution_options import SimulationExecutionOptions
    from kwave.options.simulation_options import SimulationOptions
    from openlifu.sim.kwave_if import get_karray, get_kgrid

    from .kwave_runtime import configure_dylibs, narrowband_medium
    from .openlifu_compat import medium_from_params

    configure_dylibs()
    grid, c, rho, _ = medium_from_params(params, freq)
    med = Medium(grid, c, rho)
    src = SourceGeometry.from_transducer(arr, grid.dx, transform=transform)
    pts = np.asarray(points, float).reshape(-1, 3)
    t_end = _sim_duration(pts, src, float(c.min()), freq, ramp_cycles, n_lockin)
    dt = cfl * grid.dx / float(c.max())
    kgrid = get_kgrid(params.coords, t_end=t_end, dt=dt)
    nt, dt = int(kgrid.Nt), float(kgrid.dt)
    medium = narrowband_medium(params, freq)
    tarr = arr
    if transform is not None:
        tarr = arr.copy()
        tarr.transform(transform)
    from openlifu.util.units import getunitconversion

    offset = [-float(params[d].values.mean()) * getunitconversion(params[d].attrs["units"], "m") for d in params.coords.dims]
    karray = get_karray(tarr, translation=offset)
    mask = karray.get_array_binary_mask(kgrid)
    t = np.arange(nt) * dt
    tr = ramp_cycles / freq
    env = np.where(t < tr, 0.5 - 0.5 * np.cos(np.pi * t / tr), 1.0)
    signal = (env * np.sin(2 * np.pi * freq * t))[None, :]
    window = ((nt - 1) * dt - n_lockin / freq, (nt - 1) * dt)
    start = int(np.floor(window[0] / dt))
    Z_el = med.impedance_at(src.centers)
    H = np.zeros((len(pts), src.n_elements), complex)
    for i, x in enumerate(pts):
        p_mask = np.zeros(grid.shape)
        p_mask[grid.nearest_index(x)] = 1
        source = kSource()
        source.p_mask = p_mask
        source.p = signal
        sensor = kSensor(mask, record=["p"])
        sensor.record_start_index = start + 1
        out = kspaceFirstOrder3D(
            kgrid=kgrid, medium=deepcopy(medium), source=source, sensor=sensor,
            simulation_options=SimulationOptions(pml_auto=True, pml_inside=False, save_to_disk=True, data_cast="single"),
            execution_options=SimulationExecutionOptions(is_gpu_simulation=gpu, show_sim_log=False),
        )
        p = np.asarray(out["p"])
        if p.shape[0] != mask.sum():
            p = p.T
        el = karray.combine_sensor_data(kgrid, p)  # element-averaged pressure
        tt = (start + np.arange(el.shape[1])) * dt
        A = lockin_times(el, tt, freq, window)
        Zk = med.impedance_at(x)[0]
        H[i] = src.areas / grid.dx**2 * A / C_SIN * Zk / Z_el
    return H


def lockin_times(series, t, freq, window):
    m = (t >= window[0]) & (t <= window[1])
    w = 2 * np.pi * freq
    dt = float(np.diff(t).mean())
    return 2.0 / (window[1] - window[0]) * np.sum(series[..., m] * np.exp(-1j * w * t[m]), axis=-1) * dt


# --------------------------------------------------------------------------- beamformers


def time_reversal_weights(h_target: np.ndarray) -> np.ndarray:
    """Equal-amplitude phase conjugation: maximises |sum_e h_e c_e| subject to |c_e| = 1."""
    return np.exp(-1j * np.angle(h_target))


def optimize_constrained_focus(
    h_target: np.ndarray,
    H_avoid: np.ndarray,
    max_ratio: float,
    amp_max: float = 1.0,
    x0: np.ndarray | None = None,
    maxiter: int = 500,
) -> dict:
    """max Re(h_t . c)  s.t.  |H_k . c| <= max_ratio * Re(h_t . c),  |c_e| <= amp_max."""
    from scipy.optimize import minimize

    h = np.asarray(h_target, complex)
    Hk = np.atleast_2d(np.asarray(H_avoid, complex))
    N = h.size
    hr, hi = h.real, h.imag
    c0 = time_reversal_weights(h) * amp_max if x0 is None else np.asarray(x0, complex)
    x0v = np.concatenate([c0.real, c0.imag])
    r2 = max_ratio**2

    def split(x):
        return x[:N], x[N:]

    def obj(x):
        cr, ci = split(x)
        return -(hr @ cr - hi @ ci), -np.concatenate([hr, -hi])

    def g_amp(x):
        cr, ci = split(x)
        return amp_max**2 - cr**2 - ci**2

    def g_amp_jac(x):
        cr, ci = split(x)
        return np.hstack([np.diag(-2 * cr), np.diag(-2 * ci)])

    def g_av(x):
        cr, ci = split(x)
        s = hr @ cr - hi @ ci
        re = Hk.real @ cr - Hk.imag @ ci
        im = Hk.real @ ci + Hk.imag @ cr
        return r2 * s**2 - re**2 - im**2

    def g_av_jac(x):
        cr, ci = split(x)
        s = hr @ cr - hi @ ci
        re = Hk.real @ cr - Hk.imag @ ci
        im = Hk.real @ ci + Hk.imag @ cr
        ds = np.concatenate([hr, -hi])
        dre = np.hstack([Hk.real, -Hk.imag])
        dim = np.hstack([Hk.imag, Hk.real])
        return 2 * r2 * s * ds[None, :] - 2 * re[:, None] * dre - 2 * im[:, None] * dim

    res = minimize(
        lambda x: obj(x)[0], x0v, jac=lambda x: obj(x)[1], method="SLSQP",
        constraints=[{"type": "ineq", "fun": g_amp, "jac": g_amp_jac},
                     {"type": "ineq", "fun": g_av, "jac": g_av_jac}],
        options={"maxiter": maxiter, "ftol": 1e-10},
    )
    cr, ci = split(res.x)
    c = cr + 1j * ci
    return {"weights": c, "A_target": h @ c, "A_avoid": Hk @ c, "success": bool(res.success), "message": res.message}


# --------------------------------------------------------------------------- OpenLIFU integration


def _target_m(target) -> np.ndarray:
    return np.asarray(target.get_position(units="m"), dtype=np.float64)


def transfer_for_openlifu(arr, params, points_m, freq, backend: str = "warp", transform=None, ppw_min: float = 8.0,
                          **kw) -> np.ndarray:
    if backend == "kwave":
        return reciprocal_transfer_kwave(arr, params, points_m, freq, transform=transform, **kw)
    if backend != "warp":
        raise ValueError(f"unknown backend {backend!r}")
    from .openlifu_compat import medium_from_params, required_upsampling, upsample

    grid0, c, rho, alpha = medium_from_params(params, freq)
    f = required_upsampling(grid0, float(c.min()), freq, ppw_min)
    grid, (c, rho, alpha) = upsample(grid0, [c, rho, alpha], f)
    src = SourceGeometry.from_transducer(arr, grid.dx, transform=transform)
    return reciprocal_transfer_warp(Medium(grid, c, rho, alpha), src, points_m, freq, **kw)


def _register(cls_name: str, cls) -> None:
    import openlifu.bf.delay_methods as dm

    setattr(dm, cls_name, cls)
    if cls_name not in dm.__all__:
        dm.__all__.append(cls_name)


try:  # OpenLIFU is optional for the solver itself
    import pandas as pd
    from openlifu.bf.delay_methods import DelayMethod, Direct
    from openlifu.util.annotations import OpenLIFUFieldData

    @dataclass
    class TimeReversal(DelayMethod):
        """Skull-corrected delays by time reversal (phase conjugation) of a target point source."""

        backend: Annotated[str, OpenLIFUFieldData("Solver backend", "'warp' or 'kwave'")] = "warp"
        frequency: Annotated[float, OpenLIFUFieldData("Frequency (Hz)", "0 = transducer frequency")] = 0.0
        c0: Annotated[float, OpenLIFUFieldData("Reference sound speed (m/s)", "Used to unwrap phases")] = 1500.0
        cfl: Annotated[float, OpenLIFUFieldData("CFL number", "Time step of the reciprocal run")] = 0.3

        def calc_delays(self, arr, target, params, transform: np.ndarray | None = None):
            ref = Direct(c0=self.c0).calc_delays(arr, target, params, transform=transform)
            if params is None:
                return ref
            freq = self.frequency or float(arr.frequency)
            H = transfer_for_openlifu(arr, params, _target_m(target), freq, backend=self.backend,
                                      transform=transform, cfl=self.cfl)
            delays, _ = complex_to_drive(time_reversal_weights(H[0]), freq, ref_delays=ref)
            self.last_transfer = H[0]
            return delays

        def to_dict(self):
            d = {k: v for k, v in self.__dict__.items() if k != "last_transfer"}
            d["class"] = self.__class__.__name__
            return d

        def to_table(self) -> pd.DataFrame:
            return pd.DataFrame.from_records([
                {"Name": "Type", "Value": "Time reversal", "Unit": ""},
                {"Name": "Backend", "Value": self.backend, "Unit": ""},
                {"Name": "Frequency", "Value": self.frequency or "transducer", "Unit": "Hz"},
                {"Name": "Reference Sound Speed", "Value": self.c0, "Unit": "m/s"},
            ])

    _register("TimeReversal", TimeReversal)

    def plan_constrained_focus(arr, params, target, avoid_points_m, max_ratio: float, backend: str = "warp",
                               frequency: float | None = None, c0: float = 1500.0, transform=None, **kw) -> dict:
        """Delays + apodization that maximise focal pressure with off-target caps (OpenLIFU objects)."""
        freq = frequency or float(arr.frequency)
        pts = np.vstack([_target_m(target)[None, :], np.asarray(avoid_points_m, float).reshape(-1, 3)])
        H = transfer_for_openlifu(arr, params, pts, freq, backend=backend, transform=transform, **kw)
        opt = optimize_constrained_focus(H[0], H[1:], max_ratio)
        ref = Direct(c0=c0).calc_delays(arr, target, params, transform=transform)
        delays, apod = complex_to_drive(opt["weights"], freq, ref_delays=ref)
        opt.update(delays=delays, apodization=apod, H=H)
        return opt

except ImportError:  # pragma: no cover
    pass


__all__ = [
    "Medium", "drive_to_complex", "complex_to_drive", "rayleigh_transfer", "reciprocal_transfer_warp",
    "reciprocal_transfer_kwave", "time_reversal_weights", "optimize_constrained_focus",
]
