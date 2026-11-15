"""Drop-in replacement for ``openlifu.sim.kwave_if.run_simulation`` backed by the Warp solver.

``use_warp_solver()`` patches OpenLIFU so that ``Protocol.calc_solution`` /
``Solution.simulate`` (and therefore the SlicerOpenLIFU Sonication Planner) run
the Warp FDTD solver instead of k-Wave.  Outputs are the same xarray Dataset
(``p_max``, ``p_min`` [Pa], ``intensity`` [W/cm^2]).
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np
import xarray as xa

from .fdtd_warp import WarpAcousticSolver
from .geometry import Grid, SourceGeometry

DB_PER_NP = 20.0 / math.log(10.0)  # 8.686


def alpha_np_per_m(alpha_db_cm_mhz, freq: float, alpha_power: float = 0.9):
    """OpenLIFU/k-Wave attenuation [dB/(cm MHz^y)] -> amplitude attenuation [Np/m] at freq."""
    return np.asarray(alpha_db_cm_mhz, dtype=np.float64) * (freq / 1e6) ** alpha_power * 100.0 / DB_PER_NP


def medium_from_params(params: xa.Dataset, freq: float, ref_values_only: bool = False):
    """(Grid, c, rho, alpha[Np/m]) from an OpenLIFU simulation-parameter Dataset."""
    grid = Grid.from_coords(params.coords)

    def val(name):
        if ref_values_only:
            return np.full(grid.shape, params[name].attrs["ref_value"], np.float32)
        return np.asarray(params[name].data, np.float32)

    return grid, val("sound_speed"), val("density"), alpha_np_per_m(val("attenuation"), freq).astype(np.float32)


def upsample(grid: Grid, arrays: list[np.ndarray], factor: int) -> tuple[Grid, list[np.ndarray]]:
    """Refine the grid by an integer factor so that original voxels coincide with fine voxels.

    Medium maps are resampled with nearest-neighbour lookup to keep tissue boundaries sharp.
    """
    if factor == 1:
        return grid, arrays
    shape = tuple((n - 1) * factor + 1 for n in grid.shape)
    fine = Grid(shape=shape, dx=grid.dx / factor, origin=grid.origin)
    idx = [np.clip(np.rint(np.arange(n) / factor).astype(int), 0, m - 1) for n, m in zip(shape, grid.shape)]
    out = [a[np.ix_(*idx)] for a in arrays]
    return fine, out


def required_upsampling(grid: Grid, c_min: float, freq: float, ppw_min: float) -> int:
    ppw = c_min / freq / grid.dx
    return max(1, int(math.ceil(ppw_min / ppw)))


def taper_signals(table: np.ndarray, dt: float, freq: float, cycles: float) -> np.ndarray:
    """Raised-cosine taper of ``cycles`` periods at the start and end of each non-zero segment."""
    out = np.array(table, dtype=np.float64)
    m = max(1, int(round(cycles / freq / dt)))
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(m) + 0.5) / m)
    for row in out:
        nz = np.flatnonzero(row)
        if nz.size == 0:
            continue
        a, b = nz[0], nz[-1] + 1
        k = min(m, (b - a) // 2)
        row[a:a + k] *= ramp[:k]
        row[b - k:b] *= ramp[:k][::-1]
    return out


def run_simulation(
    arr,
    params: xa.Dataset,
    delays: np.ndarray | None = None,
    apod: np.ndarray | None = None,
    freq: float = 1e6,
    cycles: float = 20,
    amplitude: float = 1,
    dt: float = 0,
    t_end: float = 0,
    cfl: float = 0.5,
    ref_values_only: bool = False,
    ppw_min: float = 8.0,
    npml: int = 12,
    taper_cycles: float = 1.0,
    return_solver: bool = False,
    **_ignored,
):
    """Same signature and outputs as ``openlifu.sim.kwave_if.run_simulation`` (k-Wave-only options ignored).

    The FDTD scheme needs ~8 points per wavelength (k-Wave's pseudospectral scheme
    needs ~3), so the grid is refined internally by an integer factor and the
    outputs are sampled back onto the original grid.

    OpenLIFU's drive starts and stops abruptly; its broadband edges are dispersed by
    the finite-difference stencil and add a ringing transient (~+9 % on the peak
    negative pressure at 7.5 points per wavelength).  ``taper_cycles`` applies a
    raised-cosine taper of that many cycles to both ends of every element signal
    (0 disables it).
    """
    delays = np.zeros(arr.numelements()) if delays is None else np.asarray(delays)
    apod = np.ones(arr.numelements()) if apod is None else np.asarray(apod)
    grid0, c, rho, alpha = medium_from_params(params, freq, ref_values_only)
    f = required_upsampling(grid0, float(c.min()), freq, ppw_min)
    grid, (c, rho, alpha) = upsample(grid0, [c, rho, alpha], f)
    cfl = min(cfl, 0.3)
    src = SourceGeometry.from_transducer(arr, grid.dx)
    solver = WarpAcousticSolver(
        grid, c, rho, alpha, sources=src, freq=freq, dt=dt or None, cfl=cfl, t_end=t_end or None, npml=npml
    )
    table = arr.calc_output(amplitude=amplitude, cycles=cycles, frequency=freq, dt=solver.dt, delays=delays, apod=apod)
    if taper_cycles > 0:
        table = taper_signals(table, solver.dt, freq, taper_cycles)
    # sample index n is applied at step n (time n*dt) like k-Wave's source.p
    res = solver.simulate(source_table=table, record_pmax=True)
    sl = tuple(slice(None, None, f) for _ in range(3))
    p_max, p_min = res.p_max[sl], -res.p_min[sl]
    Z = np.asarray(params["density"].data) * np.asarray(params["sound_speed"].data)
    ds = xa.Dataset(
        {
            "p_max": xa.DataArray(p_max, coords=params.coords, name="p_max", attrs={"units": "Pa", "long_name": "PPP"}),
            "p_min": xa.DataArray(p_min, coords=params.coords, name="p_min", attrs={"units": "Pa", "long_name": "PNP"}),
            "intensity": xa.DataArray(
                1e-4 * p_min**2 / (2 * Z), coords=params.coords, name="I", attrs={"units": "W/cm^2", "long_name": "Intensity"}
            ),
        }
    )
    return (ds, solver) if return_solver else ds


@contextmanager
def use_warp_solver(**defaults):
    """Route OpenLIFU's simulations (``Solution.simulate``) through the Warp solver inside the context."""
    import openlifu.plan.solution as sol
    import openlifu.sim as sim

    orig = (sol.run_simulation, sim.run_simulation)

    def patched(**kw):
        kw = {**defaults, **kw}
        kw.pop("gpu", None)
        return run_simulation(**kw)

    sol.run_simulation = patched
    sim.run_simulation = patched
    try:
        yield
    finally:
        sol.run_simulation, sim.run_simulation = orig
