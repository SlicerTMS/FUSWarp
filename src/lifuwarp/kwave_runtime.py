"""Make k-Wave (k-wave-python 0.4.0) usable on Apple-Silicon macOS.

Two problems were found with the ``kspaceFirstOrder-OMP`` binary that
k-wave-python downloads for ``darwin``:

1. It links against Homebrew libraries at fixed paths, including
   ``libhdf5.310.dylib`` (HDF5 1.14), which current Homebrew (HDF5 2.x) no longer
   provides.  ``configure_dylibs()`` points ``DYLD_FALLBACK_LIBRARY_PATH`` at a
   folder holding HDF5 1.14 libraries (``third_party/kwave_dylibs``).
2. Any power-law absorption with ``alpha_power != 2`` produces NaN/inf
   pressure (the fractional-Laplacian term is not guarded at k = 0).  OpenLIFU
   always uses ``alpha_power = 0.9``, so every OpenLIFU simulation on this
   binary silently returns garbage (p_min = 3.4e38).
   ``narrowband_medium()`` builds an equivalent medium with ``alpha_power = 2``
   whose attenuation matches the original at the drive frequency, which is
   exact for the single-frequency tone bursts OpenLIFU simulates.

   Limitation: k-Wave's ``alpha_power = 2`` term behaves like a viscosity that
   grows with k^2; for skull-level attenuation the explicit time step becomes
   unstable and the run diverges.  ``patched_openlifu_kwave`` therefore checks
   the output and raises instead of returning non-finite pressures.  Only weak
   absorption (water, soft tissue) is reliable with this workaround.
"""

from __future__ import annotations

import os
import platform
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

DEFAULT_DYLIB_DIR = Path(__file__).resolve().parents[2] / "third_party" / "kwave_dylibs"
IS_DARWIN = platform.system() == "Darwin"


def configure_dylibs(dylib_dir: str | os.PathLike | None = None) -> None:
    """Prepend the HDF5-1.14 folder to DYLD_FALLBACK_LIBRARY_PATH (inherited by the k-Wave subprocess)."""
    if not IS_DARWIN:
        return
    d = Path(dylib_dir or os.environ.get("LIFUWARP_KWAVE_DYLIBS", DEFAULT_DYLIB_DIR))
    if not (d / "libhdf5.310.dylib").exists():
        raise FileNotFoundError(f"libhdf5.310.dylib not found in {d}; see README (k-Wave on macOS)")
    parts = [str(d), "/usr/local/lib", "/usr/lib"]
    cur = os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
    for p in cur.split(":"):
        if p and p not in parts:
            parts.append(p)
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join(parts)


def needs_narrowband_absorption() -> bool:
    return IS_DARWIN


def equivalent_alpha_coeff(alpha_coeff, alpha_power: float, freq: float, new_power: float = 2.0):
    """alpha_coeff' with alpha_coeff' f^new_power == alpha_coeff f^alpha_power at f = freq (MHz units)."""
    f_mhz = freq / 1e6
    return np.asarray(alpha_coeff) * f_mhz ** (alpha_power - new_power)


def narrowband_medium(params, freq: float, ref_values_only: bool = False, alpha_power: float = 0.9):
    """kWaveMedium matching openlifu.sim.kwave_if.get_medium, with alpha_power=2 on macOS."""
    from kwave.kmedium import kWaveMedium

    def val(name):
        return params[name].attrs["ref_value"] if ref_values_only else params[name].data

    alpha = val("attenuation")
    y = alpha_power
    if needs_narrowband_absorption():
        alpha = equivalent_alpha_coeff(alpha, alpha_power, freq)
        y = 2.0
    alpha = np.maximum(np.asarray(alpha, dtype=np.float64), 1e-6)
    return kWaveMedium(
        sound_speed=val("sound_speed"),
        density=val("density"),
        alpha_coeff=alpha,
        alpha_power=y,
        alpha_mode="no_dispersion",
    )


@contextmanager
def patched_openlifu_kwave():
    """Run OpenLIFU's own k-Wave pipeline with the macOS fixes applied.

    Inside the context ``openlifu.sim.kwave_if.run_simulation`` uses
    ``narrowband_medium`` (drive-frequency-matched absorption) and the HDF5 dylib path.
    """
    import openlifu.sim.kwave_if as kif

    configure_dylibs()
    orig_get_medium = kif.get_medium

    def get_medium(params, ref_values_only=False):
        freq = sys._getframe(1).f_locals.get("freq")
        if freq is None or not needs_narrowband_absorption():
            return orig_get_medium(params, ref_values_only=ref_values_only)
        return narrowband_medium(params, freq, ref_values_only=ref_values_only)

    import openlifu.plan.solution as sol
    import openlifu.sim as sim

    orig_runs = (kif.run_simulation, sim.run_simulation, sol.run_simulation)

    def checked_run(*args, **kw):
        out = orig_runs[0](*args, **kw)
        ds = out[0] if isinstance(out, tuple) else out
        if not np.isfinite(ds["p_min"].values).all() or float(np.abs(ds["p_min"].values).max()) > 1e30:
            raise FloatingPointError(
                "k-Wave returned non-finite pressure (macOS binary: absorption too strong for the "
                "alpha_power=2 workaround); use the Warp solver for this medium")
        return out

    kif.get_medium = get_medium
    kif.run_simulation = sim.run_simulation = sol.run_simulation = checked_run
    try:
        yield
    finally:
        kif.get_medium = orig_get_medium
        kif.run_simulation, sim.run_simulation, sol.run_simulation = orig_runs
