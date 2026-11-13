"""Simple OpenLIFU-style simulation scenes for tests and benchmarks."""

from __future__ import annotations

import numpy as np
import xarray as xa

WATER = dict(sound_speed=1500.0, density=1000.0, attenuation=0.0022)  # attenuation in dB/(cm MHz^y)
SKULL = dict(sound_speed=2800.0, density=1900.0, attenuation=8.0)
BRAIN = dict(sound_speed=1550.0, density=1040.0, attenuation=0.6)


def make_params(x_extent, y_extent, z_extent, spacing_mm: float, fill=WATER) -> xa.Dataset:
    """OpenLIFU params Dataset (coords in mm) filled with one material."""
    axes = [np.arange(lo, hi + spacing_mm / 2, spacing_mm) for lo, hi in (x_extent, y_extent, z_extent)]
    coords = xa.Coordinates({"x": axes[0], "y": axes[1], "z": axes[2]})
    for d in "xyz":
        coords[d].attrs["units"] = "mm"
    shape = tuple(len(a) for a in axes)
    units = {"sound_speed": "m/s", "density": "kg/m^3", "attenuation": "dB/cm/MHz"}
    return xa.Dataset({k: xa.DataArray(np.full(shape, v, np.float32), coords=coords,
                                       attrs={"units": units[k], "ref_value": v}) for k, v in fill.items()})


def add_tilted_plate(params: xa.Dataset, z0_mm: float, thickness_mm: float, tilt_deg: float, material=SKULL,
                     behind=BRAIN, wobble_mm: float = 0.0, wobble_period_mm: float = 12.0) -> xa.Dataset:
    """Insert a plate z0 + x tan(tilt) (+ optional sinusoidal thickness wobble) with tissue behind it."""
    out = params.copy(deep=True)
    X, Y, Z = np.meshgrid(params.x.values, params.y.values, params.z.values, indexing="ij")
    front = z0_mm + X * np.tan(np.radians(tilt_deg))
    back = front + thickness_mm + wobble_mm * np.sin(2 * np.pi * Y / wobble_period_mm)
    plate = (Z >= front) & (Z < back)
    tissue = Z >= back
    for k in ("sound_speed", "density", "attenuation"):
        a = out[k].values
        a[tissue] = behind[k]
        a[plate] = material[k]
    return out
