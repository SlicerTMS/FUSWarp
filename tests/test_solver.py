"""Forward-solver accuracy against analytical solutions."""

import numpy as np
import pytest

from lifuwarp.fdtd_warp import Drive, WarpAcousticSolver
from lifuwarp.geometry import Grid, SourceGeometry, flat_matrix_array
from lifuwarp.reciprocity import drive_to_complex, rayleigh_transfer

F = 500e3
C = 1500.0
LAM = C / F


def point_source(x=(0, 0, 0)):
    x = np.asarray(x, float).reshape(1, 3)
    return SourceGeometry(points=x, weights=np.ones(1), element_index=np.zeros(1, np.int32), areas=np.ones(1),
                          normals=np.array([[0, 0, 1.0]]), centers=x)


@pytest.mark.parametrize("n", [33, 34])  # source on a node (odd) and between nodes (even)
def test_point_source_matches_free_space_greens_function(n):
    dx = LAM / 8
    grid = Grid((n, n, n), dx, origin=-(n - 1) / 2 * dx * np.ones(3))
    s = WarpAcousticSolver(grid, C, 1000.0, sources=point_source(), freq=F, t_end=2 * LAM / C + 10 / F, npml=10)
    r = np.array([1.0, 1.5]) * LAM
    A = s.simulate(Drive(None, None), probes=np.stack([r, 0 * r, 0 * r], 1), record_pmax=False).probe_amplitude
    k = 2 * np.pi / LAM
    A_th = k * dx**2 / (2 * np.pi * r) * np.exp(-1j * k * r)  # unit sin drive, weight 1
    np.testing.assert_allclose(np.abs(A) / np.abs(A_th), 1.0, atol=0.015)
    assert np.abs(np.degrees(np.angle(A / A_th))).max() < 2.0


def test_absorption_matches_exponential_decay():
    dx = LAM / 8
    n = 33
    grid = Grid((n, n, n), dx, origin=-(n - 1) / 2 * dx * np.ones(3))
    alpha = 20.0  # Np/m
    r = np.array([1.0, 1.75]) * LAM
    probes = np.stack([r, 0 * r, 0 * r], 1)
    amps = []
    for a in (0.0, alpha):
        s = WarpAcousticSolver(grid, C, 1000.0, a, sources=point_source(), freq=F, t_end=2 * LAM / C + 10 / F, npml=10)
        amps.append(np.abs(s.simulate(Drive(None, None), probes=probes, record_pmax=False).probe_amplitude))
    ratio = amps[1] / amps[0]
    np.testing.assert_allclose(ratio, np.exp(-alpha * r), rtol=0.02)


def test_transducer_field_matches_rayleigh_integral():
    dx = LAM / 8
    sizes, mats = flat_matrix_array(3, 3, 3e-3, 0.3e-3)
    grid = Grid((40, 40, 64), dx, origin=(-19.5 * dx, -19.5 * dx, -3 * dx))
    src = SourceGeometry.from_rects(None, sizes, mats, dx)
    s = WarpAcousticSolver(grid, C, 1000.0, sources=src, freq=F, t_end=25e-3 / C + 10 / F, npml=10)
    probes = np.array([[0, 0, 8e-3], [0, 0, 16e-3], [2e-3, 1e-3, 20e-3], [-3e-3, 0, 12e-3]])
    rng = np.random.default_rng(0)
    tau = rng.uniform(0, 1 / F, 9)
    a = rng.uniform(0.5, 1, 9)
    A = s.simulate(Drive(tau, a), probes=probes, record_pmax=False).probe_amplitude
    A_ref = rayleigh_transfer(probes, src, F, C) @ drive_to_complex(tau, a, F)
    np.testing.assert_allclose(np.abs(A) / np.abs(A_ref), 1.0, atol=0.03)
    assert np.abs(np.degrees(np.angle(A / A_ref))).max() < 4.0


def test_unstable_time_step_is_rejected():
    grid = Grid((8, 8, 8), 1e-3, origin=np.zeros(3))
    with pytest.raises(ValueError, match="stability"):
        WarpAcousticSolver(grid, C, 1000.0, freq=F, dt=1e-6)
