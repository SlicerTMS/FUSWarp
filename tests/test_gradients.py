"""Adjoint (checkpointed wp.Tape) gradients versus central finite differences."""

import numpy as np
import pytest

from fuswarp.fdtd_warp import Drive, WarpAcousticSolver, focal_intensity_objective
from fuswarp.geometry import Grid, SourceGeometry, flat_matrix_array

F = 500e3
C0 = 1500.0


@pytest.fixture(scope="module")
def setup():
    dx = C0 / F / 6
    n = (20, 20, 30)
    grid = Grid(n, dx, origin=(-9.5 * dx, -9.5 * dx, -2 * dx))
    sizes, mats = flat_matrix_array(2, 2, 3e-3, 0.3e-3)
    src = SourceGeometry.from_rects(None, sizes, mats, dx)
    c = np.full(n, C0, np.float32)
    c[:, :, 12:16] = 1800.0  # refracting layer
    s = WarpAcousticSolver(grid, c, 1000.0, 5.0, sources=src, freq=F, t_end=8 / F, npml=8)
    rng = np.random.default_rng(1)
    drive = Drive(rng.uniform(0, 0.5 / F, 4), rng.uniform(0.6, 1, 4),
                  np.array([0.2e-3, -0.1e-3, 0.1e-3, 0.02, -0.03, 0.05]))
    probes = np.array([[0.5e-3, 0.3e-3, 10e-3]])
    obj = focal_intensity_objective(0)
    J0, _, g = s.value_and_grad(obj, drive, probes, wrt=("delays", "amplitudes", "pose", "sound_speed"), segment=12)
    return s, c, drive, probes, obj, J0, g


def _J(s, obj, drive, probes, **over):
    d = Drive(over.get("delays", drive.delays), over.get("amplitudes", drive.amplitudes), over.get("pose", drive.pose))
    return obj(s.simulate(d, probes=probes, record_pmax=False).probe_amplitude)[0]


def _fd(f, h):
    return (f(h) - f(-h)) / (2 * h)


def test_objective_matches_forward(setup):
    s, c, drive, probes, obj, J0, g = setup
    assert J0 == pytest.approx(_J(s, obj, drive, probes), rel=1e-5)


@pytest.mark.parametrize("i", [0, 1])
def test_delay_and_amplitude_gradients(setup, i):
    s, c, drive, probes, obj, J0, g = setup
    e = np.eye(4)[i]
    # 10 ns (0.5 % of a period): truncation error ~2e-4, while the float32 objective's run-to-run noise (atomic adds
    # in the source scatter) stays well below the tolerance; 2 ns made the reference itself vary by ~0.1 %
    fd_tau = _fd(lambda h: _J(s, obj, drive, probes, delays=drive.delays + h * e), 1e-8)
    fd_amp = _fd(lambda h: _J(s, obj, drive, probes, amplitudes=drive.amplitudes + h * e), 1e-2)
    assert g["delays"][i] == pytest.approx(fd_tau, rel=2e-3)
    assert g["amplitudes"][i] == pytest.approx(fd_amp, rel=2e-3)


@pytest.mark.parametrize("i,h", [(0, 1e-6), (2, 1e-6), (3, 1e-3), (5, 1e-3)])
def test_pose_gradients(setup, i, h):
    # small steps: the cubic source weights have derivative jumps at grid nodes
    s, c, drive, probes, obj, J0, g = setup
    e = np.eye(6)[i]
    fd = _fd(lambda hh: _J(s, obj, drive, probes, pose=drive.pose + hh * e), h)
    assert g["pose"][i] == pytest.approx(fd, rel=1e-2)


def test_sound_speed_gradient(setup):
    s, c, drive, probes, obj, J0, g = setup
    rng = np.random.default_rng(2)
    d = rng.standard_normal(c.shape).astype(np.float32)
    d[:, :, :10] = 0  # keep the transducer surface in water

    def J(h):
        s.set_sound_speed(c + h * d)
        return _J(s, obj, drive, probes)

    try:
        fd = _fd(J, 2.0)
    finally:
        s.set_sound_speed(c)
    assert float((g["sound_speed"] * d).sum()) == pytest.approx(fd, rel=5e-3)
