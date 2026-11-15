"""Differentiable 3D linear-acoustics FDTD solver written with NVIDIA Warp.

Physics (heterogeneous fluid, linear):

    du/dt = -(1/rho) grad p
    dp/dt = -K div u - gamma p + S          K = rho c^2,  gamma = 2 alpha c

* staggered grid, 4th-order spatial / 2nd-order leap-frog time stepping;
* split-field PML (``npml`` cells) wrapped around the user domain, like k-Wave's
  ``pml_inside=False``;
* absorption ``alpha`` [Np/m] is applied at the drive frequency (narrow-band model),
  so ``gamma = 2 alpha c`` reproduces the power-law attenuation of a tone burst;
* additive pressure sources with the same scaling as k-Wave's additive
  ``kWaveArray`` source (``2 c dt / dx`` per unit drive, weight ``dA/dx^2``).

Reverse-mode gradients (``value_and_grad``) are taken with ``wp.Tape`` over
checkpointed segments of the time loop, so memory scales with
``sqrt(Nt)`` state copies instead of ``Nt``.  Differentiable inputs: element
delays, element amplitudes, a rigid transducer pose (translation + rotation
vector) and the sound-speed map.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import warp as wp

from .geometry import Grid, SourceGeometry

wp.config.quiet = True

C1 = wp.constant(9.0 / 8.0)
C2 = wp.constant(-1.0 / 24.0)
PI = wp.constant(math.pi)


# --------------------------------------------------------------------------- funcs


@wp.func
def ld(a: wp.array3d(dtype=float), i: int, j: int, k: int):
    v = float(0.0)
    if i >= 0 and j >= 0 and k >= 0 and i < a.shape[0] and j < a.shape[1] and k < a.shape[2]:
        v = a[i, j, k]
    return v


@wp.func
def ptot(
    px: wp.array3d(dtype=float), py: wp.array3d(dtype=float), pz: wp.array3d(dtype=float), i: int, j: int, k: int
):
    return ld(px, i, j, k) + ld(py, i, j, k) + ld(pz, i, j, k)


@wp.func
def add1(a: wp.array3d(dtype=float), i: int, j: int, k: int, v: float):
    if i >= 0 and j >= 0 and k >= 0 and i < a.shape[0] and j < a.shape[1] and k < a.shape[2]:
        wp.atomic_add(a, i, j, k, v)


@wp.func
def lag4(f: float):
    """4-point cubic Lagrange weights for nodes (-1, 0, 1, 2) at fractional offset f in [0, 1)."""
    return wp.vec4(
        -f * (f - 1.0) * (f - 2.0) / 6.0,
        (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0,
        -(f + 1.0) * f * (f - 2.0) / 2.0,
        (f + 1.0) * f * (f - 1.0) / 6.0,
    )


@wp.func
def scatter3(
    px: wp.array3d(dtype=float),
    py: wp.array3d(dtype=float),
    pz: wp.array3d(dtype=float),
    g: wp.vec3,
    q: float,
):
    """Cubic-Lagrange spreading of q (split equally over the three PML components).

    Trilinear spreading low-pass filters the source by cos(k dx / 2) per axis at
    half-cell offsets (~8 % at 8 points per wavelength); cubic weights reduce that
    to ~0.3 %.
    """
    i0 = int(wp.floor(g[0]))
    j0 = int(wp.floor(g[1]))
    k0 = int(wp.floor(g[2]))
    wx = lag4(g[0] - float(i0))
    wy = lag4(g[1] - float(j0))
    wz = lag4(g[2] - float(k0))
    q3 = q / 3.0
    for a in range(4):
        for b in range(4):
            for c in range(4):
                v = q3 * wx[a] * wy[b] * wz[c]
                add1(px, i0 + a - 1, j0 + b - 1, k0 + c - 1, v)
                add1(py, i0 + a - 1, j0 + b - 1, k0 + c - 1, v)
                add1(pz, i0 + a - 1, j0 + b - 1, k0 + c - 1, v)


@wp.func
def gather3(
    px: wp.array3d(dtype=float), py: wp.array3d(dtype=float), pz: wp.array3d(dtype=float), g: wp.vec3
):
    i0 = int(wp.floor(g[0]))
    j0 = int(wp.floor(g[1]))
    k0 = int(wp.floor(g[2]))
    wx = lag4(g[0] - float(i0))
    wy = lag4(g[1] - float(j0))
    wz = lag4(g[2] - float(k0))
    acc = float(0.0)
    for a in range(4):
        for b in range(4):
            for c in range(4):
                acc += wx[a] * wy[b] * wz[c] * ptot(px, py, pz, i0 + a - 1, j0 + b - 1, k0 + c - 1)
    return acc


@wp.func
def envelope(tt: float, tb: float, tr: float):
    """Tone-burst envelope: raised-cosine ramps of length tr, total length tb."""
    v = float(0.0)
    if tt > 0.0 and tt < tb:
        v = 1.0
        if tr > 0.0:
            if tt < tr:
                v = 0.5 - 0.5 * wp.cos(PI * tt / tr)
            elif tt > tb - tr:
                v = 0.5 - 0.5 * wp.cos(PI * (tb - tt) / tr)
    return v


@wp.func
def rodrigues(r: wp.vec3, p: wp.vec3):
    th = wp.length(r)
    out = p + wp.cross(r, p)
    if th > 1.0e-7:
        k = r / th
        out = p * wp.cos(th) + wp.cross(k, p) * wp.sin(th) + k * (wp.dot(k, p) * (1.0 - wp.cos(th)))
    return out


# --------------------------------------------------------------------------- kernels


@wp.kernel
def k_medium(
    c: wp.array3d(dtype=float),
    rho: wp.array3d(dtype=float),
    alpha: wp.array3d(dtype=float),
    K: wp.array3d(dtype=float),
    gam: wp.array3d(dtype=float),
):
    i, j, k = wp.tid()
    cc = c[i, j, k]
    K[i, j, k] = rho[i, j, k] * cc * cc
    gam[i, j, k] = 2.0 * alpha[i, j, k] * cc


@wp.kernel
def k_update_u(
    px: wp.array3d(dtype=float),
    py: wp.array3d(dtype=float),
    pz: wp.array3d(dtype=float),
    ux: wp.array3d(dtype=float),
    uy: wp.array3d(dtype=float),
    uz: wp.array3d(dtype=float),
    bx: wp.array3d(dtype=float),
    by: wp.array3d(dtype=float),
    bz: wp.array3d(dtype=float),
    sxf: wp.array(dtype=float),
    syf: wp.array(dtype=float),
    szf: wp.array(dtype=float),
    dt: float,
    idx: float,
    uxn: wp.array3d(dtype=float),
    uyn: wp.array3d(dtype=float),
    uzn: wp.array3d(dtype=float),
):
    i, j, k = wp.tid()
    p0 = ptot(px, py, pz, i, j, k)
    dpx = (C1 * (ptot(px, py, pz, i + 1, j, k) - p0) + C2 * (ptot(px, py, pz, i + 2, j, k) - ptot(px, py, pz, i - 1, j, k))) * idx
    dpy = (C1 * (ptot(px, py, pz, i, j + 1, k) - p0) + C2 * (ptot(px, py, pz, i, j + 2, k) - ptot(px, py, pz, i, j - 1, k))) * idx
    dpz = (C1 * (ptot(px, py, pz, i, j, k + 1) - p0) + C2 * (ptot(px, py, pz, i, j, k + 2) - ptot(px, py, pz, i, j, k - 1))) * idx
    s = sxf[i]
    uxn[i, j, k] = ((1.0 - 0.5 * dt * s) * ux[i, j, k] - dt * bx[i, j, k] * dpx) / (1.0 + 0.5 * dt * s)
    s = syf[j]
    uyn[i, j, k] = ((1.0 - 0.5 * dt * s) * uy[i, j, k] - dt * by[i, j, k] * dpy) / (1.0 + 0.5 * dt * s)
    s = szf[k]
    uzn[i, j, k] = ((1.0 - 0.5 * dt * s) * uz[i, j, k] - dt * bz[i, j, k] * dpz) / (1.0 + 0.5 * dt * s)


@wp.kernel
def k_update_p(
    uxn: wp.array3d(dtype=float),
    uyn: wp.array3d(dtype=float),
    uzn: wp.array3d(dtype=float),
    px: wp.array3d(dtype=float),
    py: wp.array3d(dtype=float),
    pz: wp.array3d(dtype=float),
    K: wp.array3d(dtype=float),
    gam: wp.array3d(dtype=float),
    sxc: wp.array(dtype=float),
    syc: wp.array(dtype=float),
    szc: wp.array(dtype=float),
    dt: float,
    idx: float,
    pxn: wp.array3d(dtype=float),
    pyn: wp.array3d(dtype=float),
    pzn: wp.array3d(dtype=float),
):
    i, j, k = wp.tid()
    dux = (C1 * (ld(uxn, i, j, k) - ld(uxn, i - 1, j, k)) + C2 * (ld(uxn, i + 1, j, k) - ld(uxn, i - 2, j, k))) * idx
    duy = (C1 * (ld(uyn, i, j, k) - ld(uyn, i, j - 1, k)) + C2 * (ld(uyn, i, j + 1, k) - ld(uyn, i, j - 2, k))) * idx
    duz = (C1 * (ld(uzn, i, j, k) - ld(uzn, i, j, k - 1)) + C2 * (ld(uzn, i, j, k + 1) - ld(uzn, i, j, k - 2))) * idx
    kk = K[i, j, k]
    g = gam[i, j, k] * dt
    s = sxc[i]
    pxn[i, j, k] = ((1.0 - 0.5 * dt * s) * px[i, j, k] - dt * kk * dux) / (1.0 + 0.5 * dt * s) - g * px[i, j, k]
    s = syc[j]
    pyn[i, j, k] = ((1.0 - 0.5 * dt * s) * py[i, j, k] - dt * kk * duy) / (1.0 + 0.5 * dt * s) - g * py[i, j, k]
    s = szc[k]
    pzn[i, j, k] = ((1.0 - 0.5 * dt * s) * pz[i, j, k] - dt * kk * duz) / (1.0 + 0.5 * dt * s) - g * pz[i, j, k]


@wp.kernel
def k_inject_param(
    pts: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=float),
    scale: wp.array(dtype=float),
    eidx: wp.array(dtype=int),
    amp: wp.array(dtype=float),
    tau: wp.array(dtype=float),
    pose: wp.array(dtype=float),
    pivot: wp.vec3,
    origin: wp.vec3,
    idx: float,
    npml: float,
    t: float,
    omega: float,
    tb: float,
    tr: float,
    px: wp.array3d(dtype=float),
    py: wp.array3d(dtype=float),
    pz: wp.array3d(dtype=float),
):
    j = wp.tid()
    e = eidx[j]
    tt = t - tau[e]
    s = amp[e] * envelope(tt, tb, tr) * wp.sin(omega * tt)
    q = s * w[j] * scale[j]
    rv = wp.vec3(pose[3], pose[4], pose[5])
    x = rodrigues(rv, pts[j] - pivot) + pivot + wp.vec3(pose[0], pose[1], pose[2])
    g = (x - origin) * idx + wp.vec3(npml, npml, npml)
    scatter3(px, py, pz, g, q)


@wp.kernel
def k_inject_table(
    gpts: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=float),
    scale: wp.array(dtype=float),
    eidx: wp.array(dtype=int),
    table: wp.array2d(dtype=float),
    n: int,
    px: wp.array3d(dtype=float),
    py: wp.array3d(dtype=float),
    pz: wp.array3d(dtype=float),
):
    j = wp.tid()
    e = eidx[j]
    s = float(0.0)
    if n < table.shape[1]:
        s = table[e, n]
    scatter3(px, py, pz, gpts[j], s * w[j] * scale[j])


@wp.kernel
def k_probe_lockin(
    px: wp.array3d(dtype=float),
    py: wp.array3d(dtype=float),
    pz: wp.array3d(dtype=float),
    gpts: wp.array(dtype=wp.vec3),
    cr: float,
    ci: float,
    are: wp.array(dtype=float),
    aim: wp.array(dtype=float),
):
    k = wp.tid()
    p = gather3(px, py, pz, gpts[k])
    wp.atomic_add(are, k, p * cr)
    wp.atomic_add(aim, k, p * ci)


@wp.kernel
def k_probe_lockin_node(
    px: wp.array3d(dtype=float),
    py: wp.array3d(dtype=float),
    pz: wp.array3d(dtype=float),
    ijk: wp.array(dtype=wp.vec3i),
    cr: float,
    ci: float,
    are: wp.array(dtype=float),
    aim: wp.array(dtype=float),
):
    """Lock-in at grid nodes (padded indices): one load per probe instead of 64."""
    k = wp.tid()
    q = ijk[k]
    p = px[q[0], q[1], q[2]] + py[q[0], q[1], q[2]] + pz[q[0], q[1], q[2]]
    wp.atomic_add(are, k, p * cr)
    wp.atomic_add(aim, k, p * ci)


@wp.kernel
def k_probe_series(
    px: wp.array3d(dtype=float),
    py: wp.array3d(dtype=float),
    pz: wp.array3d(dtype=float),
    gpts: wp.array(dtype=wp.vec3),
    n: int,
    out: wp.array2d(dtype=float),
):
    k = wp.tid()
    out[k, n] = gather3(px, py, pz, gpts[k])


@wp.kernel
def k_field_stats(
    px: wp.array3d(dtype=float),
    py: wp.array3d(dtype=float),
    pz: wp.array3d(dtype=float),
    off: int,
    pmax: wp.array3d(dtype=float),
    pmin: wp.array3d(dtype=float),
):
    i, j, k = wp.tid()
    p = px[i + off, j + off, k + off] + py[i + off, j + off, k + off] + pz[i + off, j + off, k + off]
    pmax[i, j, k] = wp.max(pmax[i, j, k], p)
    pmin[i, j, k] = wp.min(pmin[i, j, k], p)


@wp.kernel
def k_field_lockin(
    px: wp.array3d(dtype=float),
    py: wp.array3d(dtype=float),
    pz: wp.array3d(dtype=float),
    off: int,
    cr: float,
    ci: float,
    are: wp.array3d(dtype=float),
    aim: wp.array3d(dtype=float),
):
    i, j, k = wp.tid()
    p = px[i + off, j + off, k + off] + py[i + off, j + off, k + off] + pz[i + off, j + off, k + off]
    are[i, j, k] = are[i, j, k] + p * cr
    aim[i, j, k] = aim[i, j, k] + p * ci


# --------------------------------------------------------------------------- helpers


def _pml_profile(n: int, npml: int, dx: float, c_max: float, R: float, faces: bool) -> np.ndarray:
    N = n + 2 * npml
    pos = np.arange(N) + (0.5 if faces else 0.0)
    depth = np.maximum(np.maximum(npml - pos, pos - (n + npml - 1)), 0.0)
    L = npml * dx
    smax = 1.5 * c_max * math.log(1.0 / R) / L if npml > 0 else 0.0
    return (smax * (depth / max(npml, 1)) ** 2).astype(np.float32)


def _pad(a: np.ndarray, npml: int) -> np.ndarray:
    return np.pad(np.asarray(a, dtype=np.float32), npml, mode="edge")


@dataclass
class SimResult:
    dt: float
    nt: int
    p_max: np.ndarray | None = None
    p_min: np.ndarray | None = None
    field_amplitude: np.ndarray | None = None  # complex, domain grid
    probe_amplitude: np.ndarray | None = None  # complex, (K,)
    probe_series: np.ndarray | None = None  # (K, nt)
    extras: dict = field(default_factory=dict)


@dataclass
class Drive:
    """Per-element tone-burst drive  s_e(t) = a_e * env(t - tau_e) * sin(w (t - tau_e))."""

    delays: np.ndarray
    amplitudes: np.ndarray
    pose: np.ndarray = field(default_factory=lambda: np.zeros(6))
    burst: float = np.inf  # seconds; inf = continuous wave
    ramp_cycles: float = 2.0


class WarpAcousticSolver:
    """Time-domain acoustic solver on a padded Warp grid.

    Parameters
    ----------
    grid : Grid           domain grid (metres)
    c, rho, alpha : arrays on the domain grid: sound speed [m/s], density [kg/m^3],
                    absorption at ``freq`` [Np/m]
    sources : SourceGeometry or None (point-sampled transducer surface)
    """

    def __init__(
        self,
        grid: Grid,
        c,
        rho,
        alpha=None,
        *,
        sources: SourceGeometry | None = None,
        freq: float,
        dt: float | None = None,
        cfl: float = 0.3,
        t_end: float | None = None,
        npml: int = 12,
        pml_R: float = 1e-4,
        device: str | None = None,
        pose_pivot=(0.0, 0.0, 0.0),
    ):
        wp.init()
        self.device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        self.grid = grid
        self.npml = int(npml)
        self.freq = float(freq)
        shape = grid.shape
        c = np.broadcast_to(np.asarray(c, np.float32), shape)
        rho = np.broadcast_to(np.asarray(rho, np.float32), shape)
        alpha = np.zeros(shape, np.float32) if alpha is None else np.broadcast_to(np.asarray(alpha, np.float32), shape)
        self.c_dom = np.array(c)
        self.rho_dom = np.array(rho)
        self.alpha_dom = np.array(alpha)
        self.c_max = float(c.max())
        self.c_min = float(c.min())
        self.dt = float(dt) if dt else cfl * grid.dx / self.c_max
        stab = grid.dx / (self.c_max * math.sqrt(3.0) * (9 / 8 + 1 / 24))
        if self.dt > stab:
            raise ValueError(f"dt={self.dt:.3e} exceeds the FDTD stability limit {stab:.3e}")
        if t_end is None:
            t_end = float(np.linalg.norm(grid.extent)) / self.c_min
        self.nt = int(math.ceil(t_end / self.dt))
        self.pose_pivot = wp.vec3(*map(float, pose_pivot))

        n = self.npml
        self.pshape = tuple(s + 2 * n for s in shape)
        d = self.device
        rho_p = _pad(rho, n)
        self.c = wp.array(_pad(c, n), dtype=float, device=d, requires_grad=True)
        self.rho = wp.array(rho_p, dtype=float, device=d)
        self.alpha = wp.array(_pad(alpha, n), dtype=float, device=d)
        self.K = wp.zeros(self.pshape, dtype=float, device=d, requires_grad=True)
        self.gam = wp.zeros(self.pshape, dtype=float, device=d, requires_grad=True)
        bx = 2.0 / (rho_p + np.roll(rho_p, -1, 0))
        by = 2.0 / (rho_p + np.roll(rho_p, -1, 1))
        bz = 2.0 / (rho_p + np.roll(rho_p, -1, 2))
        self.b = [wp.array(b.astype(np.float32), dtype=float, device=d) for b in (bx, by, bz)]
        self.sig_f = [
            wp.array(_pml_profile(s, n, grid.dx, self.c_max, pml_R, True), dtype=float, device=d) for s in shape
        ]
        self.sig_c = [
            wp.array(_pml_profile(s, n, grid.dx, self.c_max, pml_R, False), dtype=float, device=d) for s in shape
        ]
        self._update_medium()
        self.sources = sources
        self._src_cache: dict[int, dict] = {}

    # ------------------------------------------------------------------ setup

    def _update_medium(self, tape: wp.Tape | None = None):
        wp.launch(k_medium, dim=self.pshape, inputs=[self.c, self.rho, self.alpha], outputs=[self.K, self.gam], device=self.device)

    def set_sound_speed(self, c_dom: np.ndarray):
        self.c_dom = np.asarray(c_dom, np.float32)
        self.c.assign(_pad(self.c_dom, self.npml))
        self._update_medium()

    def to_grid(self, pts: np.ndarray) -> np.ndarray:
        return (self.grid.world_to_index(np.asarray(pts).reshape(-1, 3)) + self.npml).astype(np.float32)

    def _local_c(self, pts: np.ndarray) -> np.ndarray:
        g = np.clip(np.rint(self.grid.world_to_index(pts)).astype(int), 0, np.array(self.grid.shape) - 1)
        return self.c_dom[g[:, 0], g[:, 1], g[:, 2]]

    def _source_arrays(self, src: SourceGeometry) -> dict:
        key = id(src)
        if key not in self._src_cache:
            d = self.device
            scale = 2.0 * self._local_c(src.points) * self.dt / self.grid.dx
            self._src_cache[key] = dict(
                src=src,
                pts=wp.array(src.points.astype(np.float32), dtype=wp.vec3, device=d),
                gpts=wp.array(self.to_grid(src.points), dtype=wp.vec3, device=d),
                w=wp.array(src.weights.astype(np.float32), dtype=float, device=d),
                scale=wp.array(scale.astype(np.float32), dtype=float, device=d),
                eidx=wp.array(src.element_index.astype(np.int32), dtype=int, device=d),
            )
        return self._src_cache[key]

    def _alloc_state(self, requires_grad: bool) -> list:
        return [wp.zeros(self.pshape, dtype=float, device=self.device, requires_grad=requires_grad) for _ in range(6)]

    def default_window(self, n_cycles: float = 4.0) -> tuple[float, float]:
        T = 1.0 / self.freq
        t1 = self.nt * self.dt
        return (t1 - n_cycles * T, t1)

    # ------------------------------------------------------------------ stepping

    def _step(self, n, sa, sb, drv_arrays, src, probes, window, field_rec, series):
        d = self.device
        dt, idx = self.dt, 1.0 / self.grid.dx
        px, py, pz, ux, uy, uz = sa
        pxn, pyn, pzn, uxn, uyn, uzn = sb
        wp.launch(
            k_update_u,
            dim=self.pshape,
            inputs=[px, py, pz, ux, uy, uz, *self.b, *self.sig_f, dt, idx],
            outputs=[uxn, uyn, uzn],
            device=d,
        )
        wp.launch(
            k_update_p,
            dim=self.pshape,
            inputs=[uxn, uyn, uzn, px, py, pz, self.K, self.gam, *self.sig_c, dt, idx],
            outputs=[pxn, pyn, pzn],
            device=d,
        )
        t = (n + 1) * dt
        if src is not None:
            if "table" in drv_arrays:
                wp.launch(
                    k_inject_table,
                    dim=len(src["src"].weights),
                    inputs=[src["gpts"], src["w"], src["scale"], src["eidx"], drv_arrays["table"], n],
                    outputs=[pxn, pyn, pzn],
                    device=d,
                )
            else:
                wp.launch(
                    k_inject_param,
                    dim=len(src["src"].weights),
                    inputs=[
                        src["pts"], src["w"], src["scale"], src["eidx"],
                        drv_arrays["amp"], drv_arrays["tau"], drv_arrays["pose"],
                        self.pose_pivot, wp.vec3(*self.grid.origin.astype(np.float32)), idx, float(self.npml),
                        t - 0.5 * dt, 2.0 * math.pi * self.freq, drv_arrays["tb"], drv_arrays["tr"],
                    ],
                    outputs=[pxn, pyn, pzn],
                    device=d,
                )
        if window is not None and window[0] <= t <= window[1]:
            Tw = window[1] - window[0]
            w = 2.0 * math.pi * self.freq
            cr = 2.0 / Tw * math.cos(w * t) * dt
            ci = -2.0 / Tw * math.sin(w * t) * dt
            if probes is not None:
                kern = k_probe_lockin_node if probes["node"] else k_probe_lockin
                wp.launch(kern, dim=probes["n"], inputs=[pxn, pyn, pzn, probes["g"], cr, ci],
                          outputs=[probes["re"], probes["im"]], device=d)
            if field_rec is not None and "re" in field_rec:
                wp.launch(k_field_lockin, dim=self.grid.shape, inputs=[pxn, pyn, pzn, self.npml, cr, ci],
                          outputs=[field_rec["re"], field_rec["im"]], device=d)
        if field_rec is not None and "pmax" in field_rec:
            wp.launch(k_field_stats, dim=self.grid.shape, inputs=[pxn, pyn, pzn, self.npml],
                      outputs=[field_rec["pmax"], field_rec["pmin"]], device=d)
        if series is not None:
            wp.launch(k_probe_series, dim=series["n"], inputs=[pxn, pyn, pzn, series["g"], n + 1],
                      outputs=[series["out"]], device=d)

    def _drive_arrays(self, drive: Drive | None, table: np.ndarray | None, src: SourceGeometry | None, requires_grad: bool):
        d = self.device
        if table is not None:
            return {"table": wp.array(np.asarray(table, np.float32), dtype=float, device=d)}
        if src is None:
            return {}
        ne = src.n_elements
        amp = np.ones(ne) if drive.amplitudes is None else np.asarray(drive.amplitudes, np.float64)
        tau = np.zeros(ne) if drive.delays is None else np.asarray(drive.delays, np.float64)
        pose = np.zeros(6) if drive.pose is None else np.asarray(drive.pose, np.float64)
        tb = float(min(drive.burst, 1e3))
        return {
            "amp": wp.array(amp.astype(np.float32), dtype=float, device=d, requires_grad=requires_grad),
            "tau": wp.array(tau.astype(np.float32), dtype=float, device=d, requires_grad=requires_grad),
            "pose": wp.array(pose.astype(np.float32), dtype=float, device=d, requires_grad=requires_grad),
            "tb": tb,
            "tr": float(drive.ramp_cycles / self.freq),
        }

    def _probe_arrays(self, probes, requires_grad):
        """Float probes are positions [m] (cubic interpolation); integer probes are domain voxel indices."""
        if probes is None:
            return None
        probes = np.asarray(probes)
        d = self.device
        node = np.issubdtype(probes.dtype, np.integer)
        if node:
            g = (probes.reshape(-1, 3) + self.npml).astype(np.int32)
            garr = wp.array(g, dtype=wp.vec3i, device=d)
        else:
            g = self.to_grid(probes)
            garr = wp.array(g, dtype=wp.vec3, device=d)
        return {
            "n": len(g),
            "node": node,
            "g": garr,
            "re": wp.zeros(len(g), dtype=float, device=d, requires_grad=requires_grad),
            "im": wp.zeros(len(g), dtype=float, device=d, requires_grad=requires_grad),
        }

    # ------------------------------------------------------------------ public API

    def simulate(
        self,
        drive: Drive | None = None,
        *,
        sources: SourceGeometry | None = None,
        source_table: np.ndarray | None = None,
        probes: np.ndarray | None = None,
        window: tuple[float, float] | None = None,
        record_pmax: bool = True,
        record_field_amplitude: bool = False,
        series_points: np.ndarray | None = None,
        nt: int | None = None,
    ) -> SimResult:
        """Forward simulation (no gradients)."""
        src_geom = sources if sources is not None else self.sources
        src = self._source_arrays(src_geom) if src_geom is not None else None
        nt = nt or self.nt
        if drive is None and source_table is None and src_geom is not None:
            drive = Drive(delays=None, amplitudes=None)
        drv = self._drive_arrays(drive, source_table, src_geom, False)
        if (probes is not None or record_field_amplitude) and window is None:
            window = self.default_window()
        pr = self._probe_arrays(probes, False)
        fr = {}
        if record_pmax:
            fr["pmax"] = wp.full(self.grid.shape, -1e30, dtype=float, device=self.device)
            fr["pmin"] = wp.full(self.grid.shape, 1e30, dtype=float, device=self.device)
        if record_field_amplitude:
            fr["re"] = wp.zeros(self.grid.shape, dtype=float, device=self.device)
            fr["im"] = wp.zeros(self.grid.shape, dtype=float, device=self.device)
        se = None
        if series_points is not None:
            g = self.to_grid(series_points)
            se = {"n": len(g), "g": wp.array(g, dtype=wp.vec3, device=self.device),
                  "out": wp.zeros((len(g), nt + 1), dtype=float, device=self.device)}
        sa, sb = self._alloc_state(False), self._alloc_state(False)
        for n in range(nt):
            self._step(n, sa, sb, drv, src, pr, window, fr or None, se)
            sa, sb = sb, sa
        wp.synchronize_device(self.device)
        res = SimResult(dt=self.dt, nt=nt)
        if record_pmax:
            res.p_max = fr["pmax"].numpy()
            res.p_min = fr["pmin"].numpy()
        if record_field_amplitude:
            res.field_amplitude = fr["re"].numpy() + 1j * fr["im"].numpy()
        if pr is not None:
            res.probe_amplitude = pr["re"].numpy().astype(np.float64) + 1j * pr["im"].numpy()
        if se is not None:
            res.probe_series = se["out"].numpy()
        return res

    def value_and_grad(
        self,
        objective,
        drive: Drive,
        probes: np.ndarray,
        *,
        window: tuple[float, float] | None = None,
        wrt: tuple[str, ...] = ("delays", "amplitudes", "pose"),
        segment: int | None = None,
        nt: int | None = None,
    ):
        """Objective value and reverse-mode gradients.

        ``objective(A)`` receives the complex lock-in amplitudes at ``probes`` and returns
        ``(J, dJ/dRe(A) + 1j * dJ/dIm(A))``.  Returns ``(J, A, grads)`` where ``grads`` holds
        the requested entries of ``delays``, ``amplitudes``, ``pose`` (6,) and
        ``sound_speed`` (domain grid).
        """
        if self.sources is None:
            raise ValueError("value_and_grad needs transducer sources")
        nt = nt or self.nt
        window = window or self.default_window()
        seg = segment or max(4, int(math.ceil(math.sqrt(nt))))
        src = self._source_arrays(self.sources)
        drv = self._drive_arrays(drive, None, self.sources, True)
        pr = self._probe_arrays(probes, True)
        want_c = "sound_speed" in wrt
        d = self.device

        # forward sweep: two ping-pong slots, checkpoints at segment starts
        n_seg = int(math.ceil(nt / seg))
        ckpts = []
        sa, sb = self._alloc_state(False), self._alloc_state(False)
        for s in range(n_seg):
            ckpts.append([wp.clone(a) for a in sa])
            for n in range(s * seg, min(nt, (s + 1) * seg)):
                self._step(n, sa, sb, drv, src, pr, window, None, None)
                sa, sb = sb, sa
        A = pr["re"].numpy().astype(np.float64) + 1j * pr["im"].numpy()
        J, dJ = objective(A)
        dJ = np.asarray(dJ, dtype=np.complex128)

        # backward sweep: recompute each segment on a tape, seed with the next segment's adjoint
        pr["re"].grad.assign(dJ.real.astype(np.float32))
        pr["im"].grad.assign(dJ.imag.astype(np.float32))
        if want_c:
            self.K.grad.zero_()
            self.gam.grad.zero_()
        slots = [self._alloc_state(True) for _ in range(seg + 1)]
        g_next = None
        for s in reversed(range(n_seg)):
            n0, n1 = s * seg, min(nt, (s + 1) * seg)
            for a, b in zip(slots[0], ckpts[s]):
                wp.copy(a, b)
            for sl in slots:
                for a in sl:
                    a.grad.zero_()
            tape = wp.Tape()
            with tape:
                for m, n in enumerate(range(n0, n1)):
                    self._step(n, slots[m], slots[m + 1], drv, src, pr, window, None, None)
            last = slots[n1 - n0]
            if g_next is not None:
                for a, g in zip(last, g_next):
                    a.grad.assign(g)
            tape.backward()
            g_next = [wp.clone(a.grad) for a in slots[0]]
            del tape
        wp.synchronize_device(d)

        grads = {}
        if "delays" in wrt:
            grads["delays"] = drv["tau"].grad.numpy().astype(np.float64)
        if "amplitudes" in wrt:
            grads["amplitudes"] = drv["amp"].grad.numpy().astype(np.float64)
        if "pose" in wrt:
            grads["pose"] = drv["pose"].grad.numpy().astype(np.float64)
        if want_c:
            self.c.grad.zero_()
            tape = wp.Tape()
            with tape:
                self._update_medium()
            tape.backward()
            gp = self.c.grad.numpy()
            grads["sound_speed"] = _unpad_grad(gp, self.grid.shape, self.npml)
            del tape
        return float(J), A, grads


def _unpad_grad(gp: np.ndarray, shape, npml: int) -> np.ndarray:
    """Adjoint of edge padding: fold padded-region gradients back onto the domain edges."""
    idx = [np.clip(np.arange(s + 2 * npml) - npml, 0, s - 1) for s in shape]
    out = np.zeros(shape, dtype=np.float64)
    I, J, K = np.meshgrid(*idx, indexing="ij")
    np.add.at(out, (I.ravel(), J.ravel(), K.ravel()), gp.ravel())
    return out


# --------------------------------------------------------------------------- objectives


def focal_intensity_objective(target_index: int = 0):
    """J = -|A_t|^2 (minimise to maximise focal pressure amplitude)."""

    def f(A):
        J = -abs(A[target_index]) ** 2
        g = np.zeros_like(A)
        g[target_index] = -2.0 * A[target_index]
        return J, g

    return f


def lockin(series: np.ndarray, dt: float, freq: float, window: tuple[float, float]) -> np.ndarray:
    """Complex amplitude A with p(t) ~ Re(A exp(i w t)) over ``window`` (same convention as the solver)."""
    t = np.arange(series.shape[-1]) * dt
    m = (t >= window[0]) & (t <= window[1])
    w = 2 * np.pi * freq
    Tw = window[1] - window[0]
    return 2.0 / Tw * np.sum(series[..., m] * np.exp(-1j * w * t[m]), axis=-1) * dt
