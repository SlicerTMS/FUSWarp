"""Grid and transducer-surface geometry shared by the Warp solver and the k-Wave backend.

All lengths are in metres.  Grid index (i, j, k) of the *domain* sits at
``origin + (i, j, k) * dx``; the Warp solver pads the domain with ``npml``
absorbing cells on every side.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Grid:
    shape: tuple[int, int, int]
    dx: float
    origin: np.ndarray  # (3,) physical position of domain voxel (0, 0, 0)

    def __post_init__(self):
        self.shape = tuple(int(n) for n in self.shape)
        self.origin = np.asarray(self.origin, dtype=np.float64)

    @property
    def axes(self) -> list[np.ndarray]:
        return [self.origin[d] + np.arange(n) * self.dx for d, n in enumerate(self.shape)]

    @property
    def extent(self) -> np.ndarray:
        return np.array([(n - 1) * self.dx for n in self.shape])

    def world_to_index(self, pts: np.ndarray) -> np.ndarray:
        return (np.asarray(pts, dtype=np.float64) - self.origin) / self.dx

    def nearest_index(self, pt) -> tuple[int, int, int]:
        g = np.rint(self.world_to_index(np.asarray(pt).reshape(3))).astype(int)
        g = np.clip(g, 0, np.array(self.shape) - 1)
        return tuple(int(v) for v in g)

    @staticmethod
    def from_coords(coords, units_scale: float | None = None) -> "Grid":
        """Build a grid from xarray coordinates (x, y, z) such as an OpenLIFU params Dataset."""
        from openlifu.util.units import getunitconversion

        dims = list(coords.dims) if hasattr(coords, "dims") else ["x", "y", "z"]
        axes = [np.asarray(coords[d].values, dtype=np.float64) for d in dims]
        if units_scale is None:
            units_scale = getunitconversion(coords[dims[0]].attrs.get("units", "m"), "m")
        axes = [a * units_scale for a in axes]
        dxs = [float(np.diff(a).mean()) for a in axes]
        if not np.allclose(dxs, dxs[0], rtol=1e-6):
            raise ValueError(f"Grid must be isotropic, got spacings {dxs}")
        return Grid(shape=tuple(len(a) for a in axes), dx=dxs[0], origin=np.array([a[0] for a in axes]))


@dataclass
class SourceGeometry:
    """Point-sampled transducer surface.

    ``points`` (P, 3) are in the transducer frame; ``weights`` are dA / dx**2 so that a
    uniform surface drive of amplitude s injects the same total source strength as
    k-Wave's distributed ``kWaveArray`` source.
    """

    points: np.ndarray
    weights: np.ndarray
    element_index: np.ndarray
    areas: np.ndarray  # (N,) element areas, m^2
    normals: np.ndarray  # (N, 3)
    centers: np.ndarray  # (N, 3)

    @property
    def n_elements(self) -> int:
        return len(self.areas)

    @staticmethod
    def from_rects(centers, sizes, matrices, dx: float, oversample: float = 2.0) -> "SourceGeometry":
        pts, wts, idx, areas, normals = [], [], [], [], []
        h = dx / oversample
        for e, ((w, l), m) in enumerate(zip(sizes, matrices)):
            nu = max(1, int(np.ceil(w / h)))
            nv = max(1, int(np.ceil(l / h)))
            u = (np.arange(nu) + 0.5) / nu * w - w / 2
            v = (np.arange(nv) + 0.5) / nv * l - l / 2
            uu, vv = np.meshgrid(u, v, indexing="ij")
            loc = np.stack([uu.ravel(), vv.ravel(), np.zeros(uu.size), np.ones(uu.size)])
            xyz = (m @ loc)[:3].T
            area = w * l
            pts.append(xyz)
            wts.append(np.full(len(xyz), area / len(xyz) / dx**2))
            idx.append(np.full(len(xyz), e, dtype=np.int32))
            areas.append(area)
            normals.append(m[:3, 2] / np.linalg.norm(m[:3, 2]))
        return SourceGeometry(
            points=np.concatenate(pts),
            weights=np.concatenate(wts),
            element_index=np.concatenate(idx),
            areas=np.array(areas),
            normals=np.array(normals),
            centers=np.array([m[:3, 3] for m in matrices]),
        )

    @staticmethod
    def from_transducer(arr, dx: float, oversample: float = 2.0, transform: np.ndarray | None = None) -> "SourceGeometry":
        """Sample an ``openlifu.xdc.Transducer``'s rectangular elements (positions converted to metres)."""
        from openlifu.util.units import getunitconversion

        matrix = np.eye(4) if transform is None else np.asarray(transform, dtype=np.float64)
        sizes, mats = [], []
        for el in arr.elements:
            scl = getunitconversion(el.units, "m")
            m = el.get_matrix().astype(np.float64)
            m[:3, 3] *= scl
            m = matrix @ m
            sizes.append((el.width * scl, el.length * scl))
            mats.append(m)
        return SourceGeometry.from_rects(None, sizes, mats, dx, oversample)


def flat_matrix_array(nx: int, ny: int, pitch: float, kerf: float = 0.0, z: float = 0.0) -> tuple[list, list]:
    """(sizes, matrices) of a flat nx-by-ny matrix array facing +z (metres), no OpenLIFU needed."""
    xs = (np.arange(nx) - (nx - 1) / 2) * pitch
    ys = (np.arange(ny) - (ny - 1) / 2) * pitch
    sizes, mats = [], []
    for x in xs:
        for y in ys:
            m = np.eye(4)
            m[:3, 3] = (x, y, z)
            sizes.append((pitch - kerf, pitch - kerf))
            mats.append(m)
    return sizes, mats
