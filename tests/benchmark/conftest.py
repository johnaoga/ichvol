"""Geometric solid fixtures for benchmark (accuracy) tests.

Each fixture provides a tuple of:
    (front_img, left_img, head_img, theoretical_volume_cm3)

where the three PIL images are the orthographic projections of a known
3D shape binarised at the default threshold (128), and theoretical_volume_cm3
is computed from the voxel ground truth.

The DPI used for all benchmark fixtures is 96, applied consistently when
calling reconstruct() and when computing theoretical volumes.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image as PILImage

BENCH_DPI = 96.0
GRID_SIZE = 64  # 64×64×64 voxel grid — fast but not tiny

# Type alias
SolidFixture = tuple[PILImage.Image, PILImage.Image, PILImage.Image, float]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _grid_to_pil(projection: np.ndarray) -> PILImage.Image:
    """Convert a 2D boolean projection to a PIL grayscale image.

    True (foreground) → 0 (black).
    False (background) → 255 (white).
    """
    arr = np.where(projection, 0, 255).astype(np.uint8)
    return PILImage.fromarray(arr, mode="L")


def _theoretical_volume(grid: np.ndarray, dpi: float = BENCH_DPI) -> float:
    """Compute ground-truth volume from a voxel count."""
    return int(grid.sum()) / (dpi / 2.54) ** 3


def _project(grid: np.ndarray, axis: int) -> np.ndarray:
    """Orthographic projection: collapse the given axis with OR."""
    return grid.any(axis=axis)


# ---------------------------------------------------------------------------
# Geometric solid generators (pure NumPy, no matplotlib)
# ---------------------------------------------------------------------------


def _make_cube(n: int = GRID_SIZE) -> np.ndarray:
    """Solid axis-aligned cube filling the central 50% of the grid."""
    grid = np.zeros((n, n, n), dtype=bool)
    lo, hi = n // 4, 3 * n // 4
    grid[lo:hi, lo:hi, lo:hi] = True
    return grid


def _make_cylinder(n: int = GRID_SIZE) -> np.ndarray:
    """Upright cylinder along the z-axis, radius = 25% of grid size."""
    grid = np.zeros((n, n, n), dtype=bool)
    r = n // 4
    cx, cy = n // 2, n // 2
    lo, hi = n // 4, 3 * n // 4
    xs = np.arange(n)
    ys = np.arange(n)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
    grid[:, :, lo:hi] = disk[:, :, np.newaxis]
    return grid


def _make_sphere(n: int = GRID_SIZE) -> np.ndarray:
    """Solid sphere centred at the grid centre, radius = 25% of grid size."""
    grid = np.zeros((n, n, n), dtype=bool)
    r = n // 4
    cx = cy = cz = n // 2
    xs = np.arange(n) - cx
    ys = np.arange(n) - cy
    zs = np.arange(n) - cz
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid = (xx**2 + yy**2 + zz**2) <= r**2
    return grid


def _make_pyramid(n: int = GRID_SIZE) -> np.ndarray:
    """Square pyramid with apex at the top-centre, base at z=n//4."""
    grid = np.zeros((n, n, n), dtype=bool)
    apex_z = 3 * n // 4
    base_z = n // 4
    base_half = n // 4  # half-width of the base
    cx, cy = n // 2, n // 2
    for z in range(base_z, apex_z):
        t = (z - base_z) / max(apex_z - base_z, 1)
        half = int(base_half * (1 - t))
        grid[cx - half : cx + half, cy - half : cy + half, z] = True
    return grid


def _make_cone(n: int = GRID_SIZE) -> np.ndarray:
    """Cone with circular cross-sections along z, apex at z=3n/4."""
    grid = np.zeros((n, n, n), dtype=bool)
    apex_z = 3 * n // 4
    base_z = n // 4
    base_r = n // 4
    cx, cy = n // 2, n // 2
    xs = np.arange(n) - cx
    ys = np.arange(n) - cy
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    for z in range(base_z, apex_z):
        t = (z - base_z) / max(apex_z - base_z, 1)
        r = int(base_r * (1 - t))
        grid[:, :, z] = (xx**2 + yy**2) <= r**2
    return grid


def _make_octahedron(n: int = GRID_SIZE) -> np.ndarray:
    """Regular octahedron |x|+|y|+|z| <= r centred in the grid, r = 25% of grid size."""
    r = n // 4
    c = np.arange(n) - n // 2
    xx, yy, zz = np.meshgrid(c, c, c, indexing="ij")
    return (np.abs(xx) + np.abs(yy) + np.abs(zz)) <= r


SOLID_MAKERS = {
    "cube": _make_cube,
    "cylinder": _make_cylinder,
    "sphere": _make_sphere,
    "pyramid": _make_pyramid,
    "cone": _make_cone,
    "octahedron": _make_octahedron,
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_fixture(grid: np.ndarray) -> SolidFixture:
    front = _grid_to_pil(_project(grid, axis=0))
    left = _grid_to_pil(_project(grid, axis=1))
    head = _grid_to_pil(_project(grid, axis=2))
    vol = _theoretical_volume(grid)
    return front, left, head, vol


@pytest.fixture(scope="session")
def solid_cube() -> SolidFixture:
    return _make_fixture(_make_cube())


@pytest.fixture(scope="session")
def solid_cylinder() -> SolidFixture:
    return _make_fixture(_make_cylinder())


@pytest.fixture(scope="session")
def solid_sphere() -> SolidFixture:
    return _make_fixture(_make_sphere())


@pytest.fixture(scope="session")
def solid_pyramid() -> SolidFixture:
    return _make_fixture(_make_pyramid())


@pytest.fixture(scope="session")
def solid_cone() -> SolidFixture:
    return _make_fixture(_make_cone())


@pytest.fixture(scope="session")
def solid_octahedron() -> SolidFixture:
    return _make_fixture(_make_octahedron())


@pytest.fixture(scope="session")
def solid_grids() -> dict[str, np.ndarray]:
    """Ground-truth voxel grids for every benchmark solid, keyed by name."""
    return {name: make() for name, make in SOLID_MAKERS.items()}
