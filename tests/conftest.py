"""Shared pytest fixtures for ichvol unit tests."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image as PILImage

from ichvol._types import BinaryImage

# ---------------------------------------------------------------------------
# Small synthetic masks (8×8 pixels — fast, deterministic)
# ---------------------------------------------------------------------------


@pytest.fixture
def small_mask_all_false() -> np.ndarray:
    """8×8 all-background (zero) mask."""
    return np.zeros((8, 8), dtype=bool)


@pytest.fixture
def small_mask_all_true() -> np.ndarray:
    """8×8 all-foreground (one) mask."""
    return np.ones((8, 8), dtype=bool)


@pytest.fixture
def small_mask_checkerboard() -> np.ndarray:
    """8×8 checkerboard mask — every other pixel is foreground."""
    mask = np.zeros((8, 8), dtype=bool)
    mask[::2, ::2] = True
    mask[1::2, 1::2] = True
    return mask


@pytest.fixture
def small_mask_square() -> np.ndarray:
    """8×8 mask with a 4×4 foreground square in the centre."""
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:6, 2:6] = True
    return mask


# ---------------------------------------------------------------------------
# BinaryImage fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def binary_image_all_true(small_mask_all_true: np.ndarray) -> BinaryImage:
    return BinaryImage(mask=small_mask_all_true, dpi=96.0, axis="front")


@pytest.fixture
def binary_image_square(small_mask_square: np.ndarray) -> BinaryImage:
    return BinaryImage(mask=small_mask_square, dpi=96.0, axis="front")


@pytest.fixture
def binary_image_all_false(small_mask_all_false: np.ndarray) -> BinaryImage:
    return BinaryImage(mask=small_mask_all_false, dpi=96.0, axis="front")


# ---------------------------------------------------------------------------
# PIL image fixtures
# ---------------------------------------------------------------------------


def _make_pil_grayscale(mask: np.ndarray) -> PILImage.Image:
    """Convert a bool mask to an 8-bit PIL image (0=black, 255=white)."""
    arr = np.where(mask, 0, 255).astype(np.uint8)
    return PILImage.fromarray(arr, mode="L")


@pytest.fixture
def pil_image_square(small_mask_square: np.ndarray) -> PILImage.Image:
    """8-bit PIL image with a 4×4 dark square (foreground) in the centre."""
    return _make_pil_grayscale(small_mask_square)


@pytest.fixture
def pil_image_all_white() -> PILImage.Image:
    """8×8 all-white (all-background) PIL image."""
    return PILImage.new("L", (8, 8), color=255)


@pytest.fixture
def pil_image_all_black() -> PILImage.Image:
    """8×8 all-black (all-foreground) PIL image."""
    return PILImage.new("L", (8, 8), color=0)


# ---------------------------------------------------------------------------
# Known 3D voxel grids for algorithm tests
# ---------------------------------------------------------------------------


@pytest.fixture
def unit_cube_grid() -> np.ndarray:
    """4×4×4 all-True voxel grid — a unit cube."""
    return np.ones((4, 4, 4), dtype=bool)


@pytest.fixture
def empty_grid() -> np.ndarray:
    """4×4×4 all-False voxel grid."""
    return np.zeros((4, 4, 4), dtype=bool)


@pytest.fixture
def corner_grid() -> np.ndarray:
    """4×4×4 grid with only voxel (0,0,0) set to True."""
    grid = np.zeros((4, 4, 4), dtype=bool)
    grid[0, 0, 0] = True
    return grid
