"""Tests for ichvol.extrude — 2D mask → 3D boolean voxel grid."""

from __future__ import annotations

import numpy as np
import pytest

from ichvol.extrude import extrude


@pytest.fixture
def mask_4x4_all_true() -> np.ndarray:
    return np.ones((4, 4), dtype=bool)


@pytest.fixture
def mask_4x4_all_false() -> np.ndarray:
    return np.zeros((4, 4), dtype=bool)


@pytest.fixture
def mask_4x4_half() -> np.ndarray:
    """Left half True, right half False."""
    mask = np.zeros((4, 4), dtype=bool)
    mask[:, :2] = True
    return mask


class TestExtrudeAxis0:
    """Extrude along axis 0 (front view — x-axis)."""

    def test_output_shape(self, mask_4x4_all_true: np.ndarray) -> None:
        result = extrude(mask_4x4_all_true, axis=0, depth=6)
        assert result.shape == (6, 4, 4)

    def test_dtype_is_bool(self, mask_4x4_all_true: np.ndarray) -> None:
        result = extrude(mask_4x4_all_true, axis=0, depth=4)
        assert result.dtype == bool

    def test_all_true_mask_all_true_grid(self, mask_4x4_all_true: np.ndarray) -> None:
        result = extrude(mask_4x4_all_true, axis=0, depth=4)
        assert result.all()

    def test_all_false_mask_all_false_grid(self, mask_4x4_all_false: np.ndarray) -> None:
        result = extrude(mask_4x4_all_false, axis=0, depth=4)
        assert not result.any()

    def test_all_slices_equal_input_mask(self, mask_4x4_half: np.ndarray) -> None:
        """Every slice along axis 0 should equal the input mask."""
        result = extrude(mask_4x4_half, axis=0, depth=5)
        for i in range(5):
            np.testing.assert_array_equal(result[i], mask_4x4_half)


class TestExtrudeAxis1:
    """Extrude along axis 1 (left view — y-axis)."""

    def test_output_shape(self, mask_4x4_all_true: np.ndarray) -> None:
        result = extrude(mask_4x4_all_true, axis=1, depth=7)
        assert result.shape == (4, 7, 4)

    def test_all_slices_equal_input_mask(self, mask_4x4_half: np.ndarray) -> None:
        result = extrude(mask_4x4_half, axis=1, depth=4)
        for i in range(4):
            np.testing.assert_array_equal(result[:, i, :], mask_4x4_half)


class TestExtrudeAxis2:
    """Extrude along axis 2 (head view — z-axis)."""

    def test_output_shape(self, mask_4x4_all_true: np.ndarray) -> None:
        result = extrude(mask_4x4_all_true, axis=2, depth=8)
        assert result.shape == (4, 4, 8)

    def test_all_slices_equal_input_mask(self, mask_4x4_half: np.ndarray) -> None:
        result = extrude(mask_4x4_half, axis=2, depth=4)
        for i in range(4):
            np.testing.assert_array_equal(result[:, :, i], mask_4x4_half)


class TestExtrudeErrors:
    """extrude() raises ValueError for invalid inputs."""

    def test_invalid_axis(self, mask_4x4_all_true: np.ndarray) -> None:
        with pytest.raises(ValueError, match="axis"):
            extrude(mask_4x4_all_true, axis=3, depth=4)

    def test_zero_depth(self, mask_4x4_all_true: np.ndarray) -> None:
        with pytest.raises(ValueError, match="depth"):
            extrude(mask_4x4_all_true, axis=0, depth=0)

    def test_negative_depth(self, mask_4x4_all_true: np.ndarray) -> None:
        with pytest.raises(ValueError, match="depth"):
            extrude(mask_4x4_all_true, axis=0, depth=-1)
