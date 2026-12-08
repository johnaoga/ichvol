"""Tests for ichvol.volume — voxel count → cm³ conversion."""

from __future__ import annotations

import numpy as np
import pytest

from ichvol.volume import voxels_to_cm3


class TestVoxelsToCm3Formula:
    """voxels_to_cm3() applies the correct formula from the paper."""

    def test_formula_manual_check(self) -> None:
        """
        Manual calculation:
            dpi = 96
            voxels_per_cm = 96 / 2.54 ≈ 37.7953
            voxels_per_cm3 = 37.7953^3 ≈ 54030.9
            1 voxel → 1 / 54030.9 ≈ 1.8508e-5 cm³
        """
        grid = np.zeros((2, 2, 2), dtype=bool)
        grid[0, 0, 0] = True  # exactly 1 voxel
        dpi = 96.0
        expected = 1.0 / (dpi / 2.54) ** 3
        result = voxels_to_cm3(grid, dpi=dpi)
        assert result == pytest.approx(expected, rel=1e-6)

    def test_all_false_returns_zero(self) -> None:
        grid = np.zeros((4, 4, 4), dtype=bool)
        assert voxels_to_cm3(grid, dpi=96.0) == pytest.approx(0.0)

    def test_all_true_grid(self) -> None:
        """8×8×8 all-True grid with dpi=96."""
        grid = np.ones((8, 8, 8), dtype=bool)
        voxel_count = 8 * 8 * 8
        expected = voxel_count / (96.0 / 2.54) ** 3
        assert voxels_to_cm3(grid, dpi=96.0) == pytest.approx(expected, rel=1e-6)

    def test_scales_with_dpi(self) -> None:
        """Doubling dpi should reduce volume by a factor of 8."""
        grid = np.ones((4, 4, 4), dtype=bool)
        v_low = voxels_to_cm3(grid, dpi=48.0)
        v_high = voxels_to_cm3(grid, dpi=96.0)
        assert v_low == pytest.approx(8 * v_high, rel=1e-6)

    def test_scales_linearly_with_voxel_count(self) -> None:
        """Doubling the number of True voxels should double the volume."""
        grid_half = np.zeros((4, 4, 4), dtype=bool)
        grid_half[:2, :, :] = True  # 32 voxels
        grid_full = np.ones((4, 4, 4), dtype=bool)  # 64 voxels
        v_half = voxels_to_cm3(grid_half, dpi=96.0)
        v_full = voxels_to_cm3(grid_full, dpi=96.0)
        assert v_full == pytest.approx(2 * v_half, rel=1e-6)

    def test_known_dpi_300(self) -> None:
        """Check formula with a clinical-grade scan DPI."""
        grid = np.zeros((1, 1, 1), dtype=bool)
        grid[0, 0, 0] = True
        dpi = 300.0
        expected = 1.0 / (300.0 / 2.54) ** 3
        assert voxels_to_cm3(grid, dpi=dpi) == pytest.approx(expected, rel=1e-9)

    def test_returns_float(self) -> None:
        grid = np.ones((2, 2, 2), dtype=bool)
        result = voxels_to_cm3(grid, dpi=96.0)
        assert isinstance(result, float)


class TestVoxelsToCm3Errors:
    """voxels_to_cm3() raises ValueError for invalid inputs."""

    def test_zero_dpi(self) -> None:
        grid = np.ones((4, 4, 4), dtype=bool)
        with pytest.raises(ValueError, match="dpi"):
            voxels_to_cm3(grid, dpi=0.0)

    def test_negative_dpi(self) -> None:
        grid = np.ones((4, 4, 4), dtype=bool)
        with pytest.raises(ValueError, match="dpi"):
            voxels_to_cm3(grid, dpi=-10.0)
