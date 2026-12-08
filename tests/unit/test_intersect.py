"""Tests for ichvol.algorithms.intersect — 3Ds-Intersect algorithm."""

from __future__ import annotations

import numpy as np
import pytest

from ichvol.algorithms import intersect


@pytest.fixture
def all_true_4x4() -> np.ndarray:
    return np.ones((4, 4), dtype=bool)


@pytest.fixture
def all_false_4x4() -> np.ndarray:
    return np.zeros((4, 4), dtype=bool)


@pytest.fixture
def left_half_4x4() -> np.ndarray:
    mask = np.zeros((4, 4), dtype=bool)
    mask[:, :2] = True
    return mask


@pytest.fixture
def top_half_4x4() -> np.ndarray:
    mask = np.zeros((4, 4), dtype=bool)
    mask[:2, :] = True
    return mask


class TestIntersectOutput:
    """intersect() produces a correctly shaped boolean grid."""

    def test_returns_ndarray(
        self,
        all_true_4x4: np.ndarray,
    ) -> None:
        result = intersect(all_true_4x4, all_true_4x4, all_true_4x4)
        assert isinstance(result, np.ndarray)

    def test_dtype_is_bool(self, all_true_4x4: np.ndarray) -> None:
        result = intersect(all_true_4x4, all_true_4x4, all_true_4x4)
        assert result.dtype == bool

    def test_output_is_3d(self, all_true_4x4: np.ndarray) -> None:
        result = intersect(all_true_4x4, all_true_4x4, all_true_4x4)
        assert result.ndim == 3


class TestIntersectLogic:
    """intersect() correctly applies the Visual Hull logical AND."""

    def test_all_true_inputs_all_true_output(self, all_true_4x4: np.ndarray) -> None:
        """When every view is fully occupied, the intersection is fully occupied."""
        result = intersect(all_true_4x4, all_true_4x4, all_true_4x4)
        assert result.all()

    def test_one_false_input_all_false_output(
        self,
        all_true_4x4: np.ndarray,
        all_false_4x4: np.ndarray,
    ) -> None:
        """A single all-background view makes the intersection empty."""
        result = intersect(all_false_4x4, all_true_4x4, all_true_4x4)
        assert not result.any()

    def test_all_false_inputs_all_false_output(self, all_false_4x4: np.ndarray) -> None:
        result = intersect(all_false_4x4, all_false_4x4, all_false_4x4)
        assert not result.any()

    def test_intersection_is_subset_of_each_extrusion(
        self,
        left_half_4x4: np.ndarray,
        top_half_4x4: np.ndarray,
        all_true_4x4: np.ndarray,
    ) -> None:
        """Result voxels must be foreground in every view's projection."""
        result = intersect(left_half_4x4, top_half_4x4, all_true_4x4)
        # Number of True voxels must be ≤ a grid of only left_half extruded
        full_left = intersect(left_half_4x4, all_true_4x4, all_true_4x4)
        # Every True voxel in result must also be True in full_left
        assert (result & ~full_left).sum() == 0

    def test_symmetry_all_true_views(self, all_true_4x4: np.ndarray) -> None:
        """Order of views should not matter when all are True."""
        r1 = intersect(all_true_4x4, all_true_4x4, all_true_4x4)
        r2 = intersect(all_true_4x4, all_true_4x4, all_true_4x4)
        np.testing.assert_array_equal(r1, r2)

    def test_voxel_count_less_than_or_equal_all_true(
        self,
        left_half_4x4: np.ndarray,
        all_true_4x4: np.ndarray,
    ) -> None:
        """Partial views can only reduce the voxel count."""
        full = intersect(all_true_4x4, all_true_4x4, all_true_4x4)
        partial = intersect(left_half_4x4, all_true_4x4, all_true_4x4)
        assert partial.sum() <= full.sum()


class TestIntersectErrors:
    """intersect() raises ValueError for mismatched mask shapes."""

    def test_shape_mismatch_front_vs_left(self, all_true_4x4: np.ndarray) -> None:
        big = np.ones((6, 6), dtype=bool)
        with pytest.raises(ValueError):
            intersect(big, all_true_4x4, all_true_4x4)

    def test_shape_mismatch_front_vs_head(self, all_true_4x4: np.ndarray) -> None:
        big = np.ones((6, 6), dtype=bool)
        with pytest.raises(ValueError):
            intersect(all_true_4x4, all_true_4x4, big)
