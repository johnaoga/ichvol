"""Tests for ichvol.algorithms.sculpt — TheScuptor algorithm."""

from __future__ import annotations

import numpy as np
import pytest

from ichvol.algorithms import intersect, sculpt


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


class TestSculptOutput:
    """sculpt() produces a correctly shaped boolean grid."""

    def test_returns_ndarray(self, all_true_4x4: np.ndarray) -> None:
        result = sculpt(all_true_4x4, all_true_4x4, all_true_4x4)
        assert isinstance(result, np.ndarray)

    def test_dtype_is_bool(self, all_true_4x4: np.ndarray) -> None:
        result = sculpt(all_true_4x4, all_true_4x4, all_true_4x4)
        assert result.dtype == bool

    def test_output_is_3d(self, all_true_4x4: np.ndarray) -> None:
        result = sculpt(all_true_4x4, all_true_4x4, all_true_4x4)
        assert result.ndim == 3


class TestSculptLogic:
    """sculpt() correctly applies sequential Visual Hull."""

    def test_all_true_inputs_all_true_output(self, all_true_4x4: np.ndarray) -> None:
        result = sculpt(all_true_4x4, all_true_4x4, all_true_4x4)
        assert result.all()

    def test_all_false_front_all_false_output(
        self,
        all_false_4x4: np.ndarray,
        all_true_4x4: np.ndarray,
    ) -> None:
        """All-background front view → empty result regardless of left/head."""
        result = sculpt(all_false_4x4, all_true_4x4, all_true_4x4)
        assert not result.any()

    def test_all_false_left_all_false_output(
        self,
        all_true_4x4: np.ndarray,
        all_false_4x4: np.ndarray,
    ) -> None:
        """Sculpting against all-background left view removes everything."""
        result = sculpt(all_true_4x4, all_false_4x4, all_true_4x4)
        assert not result.any()

    def test_all_false_head_all_false_output(
        self,
        all_true_4x4: np.ndarray,
        all_false_4x4: np.ndarray,
    ) -> None:
        """Sculpting against all-background head view removes everything."""
        result = sculpt(all_true_4x4, all_true_4x4, all_false_4x4)
        assert not result.any()

    def test_sculpt_equals_intersect_for_all_true(self, all_true_4x4: np.ndarray) -> None:
        """For all-True inputs, sculpt and intersect must agree."""
        s = sculpt(all_true_4x4, all_true_4x4, all_true_4x4)
        i = intersect(all_true_4x4, all_true_4x4, all_true_4x4)
        np.testing.assert_array_equal(s, i)

    def test_sculpt_result_subset_of_front_extrusion(
        self,
        all_true_4x4: np.ndarray,
        left_half_4x4: np.ndarray,
    ) -> None:
        """Sculpting can only reduce voxels — never add them."""
        from ichvol.extrude import extrude

        H, W = all_true_4x4.shape
        front_extruded = extrude(all_true_4x4, axis=0, depth=H)
        result = sculpt(all_true_4x4, left_half_4x4, all_true_4x4)
        # Every True voxel in result must also be True in front_extruded
        in_result_not_front = result & ~front_extruded
        assert in_result_not_front.sum() == 0

    def test_sculpt_volume_lte_intersect_volume(
        self,
        left_half_4x4: np.ndarray,
        all_true_4x4: np.ndarray,
    ) -> None:
        """
        For the same views, sculpt volume ≤ intersect volume when front view
        is a superset of what intersect would select from that view.

        (Both reduce voxels; sculpt starts from front extrusion only,
        intersect starts from AND of all three.)
        """
        s = sculpt(left_half_4x4, left_half_4x4, left_half_4x4)
        i = intersect(left_half_4x4, left_half_4x4, left_half_4x4)
        # They must agree on symmetric inputs
        np.testing.assert_array_equal(s, i)


class TestSculptErrors:
    """sculpt() raises ValueError for mismatched mask shapes."""

    def test_shape_mismatch(self, all_true_4x4: np.ndarray) -> None:
        big = np.ones((6, 6), dtype=bool)
        with pytest.raises(ValueError):
            sculpt(big, all_true_4x4, all_true_4x4)
