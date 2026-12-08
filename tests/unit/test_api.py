"""Tests for ichvol.api — reconstruct() integration."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from PIL import Image as PILImage

from ichvol._types import Algorithm, ReconstructionResult
from ichvol.api import reconstruct

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _black_img(size: int = 8) -> PILImage.Image:
    """All-black (all-foreground) PIL image."""
    return PILImage.new("L", (size, size), color=0)


def _white_img(size: int = 8) -> PILImage.Image:
    """All-white (all-background) PIL image."""
    return PILImage.new("L", (size, size), color=255)


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------


class TestReconstructReturnType:
    """reconstruct() always returns a ReconstructionResult."""

    def test_returns_reconstruction_result(self) -> None:
        img = _black_img()
        result = reconstruct(img, img, img, dpi=96.0)
        assert isinstance(result, ReconstructionResult)

    def test_volume_cm3_is_float(self) -> None:
        img = _black_img()
        result = reconstruct(img, img, img, dpi=96.0)
        assert isinstance(result.volume_cm3, float)

    def test_voxels_is_bool_ndarray(self) -> None:
        img = _black_img()
        result = reconstruct(img, img, img, dpi=96.0)
        assert isinstance(result.voxels, np.ndarray)
        assert result.voxels.dtype == bool

    def test_voxels_is_3d(self) -> None:
        img = _black_img()
        result = reconstruct(img, img, img, dpi=96.0)
        assert result.voxels.ndim == 3

    def test_voxel_count_matches_voxels_sum(self) -> None:
        img = _black_img()
        result = reconstruct(img, img, img, dpi=96.0)
        assert result.voxel_count == int(result.voxels.sum())

    def test_algorithm_stored(self) -> None:
        img = _black_img()
        result = reconstruct(img, img, img, dpi=96.0, algorithm=Algorithm.SCUPTOR)
        assert result.algorithm == Algorithm.SCUPTOR

    def test_dpi_stored(self) -> None:
        img = _black_img()
        result = reconstruct(img, img, img, dpi=300.0)
        assert result.dpi == pytest.approx(300.0)


# ---------------------------------------------------------------------------
# Algorithm selection
# ---------------------------------------------------------------------------


class TestAlgorithmSelection:
    """reconstruct() dispatches to the correct algorithm."""

    def test_default_is_intersect(self) -> None:
        img = _black_img()
        result = reconstruct(img, img, img, dpi=96.0)
        assert result.algorithm == Algorithm.INTERSECT

    def test_explicit_intersect(self) -> None:
        img = _black_img()
        result = reconstruct(img, img, img, dpi=96.0, algorithm=Algorithm.INTERSECT)
        assert result.algorithm == Algorithm.INTERSECT

    def test_explicit_scuptor(self) -> None:
        img = _black_img()
        result = reconstruct(img, img, img, dpi=96.0, algorithm=Algorithm.SCUPTOR)
        assert result.algorithm == Algorithm.SCUPTOR

    def test_string_intersect(self) -> None:
        """Algorithm can be passed as the string 'intersect'."""
        img = _black_img()
        result = reconstruct(img, img, img, dpi=96.0, algorithm=Algorithm("intersect"))
        assert result.algorithm == Algorithm.INTERSECT


# ---------------------------------------------------------------------------
# Volume consistency
# ---------------------------------------------------------------------------


class TestVolumeConsistency:
    """volume_cm3 is consistent with the voxel grid and the formula."""

    def test_volume_matches_manual_formula(self) -> None:
        img = _black_img(size=4)
        result = reconstruct(img, img, img, dpi=96.0)
        expected = result.voxel_count / (96.0 / 2.54) ** 3
        assert result.volume_cm3 == pytest.approx(expected, rel=1e-6)

    def test_all_white_returns_zero_volume(self) -> None:
        img = _white_img()
        result = reconstruct(img, img, img, dpi=96.0)
        assert result.volume_cm3 == pytest.approx(0.0)

    def test_all_white_returns_zero_voxels(self) -> None:
        img = _white_img()
        result = reconstruct(img, img, img, dpi=96.0)
        assert result.voxel_count == 0
        assert not result.voxels.any()


# ---------------------------------------------------------------------------
# Empty result warning
# ---------------------------------------------------------------------------


class TestEmptyResultWarning:
    """reconstruct() logs a warning when the result is zero-volume."""

    def test_zero_volume_logs_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        img = _white_img()
        with caplog.at_level(logging.WARNING, logger="ichvol"):
            reconstruct(img, img, img, dpi=96.0)
        assert any(
            "warn" in r.message.lower() or "empty" in r.message.lower() for r in caplog.records
        )


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


class TestReconstructValidation:
    """reconstruct() raises ValueError for invalid parameters."""

    def test_negative_dpi(self) -> None:
        img = _black_img()
        with pytest.raises(ValueError, match="dpi"):
            reconstruct(img, img, img, dpi=-1.0)

    def test_zero_dpi(self) -> None:
        img = _black_img()
        with pytest.raises(ValueError, match="dpi"):
            reconstruct(img, img, img, dpi=0.0)

    def test_threshold_below_zero(self) -> None:
        img = _black_img()
        with pytest.raises(ValueError, match="threshold"):
            reconstruct(img, img, img, dpi=96.0, threshold=-1)

    def test_threshold_above_255(self) -> None:
        img = _black_img()
        with pytest.raises(ValueError, match="threshold"):
            reconstruct(img, img, img, dpi=96.0, threshold=256)

    def test_dimension_mismatch_raises(self) -> None:
        small = PILImage.new("L", (4, 4), color=0)
        large = PILImage.new("L", (8, 8), color=0)
        with pytest.raises(ValueError):
            reconstruct(small, large, small, dpi=96.0)
