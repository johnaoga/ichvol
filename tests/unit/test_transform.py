"""Tests for ichvol.transform — foreground pixel coordinate extraction."""

from __future__ import annotations

import numpy as np

from ichvol._types import BinaryImage
from ichvol.transform import image_to_points


class TestImageToPoints:
    """image_to_points() returns correct (row, col) coordinates."""

    def test_returns_ndarray(self, binary_image_square: BinaryImage) -> None:
        result = image_to_points(binary_image_square)
        assert isinstance(result, np.ndarray)

    def test_shape_is_n_by_2(self, binary_image_square: BinaryImage) -> None:
        result = image_to_points(binary_image_square)
        assert result.ndim == 2
        assert result.shape[1] == 2

    def test_dtype_is_integer(self, binary_image_square: BinaryImage) -> None:
        result = image_to_points(binary_image_square)
        assert np.issubdtype(result.dtype, np.integer)

    def test_all_true_mask_returns_all_pixels(self, binary_image_all_true: BinaryImage) -> None:
        """An all-foreground 8×8 mask should return 64 points."""
        result = image_to_points(binary_image_all_true)
        assert result.shape[0] == 64

    def test_all_false_mask_returns_empty(self, binary_image_all_false: BinaryImage) -> None:
        result = image_to_points(binary_image_all_false)
        assert result.shape == (0, 2)

    def test_square_mask_count(self, binary_image_square: BinaryImage) -> None:
        """4×4 square in an 8×8 mask → 16 foreground points."""
        result = image_to_points(binary_image_square)
        assert result.shape[0] == 16

    def test_coordinates_within_bounds(self, binary_image_square: BinaryImage) -> None:
        H, W = binary_image_square.mask.shape
        result = image_to_points(binary_image_square)
        assert (result[:, 0] >= 0).all() and (result[:, 0] < H).all()
        assert (result[:, 1] >= 0).all() and (result[:, 1] < W).all()

    def test_all_returned_pixels_are_foreground(self, binary_image_square: BinaryImage) -> None:
        """Every returned (row, col) must have mask[row, col] == True."""
        result = image_to_points(binary_image_square)
        mask = binary_image_square.mask
        for row, col in result:
            assert mask[row, col], f"Non-foreground pixel at ({row}, {col})"

    def test_single_pixel(self) -> None:
        mask = np.zeros((4, 4), dtype=bool)
        mask[1, 2] = True
        bi = BinaryImage(mask=mask, dpi=96.0, axis="front")
        result = image_to_points(bi)
        assert result.shape == (1, 2)
        assert tuple(result[0]) == (1, 2)

    def test_no_duplicate_coordinates(self, binary_image_square: BinaryImage) -> None:
        result = image_to_points(binary_image_square)
        # Convert rows to tuples, check unique
        tuples = [tuple(r) for r in result]
        assert len(tuples) == len(set(tuples))
