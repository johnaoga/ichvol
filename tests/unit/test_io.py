"""Tests for ichvol.io — image loading and binarisation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

from ichvol._types import BinaryImage
from ichvol.io import load_image


class TestLoadImageFromPIL:
    """load_image() accepts a PIL Image."""

    def test_returns_binary_image(self, pil_image_square: PILImage.Image) -> None:
        result = load_image(pil_image_square, dpi=96.0, axis="front")
        assert isinstance(result, BinaryImage)

    def test_mask_is_bool(self, pil_image_square: PILImage.Image) -> None:
        result = load_image(pil_image_square, dpi=96.0, axis="front")
        assert result.mask.dtype == bool

    def test_mask_shape_matches_image(self, pil_image_square: PILImage.Image) -> None:
        result = load_image(pil_image_square, dpi=96.0, axis="front")
        w, h = pil_image_square.size
        assert result.mask.shape == (h, w)

    def test_dark_pixels_become_true(self, pil_image_all_black: PILImage.Image) -> None:
        """All-black image → all-True mask (foreground)."""
        result = load_image(pil_image_all_black, dpi=96.0, axis="front", threshold=128)
        assert result.mask.all()

    def test_white_pixels_become_false(self, pil_image_all_white: PILImage.Image) -> None:
        """All-white image → all-False mask (background)."""
        result = load_image(pil_image_all_white, dpi=96.0, axis="front", threshold=128)
        assert not result.mask.any()

    def test_dpi_stored(self, pil_image_square: PILImage.Image) -> None:
        result = load_image(pil_image_square, dpi=300.0, axis="front")
        assert result.dpi == pytest.approx(300.0)

    def test_axis_stored(self, pil_image_square: PILImage.Image) -> None:
        result = load_image(pil_image_square, dpi=96.0, axis="left")
        assert result.axis == "left"

    def test_threshold_boundary_below(self) -> None:
        """Pixel value == threshold - 1 is foreground."""
        img = PILImage.new("L", (4, 4), color=127)
        result = load_image(img, dpi=96.0, axis="front", threshold=128)
        assert result.mask.all()

    def test_threshold_boundary_at(self) -> None:
        """Pixel value == threshold is NOT foreground (threshold is exclusive)."""
        img = PILImage.new("L", (4, 4), color=128)
        result = load_image(img, dpi=96.0, axis="front", threshold=128)
        assert not result.mask.any()

    def test_rgb_image_accepted(self) -> None:
        """RGB images are converted to grayscale before binarisation."""
        img = PILImage.new("RGB", (4, 4), color=(0, 0, 0))  # black
        result = load_image(img, dpi=96.0, axis="front", threshold=128)
        assert result.mask.all()


class TestLoadImageFromNumPy:
    """load_image() accepts a NumPy array."""

    def test_bool_array(self) -> None:
        arr = np.ones((6, 6), dtype=bool)
        result = load_image(arr, dpi=96.0, axis="head")
        assert result.mask.all()

    def test_uint8_array(self) -> None:
        arr = np.zeros((6, 6), dtype=np.uint8)  # all zeros → all foreground
        result = load_image(arr, dpi=96.0, axis="head", threshold=128)
        assert result.mask.all()

    def test_float_array_converted(self) -> None:
        """Float arrays in [0,1] are scaled to 0-255 before thresholding."""
        arr = np.zeros((4, 4), dtype=float)  # all 0.0 → foreground
        result = load_image(arr, dpi=96.0, axis="head", threshold=128)
        assert result.mask.all()


class TestLoadImageFromPath:
    """load_image() accepts a str or Path to an image file."""

    def test_str_path(self, pil_image_square: PILImage.Image) -> None:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            tmp = f.name
        pil_image_square.save(tmp)
        result = load_image(tmp, dpi=96.0, axis="front")
        assert result.mask.shape == (8, 8)

    def test_path_object(self, pil_image_square: PILImage.Image) -> None:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            tmp = Path(f.name)
        pil_image_square.save(tmp)
        result = load_image(tmp, dpi=96.0, axis="front")
        assert isinstance(result, BinaryImage)


class TestLoadImageErrors:
    """load_image() raises ValueError for invalid inputs."""

    def test_negative_dpi(self, pil_image_square: PILImage.Image) -> None:
        with pytest.raises(ValueError, match="dpi"):
            load_image(pil_image_square, dpi=-1.0, axis="front")

    def test_zero_dpi(self, pil_image_square: PILImage.Image) -> None:
        with pytest.raises(ValueError, match="dpi"):
            load_image(pil_image_square, dpi=0.0, axis="front")

    def test_threshold_below_zero(self, pil_image_square: PILImage.Image) -> None:
        with pytest.raises(ValueError, match="threshold"):
            load_image(pil_image_square, dpi=96.0, axis="front", threshold=-1)

    def test_threshold_above_255(self, pil_image_square: PILImage.Image) -> None:
        with pytest.raises(ValueError, match="threshold"):
            load_image(pil_image_square, dpi=96.0, axis="front", threshold=256)

    def test_nonexistent_path(self) -> None:
        with pytest.raises((ValueError, FileNotFoundError)):
            load_image("/nonexistent/path/image.png", dpi=96.0, axis="front")
