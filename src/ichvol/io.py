"""Image I/O: load any ImageLike into a normalised BinaryImage."""

from __future__ import annotations

import math
from numbers import Integral
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image as PILImage
from PIL import UnidentifiedImageError

from ichvol._types import VIEW_AXES, BinaryImage, BoolArray, ImageLike

# ITU-R 601-2 luma weights — the same ones Pillow uses for RGB → L.
_LUMA = np.array([0.299, 0.587, 0.114])

# Pillow modes that cannot be safely converted to 8-bit "L" by Pillow itself
# (it clips instead of rescaling); they go through the NumPy path instead.
_HIGH_DEPTH_MODES = ("I", "F")


def validate_dpi(dpi: float) -> None:
    """Raise ``ValueError`` unless *dpi* is a positive finite number."""
    if isinstance(dpi, bool) or not isinstance(dpi, (int, float, np.number)):
        raise ValueError(f"dpi must be a number, got {type(dpi).__name__}")
    if not math.isfinite(dpi) or dpi <= 0:
        raise ValueError(f"dpi must be a positive finite number, got {dpi!r}")


def validate_threshold(threshold: int) -> None:
    """Raise ``ValueError`` unless *threshold* is an integer in 0–255."""
    if isinstance(threshold, bool) or not isinstance(threshold, Integral):
        raise ValueError(f"threshold must be an integer, got {type(threshold).__name__}")
    if not 0 <= threshold <= 255:
        raise ValueError(f"threshold must be in 0-255, got {threshold!r}")


def _pil_to_gray(img: PILImage.Image) -> npt.NDArray[np.float64]:
    """Convert a Pillow image to a 2D float array of 0–255 intensities."""
    base_mode = img.mode.split(";")[0]
    if base_mode in _HIGH_DEPTH_MODES:
        arr = np.asarray(img)
        if base_mode == "I":
            # Pillow stores 16-bit PNG/TIFF data in 32-bit integer mode "I".
            if arr.size and (int(arr.min()) < 0 or int(arr.max()) > 65535):
                raise ValueError("16-bit image values must lie in 0-65535")
            arr = arr.astype(np.uint16)
        return _array_to_gray(arr)
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        # Transparent pixels are background: composite onto white.
        rgba = img.convert("RGBA")
        white = PILImage.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = PILImage.alpha_composite(white, rgba)
    return np.asarray(img.convert("L"), dtype=np.float64)


def _array_to_gray(arr: np.ndarray) -> npt.NDArray[np.float64]:
    """Convert a NumPy intensity array to a 2D float array of 0–255 values.

    * ``uint16`` arrays are rescaled from 0–65535; other integer arrays must
      already hold 8-bit intensities (0–255).
    * Float arrays whose values all lie in ``[0, 1]`` are scaled by 255;
      other float arrays are taken as 0–255 intensities.
    * ``(H, W, 3)`` / ``(H, W, 4)`` arrays are converted to luma
      (alpha is ignored).
    """
    if arr.size == 0:
        raise ValueError("image array is empty")
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        arr = arr[..., :3]
    elif arr.ndim != 2:
        raise ValueError(f"image array must be 2D (H, W) or (H, W, 3|4), got shape {arr.shape}")

    if arr.dtype.kind == "f":
        if not np.isfinite(arr).all():
            raise ValueError("image array contains NaN or infinite values")
        gray = arr.astype(np.float64)
        if gray.min() >= 0.0 and gray.max() <= 1.0:
            gray = gray * 255.0
    elif arr.dtype == np.uint16:
        gray = arr.astype(np.float64) * (255.0 / 65535.0)
    elif arr.dtype.kind in "ui":
        if int(arr.min()) < 0 or int(arr.max()) > 255:
            raise ValueError("integer image values must lie in 0-255 (use uint16 for 16-bit data)")
        gray = arr.astype(np.float64)
    else:
        raise ValueError(f"unsupported image array dtype {arr.dtype}")

    if gray.ndim == 3:
        gray = gray @ _LUMA
    return gray


def _to_mask(source: ImageLike, threshold: int) -> BoolArray:
    if isinstance(source, (str, Path)):
        path = Path(source)
        try:
            with PILImage.open(path) as img:
                img.load()
                gray = _pil_to_gray(img)
        except FileNotFoundError as exc:
            raise ValueError(f"image file not found: {path}") from exc
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"cannot load or decode image {path}: {exc}") from exc
    elif isinstance(source, PILImage.Image):
        gray = _pil_to_gray(source)
    elif isinstance(source, np.ndarray):
        if source.dtype == bool:
            # Boolean arrays are already masks: True = foreground.
            if source.ndim != 2:
                raise ValueError(f"boolean mask must be 2D, got shape {source.shape}")
            if source.size == 0:
                raise ValueError("image array is empty")
            return source.copy()
        gray = _array_to_gray(source)
    else:
        raise ValueError(
            "image must be a file path (str or Path), a PIL.Image.Image or a numpy.ndarray; "
            f"got {type(source).__name__}"
        )
    return gray < threshold


def load_image(
    source: ImageLike,
    dpi: float,
    axis: str,
    threshold: int = 128,
) -> BinaryImage:
    """Load an image from various source types and binarise it.

    Parameters
    ----------
    source:
        A file path (``str`` or :class:`pathlib.Path`; PNG, JPEG, BMP or any
        Pillow-readable format), a Pillow :class:`~PIL.Image.Image`, or a
        NumPy array.  Boolean arrays are used as-is (``True`` = foreground);
        numeric arrays are treated as intensities (float arrays in ``[0, 1]``
        are scaled to 0–255).  Colour images are converted to grayscale and
        transparent pixels are treated as background.
    dpi:
        Dots per inch of the source image.
    axis:
        Anatomical view label — one of ``'front'``, ``'left'``, ``'head'``.
    threshold:
        Pixels with intensity **below** this value become ``True``
        (foreground = dark ICH region). Range 0–255.

    Returns
    -------
    BinaryImage
        Boolean mask ``(H, W)`` plus metadata.

    Raises
    ------
    ValueError
        If *dpi* ≤ 0, *threshold* is outside 0–255, *axis* is not a valid
        view label, or the source cannot be loaded or decoded.
    """
    validate_dpi(dpi)
    validate_threshold(threshold)
    if axis not in VIEW_AXES:
        raise ValueError(f"axis must be one of {VIEW_AXES}, got {axis!r}")
    mask = _to_mask(source, int(threshold))
    return BinaryImage(mask=mask, dpi=float(dpi), axis=axis)
