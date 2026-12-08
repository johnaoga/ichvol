"""Transform: extract foreground pixel coordinates from a binary mask."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ichvol._types import BinaryImage


def image_to_points(image: BinaryImage) -> npt.NDArray[np.intp]:
    """Return the ``(row, col)`` coordinates of all foreground pixels.

    Parameters
    ----------
    image:
        A :class:`~ichvol._types.BinaryImage` whose ``mask`` is a
        boolean ``(H, W)`` array.

    Returns
    -------
    np.ndarray
        Integer array of shape ``(N, 2)`` where each row is ``[row, col]``
        of a foreground pixel (``mask[row, col] is True``), in row-major order.
        Returns an empty ``(0, 2)`` array for an all-background mask.

    Notes
    -----
    This function is a pure coordinate extractor.  The resulting point set
    is used by downstream modules (extrude, algorithms) rather than by the
    public :func:`ichvol.api.reconstruct` interface directly.
    """
    mask = np.asarray(image.mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D, got shape {mask.shape}")
    return np.argwhere(mask)
