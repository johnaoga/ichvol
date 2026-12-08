"""Volume assessment: convert a voxel count to cm³."""

from __future__ import annotations

import math

import numpy as np


def voxels_to_cm3(grid: np.ndarray, dpi: float) -> float:
    """Convert a boolean voxel grid to a volume in cm³.

    Uses the formula from Aoga & Hounkponou (2024)::

        volume_cm3 = voxel_count / (dpi / 2.54) ** 3

    where ``dpi / 2.54`` converts dots-per-inch to dots-per-centimetre
    and cubing gives voxels-per-cm³.

    Parameters
    ----------
    grid:
        Boolean ``(H, W, D)`` voxel array.  ``True`` = occupied voxel.
    dpi:
        Dots per inch of the source images.  Must be positive.

    Returns
    -------
    float
        Volume in cm³.  Returns ``0.0`` for an all-False grid.

    Raises
    ------
    ValueError
        If *dpi* is zero, negative or not finite.
    """
    if not math.isfinite(dpi) or dpi <= 0:
        raise ValueError(f"dpi must be a positive finite number, got {dpi!r}")
    voxel_count = int(np.count_nonzero(grid))
    return float(voxel_count / (dpi / 2.54) ** 3)
