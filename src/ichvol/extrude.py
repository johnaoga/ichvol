"""Extrude: broadcast a 2D binary mask into a 3D boolean voxel grid.

Axis convention (fixed for the whole package)::

    grid[x, y, z]
    front view  = mask[y, z]  → extruded along axis 0 (x)
    left view   = mask[x, z]  → extruded along axis 1 (y)
    head view   = mask[x, y]  → extruded along axis 2 (z)

i.e. each view is the orthographic projection ``grid.any(axis=k)``.
"""

from __future__ import annotations

import numpy as np

from ichvol._types import BoolArray


def extrude(mask: np.ndarray, axis: int, depth: int) -> BoolArray:
    """Extrude a 2D foreground mask along the missing spatial axis.

    Given a binary mask of shape ``(H, W)`` representing foreground pixels
    in one projection plane, this function creates a 3D boolean grid where
    the mask is replicated along the specified axis for ``depth`` slices.
    The result represents all voxels that *could* produce a foreground pixel
    in that view — which is what the Visual Hull construction requires.

    Parameters
    ----------
    mask:
        Boolean array of shape ``(H, W)``.  ``True`` = foreground.
    axis:
        The spatial axis to extrude along.

        * ``0`` — extrude along x (front view, y–z plane).
        * ``1`` — extrude along y (left view, x–z plane).
        * ``2`` — extrude along z (head view, x–y plane).
    depth:
        Number of slices along the extrusion axis.  Typically the
        pixel width of the source images (all images are the same size).

    Returns
    -------
    np.ndarray
        Boolean array of shape:

        * ``(depth, H, W)`` when ``axis == 0``
        * ``(H, depth, W)`` when ``axis == 1``
        * ``(H, W, depth)`` when ``axis == 2``

        The array is a **read-only broadcast view** (no memory is allocated
        for the repeated slices); call ``.copy()`` if you need to modify it.

    Notes
    -----
    The three extruded grids (one per view) are combined by
    :func:`ichvol.algorithms.intersect` or :func:`ichvol.algorithms.sculpt`.

    Raises
    ------
    ValueError
        If ``mask`` is not 2D, ``axis`` is not 0, 1, or 2, or ``depth`` is
        non-positive.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D, got shape {mask.shape}")
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2, got {axis!r}")
    if int(depth) != depth or depth <= 0:
        raise ValueError(f"depth must be a positive integer, got {depth!r}")

    depth = int(depth)
    h, w = mask.shape
    expanded = np.expand_dims(mask, axis)
    shape = [h, w]
    shape.insert(axis, depth)
    return np.broadcast_to(expanded, tuple(shape))
