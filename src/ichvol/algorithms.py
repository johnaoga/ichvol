"""Core reconstruction algorithms: 3Ds-Intersect and TheScuptor.

Both algorithms use the axis convention documented in :mod:`ichvol.extrude`:
voxel ``(x, y, z)`` projects to ``front[y, z]``, ``left[x, z]`` and
``head[x, y]``.

All three views share one pixel grid of shape ``(H, W)``.  Because each
spatial axis appears in two views (e.g. *y* is a row in ``front`` and a
column in ``head``), non-square images are zero-padded (with background)
on the bottom/right to a common ``S × S`` canvas, ``S = max(H, W)``.
Background padding never adds voxels, so the volume is unaffected.
The returned grid therefore has shape ``(S, S, S)``.
"""

from __future__ import annotations

import logging

import numpy as np

from ichvol._types import BoolArray
from ichvol.extrude import extrude

logger = logging.getLogger("ichvol")


def _prepare(
    front_mask: np.ndarray,
    left_mask: np.ndarray,
    head_mask: np.ndarray,
) -> tuple[BoolArray, BoolArray, BoolArray, int]:
    """Validate shapes and pad the three masks to a common square canvas."""
    masks = [np.asarray(m, dtype=bool) for m in (front_mask, left_mask, head_mask)]
    for name, m in zip(("front", "left", "head"), masks):
        if m.ndim != 2:
            raise ValueError(f"{name} mask must be 2D, got shape {m.shape}")
    shapes = {m.shape for m in masks}
    if len(shapes) != 1:
        raise ValueError(
            "All three views must have the same pixel dimensions; got "
            f"front={masks[0].shape}, left={masks[1].shape}, head={masks[2].shape}"
        )
    h, w = masks[0].shape
    size = max(h, w)
    if h != w:
        pad = ((0, size - h), (0, size - w))
        masks = [np.pad(m, pad, constant_values=False) for m in masks]
    return masks[0], masks[1], masks[2], size


def intersect(
    front_mask: np.ndarray,
    left_mask: np.ndarray,
    head_mask: np.ndarray,
) -> BoolArray:
    """Reconstruct a voxel grid using the *3Ds-Intersect* algorithm.

    Equivalent to the **Visual Hull** (Laurentini 1994) under orthographic
    projection from three axis-aligned views.

    Each mask is extruded along its missing axis to fill the full bounding
    volume; the three resulting grids are combined with a logical AND.  Only
    voxels present in all three extruded volumes survive.

    Parameters
    ----------
    front_mask:
        Boolean ``(H, W)`` mask for the frontal (y–z) view.
    left_mask:
        Boolean ``(H, W)`` mask for the left/coronal (x–z) view.
    head_mask:
        Boolean ``(H, W)`` mask for the axial/top (x–y) view.

    Returns
    -------
    np.ndarray
        Boolean ``(S, S, S)`` voxel grid, ``S = max(H, W)``.
        ``True`` = occupied voxel.

    Raises
    ------
    ValueError
        If the three masks are not 2D or do not have identical shapes.
    """
    front, left, head, size = _prepare(front_mask, left_mask, head_mask)
    grid = extrude(front, axis=0, depth=size) & extrude(left, axis=1, depth=size)
    grid &= extrude(head, axis=2, depth=size)
    return grid


def sculpt(
    front_mask: np.ndarray,
    left_mask: np.ndarray,
    head_mask: np.ndarray,
) -> BoolArray:
    """Reconstruct a voxel grid using the *TheScuptor* algorithm.

    Equivalent to **sequential Visual Hull**: the front view is extruded to
    form an initial blob, which is then carved by each of the remaining views
    in turn.

    Steps:

    1. Extrude ``front_mask`` along axis 0 to create an initial 3D blob.
    2. Sculpt against ``left_mask``: for each voxel ``(x, y, z)``, its
       projection onto the left (x–z) plane gives pixel ``(x, z)``.
       Voxels projecting to background are set to ``False``.
    3. Sculpt against ``head_mask``: for each voxel ``(x, y, z)``, its
       projection onto the head (x–y) plane gives pixel ``(x, y)``.
       Voxels projecting to background are set to ``False``.

    Parameters
    ----------
    front_mask:
        Boolean ``(H, W)`` mask for the frontal (y–z) view.
    left_mask:
        Boolean ``(H, W)`` mask for the left/coronal (x–z) view.
    head_mask:
        Boolean ``(H, W)`` mask for the axial/top (x–y) view.

    Returns
    -------
    np.ndarray
        Boolean ``(S, S, S)`` voxel grid, ``S = max(H, W)``.
        ``True`` = occupied voxel.

    Notes
    -----
    Each sculpt pass removes exactly the voxels whose projection is
    background in that view.  Since these removals commute, the final grid
    is voxel-for-voxel identical to :func:`intersect` for the same three
    inputs; the two algorithms differ in how the computation is staged
    (one growing blob carved in place vs. three independent extrusions).

    Raises
    ------
    ValueError
        If the three masks are not 2D or do not have identical shapes.
    """
    front, left, head, size = _prepare(front_mask, left_mask, head_mask)
    blob = extrude(front, axis=0, depth=size).copy()
    blob &= left[:, np.newaxis, :]  # sculpt pass 1: left[x, z]
    blob &= head[:, :, np.newaxis]  # sculpt pass 2: head[x, y]
    return blob
