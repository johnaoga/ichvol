"""Public API: reconstruct() orchestrates all pipeline stages."""

from __future__ import annotations

import logging

import numpy as np

from ichvol._types import Algorithm, ImageLike, ReconstructionResult
from ichvol.algorithms import intersect, sculpt
from ichvol.io import load_image, validate_dpi, validate_threshold
from ichvol.volume import voxels_to_cm3

logger = logging.getLogger("ichvol")

_ALGORITHMS = {
    Algorithm.INTERSECT: intersect,
    Algorithm.SCUPTOR: sculpt,
}


def _coerce_algorithm(algorithm: Algorithm | str) -> Algorithm:
    try:
        return Algorithm(algorithm)
    except ValueError:
        valid = ", ".join(repr(a.value) for a in Algorithm)
        raise ValueError(f"algorithm must be one of {valid}, got {algorithm!r}") from None


def reconstruct(
    front: ImageLike,
    left: ImageLike,
    head: ImageLike,
    dpi: float,
    algorithm: Algorithm = Algorithm.INTERSECT,
    threshold: int = 128,
) -> ReconstructionResult:
    """Reconstruct an ICH voxel model and estimate its volume.

    This is the main entry point for ``ichvol``.  It accepts three
    orthogonal binary scan images and returns a 3D voxel grid together
    with the estimated volume in cm³.

    Parameters
    ----------
    front:
        Frontal (y–z) view.  Any :class:`~ichvol._types.ImageLike`.
    left:
        Left/coronal (x–z) view.  Any :class:`~ichvol._types.ImageLike`.
    head:
        Axial/top (x–y) view.  Any :class:`~ichvol._types.ImageLike`.
    dpi:
        Dots per inch of the source images.  All three images must
        share the same DPI.
    algorithm:
        :attr:`Algorithm.INTERSECT` (default) or :attr:`Algorithm.SCUPTOR`.
        The plain strings ``"intersect"`` / ``"scuptor"`` are also accepted.
    threshold:
        Binarisation threshold (0–255).  Pixels with intensity **below**
        this value are treated as foreground (dark ICH region).

    Returns
    -------
    ReconstructionResult
        Dataclass with ``volume_cm3``, ``voxels`` (H×W×D bool), ``voxel_count``,
        ``algorithm``, and ``dpi``; ``result.points`` gives the ``(N, 3)``
        point cloud.

    Raises
    ------
    ValueError
        * ``dpi <= 0``
        * ``threshold`` not in 0–255
        * ``algorithm`` is not a valid :class:`Algorithm`
        * Image dimensions do not match across the three views
        * An image cannot be loaded or decoded

    Notes
    -----
    If the algorithm returns an all-False voxel grid (zero-volume result),
    ``volume_cm3`` is ``0.0`` and a warning is logged via
    ``logging.getLogger('ichvol')``.  No exception is raised.
    """
    validate_dpi(dpi)
    validate_threshold(threshold)
    algo = _coerce_algorithm(algorithm)

    views = {
        name: load_image(src, dpi=dpi, axis=name, threshold=threshold)
        for name, src in (("front", front), ("left", left), ("head", head))
    }
    shapes = {name: v.mask.shape for name, v in views.items()}
    if len(set(shapes.values())) != 1:
        raise ValueError(
            "All three views must have the same pixel dimensions (H x W); got "
            + ", ".join(f"{name}={shape}" for name, shape in shapes.items())
        )
    for name, view in views.items():
        if not view.mask.any():
            logger.warning("View %r has no foreground pixels (all-white input).", name)

    voxels = _ALGORITHMS[algo](views["front"].mask, views["left"].mask, views["head"].mask)
    voxel_count = int(np.count_nonzero(voxels))
    if voxel_count == 0:
        logger.warning(
            "Empty reconstruction: no voxel is consistent with all three views; "
            "returning volume 0.0 cm3."
        )
        volume = 0.0
    else:
        volume = voxels_to_cm3(voxels, dpi)

    return ReconstructionResult(
        volume_cm3=volume,
        voxels=voxels,
        voxel_count=voxel_count,
        algorithm=algo,
        dpi=float(dpi),
    )
