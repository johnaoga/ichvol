"""Shared data types used across ichvol modules."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Union

import numpy as np
import numpy.typing as npt
from PIL import Image as PILImage

#: Boolean mask / voxel-grid array type.
BoolArray = npt.NDArray[np.bool_]

#: Anything :func:`ichvol.io.load_image` accepts.
ImageLike = Union[str, Path, PILImage.Image, np.ndarray]

#: Valid anatomical view labels.
VIEW_AXES = ("front", "left", "head")


# ---------------------------------------------------------------------------
# Public enum
# ---------------------------------------------------------------------------


class Algorithm(str, Enum):
    """Reconstruction algorithm to use.

    Attributes
    ----------
    INTERSECT:
        *3Ds-Intersect* — equivalent to Visual Hull (Laurentini 1994).
        Extrudes all three views and returns their logical AND.
    SCUPTOR:
        *TheScuptor* — sequential Visual Hull.
        Extrudes the front view, then sculpts against left and head.
    """

    INTERSECT = "intersect"
    SCUPTOR = "scuptor"


# ---------------------------------------------------------------------------
# Internal types
# ---------------------------------------------------------------------------


@dataclass
class BinaryImage:
    """A binarised 2D scan view.

    Parameters
    ----------
    mask:
        Boolean array ``(H, W)``. ``True`` = foreground (ICH region).
    dpi:
        Dots per inch of the source image.
    axis:
        Which anatomical view this image represents.
        One of ``'front'``, ``'left'``, or ``'head'``.
    """

    mask: BoolArray  # bool (H, W)
    dpi: float
    axis: str  # 'front' | 'left' | 'head'


# ---------------------------------------------------------------------------
# Public result type
# ---------------------------------------------------------------------------


@dataclass
class ReconstructionResult:
    """Output of :func:`ichvol.reconstruct`.

    Parameters
    ----------
    volume_cm3:
        Estimated ICH volume in cm³.
    voxels:
        Boolean ``(H, W, D)`` voxel grid. ``True`` = occupied voxel.
    voxel_count:
        Number of ``True`` voxels before unit conversion.
    algorithm:
        Which algorithm produced this result.
    dpi:
        DPI used for the cm³ conversion.
    """

    volume_cm3: float
    voxels: BoolArray  # bool (H, W, D)
    voxel_count: int
    algorithm: Algorithm
    dpi: float

    @property
    def points(self) -> npt.NDArray[np.intp]:
        """3D point cloud: ``(N, 3)`` integer array of occupied ``(x, y, z)`` voxels.

        Coordinates are voxel indices into :attr:`voxels`; multiply by
        ``2.54 / dpi`` to obtain centimetres.
        """
        return np.argwhere(self.voxels)
