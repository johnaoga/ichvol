"""
ichvol — 3D reconstruction and volume estimation of intracranial hematomas.

Implements the *3Ds-Intersect* and *TheScuptor* algorithms from:
  Aoga J.O.R. & Hounkponou P.N. (2024).
  "New Algorithms for Three-Dimensional Reconstruction and Volume Evaluation
   of Intracranial Hematomas from Two-Dimensional Brain Scans."

Quick start::

    import ichvol
    result = ichvol.reconstruct(
        front="front.png",
        left="left.png",
        head="head.png",
        dpi=96,
        algorithm=ichvol.Algorithm.INTERSECT,
    )
    print(result.volume_cm3)   # float, cm³
    print(result.voxels.shape) # (H, W, D) bool ndarray

"""

from importlib.metadata import PackageNotFoundError, version

from ichvol._types import Algorithm, BinaryImage, ImageLike, ReconstructionResult
from ichvol.api import reconstruct

try:
    __version__ = version("ichvol")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0.0.0+unknown"

__all__ = [
    "__version__",
    "Algorithm",
    "BinaryImage",
    "ImageLike",
    "ReconstructionResult",
    "reconstruct",
]
