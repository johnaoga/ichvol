# ichvol

**3D reconstruction and volume estimation of intracranial hematomas (ICH) from three orthogonal 2D brain-scan images.**

`ichvol` implements the *3Ds-Intersect* and *TheScuptor* algorithms from
Aoga J.O.R. & Hounkponou P.N. (2024), *"New Algorithms for Three-Dimensional
Reconstruction and Volume Evaluation of Intracranial Hematomas from
Two-Dimensional Brain Scans"* (LRSIA-IFRI / ENSGMM, Benin).

## Installation

```bash
pip install ichvol
```

## Quick start

```python
import ichvol

result = ichvol.reconstruct(
    front="front.png",   # frontal (y–z) view
    left="left.png",     # left/coronal (x–z) view
    head="head.png",     # axial/top (x–y) view
    dpi=96,
    algorithm=ichvol.Algorithm.INTERSECT,   # or Algorithm.SCUPTOR
)

result.volume_cm3     # float, cm³
result.voxels         # bool ndarray (S, S, S)
result.voxel_count    # int
result.points         # (N, 3) int ndarray — 3D point cloud of occupied voxels
```

Images may be file paths (PNG, JPEG, BMP…), Pillow images or NumPy arrays.

## Input contract

| Property | Requirement |
| --- | --- |
| Content | Pre-segmented: the ICH region is dark (near-black) |
| Binarisation | Pixels with intensity `< threshold` (default 128) are foreground |
| Resolution | All three images have the same pixel dimensions `H × W` |
| DPI | Supplied by the caller (never read from EXIF) |

Colour images are converted to grayscale; transparent pixels are background.
Boolean NumPy arrays are used as masks directly (`True` = foreground); float
arrays in `[0, 1]` are scaled to 0–255; `uint16` arrays are rescaled from 0–65535.

## Volume formula

```
volume_cm3 = voxel_count / (dpi / 2.54) ** 3
```

## Errors and logging

`reconstruct()` raises `ValueError` for a non-positive `dpi`, a `threshold`
outside 0–255, an unknown `algorithm`, mismatched image sizes, or an image
that cannot be loaded. An empty reconstruction is *not* an error: it returns
`volume_cm3 = 0.0` and logs a warning on the `ichvol` logger (which has no
handler by default — call `logging.basicConfig()` to see it).
