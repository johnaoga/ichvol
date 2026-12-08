# ichvol

**3D reconstruction and volume estimation of intracranial hematomas (ICH) from three orthogonal 2D brain-scan images.**

Implements the *3Ds-Intersect* and *TheScuptor* algorithms from:

> Aoga J.O.R. & Hounkponou P.N. (2024).  
> "New Algorithms for Three-Dimensional Reconstruction and Volume Evaluation  
> of Intracranial Hematomas from Two-Dimensional Brain Scans."  
> LRSIA-IFRI / ENSGMM, Benin.

[![CI](https://github.com/johnaoga/ichvol/actions/workflows/ci.yml/badge.svg)](https://github.com/johnaoga/ichvol/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ichvol)](https://pypi.org/project/ichvol/)
[![Python](https://img.shields.io/pypi/pyversions/ichvol)](https://pypi.org/project/ichvol/)

---

## Installation

```bash
pip install ichvol
```

---

## Quick start

```python
import ichvol

result = ichvol.reconstruct(
    front="front.png",   # frontal (y–z) view
    left="left.png",     # left/coronal (x–z) view
    head="head.png",     # axial/top (x–y) view
    dpi=96,              # dots per inch of the source images
    algorithm=ichvol.Algorithm.INTERSECT,  # or Algorithm.SCUPTOR
)

print(f"Volume: {result.volume_cm3:.2f} cm³")
print(f"Voxels: {result.voxel_count}")
print(f"Grid shape: {result.voxels.shape}")  # (S, S, S) bool, S = max(H, W)
points = result.points                        # (N, 3) int array: 3D point cloud
```

Inputs may be file paths (PNG/JPEG/BMP), Pillow images, or NumPy arrays.
Full documentation: <https://johnaoga.github.io/ichvol/>

---

## CLI

```bash
ichvol reconstruct \
  --front front.png \
  --left left.png \
  --head head.png \
  --dpi 96 \
  --algo intersect

# Output: volume: 12.34 cm3  |  voxels: 198432
```

Options:

| Flag | Default | Description |
|------|---------|-------------|
| `--front` | required | Path to frontal (y–z) view |
| `--left` | required | Path to left/coronal (x–z) view |
| `--head` | required | Path to axial/top (x–y) view |
| `--dpi` | required | Dots per inch of the source images |
| `--algo` | `intersect` | `intersect` or `scuptor` |
| `--threshold` | `128` | Binarisation threshold (0–255) |

---

## Algorithms

### 3Ds-Intersect (`Algorithm.INTERSECT`)

Equivalent to the **Visual Hull** (Laurentini 1994) under orthographic projection:

1. Each binary image is extruded along its missing axis to fill the bounding volume.
2. The three extruded grids are intersected with a logical AND.
3. Only voxels consistent with all three views survive.

### TheScuptor (`Algorithm.SCUPTOR`)

Sequential Visual Hull:

1. The front view is extruded to create an initial 3D blob.
2. The blob is carved by the left view.
3. The blob is carved by the head view.

Because each sculpt pass removes exactly the voxels that project to background
in that view (and these removals commute), TheScuptor returns the same voxel
grid as 3Ds-Intersect; the two differ in how the computation is staged.

### Accuracy

The Visual Hull always *contains* the true object, so the estimate is an upper
bound. It is exact for cubes, axis-aligned cylinders and square pyramids, and
over-estimates rounded solids (64³ benchmark):

| Solid | Error |
|-------|-------|
| Cube / cylinder / pyramid | 0 % |
| Sphere | +11.6 % (theory: Steinmetz tricylinder, +11.9 %) |
| Cone | +29.7 % |
| Octahedron | +49.5 % (theory: +50 %) |

---

## Input requirements

- **Format:** PNG, JPEG, or BMP (any Pillow-readable format)
- **Content:** Pre-segmented — the ICH region should appear as dark (near-black) pixels
- **Binarisation:** Pixels below `threshold` (default 128) are treated as foreground
- **Resolution:** All three images must have the same pixel dimensions (H × W)
- **DPI:** Must be supplied by the caller — not read from EXIF

---

## Development

```bash
pip install hatch

hatch run test:unit       # fast unit tests
hatch run test:coverage   # unit tests + 90% coverage gate
hatch run test:all        # unit + benchmark (geometric solid accuracy)
hatch run lint:check      # ruff + black --check + mypy
hatch run docs:serve      # live docs preview
```

Versions come from git tags (`hatch version`). Releasing:

```bash
git tag v0.1.0 && git push --tags   # → tests, build, manual approval, PyPI
```

---

## Citation

If you use `ichvol` in research, please cite the original paper:

```bibtex
@techreport{aoga2024ich,
  author    = {Aoga, John O.R. and Hounkponou, P.N.},
  title     = {New Algorithms for Three-Dimensional Reconstruction and Volume
               Evaluation of Intracranial Hematomas from Two-Dimensional Brain Scans},
  institution = {LRSIA-IFRI / ENSGMM},
  year      = {2024},
  address   = {Benin},
}
```

---

## License

MIT
