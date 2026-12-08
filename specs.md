# ichvol — PyPI Package Specs

> Python package implementing the *3Ds-Intersect* and *TheScuptor* algorithms for 3D reconstruction and volume estimation of intracranial hematomas (ICH) from three orthogonal 2D brain-scan images, published to PyPI and TestPyPI.

---

## Source

**Document:** "New Algorithms for Three-Dimensional Reconstruction and Volume Evaluation of Intracranial Hematomas from Two-Dimensional Brain" — Aoga J.O.R. & Hounkponou P.N., LRSIA-IFRI / ENSGMM, Benin (2024)

**Origin:** Academic paper

**Relationship to source:** Implementing both algorithms as described, with a clean Python API layer, packaging, and test infrastructure the paper does not provide.

**Key algorithmic facts extracted from the paper:**

| Concept | Detail |
| --- | --- |
| Input | 3 binary 2D images: front (y,z), left (x,z), head (x,y) |
| Black pixels | Represent the ICH region to reconstruct |
| 3Ds-Intersect steps | Transform → Extrude all three views → Intersect voxel sets → Count |
| TheScuptor steps | Transform → Extrude one view → Sculpt against other two → Count |
| Volume formula | Volume = (pixel count × 2.54) / DPI, expressed in cm³ |
| Validation error | MSE as low as 0.007 cm³ on cylinders, pyramids, cones, spheres |
| Limitation noted | No time-complexity data; revolving solids (spheres) are least accurate |

---

## Overview

**Problem:** Radiologists assessing stroke patients must estimate intracranial hematoma (ICH) volume from three 2D brain-scan views (frontal, coronal, axial). Manual assessment is subjective and slow; existing algorithmic methods either over-approximate (ABC/2) or require expensive 3D imaging hardware. The paper proposes two lightweight algorithms — *3Ds-Intersect* and *TheScuptor* — that derive an accurate 3D voxel model and cm³ volume from three standard 2D images alone.

**Users:** Medical imaging researchers, neurologists, and clinical-tool developers who want a pip-installable Python library to integrate ICH volume estimation into their own pipelines.

**Success criteria (3 months after first stable release):**
- Published and installable from PyPI (`pip install ichvol`)
- Both algorithms implemented and tested against paper benchmarks (MSE ≤ 0.007 cm³ on geometric solids)
- Full CI/CD: automated tests on every PR, automatic TestPyPI publish on merge to `main`, manual-gate PyPI publish on version tag

---

## Scope

### In scope

- **3Ds-Intersect algorithm:** full implementation (transform → extrude → intersect → volume)
- **TheScuptor algorithm:** full implementation (transform → extrude → sculpt → volume)
- **Image input:** accept PIL/Pillow `Image` objects, NumPy arrays, and file paths (PNG, JPEG, BMP); auto-convert to binary masks
- **Volume output:** float in cm³, with DPI passed as a parameter
- **3D point cloud output:** NumPy array of (x, y, z) voxel coordinates
- **CLI entrypoint:** `ichvol reconstruct --front f.png --left l.png --head h.png --dpi 96 --algo intersect`
- **PyPI and TestPyPI distribution:** `pip install ichvol`
- **CI/CD pipeline:** GitHub Actions — test on PR, publish to TestPyPI on merge to `main`, publish to PyPI on version tag
- **Benchmark test suite:** reproduce paper's geometric-solid validation table

### Out of scope

- **DICOM support:** medical DICOM files require `pydicom`; deferred to v2 (users pre-process to PNG)
- **Automatic segmentation:** the paper assumes pre-segmented binary images; thresholding/ML-based ICH extraction is out
- **3D mesh output (STL/OBJ):** point cloud only for v1; mesh export deferred
- **GPU acceleration:** pure NumPy for v1
- **GUI or web interface:** CLI only; web service deferred
- **Performance benchmarks / profiling:** correctness first

---

## Technical Stack

| Component | Choice | Reason |
| --- | --- | --- |
| Language | Python 3.9+ | Widest adoption in medical imaging; paper authors' field |
| Core numerics | NumPy | Voxel grids are dense 3D boolean arrays; NumPy broadcasting makes extrude/intersect/sculpt one-liners |
| Image I/O | Pillow (PIL) | Standard; supports PNG, JPEG, BMP with minimal deps |
| CLI | Click | Lightweight, testable, standard for Python CLIs |
| Build / packaging | `pyproject.toml` + Hatch | PEP 517/518 compliant; no `setup.py` |
| Version management | `hatch version` | Automatic from git tag |
| Test framework | pytest | Standard; fixtures for synthetic image generation |
| Test coverage | pytest-cov + Codecov | Coverage gate in CI |
| Linting / formatting | Ruff + Black | Fast, zero-config |
| Type checking | mypy | Strict mode on public API |
| Docs | MkDocs + mkdocstrings | Auto-generates from docstrings; hosted on GitHub Pages |
| CI/CD | GitHub Actions | Native integration with PyPI Trusted Publisher (OIDC) |
| PyPI publish | Trusted Publisher (no token) | OIDC-based; safer than stored API tokens |

---

## Architecture

The package has three layers: image ingestion, algorithm core, and output formatting. Both algorithms share the Transform stage and the Volume Assessment stage; they differ only in how they build the 3D voxel object.

```
ICHVol package
┌────────────────────────────────────────────────────┐
│ ichvol.io             load_image(path | array | PIL)│
│                       → BinaryImage(np.ndarray, dpi)│
├────────────────────────────────────────────────────┤
│ ichvol.transform      image_to_points(BinaryImage)  │
│                       → PointSet2D (N×2 array [u,v])│
├────────────────────────────────────────────────────┤
│ ichvol.extrude        extrude(PointSet2D, axis, d)  │
│                       → VoxelGrid3D (bool H×W×D)   │
├────────────────────────────────────────────────────┤
│ ichvol.algorithms     3Ds-Intersect:                │
│                         intersect(grid_f,grid_l,h)  │
│                       TheScuptor:                   │
│                         sculpt(grid_f, grid_l, h)   │
│                       → VoxelGrid3D (ICH)           │
├────────────────────────────────────────────────────┤
│ ichvol.volume         voxels_to_cm3(VoxelGrid3D,dpi)│
│                       → float (volume in cm³)       │
├────────────────────────────────────────────────────┤
│ ichvol.api            reconstruct(front,left,head,  │
│                           dpi, algorithm)           │
│                       → ReconstructionResult        │
└────────────────────────────────────────────────────┘
└── ichvol.cli (Click)  `ichvol reconstruct ...`
```

All internal stages operate on NumPy arrays. `ichvol.api` is the only stateful layer, bundling outputs into a `ReconstructionResult` dataclass.

---

## Public API Design

```python
import ichvol
from ichvol import reconstruct, Algorithm

result = ichvol.reconstruct(
    front="front.png",
    left="left.png",
    head="head.png",
    dpi=96,
    algorithm=Algorithm.INTERSECT,
)
print(result.volume_cm3)      # float
print(result.voxels.shape)    # (H, W, D) bool ndarray
```

**`reconstruct()` signature:**

```python
def reconstruct(
    front: ImageLike,          # frontal (y,z) view
    left: ImageLike,           # left/coronal (x,z) view
    head: ImageLike,           # axial/top (x,y) view
    dpi: float,                # dots per inch of the source images
    algorithm: Algorithm = Algorithm.INTERSECT,
    threshold: int = 128,      # binarisation threshold (0-255)
) -> ReconstructionResult: ...
```

`ImageLike = Union[str, Path, PIL.Image.Image, np.ndarray]`

**`ReconstructionResult` dataclass:**

```python
@dataclass
class ReconstructionResult:
    volume_cm3: float            # estimated ICH volume
    voxels: np.ndarray           # bool (H, W, D) voxel grid
    voxel_count: int             # raw count before conversion
    algorithm: Algorithm         # which algorithm was used
    dpi: float                   # DPI used for conversion
```

**CLI:**

```
ichvol reconstruct \
  --front front.png --left left.png --head head.png \
  --dpi 96 --algo intersect
# Output: volume: 12.34 cm3  |  voxels: 198432
```

**`Algorithm` enum:**

```python
class Algorithm(str, Enum):
    INTERSECT = "intersect"   # 3Ds-Intersect
    SCUPTOR   = "scuptor"     # TheScuptor
```

---

## Algorithm Detail

### 3Ds-Intersect

1. **Transform** each of the three binary images into a set of 2D (u,v) coordinates where the pixel value is black (foreground).
2. **Extrude** each point set along the missing axis to fill the full depth of the bounding volume.
3. **Intersect** the three boolean arrays with a logical AND. Only voxels present in all three extruded volumes survive.
4. **Volume Assessment** — count surviving voxels; apply: `volume_cm3 = voxel_count / (dpi / 2.54)^3`

### TheScuptor

1. **Transform** all three images to point sets (same as above).
2. **Extrude** only the **front** view along the x-axis to create an initial 3D blob.
3. **Sculpt pass 1** — retain only voxels whose projection onto the left (x,z) plane falls within the left view's black-pixel set.
4. **Sculpt pass 2** — retain only voxels whose projection onto the head (x,y) plane falls within the head view's black-pixel set.
5. **Volume Assessment** — same voxel-count formula as above.

**Key difference:** 3Ds-Intersect always produces a tighter object; TheScuptor preserves more of the original shape from the first view and prunes it.

---

## Data Model

**`BinaryImage`** — internal wrapper:

```python
@dataclass
class BinaryImage:
    mask: np.ndarray   # bool (H, W), True = foreground pixel
    dpi: float
    axis: str          # 'front' | 'left' | 'head'
```

**`VoxelGrid3D`** — `np.ndarray[bool]` of shape `(H, W, D)`. `True` = occupied voxel.

**Input image contract:**

| Property | Requirement |
| --- | --- |
| Format | PNG, JPEG, BMP (Pillow-readable); RGB or grayscale |
| Content | Pre-segmented: ICH region should be dark (near-black) |
| Binarisation | Pixels with value < `threshold` (default 128) become `True` |
| Resolution | All three images must have the same pixel dimensions (H × W) |
| DPI | Caller-supplied; not read from EXIF |

---

## Error Handling

**Input validation** — `reconstruct()` raises `ValueError` for:
- Image cannot be loaded or decoded
- Image dimensions do not match across the three views
- `dpi` is zero or negative
- `threshold` outside 0–255
- `algorithm` is not a valid `Algorithm` enum member

**Algorithm edge cases:**
- **Empty result:** Returns `volume_cm3 = 0.0` and an all-False `voxels` array; logs a warning.
- **All-black input:** Fully-occupied slice; maximum-extent estimate.
- **All-white input:** No foreground pixels; volume = 0.0 with a warning.

**Logging:** `logging.getLogger('ichvol')` with no default handler (library convention).

---

## Testing Strategy

**Unit tests** (`tests/unit/`):
- `test_io.py` — load PIL images, NumPy arrays, file paths; binarisation thresholds
- `test_transform.py` — `image_to_points` returns correct (u,v) coordinates
- `test_extrude.py` — extruded volume has correct shape; all slices equal the input mask
- `test_intersect.py` — intersection of known voxel grids produces expected result
- `test_sculpt.py` — sculpting reduces volume; correct voxels retained
- `test_volume.py` — `voxels_to_cm3` formula matches manual calculation

**Integration / benchmark tests** (`tests/benchmark/`):
- Synthetic PNG projections of a pyramid, sphere, cylinder, cone, and octahedron
- Both algorithms run against each shape; computed volume compared to theoretical
- Assertion: `abs(computed - theoretical) <= 0.1 * theoretical` (10% tolerance)
- Marked `@pytest.mark.benchmark`; excluded from fast unit-test run

**Coverage gate:** minimum 90% line coverage enforced in CI.

---

## CI/CD Pipeline

Three GitHub Actions workflows in `.github/workflows/`:

### `ci.yml` — runs on every push and PR

```yaml
jobs:
  test:
    strategy:
      matrix:
        python-version: ['3.9', '3.10', '3.11', '3.12']
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
      - run: pip install hatch
      - run: hatch run test:unit
      - run: hatch run test:coverage
      - uses: codecov/codecov-action@v4
  lint:
    steps:
      - run: hatch run lint:check   # ruff + black --check + mypy
```

### `publish-testpypi.yml` — triggers on merge to `main`

```yaml
jobs:
  publish:
    permissions:
      id-token: write
    steps:
      - run: hatch run test:all
      - run: hatch build
      - uses: pypa/gh-action-pypi-publish@release/v1
        with:
          repository-url: https://test.pypi.org/legacy/
```

### `publish-pypi.yml` — triggers on version tag `v*.*.*`

```yaml
jobs:
  publish:
    permissions:
      id-token: write
    steps:
      - run: hatch run test:all
      - run: hatch build
      - uses: pypa/gh-action-pypi-publish@release/v1
```

**PyPI setup (one-time):** Register `ichvol` on PyPI and TestPyPI as a Trusted Publisher pointing to this GitHub repo and workflow filename. No API tokens needed.

---

## Open Questions

- [ ] **Package name:** `ichvol` vs `ich3d`, `hematovol`, or other?
- [ ] **Image dimension mismatch:** auto-pad/resize to common bounding box, or hard-fail?
- [ ] **DPI source:** should CLI support reading DPI from image EXIF metadata as a fallback?
- [ ] **Output format:** should `ReconstructionResult` include `.to_npy()` / `.to_ply()` export methods?
- [ ] **Minimum Python version:** 3.9 or 3.10+?
- [ ] **Repository:** `johnaoga/ichvol` or under an organization?

---

## Decisions Log

| Decision | Choice | Reason |
| --- | --- | --- |
| Language | Python 3.9+ | Dominant language in medical imaging research |
| Core dep: numerics | NumPy only (no SciPy) | Voxel boolean ops are native NumPy; minimal footprint |
| Core dep: images | Pillow | Lightweight; avoids pulling in OpenCV for simple binarisation |
| Packaging tool | Hatch | PEP 517/621 compliant; dynamic versioning from git tags built-in |
| PyPI publish | OIDC Trusted Publisher | No long-lived secrets; industry best practice since 2023 |
| Test framework | pytest | Better fixture model for synthetic image generation |
| Scope: DICOM excluded | Deferred | Requires `pydicom`; users can pre-convert |
| Scope: auto-segmentation excluded | Out of v1 | Paper assumes pre-segmented images |
| Algorithm: both implemented | Yes, both | Complementary; small implementation cost |
| CLI | Click | Testable via `CliRunner`; standard for scientific Python tools |

---

## Literature Connections & Recommended Citations

**3Ds-Intersect is Visual Hull.** The Visual Hull of an object, as introduced by Laurentini (1994), is the maximal 3D volume consistent with a set of silhouette projections under orthographic projection. 3Ds-Intersect computes exactly this under orthographic projection from three axis-aligned views: each silhouette is extruded along the missing axis and the three resulting volumes are intersected. The result is the tightest 3D shape consistent with all three observed silhouettes — which is precisely the Visual Hull.

**TheScuptor is sequential Visual Hull.** It applies the same silhouette constraint one view at a time (starting from the front view, then sculpting against left and head), producing a result equal to 3Ds-Intersect for convex shapes, and potentially different for concave ones depending on the choice of initial view.

**Recommended citations:**

| Citation | Why |
| --- | --- |
| Laurentini, A. (1994). "The visual hull concept for silhouette-based image understanding." *IEEE TPAMI*, 16(2), 150–162. | Foundational Visual Hull paper; cite to place 3Ds-Intersect in its theoretical lineage. |
| Baumgart, B.G. (1974). "Geometric Modeling for Computer Vision." Stanford AI Lab, AIM-249. | Early volumetric intersection / silhouette carving, precursor to Visual Hull. |
| Cheung, G.K.M., Baker, S., Kanade, T. (2003). "Visual Hull Alignment and Refinement across Time." *CVPR 2003*. | Multi-view generalisation of Visual Hull. |
| Batenburg, K.J. & Sijbers, J. (2007). "Generic iterative subset algorithms for discrete tomography." *Discrete Applied Mathematics*, 157(3), 438–451. | Closest prior work at the intersection of CP and voxel reconstruction. |
| Herman, G.T. & Kuba, A. (Eds., 1999). *Discrete Tomography: Foundations, Algorithms and Applications.* Birkhäuser. | Standard reference for discrete tomographic reconstruction. |
| Kolev, K. et al. (2009). "Continuous Global Optimization in Multiview 3D Reconstruction." *IJCV*, 84(1), 80–96. | Variational relaxation of silhouette-carving; useful contrast with the discrete-voxel approach here. |

**Contextual note on the 3-view constraint:** The choice of exactly three orthogonal views is a hardware constraint: standard medical scanners in low-resource settings (the target context, Benin) produce three canonical projections. Algorithmically, both algorithms generalise to N arbitrary views — see the N-view Extensibility section below.

---

## N-view Extensibility (Planned for v2)

**Design rationale.** The v1 API accepts three named parameters (`front`, `left`, `head`) reflecting the standard medical imaging axes. The underlying algorithms are not limited to three views: 3Ds-Intersect is a logical AND over any number of extruded projections, and TheScuptor's sculpt passes can be applied to any ordered sequence of views.

**`View` dataclass (v2 internal representation):**

```python
@dataclass
class View:
    image: BinaryImage          # already binarised input
    axis: np.ndarray            # unit vector, shape (3,) — projection direction
```

**Updated `reconstruct()` signature (v2):**

```python
def reconstruct(
    views: list[View],
    dpi: float,
    algorithm: Algorithm = Algorithm.INTERSECT,
) -> ReconstructionResult: ...
```

**v1 backward-compatible wrapper:**

```python
def reconstruct(
    front: ImageLike,
    left: ImageLike,
    head: ImageLike,
    dpi: float,
    algorithm: Algorithm = Algorithm.INTERSECT,
    threshold: int = 128,
) -> ReconstructionResult:
    views = [
        View(load_image(front, dpi, threshold), axis=np.array([1, 0, 0])),
        View(load_image(left,  dpi, threshold), axis=np.array([0, 1, 0])),
        View(load_image(head,  dpi, threshold), axis=np.array([0, 0, 1])),
    ]
    return _reconstruct_views(views, dpi, algorithm)
```

**Extrusion for arbitrary axes.** For an axis-aligned view, extrusion collapses to a NumPy broadcast along the corresponding dimension. For an arbitrary unit vector `axis`, voxel `(x,y,z)` is included iff its projection onto the image plane falls within the foreground — computed via `np.einsum` or `scipy.ndimage.map_coordinates` in O(H×W×D).

**Scope:** N-view generalisation is deferred to v2. The `View` dataclass is introduced here to signal the intended extension point.

---

## Research Directions: Constraint Programming & Visual Hull

The reconstruction problem has a natural CP formulation that opens several research questions beyond the scope of v1 but worth documenting for future work.

**CSP formulation.** Let `V[x,y,z] ∈ {0, 1}` be a binary variable for each voxel in the bounding box (1 = occupied). Each input view contributes two kinds of constraints:

- **Background constraints (hard, unary):** for every pixel `(u,v)` that is white (background) in view k, every voxel projecting to `(u,v)` must be 0. Both v1 algorithms satisfy these by construction.
- **Foreground constraints (soft, disjunctive):** for every pixel `(u,v)` that is black (foreground) in view k, at least one voxel on that projection line must be 1: `∑{(x,y,z) projecting to (u,v)} V[x,y,z] ≥ 1`. These are *not* enforced by v1 algorithms.

**Visual Hull = maximum CP solution.** The Visual Hull (what 3Ds-Intersect computes) satisfies all background constraints but ignores foreground constraints. It is the maximum-cardinality feasible assignment — the largest set of voxels consistent with the silhouettes. This maximum solution is unique.

**Minimum-volume solution.** The minimum-cardinality assignment satisfying *all* constraints (background + foreground) is a Pseudo-Boolean optimisation: `min ∑ V[x,y,z]` subject to both constraint types. For large voxel grids (e.g., 512³) it may be tractable via CP solvers (OR-Tools, Choco) with strong propagators.

**Proposed global constraint: `ProjectionConsistency(grid, image, axis)`.** A new global constraint encapsulating both background and foreground reasoning for one view, with an O(H×W×D) propagator:

1. Set to 0 every voxel projecting to a background pixel.
2. For each foreground pixel whose projection line contains exactly one unfixed voxel, set that voxel to 1 (forced assignment).
3. Detect failure if any foreground pixel has an all-zero projection line.

This achieves arc-consistency in O(H×W×D) per revision — the same complexity as the v1 NumPy intersection, but encodes strictly more information.

**Open research questions:**

| # | Question |
| --- | --- |
| 1 | **Arc-consistency strength.** Does `ProjectionConsistency` achieve full arc-consistency in one pass, or do multiple views require iterative propagation? |
| 2 | **Gap between Visual Hull and minimum-volume.** For what classes of shapes does the minimum-volume CP solution differ meaningfully from the Visual Hull? Quantify the gap on the geometric-solid benchmark. |
| 3 | **Benefit from N views.** How fast does the minimum-volume solution converge to the true object as views increase? Does CP propagation reduce the view count needed vs. pure-intersection Visual Hull? |
| 4 | **New constraint types.** Can smoothness, convexity, or medical priors (max ICH volume) be expressed as CP constraints, and do they improve accuracy? |
| 5 | **Discrete Tomography connection.** Can iterative CP algorithms from 2D discrete tomography (network-flow relaxations, iterative projection) lift to 3D silhouette reconstruction? |

---

*Living doc: https://claude.ai/artifact/1H6YAZdgZsTPuHuU5Xdqqk*