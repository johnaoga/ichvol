# CLAUDE.md — ichvol

> AI context for the `ichvol` Python package.  
> Read this before touching any file in this repo.

---

## What this project is

`ichvol` implements two 3D-reconstruction algorithms from the paper  
**"New Algorithms for Three-Dimensional Reconstruction and Volume Evaluation of Intracranial Hematomas from Two-Dimensional Brain Scans"** (Aoga & Hounkponou, 2024).

Given three orthogonal 2D binary images of an intracranial hematoma (frontal, coronal, axial), both algorithms compute a 3D voxel model and return the volume in cm³.

**Algorithms:**
- `Algorithm.INTERSECT` → *3Ds-Intersect*: transform → extrude all 3 views → logical AND → volume
- `Algorithm.SCUPTOR`   → *TheScuptor*: transform → extrude front view only → sculpt against left → sculpt against head → volume

**Visual Hull connection (critical context):**  
3Ds-Intersect is exactly the Visual Hull (Laurentini 1994) under orthographic projection from 3 axis-aligned views.  
TheScuptor is sequential Visual Hull — same result for convex shapes; may differ for concave.

---

## Directory layout

```
ichvol/
├── CLAUDE.md              ← you are here
├── README.md
├── pyproject.toml         ← Hatch build, metadata, scripts, tool config
├── src/
│   └── ichvol/
│       ├── __init__.py    ← public re-exports: reconstruct, Algorithm, ReconstructionResult
│       ├── io.py          ← load_image() → BinaryImage; accepts str/Path/PIL/ndarray
│       ├── transform.py   ← image_to_points() → (N,2) int ndarray of [row,col]
│       ├── extrude.py     ← extrude(mask, axis, depth) → bool (H,W,D)
│       ├── algorithms.py  ← intersect() and sculpt() → bool (H,W,D)
│       ├── volume.py      ← voxels_to_cm3(grid, dpi) → float
│       ├── api.py         ← reconstruct() assembles all stages → ReconstructionResult
│       └── cli.py         ← Click CLI: `ichvol reconstruct ...`
└── tests/
    ├── conftest.py        ← shared fixtures: tiny synthetic images, known grids
    ├── unit/
    │   ├── test_io.py
    │   ├── test_transform.py
    │   ├── test_extrude.py
    │   ├── test_intersect.py
    │   ├── test_sculpt.py
    │   ├── test_volume.py
    │   ├── test_api.py
    │   └── test_cli.py
    └── benchmark/
        ├── conftest.py    ← geometric solid fixtures (cylinder, sphere, cube, pyramid, cone)
        └── test_benchmark.py  ← 10% volume-accuracy gate; @pytest.mark.benchmark
```

---

## Public API (implement exactly this)

```python
# ichvol/__init__.py re-exports:
from ichvol.api import reconstruct
from ichvol._types import Algorithm, ReconstructionResult, BinaryImage
```

```python
class Algorithm(str, Enum):
    INTERSECT = "intersect"   # 3Ds-Intersect = Visual Hull
    SCUPTOR   = "scuptor"     # TheScuptor = sequential Visual Hull

@dataclass
class ReconstructionResult:
    volume_cm3:   float        # cm³, from voxel_count / (dpi/2.54)^3
    voxels:       np.ndarray   # bool (H, W, D), True = occupied voxel
    voxel_count:  int          # raw count
    algorithm:    Algorithm
    dpi:          float

ImageLike = Union[str, Path, PIL.Image.Image, np.ndarray]

def reconstruct(
    front:     ImageLike,
    left:      ImageLike,
    head:      ImageLike,
    dpi:       float,
    algorithm: Algorithm = Algorithm.INTERSECT,
    threshold: int       = 128,
) -> ReconstructionResult: ...
```

---

## Module responsibilities (one sentence each)

| Module | Does exactly one thing |
|--------|------------------------|
| `io.py` | Accept any `ImageLike`, return a normalised `BinaryImage` (bool mask + metadata). |
| `transform.py` | Extract foreground pixel coordinates from a `BinaryImage` mask as a `(N,2)` integer array. |
| `extrude.py` | Broadcast a 2D mask along the missing spatial axis to fill a 3D boolean grid. |
| `algorithms.py` | Combine three extruded grids via AND (intersect) or sequential sculpting (scuptor). |
| `volume.py` | Convert a voxel count to cm³ using `count / (dpi/2.54)^3`. |
| `api.py` | Orchestrate io → transform (unused directly) → extrude → algorithm → volume; return dataclass. |
| `cli.py` | Parse `--front`, `--left`, `--head`, `--dpi`, `--algo`, `--threshold`; call `reconstruct()`; print result. |

---

## Volume formula (critical — do not change)

```
volume_cm3 = voxel_count / (dpi / 2.54) ** 3
```

`dpi / 2.54` converts dots-per-inch to dots-per-centimetre.  
Cubing gives voxels-per-cm³.  
Dividing gives cm³.

The paper uses this formula. `test_volume.py` verifies it exactly.

---

## Algorithm detail: 3Ds-Intersect

```
1. load front (H×W bool), left (H×W bool), head (H×W bool)
2. front_grid = extrude(front_mask, axis=0, depth=W)   # shape (W, H, W)
   left_grid  = extrude(left_mask,  axis=1, depth=W)   # shape (H, W, W)
   head_grid  = extrude(head_mask,  axis=2, depth=H)   # shape (H, W, H)
   NOTE: all three grids must end up the same shape (H, W, D).
         Choose D = image width (pixels are square).
3. result = front_grid & left_grid & head_grid
4. volume_cm3 = result.sum() / (dpi/2.54)**3
```

## Algorithm detail: TheScuptor

```
1. Start: blob = extrude(front_mask, axis=0, depth=D)
2. Sculpt vs left:
   For each voxel (x,y,z), project onto left (x,z) plane → pixel (x,z).
   If left_mask[x, z] is False (background), set blob[x,y,z] = False.
   Equivalent one-liner: blob &= left_mask[:, np.newaxis, :]  (check axis mapping)
3. Sculpt vs head:
   Project onto head (x,y) plane → pixel (x,y).
   blob &= head_mask[:, :, np.newaxis]  (check axis mapping)
4. volume_cm3 = blob.sum() / (dpi/2.54)**3
```

**Axis mapping convention** (establish once in `extrude.py` and never change):

```
axis 0 (x) = row    in front image  (y,z plane)
axis 1 (y) = column in left image   (x,z plane)
axis 2 (z) = depth  in head image   (x,y plane)
grid shape = (H, W, D)
```

---

## Error handling rules

`reconstruct()` raises `ValueError` for:
- `dpi <= 0`
- `threshold` not in 0–255
- image dimensions mismatch across the three views
- image cannot be loaded

Empty result (all-False after algorithm): return `volume_cm3=0.0`, log a WARNING via `logging.getLogger('ichvol')`.  
Never raise on empty result — it is a valid (zero-volume) answer.

---

## Test conventions

- All tests use `pytest`; fixtures are in `tests/conftest.py` and `tests/benchmark/conftest.py`.
- Synthetic images are created with `PIL.Image.new` or NumPy — no disk files in `tests/unit/`.
- Benchmark tests use `@pytest.mark.benchmark` and are excluded from the fast run:  
  `hatch run test:unit` → unit only; `hatch run test:all` → unit + benchmark.
- Coverage gate: 90% line coverage, enforced by `hatch run test:coverage`.
- Use `pytest.approx` for all float comparisons.
- CLI tests use `click.testing.CliRunner` — no subprocess calls.

---

## Running locally

```bash
pip install hatch
hatch run test:unit        # fast unit tests only
hatch run test:coverage    # unit + coverage gate (90%)
hatch run test:all         # unit + benchmark
hatch run lint:check       # ruff + black --check + mypy
ichvol reconstruct --front f.png --left l.png --head h.png --dpi 96 --algo intersect
```

---

## Implementation order (suggested)

1. `_types.py` — dataclasses and enums (no deps)
2. `volume.py` — one formula (test first)
3. `io.py` — image loading (depends on Pillow)
4. `extrude.py` — NumPy broadcasting (depends on numpy)
5. `algorithms.py` — depends on extrude
6. `api.py` — wires everything together
7. `cli.py` — depends on api
8. `__init__.py` — re-export public symbols

---

## Do not

- Do not add `scipy` or `cv2` as a dependency — NumPy + Pillow only for v1.
- Do not read DPI from EXIF — always require the caller to pass it.
- Do not store state between `reconstruct()` calls — every call is stateless.
- Do not change the volume formula — it comes from the paper.
- Do not rename `Algorithm.INTERSECT` or `Algorithm.SCUPTOR` — the CLI and tests depend on these strings.
