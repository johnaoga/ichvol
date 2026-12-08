# Algorithms

## Coordinate convention

The voxel grid is indexed `grid[x, y, z]`. Each input view is the orthographic
projection of the object along one axis:

| View | Image indices | Projection | Extruded along |
| --- | --- | --- | --- |
| `front` | `[y, z]` | `grid.any(axis=0)` | x (axis 0) |
| `left` | `[x, z]` | `grid.any(axis=1)` | y (axis 1) |
| `head` | `[x, y]` | `grid.any(axis=2)` | z (axis 2) |

Because each spatial axis appears in two views, non-square images
(`H ≠ W`) are padded with background on the bottom/right to a common
`S × S` canvas (`S = max(H, W)`); the result grid is `S × S × S`.
Padding never changes the volume.

## 3Ds-Intersect (`Algorithm.INTERSECT`)

1. **Transform** — binarise each image into a foreground mask.
2. **Extrude** — broadcast each mask along its missing axis.
3. **Intersect** — logical AND of the three extruded volumes.
4. **Volume** — `voxel_count / (dpi / 2.54) ** 3`.

This is exactly the **Visual Hull** (Laurentini, 1994) of the three
silhouettes under orthographic projection: the largest voxel set consistent
with all three views.

## TheScuptor (`Algorithm.SCUPTOR`)

1. **Transform** — as above.
2. **Extrude** only the front view into an initial blob.
3. **Sculpt** against the left view: remove voxels whose `(x, z)` projection is background.
4. **Sculpt** against the head view: remove voxels whose `(x, y)` projection is background.
5. **Volume** — same formula.

!!! note "Relationship between the two algorithms"
    Each sculpt pass removes exactly the voxels that project to background in
    that view, and these removals commute. TheScuptor therefore returns the
    *same voxel grid* as 3Ds-Intersect for any input — convex or not. The
    benchmark suite asserts this voxel-for-voxel. The algorithms differ in how
    the computation is organised (one blob carved in place vs. three
    independent extrusions), not in the result.

## Accuracy: what three silhouettes can and cannot recover

The Visual Hull always **contains** the true object, so the estimate is an
upper bound. It is exact when the object's cross-sections are fully
determined by its three silhouettes, and over-estimates otherwise.
Measured on 64³ voxel solids (`tests/benchmark/`):

| Solid | Hull / true volume | Error | Continuum value |
| --- | --- | --- | --- |
| Cube | 1.000 | 0 % | 1 |
| Cylinder (axis ∥ z) | 1.000 | 0 % | 1 |
| Square pyramid | 1.000 | 0 % | 1 |
| Sphere | 1.116 | +11.6 % | 8(2−√2)/(4π/3) ≈ 1.119 (Steinmetz tricylinder) |
| Cone (axis ∥ z) | 1.297 | +29.7 % | — (hull cross-sections are squares) |
| Octahedron | 1.495 | +49.5 % | 2 / (4/3) = 1.5 |

Rounded, revolving solids are the least accurate, which is consistent with
the paper's observation about spheres.

## Related work

- Laurentini, A. (1994). The visual hull concept for silhouette-based image understanding. *IEEE TPAMI* 16(2).
- Baumgart, B. G. (1974). *Geometric Modeling for Computer Vision.* Stanford AIM-249.
- Herman, G. T. & Kuba, A. (Eds., 1999). *Discrete Tomography.* Birkhäuser.
