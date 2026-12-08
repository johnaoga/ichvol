"""Benchmark tests: volume accuracy against geometric ground truth.

Both algorithms are run against five synthetic solids (cube, cylinder, sphere,
pyramid, cone).  For each, the computed volume must be within 10% of the
theoretical ground-truth volume derived from the voxel model itself.

Run with: ``hatch run test:all``
Skip with: ``hatch run test:unit``  (benchmark tests are excluded)

Tolerance: |computed - theoretical| / theoretical ≤ 0.10 (10%).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ichvol._types import Algorithm
from ichvol.api import reconstruct

from .conftest import BENCH_DPI, SolidFixture

TOLERANCE = 0.10  # 10% relative error tolerance

# 3Ds-Intersect / TheScuptor compute the Visual Hull of three axis-aligned
# silhouettes, which always *contains* the true object.  For shapes that are
# not "silhouette-exact" from these three directions, the over-estimate is a
# property of the method, not an implementation bug:
#   sphere      → Steinmetz tricylinder, 8(2-√2)r³ vs (4/3)πr³  ≈ +11.9%
#   cone        → hull cross-sections are squares, not disks     ≈ +27..30%
#   octahedron  → 2r³ vs (4/3)r³                                 = +50%
# These cases are strict xfails: if they ever start passing, CI will flag it.
VISUAL_HULL_LIMIT = pytest.mark.xfail(
    strict=True,
    reason="Visual Hull of 3 orthogonal silhouettes over-estimates this solid by >10%",
)


def _assert_within_tolerance(
    computed: float,
    theoretical: float,
    label: str,
    algorithm: Algorithm,
) -> None:
    if theoretical == 0.0:
        pytest.skip(f"Theoretical volume is zero for {label} — skipping.")
    rel_error = abs(computed - theoretical) / theoretical
    assert rel_error <= TOLERANCE, (
        f"{label} [{algorithm.value}]: "
        f"computed={computed:.4f} cm³, "
        f"theoretical={theoretical:.4f} cm³, "
        f"rel_error={rel_error:.2%} > {TOLERANCE:.0%}"
    )


# ---------------------------------------------------------------------------
# 3Ds-Intersect benchmark
# ---------------------------------------------------------------------------


@pytest.mark.benchmark
class TestIntersectAccuracy:
    """3Ds-Intersect: volume within 10% of ground truth."""

    def test_cube_intersect(self, solid_cube: SolidFixture) -> None:
        front, left, head, theoretical = solid_cube
        result = reconstruct(front, left, head, dpi=BENCH_DPI, algorithm=Algorithm.INTERSECT)
        _assert_within_tolerance(result.volume_cm3, theoretical, "cube", Algorithm.INTERSECT)

    def test_cylinder_intersect(self, solid_cylinder: SolidFixture) -> None:
        front, left, head, theoretical = solid_cylinder
        result = reconstruct(front, left, head, dpi=BENCH_DPI, algorithm=Algorithm.INTERSECT)
        _assert_within_tolerance(result.volume_cm3, theoretical, "cylinder", Algorithm.INTERSECT)

    @VISUAL_HULL_LIMIT
    def test_sphere_intersect(self, solid_sphere: SolidFixture) -> None:
        front, left, head, theoretical = solid_sphere
        result = reconstruct(front, left, head, dpi=BENCH_DPI, algorithm=Algorithm.INTERSECT)
        _assert_within_tolerance(result.volume_cm3, theoretical, "sphere", Algorithm.INTERSECT)

    def test_pyramid_intersect(self, solid_pyramid: SolidFixture) -> None:
        front, left, head, theoretical = solid_pyramid
        result = reconstruct(front, left, head, dpi=BENCH_DPI, algorithm=Algorithm.INTERSECT)
        _assert_within_tolerance(result.volume_cm3, theoretical, "pyramid", Algorithm.INTERSECT)

    @VISUAL_HULL_LIMIT
    def test_cone_intersect(self, solid_cone: SolidFixture) -> None:
        front, left, head, theoretical = solid_cone
        result = reconstruct(front, left, head, dpi=BENCH_DPI, algorithm=Algorithm.INTERSECT)
        _assert_within_tolerance(result.volume_cm3, theoretical, "cone", Algorithm.INTERSECT)

    @VISUAL_HULL_LIMIT
    def test_octahedron_intersect(self, solid_octahedron: SolidFixture) -> None:
        front, left, head, theoretical = solid_octahedron
        result = reconstruct(front, left, head, dpi=BENCH_DPI, algorithm=Algorithm.INTERSECT)
        _assert_within_tolerance(result.volume_cm3, theoretical, "octahedron", Algorithm.INTERSECT)


# ---------------------------------------------------------------------------
# TheScuptor benchmark
# ---------------------------------------------------------------------------


@pytest.mark.benchmark
class TestSculptAccuracy:
    """TheScuptor: volume within 10% of ground truth."""

    def test_cube_scuptor(self, solid_cube: SolidFixture) -> None:
        front, left, head, theoretical = solid_cube
        result = reconstruct(front, left, head, dpi=BENCH_DPI, algorithm=Algorithm.SCUPTOR)
        _assert_within_tolerance(result.volume_cm3, theoretical, "cube", Algorithm.SCUPTOR)

    def test_cylinder_scuptor(self, solid_cylinder: SolidFixture) -> None:
        front, left, head, theoretical = solid_cylinder
        result = reconstruct(front, left, head, dpi=BENCH_DPI, algorithm=Algorithm.SCUPTOR)
        _assert_within_tolerance(result.volume_cm3, theoretical, "cylinder", Algorithm.SCUPTOR)

    @VISUAL_HULL_LIMIT
    def test_sphere_scuptor(self, solid_sphere: SolidFixture) -> None:
        front, left, head, theoretical = solid_sphere
        result = reconstruct(front, left, head, dpi=BENCH_DPI, algorithm=Algorithm.SCUPTOR)
        _assert_within_tolerance(result.volume_cm3, theoretical, "sphere", Algorithm.SCUPTOR)

    def test_pyramid_scuptor(self, solid_pyramid: SolidFixture) -> None:
        front, left, head, theoretical = solid_pyramid
        result = reconstruct(front, left, head, dpi=BENCH_DPI, algorithm=Algorithm.SCUPTOR)
        _assert_within_tolerance(result.volume_cm3, theoretical, "pyramid", Algorithm.SCUPTOR)

    @VISUAL_HULL_LIMIT
    def test_cone_scuptor(self, solid_cone: SolidFixture) -> None:
        front, left, head, theoretical = solid_cone
        result = reconstruct(front, left, head, dpi=BENCH_DPI, algorithm=Algorithm.SCUPTOR)
        _assert_within_tolerance(result.volume_cm3, theoretical, "cone", Algorithm.SCUPTOR)

    @VISUAL_HULL_LIMIT
    def test_octahedron_scuptor(self, solid_octahedron: SolidFixture) -> None:
        front, left, head, theoretical = solid_octahedron
        result = reconstruct(front, left, head, dpi=BENCH_DPI, algorithm=Algorithm.SCUPTOR)
        _assert_within_tolerance(result.volume_cm3, theoretical, "octahedron", Algorithm.SCUPTOR)


# ---------------------------------------------------------------------------
# Comparative: intersect ≤ scuptor for symmetric shapes
# ---------------------------------------------------------------------------


@pytest.mark.benchmark
class TestAlgorithmComparison:
    """For symmetric shapes, 3Ds-Intersect and TheScuptor produce equal volumes."""

    def test_cube_algorithms_agree(self, solid_cube: SolidFixture) -> None:
        front, left, head, _ = solid_cube
        r_i = reconstruct(front, left, head, dpi=BENCH_DPI, algorithm=Algorithm.INTERSECT)
        r_s = reconstruct(front, left, head, dpi=BENCH_DPI, algorithm=Algorithm.SCUPTOR)
        # Both must be within 1% of each other on a symmetric shape
        if r_i.volume_cm3 > 0:
            rel = abs(r_i.volume_cm3 - r_s.volume_cm3) / r_i.volume_cm3
            assert rel <= 0.01, (
                f"Cube: intersect={r_i.volume_cm3:.4f}, scuptor={r_s.volume_cm3:.4f}, "
                f"rel_diff={rel:.2%}"
            )

    def test_sphere_algorithms_within_tolerance(self, solid_sphere: SolidFixture) -> None:
        front, left, head, _ = solid_sphere
        r_i = reconstruct(front, left, head, dpi=BENCH_DPI, algorithm=Algorithm.INTERSECT)
        r_s = reconstruct(front, left, head, dpi=BENCH_DPI, algorithm=Algorithm.SCUPTOR)
        # For a sphere, both should land within 10% of each other
        if r_i.volume_cm3 > 0:
            rel = abs(r_i.volume_cm3 - r_s.volume_cm3) / r_i.volume_cm3
            assert rel <= 0.10


# ---------------------------------------------------------------------------
# Visual Hull theory: what the algorithms *should* produce
# ---------------------------------------------------------------------------

# Continuum ratio  hull_volume / true_volume  for the solids where it is known.
_ANALYTIC_HULL_RATIO = {
    "cube": 1.0,
    "cylinder": 1.0,
    "pyramid": 1.0,
    "sphere": 8 * (2 - math.sqrt(2)) / (4 / 3 * math.pi),  # ≈ 1.1190
    "octahedron": 2 / (4 / 3),  # = 1.5
}


def _hull(grid: np.ndarray, algorithm: Algorithm) -> np.ndarray:
    views = [np.where(grid.any(axis=k), 0, 255).astype(np.uint8) for k in range(3)]
    return reconstruct(*views, dpi=BENCH_DPI, algorithm=algorithm).voxels


@pytest.mark.benchmark
@pytest.mark.parametrize("algorithm", list(Algorithm))
class TestVisualHullTheory:
    """Both algorithms compute the Visual Hull: a superset of the true object."""

    @pytest.mark.parametrize(
        "name", ["cube", "cylinder", "sphere", "pyramid", "cone", "octahedron"]
    )
    def test_hull_contains_object(
        self, solid_grids: dict[str, np.ndarray], name: str, algorithm: Algorithm
    ) -> None:
        grid = solid_grids[name]
        hull = _hull(grid, algorithm)
        assert hull.shape == grid.shape
        assert not (grid & ~hull).any(), f"{name}: a true voxel was carved away"

    @pytest.mark.parametrize("name", sorted(_ANALYTIC_HULL_RATIO))
    def test_hull_ratio_matches_theory(
        self, solid_grids: dict[str, np.ndarray], name: str, algorithm: Algorithm
    ) -> None:
        grid = solid_grids[name]
        ratio = _hull(grid, algorithm).sum() / grid.sum()
        assert ratio == pytest.approx(_ANALYTIC_HULL_RATIO[name], rel=0.03)

    def test_algorithms_identical(
        self, solid_grids: dict[str, np.ndarray], algorithm: Algorithm
    ) -> None:
        """Sculpt passes commute with AND, so both algorithms give the same voxels."""
        for grid in solid_grids.values():
            np.testing.assert_array_equal(_hull(grid, algorithm), _hull(grid, Algorithm.INTERSECT))
