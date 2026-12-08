"""Edge-case tests for behaviour beyond the core contract tests.

Covers: input normalisation (RGB/alpha/16-bit/float arrays), non-square
images, point-cloud output, validation messages and CLI error reporting.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image as PILImage

import ichvol
from ichvol._types import Algorithm, BinaryImage
from ichvol.algorithms import intersect, sculpt
from ichvol.api import reconstruct
from ichvol.cli import main
from ichvol.extrude import extrude
from ichvol.io import load_image
from ichvol.transform import image_to_points

# ---------------------------------------------------------------------------
# io.load_image
# ---------------------------------------------------------------------------


class TestLoadImageInputs:
    def test_numpy_rgb_uint8(self) -> None:
        arr = np.full((4, 4, 3), 255, dtype=np.uint8)
        arr[1, 2] = 0
        mask = load_image(arr, dpi=96.0, axis="front").mask
        assert mask.sum() == 1 and mask[1, 2]

    def test_numpy_rgba_float_ignores_alpha(self) -> None:
        arr = np.zeros((3, 3, 4), dtype=float)  # black, fully transparent
        assert load_image(arr, dpi=96.0, axis="front").mask.all()

    def test_float_array_in_0_255_range(self) -> None:
        arr = np.array([[0.0, 200.0], [100.0, 255.0]])
        mask = load_image(arr, dpi=96.0, axis="front").mask
        np.testing.assert_array_equal(mask, [[True, False], [True, False]])

    def test_uint16_array_rescaled(self) -> None:
        arr = np.array([[0, 65535], [30000, 40000]], dtype=np.uint16)
        mask = load_image(arr, dpi=96.0, axis="front").mask
        np.testing.assert_array_equal(mask, [[True, False], [True, False]])

    def test_pil_16bit_image(self) -> None:
        img = PILImage.fromarray(np.array([[0, 60000]], dtype=np.int32), mode="I")
        mask = load_image(img, dpi=96.0, axis="front").mask
        assert mask.tolist() == [[True, False]]

    def test_pil_float_image(self) -> None:
        img = PILImage.fromarray(np.array([[0.0, 1.0]], dtype=np.float32), mode="F")
        assert load_image(img, dpi=96.0, axis="front").mask.tolist() == [[True, False]]

    def test_pil_32bit_out_of_range(self) -> None:
        img = PILImage.fromarray(np.array([[0, 70000]], dtype=np.int32), mode="I")
        with pytest.raises(ValueError, match="0-65535"):
            load_image(img, dpi=96.0, axis="front")

    def test_transparent_pixels_are_background(self) -> None:
        img = PILImage.new("RGBA", (2, 1), (0, 0, 0, 0))
        img.putpixel((1, 0), (0, 0, 0, 255))
        mask = load_image(img, dpi=96.0, axis="front").mask
        assert mask.tolist() == [[False, True]]

    def test_bilevel_image(self) -> None:
        img = PILImage.new("1", (3, 3), 0)
        assert load_image(img, dpi=96.0, axis="front").mask.all()

    def test_bool_mask_is_copied(self) -> None:
        arr = np.ones((2, 2), dtype=bool)
        mask = load_image(arr, dpi=96.0, axis="front").mask
        arr[0, 0] = False
        assert mask[0, 0]

    @pytest.mark.parametrize("suffix", [".png", ".jpg", ".bmp"])
    def test_file_formats(self, tmp_path: Path, suffix: str) -> None:
        path = tmp_path / f"img{suffix}"
        PILImage.new("RGB", (5, 4), (0, 0, 0)).save(path)
        mask = load_image(path, dpi=96.0, axis="head").mask
        assert mask.shape == (4, 5) and mask.all()


class TestLoadImageErrors:
    def test_corrupt_file(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.png"
        path.write_bytes(b"not an image")
        with pytest.raises(ValueError, match="decode"):
            load_image(path, dpi=96.0, axis="front")

    def test_missing_file_is_value_error(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="not found"):
            load_image(tmp_path / "missing.png", dpi=96.0, axis="front")

    def test_unsupported_type(self) -> None:
        with pytest.raises(ValueError, match="image must be"):
            load_image(123, dpi=96.0, axis="front")  # type: ignore[arg-type]

    def test_invalid_axis(self) -> None:
        with pytest.raises(ValueError, match="axis"):
            load_image(np.ones((2, 2), dtype=bool), dpi=96.0, axis="top")

    @pytest.mark.parametrize(
        ("arr", "match"),
        [
            (np.ones((2, 2, 2), dtype=np.uint8), "2D"),
            (np.ones((2,), dtype=bool), "2D"),
            (np.zeros((0, 3), dtype=np.uint8), "empty"),
            (np.zeros((0, 3), dtype=bool), "empty"),
            (np.array([[np.nan, 0.0]]), "NaN"),
            (np.array([[300]], dtype=np.int32), "0-255"),
            (np.array([[-1]], dtype=np.int8), "0-255"),
            (np.array([["a"]]), "dtype"),
        ],
    )
    def test_bad_arrays(self, arr: np.ndarray, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            load_image(arr, dpi=96.0, axis="front")

    @pytest.mark.parametrize("dpi", [float("nan"), float("inf"), "96", True])
    def test_bad_dpi_values(self, dpi: object) -> None:
        with pytest.raises(ValueError, match="dpi"):
            load_image(np.ones((2, 2), dtype=bool), dpi=dpi, axis="front")  # type: ignore[arg-type]

    @pytest.mark.parametrize("threshold", [12.5, True])
    def test_non_integer_threshold(self, threshold: object) -> None:
        with pytest.raises(ValueError, match="threshold"):
            load_image(np.ones((2, 2), dtype=bool), dpi=96.0, axis="front", threshold=threshold)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# transform / extrude / algorithms
# ---------------------------------------------------------------------------


def test_image_to_points_rejects_non_2d() -> None:
    bi = BinaryImage(mask=np.ones((2, 2, 2), dtype=bool), dpi=96.0, axis="front")
    with pytest.raises(ValueError, match="2D"):
        image_to_points(bi)


def test_extrude_rejects_non_2d() -> None:
    with pytest.raises(ValueError, match="2D"):
        extrude(np.ones((2, 2, 2), dtype=bool), axis=0, depth=2)


def test_algorithms_reject_non_2d() -> None:
    with pytest.raises(ValueError, match="2D"):
        intersect(np.ones(4, dtype=bool), np.ones(4, dtype=bool), np.ones(4, dtype=bool))


class TestAxisConvention:
    """Voxel (x, y, z) projects to front[y, z], left[x, z], head[x, y]."""

    @pytest.mark.parametrize("algo", [intersect, sculpt])
    def test_single_voxel_round_trip(self, algo: object) -> None:
        grid = np.zeros((5, 5, 5), dtype=bool)
        grid[1, 2, 3] = True
        result = algo(grid.any(axis=0), grid.any(axis=1), grid.any(axis=2))  # type: ignore[operator]
        np.testing.assert_array_equal(result, grid)

    def test_non_square_images_padded(self) -> None:
        grid = np.zeros((6, 6, 6), dtype=bool)
        grid[1:3, 0:2, 2:5] = True  # x<3, y<2 -> fits a (3, 5) canvas for every view
        front = grid.any(axis=0)[:3, :5]  # (y, z)
        left = grid.any(axis=1)[:3, :5]  # (x, z)
        head = grid.any(axis=2)[:3, :5]  # (x, y)
        for algo in (intersect, sculpt):
            out = algo(front, left, head)
            assert out.shape == (5, 5, 5)
            assert out.sum() == grid.sum()
            np.testing.assert_array_equal(out, grid[:5, :5, :5])


# ---------------------------------------------------------------------------
# api.reconstruct
# ---------------------------------------------------------------------------


class TestReconstructExtras:
    def test_points_cloud(self) -> None:
        grid = np.zeros((4, 4, 4), dtype=bool)
        grid[0, 1, 2] = True
        grid[3, 3, 3] = True
        views = [grid.any(axis=k) for k in range(3)]
        result = reconstruct(*views, dpi=96.0)
        assert result.points.shape == (result.voxel_count, 3)
        assert {tuple(p) for p in result.points} >= {(0, 1, 2), (3, 3, 3)}

    def test_algorithm_as_plain_string(self) -> None:
        img = np.ones((3, 3), dtype=bool)
        result = reconstruct(img, img, img, dpi=96.0, algorithm="scuptor")  # type: ignore[arg-type]
        assert result.algorithm is Algorithm.SCUPTOR

    def test_invalid_algorithm(self) -> None:
        img = np.ones((3, 3), dtype=bool)
        with pytest.raises(ValueError, match="algorithm"):
            reconstruct(img, img, img, dpi=96.0, algorithm="carve")  # type: ignore[arg-type]

    def test_empty_view_warns_with_view_name(self, caplog: pytest.LogCaptureFixture) -> None:
        full = np.ones((3, 3), dtype=bool)
        empty = np.zeros((3, 3), dtype=bool)
        with caplog.at_level(logging.WARNING, logger="ichvol"):
            result = reconstruct(full, full, empty, dpi=96.0)
        assert result.volume_cm3 == 0.0
        assert any("'head'" in r.getMessage() for r in caplog.records)

    def test_disjoint_views_give_empty_result(self) -> None:
        a = np.zeros((4, 4), dtype=bool)
        a[0, 0] = True
        b = np.zeros((4, 4), dtype=bool)
        b[3, 3] = True
        result = reconstruct(a, b, a, dpi=96.0)
        assert result.voxel_count == 0 and result.volume_cm3 == 0.0

    def test_mixed_input_types(self, tmp_path: Path) -> None:
        path = tmp_path / "head.png"
        PILImage.new("L", (4, 4), 0).save(path)
        result = reconstruct(
            PILImage.new("L", (4, 4), 0), np.zeros((4, 4), dtype=np.uint8), str(path), dpi=96.0
        )
        assert result.voxel_count == 64

    def test_public_exports(self) -> None:
        assert ichvol.reconstruct is reconstruct
        assert isinstance(ichvol.__version__, str)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestCliExtras:
    def _png(self, tmp_path: Path, name: str, size: int = 4, color: int = 0) -> str:
        path = tmp_path / name
        PILImage.new("L", (size, size), color).save(path)
        return str(path)

    def test_output_format(self, tmp_path: Path) -> None:
        f = self._png(tmp_path, "f.png")
        result = CliRunner().invoke(
            main, ["reconstruct", "--front", f, "--left", f, "--head", f, "--dpi", "2.54"]
        )
        assert result.exit_code == 0
        assert result.output.strip() == "volume: 64.00 cm3  |  voxels: 64"

    def test_dimension_mismatch_reports_error(self, tmp_path: Path) -> None:
        small = self._png(tmp_path, "s.png", size=4)
        big = self._png(tmp_path, "b.png", size=8)
        result = CliRunner().invoke(
            main, ["reconstruct", "--front", small, "--left", big, "--head", small, "--dpi", "96"]
        )
        assert result.exit_code == 1
        assert "same pixel dimensions" in result.output

    def test_missing_file_reports_error(self, tmp_path: Path) -> None:
        f = self._png(tmp_path, "f.png")
        missing = str(tmp_path / "nope.png")
        result = CliRunner().invoke(
            main, ["reconstruct", "--front", missing, "--left", f, "--head", f, "--dpi", "96"]
        )
        assert result.exit_code == 1
        assert "not found" in result.output

    def test_non_positive_dpi_rejected(self, tmp_path: Path) -> None:
        f = self._png(tmp_path, "f.png")
        result = CliRunner().invoke(
            main, ["reconstruct", "--front", f, "--left", f, "--head", f, "--dpi", "0"]
        )
        assert result.exit_code == 2

    def test_algo_case_insensitive(self, tmp_path: Path) -> None:
        f = self._png(tmp_path, "f.png")
        result = CliRunner().invoke(
            main,
            [
                "reconstruct",
                "--front",
                f,
                "--left",
                f,
                "--head",
                f,
                "--dpi",
                "96",
                "--algo",
                "SCUPTOR",
            ],
        )
        assert result.exit_code == 0

    def test_version(self) -> None:
        result = CliRunner().invoke(main, ["--version"])
        assert result.exit_code == 0
        assert ichvol.__version__ in result.output
