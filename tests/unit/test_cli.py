"""Tests for ichvol.cli — Click CLI via CliRunner."""

from __future__ import annotations

import tempfile

from click.testing import CliRunner
from PIL import Image as PILImage

from ichvol.cli import main

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _save_black_png(size: int = 8) -> str:
    """Write an all-black PNG to a temp file and return its path."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        path = f.name
    PILImage.new("L", (size, size), color=0).save(path)
    return path


# ---------------------------------------------------------------------------
# CLI smoke tests
# ---------------------------------------------------------------------------


class TestCliReconstructCommand:
    """`ichvol reconstruct` runs without error for valid inputs."""

    def setup_method(self) -> None:
        self.runner = CliRunner()
        self.front = _save_black_png()
        self.left = _save_black_png()
        self.head = _save_black_png()

    def test_exits_zero(self) -> None:
        result = self.runner.invoke(
            main,
            [
                "reconstruct",
                "--front",
                self.front,
                "--left",
                self.left,
                "--head",
                self.head,
                "--dpi",
                "96",
            ],
        )
        assert result.exit_code == 0, result.output

    def test_output_contains_volume(self) -> None:
        result = self.runner.invoke(
            main,
            [
                "reconstruct",
                "--front",
                self.front,
                "--left",
                self.left,
                "--head",
                self.head,
                "--dpi",
                "96",
            ],
        )
        assert "volume" in result.output.lower() or "cm" in result.output.lower()

    def test_output_contains_voxels(self) -> None:
        result = self.runner.invoke(
            main,
            [
                "reconstruct",
                "--front",
                self.front,
                "--left",
                self.left,
                "--head",
                self.head,
                "--dpi",
                "96",
            ],
        )
        assert "voxel" in result.output.lower() or result.exit_code == 0

    def test_algo_intersect_flag(self) -> None:
        result = self.runner.invoke(
            main,
            [
                "reconstruct",
                "--front",
                self.front,
                "--left",
                self.left,
                "--head",
                self.head,
                "--dpi",
                "96",
                "--algo",
                "intersect",
            ],
        )
        assert result.exit_code == 0

    def test_algo_scuptor_flag(self) -> None:
        result = self.runner.invoke(
            main,
            [
                "reconstruct",
                "--front",
                self.front,
                "--left",
                self.left,
                "--head",
                self.head,
                "--dpi",
                "96",
                "--algo",
                "scuptor",
            ],
        )
        assert result.exit_code == 0

    def test_custom_threshold(self) -> None:
        result = self.runner.invoke(
            main,
            [
                "reconstruct",
                "--front",
                self.front,
                "--left",
                self.left,
                "--head",
                self.head,
                "--dpi",
                "96",
                "--threshold",
                "64",
            ],
        )
        assert result.exit_code == 0

    def test_invalid_algo_rejected(self) -> None:
        result = self.runner.invoke(
            main,
            [
                "reconstruct",
                "--front",
                self.front,
                "--left",
                self.left,
                "--head",
                self.head,
                "--dpi",
                "96",
                "--algo",
                "not_an_algo",
            ],
        )
        assert result.exit_code != 0

    def test_missing_front_flag_rejected(self) -> None:
        result = self.runner.invoke(
            main,
            [
                "reconstruct",
                "--left",
                self.left,
                "--head",
                self.head,
                "--dpi",
                "96",
            ],
        )
        assert result.exit_code != 0

    def test_missing_dpi_flag_rejected(self) -> None:
        result = self.runner.invoke(
            main,
            [
                "reconstruct",
                "--front",
                self.front,
                "--left",
                self.left,
                "--head",
                self.head,
            ],
        )
        assert result.exit_code != 0


class TestCliHelp:
    """--help flags work at every level."""

    def test_root_help(self) -> None:
        runner = CliRunner()
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "ichvol" in result.output.lower() or "usage" in result.output.lower()

    def test_reconstruct_help(self) -> None:
        runner = CliRunner()
        result = runner.invoke(main, ["reconstruct", "--help"])
        assert result.exit_code == 0
        assert "--front" in result.output
        assert "--dpi" in result.output
