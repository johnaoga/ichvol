"""CLI entry point: `ichvol reconstruct ...`"""

from __future__ import annotations

import click

from ichvol import __version__
from ichvol._types import Algorithm
from ichvol.api import reconstruct


@click.group()
@click.version_option(__version__, prog_name="ichvol")
def main() -> None:
    """ichvol — intracranial hematoma 3D volume estimation."""


@main.command("reconstruct")
@click.option("--front", required=True, help="Path to the frontal (y-z) view image.")
@click.option("--left", required=True, help="Path to the left/coronal (x-z) view image.")
@click.option("--head", required=True, help="Path to the axial/top (x-y) view image.")
@click.option(
    "--dpi",
    required=True,
    type=click.FloatRange(min=0, min_open=True),
    help="Dots per inch of the source images.",
)
@click.option(
    "--algo",
    default="intersect",
    show_default=True,
    type=click.Choice([a.value for a in Algorithm], case_sensitive=False),
    help="Reconstruction algorithm.",
)
@click.option(
    "--threshold",
    default=128,
    show_default=True,
    type=click.IntRange(0, 255),
    help="Binarisation threshold (pixels below this value = foreground).",
)
def reconstruct_cmd(
    front: str,
    left: str,
    head: str,
    dpi: float,
    algo: str,
    threshold: int,
) -> None:
    """Reconstruct a 3D ICH model from three orthogonal 2D scan images.

    Example::

        ichvol reconstruct --front f.png --left l.png --head h.png --dpi 96 --algo intersect

    Output::

        volume: 12.34 cm3  |  voxels: 198432
    """
    try:
        result = reconstruct(
            front=front,
            left=left,
            head=head,
            dpi=dpi,
            algorithm=Algorithm(algo.lower()),
            threshold=threshold,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"volume: {result.volume_cm3:.2f} cm3  |  voxels: {result.voxel_count}")
