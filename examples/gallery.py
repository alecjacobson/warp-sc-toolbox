"""Plot the images of orthogonal grids under all seven conformal maps.

Run with `uv run --with matplotlib python examples/gallery.py`.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import warp_sc as sc

# Use the same polygons as sc-toolbox-cpp's Python examples.
HEXAGON = np.array([4, 2j, -2 + 4j, -3, -3 - 1j, 2 - 2j])
L_SHAPE = np.array([1j, -1 + 1j, -1 - 1j, 1 - 1j, 1, 0])
SAMPLES = 2400
INK = "#162c40"
COLORS = LinearSegmentedColormap.from_list(
    "angle", ["#3852ab", "#078e9e", "#42a275", "#df9619", "#e45a3d", "#a2418d", "#3852ab"]
)


def polar_grid(start=0, rings=10):
    """Sample spokes and concentric circles on a disk or annulus."""
    angles = (np.arange(40) + 0.5) * (2 * np.pi / 40)
    radii = np.linspace(start, 1, rings + 2)[1:-1]
    if start == 0:
        # Resolve the long arms in the L-shaped polygon near the unit circle.
        radii = np.append(radii, [0.959, 0.982, 0.994])
    spokes = np.exp(1j * angles[:, None]) * np.linspace(start, 0.99999, SAMPLES)
    circles = radii[:, None] * np.exp(2j * np.pi * np.linspace(0, 1, SAMPLES))
    return spokes, circles


def half_plane_grid():
    """Use geometrically spaced semicircles centered near the cluster of prevertices."""
    radii = np.geomspace(0.006, 60, SAMPLES)
    angles = np.linspace(0, np.pi, SAMPLES)
    rays = 0.94 + np.exp(1j * np.linspace(0.07, np.pi - 0.07, 27)[:, None]) * radii
    semicircles = 0.94 + np.geomspace(radii[0], radii[-1], 30)[:, None] * np.exp(1j * angles)
    return rays, semicircles


def orthogonal_grid(width, height, verticals, horizontals):
    """Sample the rectangular coordinate lines of a strip or rectangle."""
    x = np.linspace(-width / 2, width / 2, SAMPLES)
    y = np.linspace(0, height, SAMPLES)
    return np.linspace(*x[[0, -1]], verticals)[:, None] + 1j * y, x + 1j * np.linspace(0, height, horizontals)[:, None]


def panel(ax, title, mapping, grid, *boundaries, extent=None):
    """Map each family of curves and outline the target."""
    first, second = grid if mapping is None else [mapping.eval(lines) for lines in grid]
    ax.plot(second.real.T, second.imag.T, color="#607788", lw=0.7, alpha=0.7)
    for points, color in zip(first, COLORS(np.linspace(0, 1, len(first), endpoint=False)), strict=True):
        ax.plot(points.real, points.imag, color=color, lw=1)
    for boundary in boundaries:
        closed = np.append(boundary, boundary[0])
        ax.plot(closed.real, closed.imag, color=INK, lw=1.9, solid_joinstyle="round")
    z = boundaries[0]
    center = (z.real.max() + z.real.min() + 1j * (z.imag.max() + z.imag.min())) / 2
    half = extent or 0.52 * max(np.ptp(z.real), np.ptp(z.imag))
    ax.set(xlim=(center.real - half, center.real + half), ylim=(center.imag - half, center.imag + half))
    ax.set_title(title, fontsize=13, color=INK, weight="bold", pad=9)
    ax.set_aspect("equal")
    ax.set_axis_off()


def recenter(mapping, center):
    """Move the disk grid origin to the chosen interior point by a Möbius transformation."""
    z = mapping.evalinv([center])[0]
    return sc.Composite(sc.Moebius(z, 1, 1, z.conjugate()), mapping)


def main():
    """Save the gallery next to this script."""
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.1))
    fig.subplots_adjust(left=0.018, right=0.982, bottom=0.02, top=0.94, hspace=0.24, wspace=0.10)
    polygon = sc.Polygon(HEXAGON)
    disk = polar_grid()
    panel(axes[0, 0], "Unit disk", None, disk, np.exp(2j * np.pi * np.linspace(0, 1, SAMPLES)))
    panel(axes[0, 1], "DiskMap", recenter(sc.DiskMap(polygon), 0.3j), disk, HEXAGON)
    panel(axes[0, 2], "CrDiskMap", recenter(sc.CrDiskMap(sc.Polygon(L_SHAPE)), -0.4 - 0.4j), disk, L_SHAPE)
    panel(axes[0, 3], "ExterMap", sc.ExterMap(polygon), polar_grid(0.16), HEXAGON, extent=7)
    panel(axes[1, 0], "HplMap", sc.HplMap(polygon), half_plane_grid(), HEXAGON)
    panel(axes[1, 1], "StripMap", sc.StripMap(polygon, (1, 4)), orthogonal_grid(3.6, 1, 41, 13), HEXAGON)
    rect = sc.RectMap(polygon, (1, 2, 3, 4))
    width, height = np.ptp(rect.prevertex.real), np.ptp(rect.prevertex.imag)
    panel(axes[1, 2], "RectMap", rect, orthogonal_grid(width, height, 28, 21), HEXAGON)
    q = np.sqrt(2)
    outer = (1 + q) * np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j])
    inner = q * np.array([1, 1j, -1, -1j])
    annulus = sc.AnnulusMap(sc.Polygon(outer), sc.Polygon(inner))
    panel(axes[1, 3], "AnnulusMap", annulus, polar_grid(annulus.u, 6), outer, inner)
    fig.savefig(Path(__file__).with_name("gallery.png"), dpi=145)


if __name__ == "__main__":
    main()
