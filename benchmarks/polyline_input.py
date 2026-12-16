"""Read a ZIP of numbered OBJ polylines for rectangle mapping benchmarks."""

import re
from numbers import Integral
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np


def _polyline(archive, entry):
    """Read one OBJ line and orient it from left to right."""
    name = entry.filename
    vertices = []
    indices = None
    for raw in archive.read(entry).decode("utf-8-sig").splitlines():
        fields = raw.partition("#")[0].split()
        if not fields or fields[0] in ("o", "g"):
            continue
        kind, *values = fields
        if kind == "v":
            if len(values) != 3:
                raise ValueError(f"{name} requires three coordinates per vertex")
            vertices.append([float(value) for value in values])
        elif kind == "l":
            if indices is not None or len(values) < 2:
                raise ValueError(f"{name} requires a single OBJ line with at least two vertices")
            if not all(value.isdecimal() for value in values):
                raise ValueError(f"{name} requires positive one-based OBJ indices")
            indices = [int(value) for value in values]
        else:
            raise ValueError(f"{name} contains unsupported OBJ record {kind!r}")
    if indices is None:
        raise ValueError(f"{name} has no OBJ line")
    if min(indices) < 1 or max(indices) > len(vertices):
        raise ValueError(f"{name} contains an out-of-range OBJ index")
    xyz = np.asarray(vertices, dtype=np.float64)
    if not np.isfinite(xyz).all():
        raise ValueError(f"{name} requires finite coordinates")
    ordered = xyz[np.asarray(indices) - 1]
    if ordered[-1, 0] < ordered[0, 0]:
        ordered = ordered[::-1]
    if np.any(ordered[1:, 0] <= ordered[:-1, 0]):
        raise ValueError(f"{name} requires strictly monotone x coordinates")
    return ordered


def problem(path, samples_per_segment=200):
    """Return CCW strip polygons, one-based corners and lower-then-upper midpoint samples."""
    if isinstance(samples_per_segment, bool) or not isinstance(samples_per_segment, Integral):
        raise TypeError("Expected an integer number of samples per segment")
    if samples_per_segment < 1:
        raise ValueError("Expected at least one sample per segment")

    with ZipFile(path) as archive:
        entries = {}
        for entry in archive.infolist():
            member = PurePosixPath(entry.filename)
            if entry.is_dir() or "__MACOSX" in member.parts:
                continue
            match = re.fullmatch(r"([0-9]+).*\.obj", member.name, re.IGNORECASE)
            if match:
                number = int(match[1])
                if number in entries:
                    raise ValueError(f"Duplicate OBJ numeric prefix {number}")
                entries[number] = entry
        if len(entries) < 2:
            raise ValueError("Expected at least two numbered OBJ polylines")
        curves = [_polyline(archive, entries[i]) for i in sorted(entries)]

    if any(not np.array_equal(curve[:, 0], curves[0][:, 0]) for curve in curves[1:]):
        raise ValueError("All polylines must share the same x samples")
    xyz = np.stack(curves)
    if np.any(xyz[:, :, 2] != xyz[0, 0, 2]):
        raise ValueError("All polylines must share a constant z coordinate")
    if np.any(xyz[1:, :, 1] >= xyz[:-1, :, 1]):
        raise ValueError("Polylines must be numbered strictly from top to bottom")

    lines = xyz[:, :, 0] + 1j * xyz[:, :, 1]
    n = lines.shape[1]
    vertices = np.concatenate((lines[1:], lines[:-1, ::-1]), axis=1)
    corners = np.array([1, n, n + 1, 2 * n])
    # Both query chains run left to right, including the reversed polygon side.
    t = (np.arange(samples_per_segment, dtype=np.float64) + 0.5) / samples_per_segment
    a, b = lines[:, :-1, None], lines[:, 1:, None]
    samples = (a + (b - a) * t).reshape(len(lines), -1)
    points = np.concatenate((samples[1:], samples[:-1]), axis=1)
    return vertices, corners, points
