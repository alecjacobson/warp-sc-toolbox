"""Check ZIP parsing and the order of polygon and query coordinates."""

from io import BytesIO
from itertools import pairwise
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks.polyline_input import interior_problem, problem

_TOP = "o top\nv 4 4 0\nv 0 3 0\nv 2 2 0\nl 2 3 1 # index permutation\n"
_MIDDLE = "v 0 1 0\nv 2 0 0\nv 4 1 0\nl 3 2 1\n"
_BOTTOM = "v 0 -1 0\nv 2 -2 0\nv 4 -3 0\nl 1 2 3\n"


def _archive(entries):
    """Pack synthetic OBJ files into a seekable ZIP."""
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    stream.seek(0)
    return stream


def test_polyline_problem(tmp_path):
    """Honor numeric prefixes and line indices while sampling both sides left to right."""
    stream = _archive(
        {
            "lines/10_bottom.obj": _BOTTOM,
            "lines/01_top.obj": _TOP,
            "lines/2_middle.OBJ": _MIDDLE,
            "__MACOSX/01_top.obj": "ignored",
            "lines/shape.obj": "ignored",
            "lines/00_notes.txt": "ignored",
        }
    )
    path = tmp_path / "polylines.zip"
    path.write_bytes(stream.getvalue())
    vertices, corners, points = problem(path, samples_per_segment=2)
    np.testing.assert_array_equal(corners, [1, 3, 4, 6])
    np.testing.assert_array_equal(
        vertices,
        [[1j, 2, 4 + 1j, 4 + 4j, 2 + 2j, 3j], [-1j, 2 - 2j, 4 - 3j, 4 + 1j, 2, 1j]],
    )
    x = np.array([0.5, 1.5, 2.5, 3.5])
    top = x + 1j * np.array([2.75, 2.25, 2.5, 3.5])
    middle = x + 1j * np.array([0.75, 0.25, 0.25, 0.75])
    bottom = x - 1j * np.array([1.25, 1.75, 2.25, 2.75])
    np.testing.assert_array_equal(points, [np.r_[middle, top], np.r_[bottom, middle]])


def test_polyline_default_samples():
    """Match scalar midpoint arithmetic for all 200 samples on each segment."""
    vertices, _, points = problem(_archive({"00.obj": _TOP, "01.obj": _MIDDLE}))
    expected = [
        a + (b - a) * ((j + 0.5) / 200)
        for line in (vertices[0, :3], vertices[0, 3:][::-1])
        for a, b in pairwise(line)
        for j in range(200)
    ]
    np.testing.assert_array_equal(points, [expected])


def test_interior_problem():
    """Preserve the polygons and sample reproducibly between their piecewise linear sides."""
    archive = _archive({"00.obj": _TOP, "01.obj": _MIDDLE, "02.obj": _BOTTOM})
    expected, labels, _ = problem(archive)
    vertices, corners, points = interior_problem(archive, 503)
    np.testing.assert_array_equal(vertices, expected)
    np.testing.assert_array_equal(corners, labels)
    np.testing.assert_equal(points.shape, (2, 503))
    np.testing.assert_array_equal(points, interior_problem(archive, 503, seed=47)[2])
    np.testing.assert_equal(np.array_equal(points, interior_problem(archive, 503, seed=48)[2]), False)
    for polygon, row in zip(vertices, points, strict=True):
        lower, upper = polygon[:3], polygon[3:][::-1]
        np.testing.assert_array_less(lower[0].real, row.real)
        np.testing.assert_array_less(row.real, lower[-1].real)
        np.testing.assert_array_less(np.interp(row.real, lower.real, lower.imag), row.imag)
        np.testing.assert_array_less(row.imag, np.interp(row.real, upper.real, upper.imag))


def test_uniform_interior_area():
    """Check the area-weighted x distribution and relative heights in a steep trapezoid."""
    archive = _archive({"0.obj": "v 0 1 0\nv 1 10005 0\nl 1 2", "1.obj": "v 0 0 0\nv 1 10000 0\nl 1 2"})
    _, _, points = interior_problem(archive)
    np.testing.assert_equal(points.shape, (1, 20_000))
    x = points.real
    # Height 1 + 4x gives density (1 + 4x) / 3 and a uniform conditional height.
    fraction = (points.imag - 10_000 * x) / (1 + 4 * x)
    np.testing.assert_array_less(0, fraction)
    np.testing.assert_array_less(fraction, 1)
    np.testing.assert_allclose([x.mean(), (x < 0.5).mean(), fraction.mean()], [11 / 18, 1 / 3, 0.5], atol=0.01)


def test_interior_rejections():
    """Reject invalid sample counts and a strip with no representable interior height."""
    archive = _archive(
        {"0.obj": "v 0 1.0000000000000002 0\nv 1 1.0000000000000002 0\nl 1 2", "1.obj": "v 0 1 0\nv 1 1 0\nl 1 2"}
    )
    with pytest.raises(ValueError, match="at least one"):
        interior_problem(archive, 0)
    with pytest.raises(TypeError, match="integer"):
        interior_problem(archive, 1.5)
    with pytest.raises(ValueError, match="strictly interior"):
        interior_problem(archive, 2)


def test_interior_benchmark(tmp_path, monkeypatch, capsys):
    """Compare two strips against analytic interior inverses and reject a new random seed."""
    from benchmarks.interior import main

    archive = tmp_path / "lines.zip"
    lines = [f"v 0 {y} 0\nv 64 {y} 0\nl 1 2\n" for y in (3, 1, 0)]
    archive.write_bytes(_archive({f"{i}.obj": line for i, line in enumerate(lines)}).getvalue())
    vertices, corners, points = interior_problem(archive, 20)
    scale = np.pi / np.array([[2], [1]])
    z = np.pi / 2 + 1j * scale * (points - vertices[:, :1])
    path = tmp_path / "reference.npz"
    np.savez(path, vertices=vertices, corners=corners, points=points, z=z)
    args = ["interior", str(archive), "--points-per-strip", "20", "--repeats", "1", "--reference", str(path)]
    monkeypatch.setattr("sys.argv", args)
    main()
    output = capsys.readouterr().out.split()
    np.testing.assert_equal("success=40/40" in output, True)
    np.testing.assert_equal("cpp_compared=40/40" in output, True)
    worst = next(token.split("=")[1] for token in output if token.startswith("cpp_z_max="))
    np.testing.assert_array_less(float(worst), 1e-7)
    monkeypatch.setattr("sys.argv", [*args, "--seed", "48"])
    with pytest.raises(ValueError, match="different points"):
        main()


@pytest.mark.parametrize(
    "bad, message",
    [
        (_MIDDLE.replace("l 3 2 1", ""), "no OBJ line"),
        (_MIDDLE + "l 1 2 3", "single OBJ line"),
        (_MIDDLE + "f 1 2 3", "unsupported OBJ record"),
        (_MIDDLE.replace("3 2 1", "1/1 2/2"), "one-based"),
        (_MIDDLE.replace("3 2 1", "-3 -2 -1"), "one-based"),
        (_MIDDLE.replace("3 2 1", "0 1 2"), "out-of-range"),
        (_MIDDLE.replace("3 2 1", "2 3 4"), "out-of-range"),
        (_MIDDLE.replace("3 2 1", "1 3 2"), "strictly monotone"),
        (_MIDDLE.replace("v 2 0 0", "v 2 0"), "three coordinates"),
        (_MIDDLE.replace("v 2 0 0", "v 2 nan 0"), "finite"),
        (_MIDDLE.replace("v 2 0 0", "v 2 0 1"), "constant z"),
        (_MIDDLE.replace("v 2 0 0", "v 1 0 0"), "same x"),
        (_MIDDLE.replace("3 2 1", "3 1"), "same x"),
        (_MIDDLE.replace("v 2 0 0", "v 2 2 0"), "top to bottom"),
    ],
)
def test_invalid_polylines(bad, message):
    """Reject unsupported OBJ records, bad indexing and incompatible coordinates."""
    with pytest.raises(ValueError, match=message):
        problem(_archive({"00.obj": _TOP, "01.obj": bad}))


def test_invalid_archive_and_count():
    """Reject missing boundaries, ambiguous numbering and invalid sample counts."""
    with pytest.raises(ValueError, match="at least two"):
        problem(_archive({"00.obj": _TOP, "other.obj": _MIDDLE}))
    with pytest.raises(ValueError, match="Duplicate"):
        problem(_archive({"01.obj": _TOP, "1_lower.obj": _MIDDLE}))
    archive = _archive({"00.obj": _TOP, "01.obj": _MIDDLE})
    with pytest.raises(ValueError, match="at least one"):
        problem(archive, 0)
    with pytest.raises(TypeError, match="integer"):
        problem(archive, 1.5)


def test_polyline_benchmark(tmp_path, monkeypatch, capsys):
    """Check both inverse methods against analytic inverses of two straight strips."""
    from benchmarks.polyline import main

    archive = tmp_path / "lines.zip"
    lines = [f"v 0 {y} 0\nv 64 {y} 0\nl 1 2\n" for y in (3, 1, 0)]
    archive.write_bytes(_archive({f"{i}.obj": line for i, line in enumerate(lines)}).getvalue())
    vertices, corners, points = problem(archive, 4)
    # The native rectangle has width pi to double precision for both aspect ratios.
    scale = np.pi / np.array([[2], [1]])
    z = np.pi / 2 + 1j * scale * (points - vertices[:, :1])
    det = np.broadcast_to(scale**2, points.shape).copy()
    reference = tmp_path / "exact.npz"

    def write_reference():
        np.savez(
            reference, vertices=vertices, corners=corners, points=points, z=z, det=det, residual=np.zeros_like(det)
        )

    write_reference()
    args = ["polyline", str(archive), "--device", "cpu", "--repeats", "1", "--reference", str(reference)]
    monkeypatch.setattr("sys.argv", [*args, "--samples", "4", "--compare-direct"])
    main()
    output = capsys.readouterr().out
    np.testing.assert_equal(output.count("Warp direct_query_ms="), 1)
    np.testing.assert_equal(output.count("cpp_max_coordinate_diff="), 2)
    np.testing.assert_equal(output.count("edge_vs_direct_max_det_rel_diff="), 1)
    det[0, 0] = 0
    write_reference()
    with pytest.raises(ArithmeticError, match="nonpositive determinant"):
        main()
    monkeypatch.setattr("sys.argv", [*args, "--samples", "5"])
    with pytest.raises(ValueError, match="different points"):
        main()
    monkeypatch.setattr("sys.argv", ["polyline", str(archive), "--cpp", str(reference), "--compare-direct"])
    with pytest.raises(SystemExit, match="2"):
        main()
