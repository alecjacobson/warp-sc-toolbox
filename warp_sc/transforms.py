"""Möbius transformations and ordered compositions of conformal maps."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import warp as wp

from .core import EPS, as_complex, div, mul, to_numpy


@wp.func
def _coefficients(z0: wp.vec2d, z2: wp.vec2d, w0: wp.vec2d, w2: wp.vec2d, t1: wp.vec2d, t2: wp.vec2d):
    a = mul(mul(w2, z0), t2) - mul(mul(w0, z2), t1)
    b = mul(w0, t1) - mul(w2, t2)
    c = mul(z0, t2) - mul(z2, t1)
    d = t1 - t2
    return a, b, c, d


@wp.func
def moebius3(z0: wp.vec2d, z1: wp.vec2d, z2: wp.vec2d, w0: wp.vec2d, w1: wp.vec2d, w2: wp.vec2d):
    """Return coefficients for the transformation between two finite triples."""
    t1 = mul(z0 - z1, w2 - w1)
    t2 = mul(z1 - z2, w1 - w0)
    return _coefficients(z0, z2, w0, w2, t1, t2)


@wp.func
def moebius(coeff: wp.array[wp.vec2d], z: wp.vec2d) -> wp.vec2d:
    """Evaluate (a + bz)/(c + dz), including the extended complex plane."""
    inf = wp.vec2d(wp.float64(wp.inf), wp.float64(0))
    if wp.isinf(z):
        if coeff[3] == wp.vec2d():
            return inf
        value = div(coeff[1], coeff[3])
    else:
        denominator = coeff[2] + mul(coeff[3], z)
        if wp.length(denominator) < wp.float64(3) * EPS:
            return inf
        value = div(coeff[0] + mul(coeff[1], z), denominator)
    if wp.isnan(value):
        return inf
    return value


@wp.func
def moebius_diff(coeff: wp.array[wp.vec2d], z: wp.vec2d) -> wp.vec2d:
    """Return the complex derivative of a Möbius map away from its pole."""
    if wp.isinf(z) and wp.length_sq(coeff[3]) > wp.float64(0):
        return wp.vec2d()
    denominator = coeff[2] + mul(coeff[3], z)
    return div(mul(coeff[1], coeff[2]) - mul(coeff[0], coeff[3]), mul(denominator, denominator))


@wp.kernel(enable_backward=False)
def _construct_kernel(
    source: wp.array[wp.vec2d],
    image: wp.array[wp.vec2d],
    out: wp.array[wp.vec2d],
):
    # Move one infinite entry to the middle. When they occur at different
    # positions, put the infinite source first and infinite image second.
    infinite_source = int(-1)
    infinite_image = int(-1)
    for i in range(3):
        if wp.isinf(source[i]):
            infinite_source = i
        if wp.isinf(image[i]):
            infinite_image = i
    center = wp.where(infinite_image >= 0, infinite_image, wp.max(0, infinite_source))
    if infinite_source < 0 and infinite_image < 0:
        center = 1
    first = (center + 2) % 3
    last = (center + 1) % 3
    if infinite_source == last:
        first, last = last, first
    z0, z1, z2 = wp.vec2d(source[first]), wp.vec2d(source[center]), wp.vec2d(source[last])
    w0, w1, w2 = wp.vec2d(image[first]), wp.vec2d(image[center]), wp.vec2d(image[last])
    source[0] = z0
    source[1] = z1
    source[2] = z2
    image[0] = w0
    image[1] = w1
    image[2] = w2
    one = wp.vec2d(wp.float64(1), wp.float64(0))
    if infinite_image >= 0:
        if infinite_source < 0:
            a, b, c, d = _coefficients(z0, z2, w0, w2, z1 - z0, z1 - z2)
        elif infinite_source == infinite_image:
            a, b, c, d = _coefficients(z0, z2, w0, w2, one, one)
        else:
            a = mul(w2, z2 - z1) - mul(w0, z2)
            b, c, d = w0, -z1, one
    elif infinite_source >= 0:
        a, b, c, d = _coefficients(z0, z2, w0, w2, w1 - w2, w1 - w0)
    else:
        a, b, c, d = moebius3(z0, z1, z2, w0, w1, w2)
    out[0] = a
    out[1] = b
    out[2] = c
    out[3] = d


@wp.kernel
def _evaluate_kernel(
    coeff: wp.array[wp.vec2d],
    points: wp.array[wp.vec2d],
    operation: int,
    out: wp.array[wp.vec2d],
):
    i = wp.tid()
    if operation == 2:
        out[i] = moebius_diff(coeff, points[i])
    else:
        out[i] = moebius(coeff, points[i])


@wp.kernel
def _compose_kernel(outer: wp.array[wp.vec2d], inner: wp.array[wp.vec2d], out: wp.array[wp.vec2d]):
    i = wp.tid()
    row = i - i % 2
    col = i % 2
    out[i] = mul(outer[row], inner[col + 2]) + mul(outer[row + 1], inner[col])


@wp.kernel
def _normal_kernel(coeff: wp.array[wp.vec2d], out: wp.array[wp.vec2d]):
    i = wp.tid()
    scale = coeff[2]
    if scale == wp.vec2d():
        scale = coeff[3]
    out[i] = div(coeff[i], scale)


@wp.kernel
def _inverse_kernel(coeff: wp.array[wp.vec2d], out: wp.array[wp.vec2d]):
    out[0] = coeff[0]
    out[1] = -coeff[2]
    out[2] = -coeff[1]
    out[3] = coeff[3]


class Moebius:
    """Represent a transformation of the extended complex plane.

    Pass four coefficients in constant-first order, an array containing
    them, or two corresponding triples of points. One point per triple
    can be infinite. The device function ``moebius(data, point)`` takes
    the coefficient array exposed by ``data``.
    """

    def __init__(self, *args, device=None):
        self.device = wp.get_device(device)
        self.source = self.image = None
        if len(args) == 2:
            source, image = (np.asarray(points, dtype=np.complex128).reshape(-1) for points in args)
            for points in (source, image):
                if points.size != 3 or np.isinf(points).sum() > 1 or np.isnan(points).any():
                    raise ValueError("Expected three points with at most one infinity")
                if np.unique(points).size != 3:
                    raise ValueError("A Möbius transformation requires distinct points in each triple")
            z = as_complex(source.copy(), self.device)
            w = as_complex(image.copy(), self.device)
            self.data = wp.empty(4, dtype=wp.vec2d, device=self.device)
            wp.launch(_construct_kernel, 1, [z, w, self.data], device=self.device)
            self.source = to_numpy(z)
            self.image = to_numpy(w)
        else:
            values = args[0] if len(args) == 1 else args
            if len(args) == 0:
                values = [0, 0, 0, 0]
            if np.size(values) != 4:
                raise TypeError("Pass four coefficients or two point triples")
            self.data = as_complex(values, self.device)

    @property
    def coeff(self):
        """Return [a, b, c, d] for (a + bz)/(c + dz)."""
        return to_numpy(self.data)

    def _device_query(self, points, operation):
        if operation == 1:
            return self.inverse()._device_query(points, 0)
        out = wp.empty_like(points)
        if points.size:
            wp.launch(_evaluate_kernel, points.size, [self.data, points, operation, out], device=self.device)
        return out

    def eval(self, z):
        """Map points to their images, returning infinity at poles."""
        result = self._device_query(as_complex(z, self.device), 0)
        return to_numpy(result).reshape(np.shape(z))

    def evaldiff(self, z):
        """Evaluate the complex derivative at each query point."""
        result = self._device_query(as_complex(z, self.device), 2)
        return to_numpy(result).reshape(np.shape(z))

    diff = evaldiff

    def evalinv(self, w):
        """Map image points back to their source."""
        return self.inverse().eval(w)

    def _result(self, operation, size, *args):
        result = Moebius.__new__(Moebius)
        result.device = self.device
        result.source = result.image = None
        result.data = wp.empty_like(self.data)
        wp.launch(operation, size, [self.data, *args, result.data], device=self.device)
        return result

    def inverse(self):
        """Return the inverse map, exchanging the original point triples when present."""
        result = self._result(_inverse_kernel, 1)
        result.source, result.image = self.image, self.source
        return result

    def normal(self):
        """Normalize by the first nonzero denominator coefficient."""
        result = self._result(_normal_kernel, 4)
        result.source, result.image = self.source, self.image
        return result

    def compose(self, inner):
        """Return the map that applies inner followed by this map."""
        if not isinstance(inner, Moebius):
            raise TypeError("Moebius.compose expects a Möbius map")
        if self.device != inner.device:
            raise ValueError("Both maps must use the same device")
        return self._result(_compose_kernel, 4, inner.data)

    def __add__(self, scalar):
        return Moebius(scalar, 1, 1, 0, device=self.device).compose(self)

    __radd__ = __add__

    def __sub__(self, scalar):
        return self + (-scalar)

    def __neg__(self):
        result = self * (-1)
        result.source, result.image = self.source, self.image
        return result

    def __mul__(self, scalar):
        return Moebius(0, scalar, 1, 0, device=self.device).compose(self)

    __rmul__ = __mul__

    def __truediv__(self, scalar):
        return Moebius(0, 1, scalar, 0, device=self.device).compose(self)

    def __rtruediv__(self, scalar):
        return Moebius(scalar, 0, 0, 1, device=self.device).compose(self)


@dataclass(frozen=True)
class _Member:
    forward: Callable
    backward: Callable | None
    name: str
    mapping: object = None
    inverted: bool = False

    def inverse(self):
        if self.backward is None:
            raise ValueError(f"Composite member {self.name!r} has no inverse")
        return _Member(self.backward, self.forward, self.name, self.mapping, not self.inverted)


class Composite:
    """Apply maps in order, so Composite(f, g) evaluates g(f(z))."""

    def __init__(self, *maps):
        self._members = []
        for mapping in maps:
            self.append(mapping)

    @property
    def members(self):
        """Return the flattened sequence of members."""
        return tuple(self._members)

    def __len__(self):
        return len(self._members)

    @staticmethod
    def member(mapping, name=None):
        """Pair the evaluation and inverse functions of a map."""
        return _Member(mapping.eval, mapping.evalinv, name or type(mapping).__name__, mapping)

    @staticmethod
    def inverse_member(mapping, name=None):
        """Make an inverse map usable as a forward member."""
        return Composite.member(mapping, name).inverse()

    @staticmethod
    def function(forward, name="function"):
        """Wrap a host callback that has no inverse."""
        return _Member(forward, None, name)

    def append(self, mapping):
        """Append a map, member or composite, flattening nested composites."""
        if isinstance(mapping, Composite):
            self._members.extend(mapping.members)
        elif isinstance(mapping, _Member):
            self._members.append(mapping)
        elif callable(mapping) and not hasattr(mapping, "eval"):
            self._members.append(self.function(mapping))
        else:
            self._members.append(self.member(mapping))
        return self

    def eval(self, points):
        """Apply each map to the preceding result, in insertion order."""
        for member in self._members:
            points = member.forward(points)
        return points

    def eval_device(self, points):
        """Chain compatible maps on one device using flat Warp vec2d arrays."""
        if not isinstance(points, wp.array) or points.dtype != wp.vec2d or points.ndim != 1:
            raise TypeError("Expected a one-dimensional Warp vec2d array")
        for member in self._members:
            if not hasattr(member.mapping, "_device_query"):
                raise TypeError(f"Composite member {member.name!r} has no device evaluator")
            if member.mapping.device != points.device:
                raise ValueError("Composite maps and queries must use the same device")
        for member in self._members:
            points = member.mapping._device_query(points, int(member.inverted))
        return points

    def inverse(self):
        """Reverse the order and exchange each member with its inverse."""
        return Composite(*(member.inverse() for member in reversed(self._members)))

    def evalinv(self, points):
        """Apply the inverse composition to the supplied points."""
        return self.inverse().eval(points)
