"""Schwarz–Christoffel conformal maps in NVIDIA Warp."""

from .broyden import nesolve
from .core import Polygon, as_complex, gaussj, isinpoly, scangle, scqdata, to_numpy
from .fix import scaddvtx, scfix
from .solve import solve

from .canonical import (
    DiskMap,
    ExterMap,
    HplMap,
    MapData,
    derivative,
    second_derivative,
    forward_map,
    inverse_map,
    inverse_from,
)

__all__ = [
    "Polygon",
    "as_complex",
    "gaussj",
    "isinpoly",
    "scangle",
    "scqdata",
    "to_numpy",
    "scaddvtx",
    "scfix",
    "solve",
    "nesolve",
]

__all__ += [
    "DiskMap",
    "ExterMap",
    "HplMap",
    "MapData",
    "derivative",
    "second_derivative",
    "forward_map",
    "inverse_map",
    "inverse_from",
]
