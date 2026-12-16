"""Schwarz–Christoffel conformal maps in NVIDIA Warp."""

from . import gradients as gradients
from .annulus import AnnulusData, AnnulusMap, annulus_derivative, annulus_inverse_map, annulus_map
from .batch import DiskBatch, DiskWork, tile_solve_disk
from .broyden import nesolve
from .canonical import (
    DiskMap,
    ExterMap,
    HplMap,
    MapData,
    derivative,
    forward_map,
    inverse_from,
    inverse_map,
    second_derivative,
)
from .core import Polygon, as_complex, gaussj, isinpoly, scangle, scqdata, to_numpy
from .crdisk import CrDiskData, CrDiskMap, crderiv, crinvmap, crmap, crossrat
from .crgeometry import QGraph
from .elliptic import ellipjc, ellipkkp, r2strip
from .fix import scaddvtx, scfix
from .lookup import DiskInverseData, DiskInverseTable, lookup_inverse, refine_inverse
from .sensitivity import DiskSensitivity, DiskVariation, DiskVariationData, disk_inverse_shape_jvp, disk_shape_jvp
from .series import DiskSeries, DiskSeriesData, series_inverse
from .single import derivative_mixed, forward_map_mixed, inverse_map_mixed
from .solve import solve
from .strip import (
    RectMap,
    StripData,
    StripMap,
    rect_derivative,
    rect_inverse,
    rect_map,
    rect_map_raw,
    strip_derivative,
    strip_inverse,
    strip_map,
)
from .transforms import Composite, Moebius, moebius, moebius3, moebius_diff

__all__ = [
    "DiskSensitivity",
    "DiskVariation",
    "DiskVariationData",
    "disk_shape_jvp",
    "disk_inverse_shape_jvp",
    "DiskSeries",
    "DiskSeriesData",
    "series_inverse",
    "DiskInverseData",
    "DiskInverseTable",
    "lookup_inverse",
    "refine_inverse",
    "forward_map_mixed",
    "derivative_mixed",
    "inverse_map_mixed",
    "DiskBatch",
    "DiskWork",
    "tile_solve_disk",
    "QGraph",
    "AnnulusMap",
    "AnnulusData",
    "annulus_map",
    "annulus_inverse_map",
    "annulus_derivative",
    "StripMap",
    "RectMap",
    "StripData",
    "strip_map",
    "strip_derivative",
    "strip_inverse",
    "rect_map",
    "rect_derivative",
    "rect_inverse",
    "rect_map_raw",
    "ellipkkp",
    "ellipjc",
    "r2strip",
    "CrDiskMap",
    "CrDiskData",
    "crmap",
    "crinvmap",
    "crderiv",
    "crossrat",
    "Moebius",
    "Composite",
    "moebius",
    "moebius_diff",
    "moebius3",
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
