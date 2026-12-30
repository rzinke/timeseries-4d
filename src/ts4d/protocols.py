# -*- coding: utf-8 -*-
"""Shared types: the option vocabularies and the duck-typed CRS contract.

Named for what it holds, like `collection` and `grid`. Nothing here imports
GDAL, pyarrow or anything else, so annotating against it costs nothing.

The `Literal` aliases are the point of the exercise. An editor offers the
valid strings as you type `estimator=`, which puts them in front of you
instead of in a docstring you have to go and find.
"""

from __future__ import annotations

import datetime
from typing import Literal, Protocol, Union, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "ArrayLike",
    "CRSLike",
    "EpochLike",
    "ErrorKind",
    "Estimator",
    "RampOrder",
    "SpatialUnits",
    "SpatialReferenceLike",
]

# --- option vocabularies ----------------------------------------------------
#: How to collapse a set of samples to one value.
Estimator = Literal["mean", "median"]

#: Where an uncertainty comes from. 'empirical' measures how much the samples
#: disagree; 'robust' does the same from a scaled median absolute deviation.
ErrorKind = Literal["empirical", "robust"]

#: How to read coordinate numbers when the CRS cannot settle it.
SpatialUnits = Literal["deg", "m"]

#: Shape of the polynomial fitted by `referencing.fit_ramp`.
RampOrder = Literal["offset", "plane"]

#: A date: "2022-11-22", a `np.datetime64`, or a `datetime.date`. Integers
#: are left out on purpose even though `np.datetime64` would take one --
#: `epoch=2` is ambiguous between the third epoch and a year, so the package
#: refuses it at runtime and a checker now refuses it earlier.
EpochLike = Union[str, np.datetime64, datetime.date]


# --- the CRS contract -------------------------------------------------------
@runtime_checkable
class SpatialReferenceLike(Protocol):
    """What this package needs of an `osr.SpatialReference`.

    Only these, so a test stand-in is small and a different CRS library can
    be dropped in without inheriting from anything.
    """

    def IsGeographic(self) -> int:
        """Non-zero when the coordinates are longitude and latitude."""

    def GetName(self) -> str:
        """A human-readable name, for messages and reprs."""


@runtime_checkable
class CRSLike(Protocol):
    """What this package needs of a coordinate reference system.

    `srs` is None when the CRS is explicitly unknown, which is different from
    there being no CRS at all: the latter is refused by the constructors.

    `GetLinearUnits` is optional. When a projected CRS does not offer it, its
    units are taken as metres, which is right for almost every projected CRS
    and wrong for the few measured in feet.
    """

    srs: SpatialReferenceLike | None

    def to_wkt(self) -> str:
        """Well-known text, used only for comparison and display."""


# end of file
