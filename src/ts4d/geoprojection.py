"""GeoProjection: a thin wrapper around osr.SpatialReference.

This module needs GDAL at import time, so nothing in ts4d imports it
automatically. Import it yourself: `from ts4d.geoprojection import GeoProjection`.
PointCollection only needs the duck-typed interface (.srs, .to_wkt()).
"""
# Copyright (c) 2025 Rob Zinke. Licensed under the MIT License.


# Import modules
from osgeo import osr
osr.UseExceptions()


#################### GEOPROJECTION CLASS ####################
class GeoProjection:
    """GeoProjection."""

    def __init__(self, srs: osr.SpatialReference | None = None):
        self._srs = srs.Clone() if srs is not None else None

    @classmethod
    def from_wkt(cls, wkt: str):
        # Return trivial case
        if not wkt:
            return cls()

        # Define spatial reference system
        srs = osr.SpatialReference()

        # Raise custom ValueError if osr.UseExceptions raises
        try:
            err = srs.ImportFromWkt(wkt)
        except RuntimeError as e:
            raise ValueError(
                f"Failed to parse WKT string ({e}): {wkt!r}"
            ) from e

        if err != 0:
            raise ValueError(
                f"Failed to parse WKT string (OGR error code {err}): {wkt!r}"
            )

        return cls(srs)

    @property
    def srs(self) -> osr.SpatialReference | None:
        return self._srs

    @property
    def projection(self) -> str | None:
        return (
            self._srs.GetAttrValue("PROJECTION") if self._srs is not None
            else None
        )

    @property
    def datum(self) -> str | None:
        return (
            self._srs.GetAttrValue("DATUM") if self._srs is not None
            else None
        )

    @property
    def unit(self) -> str | None:
        return (
            self._srs.GetLinearUnitsName() if self._srs is not None
            else None
        )

    def to_wkt(self) -> str:
        return (
            self._srs.ExportToWkt() if self._srs is not None
            else ""
        )

    def __deepcopy__(self, memo):
        return GeoProjection(
            self._srs.Clone() if self._srs is not None else None
        )

    def __bool__(self):
        return self._srs is not None

    def __hash__(self):
        return hash(self.to_wkt())

    def __eq__(self, other: object) -> bool:
        """Determine the equality of this geoprojection with another.
        Directly comparing raw WKT strings can be too strict, so first check
        whether the SRS is None, and then compare SRSs using the IsSame
        builtin.
        """
        # Check that the other object is a GeoProjection
        if not isinstance(other, GeoProjection):
            return NotImplemented

        # Compare undefined SRSs
        if self._srs is None or other._srs is None:
            return self._srs is None and other._srs is None

        # Compare defined SRSs
        return bool(self._srs.IsSame(other._srs))

    def __str__(self):
        print_str = (
            f"GeoProjection:"
            f"\n{self.to_wkt()}"
        )

        return print_str


# end of file
