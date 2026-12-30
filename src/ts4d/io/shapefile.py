# -*- coding: utf-8 -*-
"""Read a profile line from an ESRI Shapefile, or anything else OGR opens.

Only what `sample_along` needs: the vertices of one line feature, and the
CRS they are in so a mismatch with the data can be caught rather than
silently producing a profile through the wrong place.

GDAL is imported inside the reader, so importing this module costs nothing
and the rest of the package stays free of it.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

__all__ = ["Polyline", "read_polyline"]


class Polyline(NamedTuple):
    """Vertices of one line feature, with the CRS they were stored in.

    Attributes
    ----------
    vertices : (V, 2) float64
        Corners, in the file's own coordinates. Pass straight to
        `PointCollection.sample_along(vertices=...)`.
    crs_wkt : str | None
        Well-known text of the layer's CRS, or None when the file declares
        none. Worth comparing against `pc.crs.to_wkt()`: a profile line in
        UTM read against lon/lat data produces a profile through the wrong
        place, with nothing to signal it.
    n_features : int
        Features in the layer, so `feature=` can be chosen knowingly.
    """

    vertices: np.ndarray
    crs_wkt: str | None
    n_features: int

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    @property
    def n_segments(self) -> int:
        return len(self.vertices) - 1

    def __repr__(self):
        crs = "no crs" if self.crs_wkt is None else "with crs"
        return (
            f"<Polyline {self.n_vertices} vertices, "
            f"{self.n_segments} segments, {crs}, "
            f"1 of {self.n_features} features>"
        )


def _vertices_from_geometry(geom, part: int = 0) -> np.ndarray:
    """Vertices of a line geometry, as (V, 2).

    Takes the geometry rather than the file so the awkward cases -- a
    multi-part line, a 3D line, a polygon by mistake -- can be tested
    without GDAL installed. Anything with OGR's geometry interface works.
    """
    if geom is None:
        raise ValueError("the feature has no geometry")

    name = str(geom.GetGeometryName()).upper()
    if name.startswith("MULTI") or name == "GEOMETRYCOLLECTION":
        count = int(geom.GetGeometryCount())
        if part >= count:
            raise ValueError(
                f"the feature has {count} part(s); part={part} is out of range"
            )
        return _vertices_from_geometry(geom.GetGeometryRef(part), 0)

    if "LINE" not in name:
        raise ValueError(
            f"expected a line feature, got {name}. A profile needs a "
            f"LineString; a polygon or point cannot define one"
        )

    points = geom.GetPoints()
    if points is None:
        raise ValueError(f"the {name} holds no points")

    # Shapefiles may carry z, and sometimes m, after x and y
    vertices = np.asarray([(float(p[0]), float(p[1])) for p in points])
    if len(vertices) < 2:
        raise ValueError(f"a profile needs at least two vertices, got {len(vertices)}")
    return vertices


def read_polyline(path, *, feature: int = 0, part: int = 0) -> Polyline:
    """Read one line feature as a `Polyline`.

    Parameters
    ----------
    path : str | Path
        Any vector file OGR can open: .shp, .geojson, .gpkg and the rest.
    feature : int
        Which feature of the first layer. Files often hold several lines.
    part : int
        Which part, for a multi-part line.

    Returns
    -------
    Polyline
        Its `vertices` go straight into `sample_along`.
    """
    try:
        from osgeo import ogr
    except ImportError as e:
        raise ImportError(
            f"reading a shapefile needs GDAL ({e}). Pass the vertices to "
            f"sample_along directly if you have them another way"
        ) from e

    ogr.UseExceptions()
    source = ogr.Open(str(path))
    if source is None:
        raise ValueError(f"OGR could not open {path!s}")

    try:
        layer = source.GetLayerByIndex(0)
        if layer is None:
            raise ValueError(f"{path!s} holds no layers")

        n_features = int(layer.GetFeatureCount())
        if not 0 <= feature < n_features:
            raise ValueError(
                f"{path!s} holds {n_features} feature(s); feature={feature} "
                f"is out of range"
            )

        item = layer.GetFeature(feature)
        if item is None:  # sparse or deleted ids
            layer.ResetReading()
            for _ in range(feature + 1):
                item = layer.GetNextFeature()
            if item is None:
                raise ValueError(f"could not read feature {feature}")

        vertices = _vertices_from_geometry(item.GetGeometryRef(), part)
        reference = layer.GetSpatialRef()
        crs_wkt = None if reference is None else reference.ExportToWkt()
        return Polyline(vertices=vertices, crs_wkt=crs_wkt, n_features=n_features)
    finally:
        source = None  # close the datasource


# end of file
