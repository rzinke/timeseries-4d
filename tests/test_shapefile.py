"""The polyline reader. The geometry handling is tested without GDAL by
standing in for OGR's interface; opening a real file needs GDAL and skips."""

import numpy as np
import pytest

from ts4d.io.shapefile import Polyline, _vertices_from_geometry, read_polyline


class FakeGeometry:
    """Just enough of OGR's geometry interface to exercise the reader."""

    def __init__(self, name, points=None, parts=()):
        self._name, self._points, self._parts = name, points, parts

    def GetGeometryName(self):
        return self._name

    def GetPoints(self):
        return self._points

    def GetGeometryCount(self):
        return len(self._parts)

    def GetGeometryRef(self, i):
        return self._parts[i]


#### Geometry handling
def test_a_line_gives_its_vertices():
    line = FakeGeometry("LINESTRING", [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)])
    assert _vertices_from_geometry(line).tolist() == [[0, 0], [1, 1], [2, 0]]


def test_a_three_dimensional_line_drops_z():
    line = FakeGeometry("LINESTRING25D", [(1.0, 2.0, 30.0), (3.0, 4.0, 40.0)])
    assert _vertices_from_geometry(line).shape == (2, 2)
    assert _vertices_from_geometry(line).tolist() == [[1, 2], [3, 4]]


def test_a_multi_part_line_takes_the_part_asked_for():
    first = FakeGeometry("LINESTRING", [(0.0, 0.0), (1.0, 1.0)])
    second = FakeGeometry("LINESTRING", [(5.0, 5.0), (6.0, 6.0)])
    multi = FakeGeometry("MULTILINESTRING", parts=(first, second))
    assert _vertices_from_geometry(multi).tolist() == [[0, 0], [1, 1]]
    assert _vertices_from_geometry(multi, 1).tolist() == [[5, 5], [6, 6]]


def test_a_part_out_of_range():
    multi = FakeGeometry(
        "MULTILINESTRING",
        parts=(FakeGeometry("LINESTRING", [(0.0, 0.0), (1.0, 1.0)]),),
    )
    with pytest.raises(ValueError, match="1 part.*part=3 is out of range"):
        _vertices_from_geometry(multi, 3)


def test_a_polygon_is_refused():
    shape = FakeGeometry("POLYGON", [(0.0, 0.0), (1.0, 1.0), (0.0, 0.0)])
    with pytest.raises(ValueError, match="expected a line feature, got POLYGON"):
        _vertices_from_geometry(shape)


def test_one_vertex_is_not_a_profile():
    with pytest.raises(ValueError, match="at least two vertices"):
        _vertices_from_geometry(FakeGeometry("LINESTRING", [(0.0, 0.0)]))


def test_a_feature_without_geometry():
    with pytest.raises(ValueError, match="no geometry"):
        _vertices_from_geometry(None)


def test_an_empty_line():
    with pytest.raises(ValueError, match="holds no points"):
        _vertices_from_geometry(FakeGeometry("LINESTRING", None))


#### The container
def test_polyline_reports_its_shape():
    p = Polyline(vertices=np.zeros((4, 2)), crs_wkt=None, n_features=3)
    assert p.n_vertices == 4 and p.n_segments == 3
    assert "4 vertices" in repr(p) and "no crs" in repr(p)


def test_polyline_vertices_feed_sample_along(epochs, utm32):
    from ts4d import PointCollection

    pc = PointCollection.from_xy(
        x=np.arange(0.0, 1100.0, 100.0),
        y=np.zeros(11),
        epochs=epochs,
        values=np.ones((11, len(epochs))),
        components=("LOS",),
        crs=utm32,
    )
    line = Polyline(
        vertices=np.array([[0.0, 0.0], [1000.0, 0.0]]),
        crs_wkt=None,
        n_features=1,
    )
    out = pc.sample_along(vertices=line.vertices, spacing_m=250, swath_width_m=50)
    assert out.n_sites == 5


#### Opening a real file
def test_reading_a_shapefile_needs_gdal(tmp_path):
    pytest.importorskip("osgeo")
    with pytest.raises(ValueError, match="could not open"):
        read_polyline(tmp_path / "nothing.shp")


# end of file
