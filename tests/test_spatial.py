import numpy as np
import pytest

from ts4d import PointCollection


class _FeetSRS:
    """A projected CRS measured in US survey feet, to test unit conversion."""

    def IsGeographic(self):
        return 0

    def GetName(self):
        return "NAD83 / Texas South (ftUS)"

    def GetLinearUnits(self):
        return 0.3048006096012192


class _FeetCRS:
    def __init__(self):
        self.srs = _FeetSRS()

    def to_wkt(self):
        return "feet"


@pytest.fixture
def grid(epochs, utm32):
    """A 5 x 5 grid of sites 100 m apart, in a projected CRS."""
    xs, ys = np.meshgrid(
        np.arange(5) * 100.0 + 500_000, np.arange(5) * 100.0 + 5_000_000
    )
    x, y = xs.ravel(), ys.ravel()
    return PointCollection.from_xy(
        x=x,
        y=y,
        epochs=epochs,
        values=np.zeros((25, len(epochs))),
        components=("LOS",),
        crs=utm32,
        site_attrs={"flag": np.arange(25, dtype=np.uint8)},
    )


@pytest.fixture
def geo(epochs, wgs84):
    """Three sites: the origin, one 1 deg east, one 1 deg north, at 38 N."""
    return PointCollection.from_lonlat(
        lon=np.array([21.0, 22.0, 21.0]),
        lat=np.array([38.0, 38.0, 39.0]),
        epochs=epochs,
        values=np.zeros((3, len(epochs))),
        components=("LOS",),
        crs=wgs84,
    )


#### Distances
def test_projected_distances_are_exact(grid):
    d = grid.distances_to(x=500_000, y=5_000_000)
    assert d.shape == (25,)
    assert d[0] == pytest.approx(0.0)
    assert sorted(np.round(d[:3])) == [0.0, 100.0, 200.0]
    assert d.max() == pytest.approx(np.hypot(400, 400))


def test_geographic_longitude_is_scaled_by_cos_latitude(geo):
    d = geo.distances_to(x=21.0, y=38.0)
    # One degree of longitude at 38 N is about 87.8 km, one of latitude 111 km
    assert d[1] == pytest.approx(87_831, rel=1e-3)
    assert d[2] == pytest.approx(110_996, rel=1e-3)
    assert d[1] < d[2]  # the point due east is closer


def test_degrees_near_the_antimeridian_take_the_short_way(epochs, wgs84):
    pc = PointCollection.from_lonlat(
        lon=np.array([179.5, -179.5]),
        lat=np.array([0.0, 0.0]),
        epochs=epochs,
        values=np.zeros((2, len(epochs))),
        components=("LOS",),
        crs=wgs84,
    )
    d = pc.distances_to(x=179.9, y=0.0)
    assert d[1] < 80_000  # 0.6 deg, not 359.4 deg


def test_missing_coordinates_give_nan(epochs, wgs84):
    pc = PointCollection(
        coords=np.array([[21.0, 38.0, np.nan], [np.nan, np.nan, np.nan]]),
        epochs=epochs,
        values=np.zeros((2, len(epochs))),
        components=("LOS",),
        crs=wgs84,
    )
    d = pc.distances_to(x=21.0, y=38.0)
    assert d[0] == pytest.approx(0.0) and np.isnan(d[1])


def test_projected_units_are_converted_to_metres(epochs):
    crs = _FeetCRS()
    pc = PointCollection.from_xy(
        x=np.array([0.0, 1000.0]),
        y=np.zeros(2),
        epochs=epochs,
        values=np.zeros((2, len(epochs))),
        components=("LOS",),
        crs=crs,
    )
    assert pc.distances_to(x=0.0, y=0.0)[1] == pytest.approx(304.8, rel=1e-4)


#### within
def test_within_returns_a_collection_and_cuts_attributes(grid):
    sub = grid.within(x=500_000, y=5_000_000, radius_m=150)
    # self, two neighbours at 100 m, one diagonal at 141 m
    assert isinstance(sub, PointCollection) and sub.n_sites == 4
    assert sub.site_attrs["flag"].dtype == np.uint8
    assert sub.values.shape == (4, grid.n_epochs, 1)


def test_within_boundary_is_inclusive(grid):
    assert grid.within(x=500_000, y=5_000_000, radius_m=100).n_sites == 3
    assert grid.within(x=500_000, y=5_000_000, radius_m=99.9).n_sites == 1


def test_within_can_be_empty(grid):
    assert grid.within(x=400_000, y=5_000_000, radius_m=500).n_sites == 0


def test_within_excludes_missing_coordinates(epochs, wgs84):
    pc = PointCollection(
        coords=np.array([[21.0, 38.0, np.nan], [np.nan, np.nan, np.nan]]),
        epochs=epochs,
        values=np.zeros((2, len(epochs))),
        components=("LOS",),
        crs=wgs84,
    )
    assert pc.within(x=21.0, y=38.0, radius_m=1000).n_sites == 1


#### Undefined CRS
def _undefined(epochs, crs, x, y):
    return PointCollection(
        coords=np.column_stack([x, y]),
        epochs=epochs,
        values=np.zeros((len(x), len(epochs))),
        components=("LOS",),
        crs=crs,
    )


def test_undefined_crs_assumes_metres(epochs, undefined_crs):
    pc = _undefined(epochs, undefined_crs, [500_000.0, 500_100.0], [5e6, 5e6])
    assert pc.distances_to(x=500_000, y=5_000_000)[1] == pytest.approx(100.0)


def test_undefined_crs_refuses_when_coordinates_look_like_degrees(
    epochs, undefined_crs
):
    pc = _undefined(epochs, undefined_crs, [21.0, 22.0], [38.0, 38.0])
    with pytest.raises(ValueError, match="probably degrees rather than metres"):
        pc.distances_to(x=21.0, y=38.0)
    with pytest.raises(ValueError, match="units='deg'"):
        pc.within(x=21.0, y=38.0, radius_m=500)


def test_units_override_lets_degrees_through(epochs, undefined_crs):
    pc = _undefined(epochs, undefined_crs, [21.0, 22.0], [38.0, 38.0])
    d = pc.distances_to(x=21.0, y=38.0, units="deg")
    assert d[1] == pytest.approx(87_831, rel=1e-3)


def test_units_m_override_insists_on_metres(epochs, undefined_crs):
    pc = _undefined(epochs, undefined_crs, [21.0, 22.0], [38.0, 38.0])
    assert pc.distances_to(x=21.0, y=38.0, units="m")[1] == pytest.approx(1.0)


def test_units_override_on_a_geographic_collection(geo):
    assert geo.distances_to(x=21.0, y=38.0, units="m")[1] == pytest.approx(1.0)


def test_bad_units_value(geo):
    with pytest.raises(ValueError, match="units must be 'deg'"):
        geo.within(x=21.0, y=38.0, radius_m=100, units="metres")


#### Argument checks
@pytest.mark.parametrize("bad", [0, -5, np.inf, np.nan])
def test_radius_must_be_positive_and_finite(grid, bad):
    with pytest.raises(ValueError, match="radius_m must be positive"):
        grid.within(x=500_000, y=5_000_000, radius_m=bad)


@pytest.mark.parametrize("bad", ["100", None, True, [100]])
def test_radius_must_be_a_number(grid, bad):
    with pytest.raises(TypeError, match="radius_m must be a number"):
        grid.within(x=500_000, y=5_000_000, radius_m=bad)


def test_arguments_are_keyword_only(grid):
    with pytest.raises(TypeError):
        grid.within(500_000, 5_000_000, 100)


def test_radius_is_required(grid):
    with pytest.raises(TypeError):
        grid.within(x=500_000, y=5_000_000)


def test_an_impossible_query_latitude_is_caught(geo):
    with pytest.raises(ValueError, match="Were longitude and latitude swapped"):
        geo.within(x=38.0, y=121.0, radius_m=1000)  # swapped, out of range


#### nearest
def test_nearest_returns_a_point_series(grid):
    from ts4d import PointSeries

    s = grid.nearest(x=500_010, y=5_000_010, radius_m=100)
    assert isinstance(s, PointSeries)
    assert np.allclose(s.coords[:2], [500_000, 5_000_000])
    assert s.attrs["flag"] == 0


def test_nearest_refuses_beyond_the_radius(grid):
    with pytest.raises(ValueError, match="no site within 40 m.*nearest is 50 m away"):
        grid.nearest(x=500_150, y=5_000_000, radius_m=40)


def test_nearest_reports_distance_in_km_when_far(grid):
    with pytest.raises(ValueError, match="nearest is 99.6 km away"):
        grid.nearest(x=600_000, y=5_000_000, radius_m=1000)


def test_nearest_boundary_is_inclusive(grid):
    assert grid.nearest(x=500_050, y=5_000_000, radius_m=50) is not None
    with pytest.raises(ValueError):
        grid.nearest(x=500_050, y=5_000_000, radius_m=49.9)


def test_nearest_ties_go_to_the_lowest_index(grid):
    # Sites 0 and 1 are both 50 m away
    assert grid.nearest(x=500_050, y=5_000_000, radius_m=100).attrs["flag"] == 0


def test_nearest_ignores_sites_without_coordinates(epochs, wgs84):
    pc = PointCollection(
        coords=np.array([[np.nan, np.nan, np.nan], [21.0, 38.0, np.nan]]),
        epochs=epochs,
        values=np.zeros((2, len(epochs))),
        components=("LOS",),
        crs=wgs84,
    )
    assert np.allclose(pc.nearest(x=21.0, y=38.0, radius_m=10).coords[:2], [21.0, 38.0])


def test_nearest_when_every_coordinate_is_missing(epochs, wgs84):
    pc = PointCollection(
        coords=np.full((2, 3), np.nan),
        epochs=epochs,
        values=np.zeros((2, len(epochs))),
        components=("LOS",),
        crs=wgs84,
    )
    with pytest.raises(ValueError, match="every site has a missing coordinate"):
        pc.nearest(x=21.0, y=38.0, radius_m=10)


def test_nearest_on_an_empty_collection(grid):
    with pytest.raises(ValueError, match="no sites"):
        grid[[]].nearest(x=500_000, y=5_000_000, radius_m=100)


def test_nearest_checks_its_radius_like_within(grid):
    with pytest.raises(ValueError, match="radius_m must be positive"):
        grid.nearest(x=500_000, y=5_000_000, radius_m=0)
    with pytest.raises(TypeError, match="radius_m must be a number"):
        grid.nearest(x=500_000, y=5_000_000, radius_m="100")
    with pytest.raises(TypeError):
        grid.nearest(500_000, 5_000_000, 100)
    with pytest.raises(TypeError):
        grid.nearest(x=500_000, y=5_000_000)


def test_nearest_honours_the_undefined_crs_guard(epochs, undefined_crs):
    pc = PointCollection(
        coords=np.column_stack([[21.0, 22.0], [38.0, 38.0]]),
        epochs=epochs,
        values=np.zeros((2, len(epochs))),
        components=("LOS",),
        crs=undefined_crs,
    )
    with pytest.raises(ValueError, match="probably degrees rather than metres"):
        pc.nearest(x=21.0, y=38.0, radius_m=500)
    assert pc.nearest(x=21.0, y=38.0, radius_m=500, units="deg") is not None


# end of file
