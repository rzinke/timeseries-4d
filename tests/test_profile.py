import numpy as np
import pytest

from ts4d import PointCollection


@pytest.fixture
def line(epochs, utm32):
    """Eleven sites on y = 0 at x = 0..1000 m, value = x / 100."""
    x = np.arange(0.0, 1100.0, 100.0)
    v = np.tile((x / 100)[:, None], (1, len(epochs)))
    return PointCollection.from_xy(
        x=x,
        y=np.zeros(11),
        epochs=epochs,
        values=v,
        components=("LOS",),
        crs=utm32,
        site_attrs={"coh": np.linspace(0.5, 0.95, 11)},
    )


@pytest.fixture
def scatter(epochs, utm32):
    """Sites spread either side of y = 0, value equal to the y offset."""
    x = np.repeat(np.arange(0.0, 1100.0, 100.0), 3)
    y = np.tile(np.array([-100.0, 0.0, 100.0]), 11)
    v = np.tile(y[:, None], (1, len(epochs)))
    return PointCollection.from_xy(
        x=x, y=y, epochs=epochs, values=v, components=("LOS",), crs=utm32
    )


#### Stations
def test_stations_are_evenly_spaced_and_on_the_line(line):
    p = line.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)], spacing_m=200, swath_width_m=50
    )
    assert p.n_sites == 6
    assert np.allclose(p.site_attrs["distance_m"], [0, 200, 400, 600, 800, 1000])
    assert np.allclose(p.coords[:, 0], [0, 200, 400, 600, 800, 1000])
    assert np.allclose(p.coords[:, 1], 0.0)
    assert np.isnan(p.coords[:, 2]).all()


def test_stations_follow_a_diagonal_line(line, epochs, utm32):
    pc = PointCollection.from_xy(
        x=np.array([0.0, 300.0, 600.0]),
        y=np.array([0.0, 400.0, 800.0]),
        epochs=epochs,
        values=np.ones((3, len(epochs))),
        components=("LOS",),
        crs=utm32,
    )
    p = pc.sample_along(
        vertices=[(0.0, 0.0), (300.0, 400.0)], spacing_m=250, swath_width_m=100
    )
    # the line is 500 m long, so stations at 0, 250 and 500 m along it,
    # the last sitting exactly on the end
    assert np.allclose(p.site_attrs["distance_m"], [0.0, 250.0, 500.0])
    assert np.allclose(p.coords[0, :2], [0.0, 0.0])
    assert np.allclose(p.coords[1, :2], [150.0, 200.0])  # 3-4-5 triangle
    assert np.allclose(p.coords[2, :2], [300.0, 400.0])


def test_values_follow_the_profile(line):
    p = line.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)], spacing_m=200, swath_width_m=50
    )
    # station 200 takes the sites at x = 100 and 200, values 1 and 2
    assert np.allclose(p.values[:, 0, 0], [0.0, 1.5, 3.5, 5.5, 7.5, 9.5])
    assert np.allclose(p.errors[1:, 0, 0], np.std([1, 2], ddof=1) / np.sqrt(2))


def test_the_end_stations_gather_less(line):
    """Their neighbourhoods hang half off the line; n_sites says so."""
    p = line.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)], spacing_m=200, swath_width_m=50
    )
    assert p.site_attrs["n_sites"].tolist() == [1, 2, 2, 2, 2, 2]
    assert np.isnan(p.errors[0, 0, 0])  # one site: unknown spread


#### The swath
def test_the_swath_selects_across_track(scatter):
    narrow = scatter.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)], spacing_m=200, swath_width_m=50
    )
    wide = scatter.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)], spacing_m=200, swath_width_m=300
    )
    # values equal the y offset, so a narrow swath keeps only y = 0
    assert np.allclose(narrow.values[1:, 0, 0], 0.0)
    assert narrow.site_attrs["n_sites"][1] == 2
    assert wide.site_attrs["n_sites"][1] == 6  # three rows, two columns
    assert np.allclose(wide.values[1:, 0, 0], 0.0)  # symmetric either side


def test_the_swath_boundary_is_inclusive(scatter):
    p = scatter.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)], spacing_m=200, swath_width_m=200
    )
    assert p.site_attrs["n_sites"][1] == 6  # y = +-100 is exactly on it


#### Bin width
def test_bin_width_defaults_to_the_spacing(line):
    a = line.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)], spacing_m=200, swath_width_m=50
    )
    b = line.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)],
        spacing_m=200,
        swath_width_m=50,
        bin_width_m=200,
    )
    assert np.allclose(a.values, b.values, equal_nan=True)


def test_wider_bins_overlap(line):
    p = line.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)],
        spacing_m=200,
        swath_width_m=50,
        bin_width_m=400,
    )
    assert p.site_attrs["n_sites"][1] == 4  # x = 0..300
    assert np.allclose(p.values[1, 0, 0], np.mean([0, 1, 2, 3]))


def test_narrow_bins_warn_about_the_gaps(line):
    with pytest.warns(UserWarning, match="narrower than spacing_m"):
        line.sample_along(
            vertices=[(0.0, 0.0), (1000.0, 0.0)],
            spacing_m=200,
            swath_width_m=50,
            bin_width_m=50,
        )


#### What the result is for
def test_the_distance_time_image_is_just_values(line):
    p = line.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)], spacing_m=200, swath_width_m=50
    )
    image = p.values[:, :, 0]
    assert image.shape == (p.n_sites, p.n_epochs)
    assert len(p.site_attrs["distance_m"]) == image.shape[0]
    assert len(p.epochs) == image.shape[1]


def test_widths_ride_along_and_survive_subsetting(line):
    p = line.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)],
        spacing_m=200,
        swath_width_m=50,
        bin_width_m=300,
    )
    assert np.allclose(p.site_attrs["bin_width_m"], 300.0)
    assert np.allclose(p.site_attrs["swath_width_m"], 50.0)
    kept = p[p.site_attrs["n_sites"] >= 2]
    assert kept.site_attrs["distance_m"].shape == (kept.n_sites,)


def test_an_empty_station_keeps_its_place(epochs, utm32):
    """A gap along the profile stays where it belongs."""
    x = np.array([0.0, 1000.0])
    pc = PointCollection.from_xy(
        x=x,
        y=np.zeros(2),
        epochs=epochs,
        values=np.ones((2, len(epochs))),
        components=("LOS",),
        crs=utm32,
    )
    p = pc.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)], spacing_m=250, swath_width_m=50
    )
    assert p.n_sites == 5
    assert p.site_attrs["n_sites"].tolist() == [1, 0, 0, 0, 1]
    assert np.isnan(p.values[1:4]).all()
    assert np.allclose(p.coords[2, :2], [500.0, 0.0])  # still on the line


def test_estimator_and_error_options(line):
    med = line.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)],
        spacing_m=400,
        swath_width_m=50,
        estimator="median",
        error="robust",
    )
    assert med.errors is not None
    none = line.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)],
        spacing_m=400,
        swath_width_m=50,
        error=None,
    )
    assert none.errors is None


def test_a_quality_cut_composes_before_the_profile(line):
    good = line[line.site_attrs["coh"] > 0.7]
    p = good.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)], spacing_m=200, swath_width_m=50
    )
    whole = line.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)], spacing_m=200, swath_width_m=50
    )
    assert p.site_attrs["n_sites"].sum() < whole.site_attrs["n_sites"].sum()


#### Geographic coordinates
def test_a_geographic_profile_measures_in_metres(epochs, wgs84):
    # one degree of longitude at 38 N is about 87.8 km
    lon = np.array([21.0, 21.5, 22.0])
    pc = PointCollection.from_lonlat(
        lon=lon,
        lat=np.full(3, 38.0),
        epochs=epochs,
        values=np.ones((3, len(epochs))),
        components=("LOS",),
        crs=wgs84,
    )
    p = pc.sample_along(
        vertices=[(21.0, 38.0), (22.0, 38.0)], spacing_m=43_915, swath_width_m=1000
    )
    assert p.n_sites == 3
    assert np.allclose(p.coords[:, 0], lon, atol=1e-3)
    assert p.site_attrs["n_sites"].tolist() == [1, 1, 1]


#### Argument checks
def test_a_zero_length_line(line):
    with pytest.raises(ValueError, match="zero-length segment"):
        line.sample_along(
            vertices=[(0.0, 0.0), (0.0, 0.0)], spacing_m=100, swath_width_m=50
        )


@pytest.mark.parametrize("name", ["spacing_m", "swath_width_m", "bin_width_m"])
@pytest.mark.parametrize("bad", [0, -5, np.nan])
def test_bad_lengths(line, name, bad):
    kw = dict(vertices=[(0.0, 0.0), (1000.0, 0.0)], spacing_m=200, swath_width_m=50)
    kw[name] = bad
    with pytest.raises(ValueError, match=f"{name} must be positive"):
        line.sample_along(**kw)


def test_arguments_are_keyword_only(line):
    with pytest.raises(TypeError):
        line.sample_along([(0.0, 0.0), (1000.0, 0.0)], 200, 50)


#### Polylines
@pytest.fixture
def corner(epochs, utm32):
    """An L of sites: east along y=0 to x=1000, then north to y=1000."""
    x = np.concatenate([np.arange(0.0, 1100.0, 100.0), np.full(10, 1000.0)])
    y = np.concatenate([np.zeros(11), np.arange(100.0, 1100.0, 100.0)])
    v = np.tile(np.arange(len(x))[:, None] * 1.0, (1, len(epochs)))
    return PointCollection.from_xy(
        x=x, y=y, epochs=epochs, values=v, components=("LOS",), crs=utm32
    )


BEND = [(0.0, 0.0), (1000.0, 0.0), (1000.0, 1000.0)]


def test_stations_follow_the_bend(corner):
    p = corner.sample_along(vertices=BEND, spacing_m=250, swath_width_m=100)
    assert p.n_sites == 9  # 2000 m of polyline at 250 m
    assert np.allclose(p.site_attrs["distance_m"], np.arange(9) * 250.0)
    assert np.allclose(p.coords[:5, 0], [0, 250, 500, 750, 1000])
    assert np.allclose(p.coords[:5, 1], 0.0)
    assert np.allclose(p.coords[4:, 0], 1000.0)  # after the corner
    assert np.allclose(p.coords[4:, 1], [0, 250, 500, 750, 1000])


def test_distance_is_measured_along_the_polyline(corner):
    """Not as the crow flies: the last station is 2000 m along a line whose
    ends are 1414 m apart."""
    p = corner.sample_along(vertices=BEND, spacing_m=250, swath_width_m=100)
    assert p.site_attrs["distance_m"][-1] == pytest.approx(2000.0)
    straight = np.hypot(*(np.array(BEND[-1]) - np.array(BEND[0])))
    assert straight == pytest.approx(1414.2, abs=0.1)


def test_no_site_is_counted_twice_at_a_bend(corner):
    """The reason for projecting onto the nearest segment rather than
    sampling each segment and concatenating."""
    p = corner.sample_along(vertices=BEND, spacing_m=250, swath_width_m=100)
    assert p.site_attrs["n_sites"].sum() == corner.n_sites


def test_a_two_vertex_polyline_is_a_straight_profile(line):
    a = line.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)], spacing_m=200, swath_width_m=50
    )
    b = line.sample_along(
        vertices=np.array([[0.0, 0.0], [1000.0, 0.0]]),
        spacing_m=200,
        swath_width_m=50,
    )
    assert np.allclose(a.values, b.values, equal_nan=True)


def test_a_site_belongs_to_its_nearest_segment(corner):
    """A site just inside the corner is nearer the second leg, so it lands
    there rather than being claimed by both."""
    p = corner.sample_along(vertices=BEND, spacing_m=2000, swath_width_m=4000)
    assert p.n_sites == 2
    assert p.site_attrs["n_sites"].sum() == corner.n_sites


def test_too_few_vertices(line):
    with pytest.raises(ValueError, match=r"at least two corners"):
        line.sample_along(vertices=[(0.0, 0.0)], spacing_m=200, swath_width_m=50)


def test_badly_shaped_vertices(line):
    with pytest.raises(ValueError, match=r"\(V, 2\) array"):
        line.sample_along(vertices=[0.0, 1000.0], spacing_m=200, swath_width_m=50)


def test_a_repeated_vertex(line):
    with pytest.raises(ValueError, match="zero-length segment"):
        line.sample_along(
            vertices=[(0.0, 0.0), (500.0, 0.0), (500.0, 0.0), (1000.0, 0.0)],
            spacing_m=200,
            swath_width_m=50,
        )


# end of file
