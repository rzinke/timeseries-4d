import numpy as np
import pytest

from ts4d import PointCollection


@pytest.fixture
def geo(epochs, wgs84):
    return PointCollection.from_lonlat(
        lon=np.array([21.0, 21.1]),
        lat=np.array([38.0, 38.1]),
        height=np.array([100.0, 200.0]),
        epochs=epochs,
        values=np.ones((2, len(epochs))),
        components=("LOS",),
        crs=wgs84,
    )


@pytest.fixture
def utm(epochs, utm32):
    return PointCollection.from_xy(
        x=np.array([500_000.0, 510_000.0]),
        y=np.array([4e6, 4e6]),
        epochs=epochs,
        values=np.ones((2, len(epochs))),
        components=("LOS",),
        crs=utm32,
    )


#### x, y, z
def test_xyz_are_the_coordinate_columns(geo):
    assert np.array_equal(geo.x, geo.coords[:, 0])
    assert np.array_equal(geo.y, geo.coords[:, 1])
    assert np.array_equal(geo.z, geo.coords[:, 2])
    assert np.allclose(geo.z, [100.0, 200.0])


def test_xyz_work_whatever_the_crs(utm):
    assert np.allclose(utm.x, [500_000, 510_000])
    assert np.isnan(utm.z).all()


def test_accessors_are_views_not_copies(geo):
    assert np.shares_memory(geo.x, geo.coords)


def test_accessors_cannot_be_reassigned(geo):
    with pytest.raises(AttributeError):
        geo.x = np.zeros(2)


#### crs_kind
def test_crs_kind_reports_what_x_and_y_mean(geo, utm):
    assert geo.crs_kind == "geographic"
    assert utm.crs_kind == "projected"


def test_crs_kind_on_an_undefined_crs(epochs, undefined_crs):
    pc = PointCollection(
        coords=np.array([[21.0, 38.0], [21.1, 38.1]]),
        epochs=epochs,
        values=np.ones((2, len(epochs))),
        components=("LOS",),
        crs=undefined_crs,
    )
    assert pc.crs_kind == "undefined"


def test_there_is_no_lon_lat_pair(geo):
    """x and y are the accessors; crs_kind is how you check what they mean."""
    assert not hasattr(geo, "lon") and not hasattr(geo, "lat")


def test_a_series_reports_its_crs_kind(geo):
    assert geo[0].crs_kind == "geographic"


def test_a_series_carries_the_accessors(geo):
    s = geo[0]
    assert s.x == pytest.approx(21.0) and s.y == pytest.approx(38.0)
    assert s.z == pytest.approx(100.0)


#### epoch_index
def test_epoch_index_finds_a_date(geo):
    i = geo.epoch_index(geo.epochs[2])
    assert i == 2 and geo.epochs[i] == geo.epochs[2]


def test_epoch_index_accepts_a_string(geo):
    assert geo.epoch_index(str(geo.epochs[1])) == 1


def test_epoch_index_names_the_nearest_when_it_misses(geo):
    missing = geo.epochs[1] + np.timedelta64(1, "D")
    with pytest.raises(ValueError, match="is not in this collection.*nearest"):
        geo.epoch_index(missing)


def test_epoch_index_past_the_end(geo):
    with pytest.raises(ValueError, match="not in this collection"):
        geo.epoch_index("2099-01-01")


def test_epoch_index_pairs_with_component_index(geo):
    t = geo.epoch_index(geo.epochs[1])
    k = geo.component_index("LOS")
    assert geo.values[:, t, k].shape == (geo.n_sites,)


def test_a_series_has_epoch_index_too(geo):
    s = geo[0]
    assert s.epoch_index(s.epochs[2]) == 2
    with pytest.raises(ValueError, match="not in this series"):
        s.epoch_index("2099-01-01")


#### Grid edges and centers
def test_grid_edges_bound_the_cells(utm):
    g = utm.to_grid(utm.values[:, 0, 0], cell_size=5000)
    x_edges, y_edges = g.edges
    ny, nx = g.shape
    assert x_edges.shape == (nx + 1,) and y_edges.shape == (ny + 1,)
    assert x_edges[0] == g.bounds[0] and x_edges[-1] == g.bounds[2]
    assert y_edges[0] == g.bounds[3] and y_edges[-1] == g.bounds[1]
    assert (np.diff(y_edges) < 0).all()  # north first


def test_grid_centers_sit_between_the_edges(utm):
    g = utm.to_grid(utm.values[:, 0, 0], cell_size=5000)
    x_c, y_c = g.centers
    x_e, y_e = g.edges
    ny, nx = g.shape
    assert x_c.shape == (nx,) and y_c.shape == (ny,)
    assert np.allclose(x_c, 0.5 * (x_e[:-1] + x_e[1:]))
    assert x_c[0] == pytest.approx(x_e[0] + g.cell_size[0] / 2)


def test_edges_match_what_pcolormesh_needs(utm):
    g = utm.to_grid(utm.values[:, 0, 0], cell_size=5000)
    x_edges, y_edges = g.edges
    # pcolormesh(X, Y, C) with C of shape (ny, nx) wants edges one longer
    assert (len(y_edges), len(x_edges)) == (
        g.values.shape[0] + 1,
        g.values.shape[1] + 1,
    )


#### Positions cannot be changed in place
def test_coords_cannot_be_written_through(geo):
    with pytest.raises(ValueError, match="read-only"):
        geo.coords[0, 0] = 99.0


def test_the_accessors_cannot_be_written_through_either(geo):
    for name in ("x", "y", "z"):
        with pytest.raises(ValueError, match="read-only"):
            getattr(geo, name)[0] = 99.0


def test_the_classic_footgun_is_closed(geo):
    """`lon += offset` on a view would otherwise move the whole collection."""
    lon = geo.x
    with pytest.raises(ValueError, match="read-only"):
        lon += 1.0
    assert geo.coords[0, 0] == pytest.approx(21.0)


def test_a_copy_is_still_yours_to_edit(geo):
    lon = geo.x.copy()
    lon += 1.0
    assert lon[0] == pytest.approx(22.0)
    assert geo.coords[0, 0] == pytest.approx(21.0)


def test_values_stay_editable_in_place(geo):
    """Correcting a measurement is ordinary; moving a site is not."""
    geo.values[0, 0, 0] = 5.0
    assert geo.values[0, 0, 0] == 5.0


def test_the_constructors_do_not_freeze_the_caller_array(epochs, wgs84):
    mine = np.array([[21.0, 38.0, np.nan], [21.1, 38.1, np.nan]])
    PointCollection(
        coords=mine,
        epochs=epochs,
        values=np.ones((2, len(epochs))),
        components=("LOS",),
        crs=wgs84,
    )
    mine[0, 0] = 99.0  # still my array, still writable
    assert mine[0, 0] == 99.0


def test_a_series_position_is_read_only(geo):
    with pytest.raises(ValueError, match="read-only"):
        geo[0].coords[0] = 99.0


#### get_error, the counterpart to get_component
@pytest.fixture
def with_errors(epochs, wgs84):
    n, T = 3, len(epochs)
    v = np.arange(float(n * T * 2)).reshape(n, T, 2)
    return PointCollection.from_lonlat(
        lon=np.array([21.0, 21.1, 21.2]),
        lat=np.full(3, 38.0),
        epochs=epochs,
        values=v,
        errors=v * 0.1,
        components=("E", "U"),
        crs=wgs84,
    )


def test_get_error_mirrors_get_component(with_errors):
    val = with_errors.get_component("U")
    err = with_errors.get_error("U")
    assert val.shape == err.shape == (with_errors.n_sites, with_errors.n_epochs)
    assert np.allclose(err, val * 0.1)


def test_get_error_copies_by_default(with_errors):
    assert not np.shares_memory(with_errors.get_error("E"), with_errors.errors)
    assert np.shares_memory(with_errors.get_error("E", view=True), with_errors.errors)


def test_get_error_picks_the_named_component(with_errors):
    assert np.allclose(with_errors.get_error("E"), with_errors.errors[:, :, 0])
    assert np.allclose(with_errors.get_error("U"), with_errors.errors[:, :, 1])


def test_get_error_rejects_an_unknown_component(with_errors):
    with pytest.raises(ValueError, match="component 'LOS' not present"):
        with_errors.get_error("LOS")


def test_get_error_without_errors_says_where_they_come_from(geo):
    assert geo.errors is None
    with pytest.raises(ValueError, match="no errors.*reduce_sites"):
        geo.get_error("LOS")


def test_a_series_has_get_error_too(with_errors):
    s = with_errors[1]
    assert np.allclose(s.get_error("U"), s.errors[:, 1])
    assert not np.shares_memory(s.get_error("U"), s.errors)


def test_a_series_without_errors(geo):
    with pytest.raises(ValueError, match="this series has no errors"):
        geo[0].get_error("LOS")


def test_both_classes_reject_an_unknown_component_the_same_way(with_errors):
    """One exception type and one wording, so either class can be caught."""
    pair = (with_errors, with_errors[0])
    messages = []
    for obj in pair:
        for method in ("component_index", "get_component", "get_error"):
            with pytest.raises(ValueError) as caught:
                getattr(obj, method)("nope")
            messages.append(str(caught.value))
    assert len(set(messages)) == 1
    assert "component 'nope' not present" in messages[0]


#### get_field: one component, one epoch
def test_get_field_returns_one_value_per_site(with_errors):
    date = with_errors.epochs[1]
    f = with_errors.get_field(component="U", epoch=date)
    assert f.shape == (with_errors.n_sites,)
    assert np.allclose(f, with_errors.values[:, 1, 1])


def test_get_field_matches_the_long_form(with_errors):
    date = with_errors.epochs[2]
    long_form = with_errors.values[
        :, with_errors.epoch_index(date), with_errors.component_index("E")
    ]
    assert np.allclose(with_errors.get_field(component="E", epoch=date), long_form)


def test_get_field_accepts_a_date_string(with_errors):
    date = str(with_errors.epochs[0])
    assert np.allclose(
        with_errors.get_field(component="E", epoch=date), with_errors.values[:, 0, 0]
    )


def test_get_field_selectors_cannot_be_transposed(with_errors):
    """Both are keyword-only, so there is no order to get wrong."""
    with pytest.raises(TypeError):
        with_errors.get_field("E", with_errors.epochs[0])


def test_get_field_requires_both_selectors(with_errors):
    with pytest.raises(TypeError):
        with_errors.get_field(component="E")
    with pytest.raises(TypeError):
        with_errors.get_field(epoch=with_errors.epochs[0])


def test_get_field_refuses_a_position_as_an_epoch(with_errors):
    with pytest.raises(ValueError, match="not in this collection"):
        with_errors.get_field(component="E", epoch=1)


def test_get_field_copies_by_default(with_errors):
    date = with_errors.epochs[0]
    assert not np.shares_memory(
        with_errors.get_field(component="E", epoch=date), with_errors.values
    )
    assert np.shares_memory(
        with_errors.get_field(component="E", epoch=date, view=True), with_errors.values
    )


def test_get_error_field_mirrors_it(with_errors):
    date = with_errors.epochs[1]
    val = with_errors.get_field(component="U", epoch=date)
    err = with_errors.get_error_field(component="U", epoch=date)
    assert err.shape == val.shape
    assert np.allclose(err, val * 0.1)


def test_get_error_field_without_errors(geo):
    with pytest.raises(ValueError, match="no errors"):
        geo.get_error_field(component="LOS", epoch=geo.epochs[0])


def test_get_field_feeds_to_grid(with_errors):
    g = with_errors.to_grid(
        with_errors.get_field(component="E", epoch=with_errors.epochs[0]),
        cell_size=0.05,
    )
    assert np.isfinite(g.values).any()


def test_get_component_is_still_every_epoch(with_errors):
    """The two names say what they return: a field is one epoch, a
    component is all of them."""
    assert with_errors.get_component("E").shape == (
        with_errors.n_sites,
        with_errors.n_epochs,
    )
    assert "epoch" not in str(PointCollection.get_component.__code__.co_varnames)


# end of file
