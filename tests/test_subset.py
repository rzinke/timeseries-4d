import numpy as np
import pytest

from ts4d import PointCollection, PointSeries


@pytest.fixture
def pc(sites, epochs, wgs84, rng):
    n = len(sites["lon"])
    return PointCollection.from_lonlat(
        lon=sites["lon"],
        lat=sites["lat"],
        height=rng.uniform(400, 600, n),
        epochs=epochs,
        values=sites["v"],
        errors=sites["v"] * 0.1,
        components=("LOS",),
        crs=wgs84,
        site_attrs={
            "flag": rng.integers(0, 4, n).astype(np.uint8),
            "coh": rng.uniform(0, 1, n).astype(np.float32),
        },
    )


#### pc[mask] and friends
def test_mask_cuts_everything_together(pc):
    mask = pc.site_attrs["coh"] > 0.5
    sub = pc[mask]
    assert isinstance(sub, PointCollection) and sub.n_sites == mask.sum()
    assert np.array_equal(sub.coords, pc.coords[mask], equal_nan=True)
    assert np.array_equal(sub.values, pc.values[mask])
    assert np.array_equal(sub.errors, pc.errors[mask])
    for name in ("flag", "coh"):
        assert np.array_equal(sub.site_attrs[name], pc.site_attrs[name][mask])
    assert sub.site_attrs["flag"].dtype == np.uint8
    assert sub.crs is pc.crs and sub.components == pc.components
    assert np.array_equal(sub.epochs, pc.epochs)


def test_integer_list_keeps_the_order_given(pc):
    sub = pc[[5, 1, 3]]
    assert np.array_equal(sub.coords, pc.coords[[5, 1, 3]], equal_nan=True)
    assert np.array_equal(sub.site_attrs["flag"], pc.site_attrs["flag"][[5, 1, 3]])


def test_slice_is_a_copy_not_a_view(pc):
    sub = pc[2:6]
    assert sub.n_sites == 4
    assert not np.shares_memory(sub.values, pc.values)
    before = pc.values[2, 0, 0]
    sub.values[0, 0, 0] = 1e9
    assert pc.values[2, 0, 0] == before  # the parent is untouched


def test_empty_selections(pc):
    assert pc[[]].n_sites == 0
    assert pc[np.zeros(pc.n_sites, bool)].shape == (0, pc.n_epochs, 1)
    assert pc[[]].site_attrs["flag"].shape == (0,)


def test_negative_index_slice_step(pc):
    assert np.array_equal(pc[::-1].coords, pc.coords[::-1], equal_nan=True)


def test_subset_of_a_collection_without_errors(sites, epochs, wgs84):
    pc = PointCollection.from_lonlat(
        lon=sites["lon"],
        lat=sites["lat"],
        epochs=epochs,
        values=sites["v"],
        components=("LOS",),
        crs=wgs84,
    )
    assert pc[:3].errors is None


def test_tuple_index_is_refused(pc):
    with pytest.raises(TypeError, match="index sites only"):
        pc[3, 5]


def test_wrong_length_mask(pc):
    with pytest.raises(IndexError, match="boolean mask"):
        pc[np.ones(pc.n_sites - 1, bool)]


def test_float_index_is_refused(pc):
    with pytest.raises(TypeError, match="dtype float"):
        pc[np.array([1.0, 2.0])]


def test_2d_index_array_is_refused(pc):
    with pytest.raises(IndexError, match="1D"):
        pc[np.array([[0, 1], [2, 3]])]


#### pc[i] -> PointSeries
def test_integer_gives_a_point_series(pc):
    s = pc[3]
    assert isinstance(s, PointSeries)
    assert np.array_equal(s.coords, pc.coords[3], equal_nan=True)
    assert np.array_equal(s.values, pc.values[3]) and s.values.shape == (pc.n_epochs, 1)
    assert np.array_equal(s.errors, pc.errors[3])
    assert s.attrs["flag"] == pc.site_attrs["flag"][3]
    assert s.attrs["flag"].dtype == np.uint8
    assert s.crs is pc.crs and s.components == ("LOS",)


def test_negative_integer_and_numpy_integer(pc):
    assert np.array_equal(pc[-1].values, pc.values[-1])
    assert np.array_equal(pc[np.int64(2)].values, pc.values[2])


def test_integer_out_of_range(pc):
    with pytest.raises(IndexError, match="out of range"):
        pc[pc.n_sites]


def test_a_series_is_a_copy(pc):
    s = pc[3]
    assert not np.shares_memory(s.values, pc.values)
    before = pc.values[3, 0, 0]
    s.values[0, 0] = 1e9
    assert pc.values[3, 0, 0] == before


def test_iteration_gives_series(pc):
    first = next(iter(pc))
    assert isinstance(first, PointSeries)


def test_boolean_scalar_is_not_an_integer(pc):
    with pytest.raises((IndexError, TypeError)):
        pc[True]


def test_get_component_and_repr(pc):
    s = pc[0]
    assert s.get_component("LOS").shape == (pc.n_epochs,)
    assert not np.shares_memory(s.get_component("LOS"), s.values)
    assert np.shares_memory(s.get_component("LOS", view=True), s.values)
    with pytest.raises(ValueError, match="component 'E' not present"):
        s.get_component("E")
    assert "PointSeries" in repr(s) and "LOS" in repr(s)


#### Direct construction
def test_series_built_directly(epochs, wgs84):
    s = PointSeries(
        coords=[10.5, 48.0],
        epochs=epochs,
        values=np.arange(12.0),
        components=("LOS",),
        crs=wgs84,
        attrs={"flag": 2},
    )
    assert s.shape == (12, 1) and np.isnan(s.coords[2])
    assert s.attrs["flag"] == 2


def test_series_follows_the_collections_rules(epochs, wgs84):
    ok = dict(epochs=epochs, components=("LOS",), crs=wgs84)
    with pytest.raises(ValueError, match="latitude|lat"):
        PointSeries(coords=[10.5, 148.0], values=np.zeros(12), **ok)  # swapped/invalid
    with pytest.raises(ValueError, match="values has shape"):
        PointSeries(coords=[10.5, 48.0], values=np.zeros(11), **ok)
    with pytest.raises(ValueError, match="component labels"):
        PointSeries(
            coords=[10.5, 48.0],
            values=np.zeros(12),
            epochs=epochs,
            components=("E", "N"),
            crs=wgs84,
        )
    with pytest.raises(TypeError):
        PointSeries(
            coords=[10.5, 48.0],
            values=np.zeros(12),
            epochs=epochs,
            components=("LOS",),
            crs="EPSG:4326",
        )


def test_series_attrs_must_be_scalars(epochs, wgs84):
    with pytest.raises(ValueError, match="single value"):
        PointSeries(
            coords=[10.5, 48.0],
            epochs=epochs,
            values=np.zeros(12),
            components=("LOS",),
            crs=wgs84,
            attrs={"flag": [1, 2]},
        )


def test_series_attrs_are_read_only(pc):
    with pytest.raises(TypeError):
        pc[0].attrs["flag"] = 3


def test_series_values_are_editable_in_place_but_not_reassignable(pc):
    s = pc[0]
    s.values[0, 0] = 5.0
    with pytest.raises(AttributeError):
        s.values = np.zeros_like(s.values)


#### Time subsetting
def test_select_times_start_stop_half_open(pc):
    t = pc.epochs
    sub = pc.select_epochs(start=t[2], stop=t[7])
    assert np.array_equal(sub.epochs, t[2:7])  # stop excluded
    assert np.array_equal(sub.values, pc.values[:, 2:7])
    assert np.array_equal(sub.errors, pc.errors[:, 2:7])
    assert sub.n_sites == pc.n_sites


def test_select_times_every_applies_after_start_stop(pc):
    t = pc.epochs
    sub = pc.select_epochs(start=t[1], every=3)
    assert np.array_equal(sub.epochs, t[1:][::3])
    assert np.array_equal(sub.values, pc.values[:, 1:][:, ::3])


def test_select_times_accepts_month_strings(pc):
    sub = pc.select_epochs(start="2018-02", stop="2018-03")
    assert 0 < sub.n_epochs < pc.n_epochs
    assert (
        (sub.epochs >= np.datetime64("2018-02-01"))
        & (sub.epochs < np.datetime64("2018-03-01"))
    ).all()


def test_select_times_leaves_sites_untouched_and_copies(pc):
    sub = pc.select_epochs(every=2)
    assert np.array_equal(sub.coords, pc.coords, equal_nan=True)
    assert np.array_equal(sub.site_attrs["flag"], pc.site_attrs["flag"])
    assert sub.site_attrs["flag"].dtype == np.uint8
    assert sub.crs is pc.crs and sub.components == pc.components
    for a, b in [
        (sub.values, pc.values),
        (sub.coords, pc.coords),
        (sub.site_attrs["coh"], pc.site_attrs["coh"]),
    ]:
        assert not np.shares_memory(a, b)
    before = pc.values[0, 0, 0]
    sub.values[0, 0, 0] = 1e9
    assert pc.values[0, 0, 0] == before


def test_select_times_without_errors(sites, epochs, wgs84):
    pc = PointCollection.from_lonlat(
        lon=sites["lon"],
        lat=sites["lat"],
        epochs=epochs,
        values=sites["v"],
        components=("LOS",),
        crs=wgs84,
    )
    assert pc.select_epochs(every=2).errors is None


def test_select_times_no_arguments_is_a_copy(pc):
    sub = pc.select_epochs()
    assert np.array_equal(sub.values, pc.values) and sub is not pc


def test_select_times_zero_epochs_raises_with_the_span(pc):
    with pytest.raises(ValueError, match="no epochs between.*spans 2018-01-03"):
        pc.select_epochs(start="2030-01-01")


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2"])
def test_select_times_bad_every(pc, bad):
    with pytest.raises(ValueError, match="every must be an integer >= 1"):
        pc.select_epochs(every=bad)


def test_select_times_is_keyword_only(pc):
    with pytest.raises(TypeError):
        pc.select_epochs("2018-02")


def test_select_times_composes_with_site_subsetting(pc):
    a = pc[:5].select_epochs(every=2)
    b = pc.select_epochs(every=2)[:5]
    assert np.array_equal(a.values, b.values) and np.array_equal(a.epochs, b.epochs)


# end of file
