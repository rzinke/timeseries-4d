import numpy as np
import pytest

from ts4d import PointCollection


@pytest.fixture
def los(sites, epochs, wgs84):
    """Keyword arguments for a valid single-component collection."""
    return dict(
        coords=np.c_[sites["lon"], sites["lat"]],
        epochs=epochs,
        values=sites["v"],
        components=("LOS",),
        crs=wgs84,
    )


#### Construction
def test_from_lonlat_column_order(sites, epochs, wgs84):
    pc = PointCollection.from_lonlat(
        lon=sites["lon"],
        lat=sites["lat"],
        epochs=epochs,
        values=sites["v"],
        components=("LOS",),
        crs=wgs84,
    )
    assert np.array_equal(pc.coords[:, 0], sites["lon"])
    assert np.array_equal(pc.coords[:, 1], sites["lat"])
    assert np.isnan(pc.coords[:, 2]).all()  # unknown height, not 0


def test_height_lands_in_third_column(sites, epochs, wgs84, rng):
    h = rng.uniform(400, 600, len(sites["lon"]))
    pc = PointCollection.from_lonlat(
        lon=sites["lon"],
        lat=sites["lat"],
        height=h,
        epochs=epochs,
        values=sites["v"],
        components=("LOS",),
        crs=wgs84,
    )
    assert np.array_equal(pc.coords[:, 2], h)


def test_2d_values_become_one_component(los):
    pc = PointCollection(**los)
    assert pc.shape == (1000, 12, 1)


def test_no_copy_of_values(los, sites):
    assert np.shares_memory(PointCollection(**los).values, sites["v"])


def test_integer_values_cast_to_float32(los):
    pc = PointCollection(**{**los, "values": np.zeros((1000, 12), np.int16)})
    assert pc.values.dtype == np.float32


def test_errors_not_allocated_by_default(los):
    assert PointCollection(**los).errors is None


#### Read-only attributes, mutable contents
def test_cannot_rebind_but_can_edit_in_place(los, sites):
    pc = PointCollection(**los)
    with pytest.raises(AttributeError):
        pc.values = np.zeros((1000, 12, 1))
    with pytest.raises(AttributeError):
        pc.crs = None
    pc.values[0, :, 0] = 0.0
    assert (sites["v"][0] == 0).all()  # edit reached the input


#### Components
def test_lookup_by_name_independent_of_order(sites, epochs, wgs84):
    cube = sites["cube"]
    kw = dict(coords=np.c_[sites["lon"], sites["lat"]], epochs=epochs, crs=wgs84)
    enu = PointCollection(values=cube, components=("E", "N", "U"), **kw)
    ue = PointCollection(values=cube[:, :, [2, 0]], components=("U", "E"), **kw)
    assert np.array_equal(enu.get_component("U"), cube[:, :, 2])
    assert np.array_equal(ue.get_component("E"), cube[:, :, 0])


def test_get_component_copy_vs_view(sites, epochs, wgs84):
    pc = PointCollection(
        coords=np.c_[sites["lon"], sites["lat"]],
        epochs=epochs,
        values=sites["cube"].copy(),
        components=("E", "N", "U"),
        crs=wgs84,
    )
    pc.get_component("N")[:] = 0  # copy: no effect
    assert not (pc.values[:, :, 1] == 0).all()
    pc.get_component("N", view=True)[:] = 0  # view: writes through
    assert (pc.values[:, :, 1] == 0).all()


def test_unknown_component(los):
    with pytest.raises(ValueError, match="not present"):
        PointCollection(**los).component_index("Z")


@pytest.mark.parametrize(
    "components, exc",
    [
        ("LOS", TypeError),  # bare string
        (("E", ""), TypeError),  # empty label
        (("E", 1), TypeError),  # non-string label
        (("E", "N"), ValueError),  # wrong count
        (("E", "E"), ValueError),  # duplicate (and wrong count)
    ],
)
def test_bad_components(los, components, exc):
    with pytest.raises(exc):
        PointCollection(**{**los, "components": components})


def test_duplicate_labels_rejected(sites, epochs, wgs84):
    with pytest.raises(ValueError, match="unique"):
        PointCollection(
            coords=np.c_[sites["lon"], sites["lat"]],
            epochs=epochs,
            values=sites["cube"],
            components=("E", "N", "N"),
            crs=wgs84,
        )


def test_components_required(los):
    del los["components"]
    with pytest.raises(TypeError):
        PointCollection(**los)


#### Validation of shapes and epochs
def test_times_must_increase(los, epochs):
    with pytest.raises(ValueError, match="strictly increasing"):
        PointCollection(**{**los, "epochs": epochs[::-1]})


def test_times_reject_nat(los, epochs):
    nat = np.array(["NaT"], dtype="datetime64[D]")
    with pytest.raises(ValueError, match="NaT"):
        PointCollection(**{**los, "epochs": np.concatenate([epochs[:-1], nat])})


def test_site_count_mismatch(los):
    with pytest.raises(ValueError, match="sites"):
        PointCollection(**{**los, "coords": los["coords"][:10]})


def test_errors_shape_mismatch(los, sites):
    with pytest.raises(ValueError, match="errors"):
        PointCollection(**{**los, "errors": sites["v"][:, :5]})


def test_bad_coords_shape(los):
    with pytest.raises(ValueError, match="coords"):
        PointCollection(**{**los, "coords": np.zeros((1000, 4))})


#### CRS argument
def test_crs_required(los):
    del los["crs"]
    with pytest.raises(TypeError):
        PointCollection(**los)


@pytest.mark.parametrize("bad", ["EPSG:4326", None, 4326])
def test_crs_must_be_a_geoprojection(los, bad):
    with pytest.raises(TypeError, match="GeoProjection"):
        PointCollection(**{**los, "crs": bad})


def test_repr_names_crs_and_components(los, undefined_crs):
    assert "LOS" in repr(PointCollection(**los))
    assert "WGS 84" in repr(PointCollection(**los))
    assert "undefined" in repr(PointCollection(**{**los, "crs": undefined_crs}))


#### Longitude / latitude protection
def test_from_lonlat_catches_us_style_swap(epochs, wgs84, rng):
    lon, lat = rng.uniform(-125, -115, 50), rng.uniform(33, 37, 50)
    v = np.zeros((50, 12), np.float32)
    with pytest.raises(ValueError, match="swapped"):
        PointCollection.from_lonlat(
            lon=lat, lat=lon, epochs=epochs, values=v, components=("LOS",), crs=wgs84
        )


def test_from_lonlat_check_works_with_undefined_crs(epochs, undefined_crs, rng):
    lon, lat = rng.uniform(-125, -115, 50), rng.uniform(33, 37, 50)
    v = np.zeros((50, 12), np.float32)
    with pytest.raises(ValueError, match="swapped"):
        PointCollection.from_lonlat(
            lon=lat,
            lat=lon,
            epochs=epochs,
            values=v,
            components=("LOS",),
            crs=undefined_crs,
        )


def test_easting_passed_as_lon(sites, epochs, wgs84, rng):
    with pytest.raises(ValueError, match="easting"):
        PointCollection.from_lonlat(
            lon=rng.uniform(6e5, 7e5, 1000),
            lat=sites["lat"],
            epochs=epochs,
            values=sites["v"],
            components=("LOS",),
            crs=wgs84,
        )


def test_raw_coords_checked_when_crs_geographic(epochs, wgs84, rng):
    xy = np.c_[rng.uniform(33, 37, 50), rng.uniform(-125, -115, 50)]  # lat, lon
    with pytest.raises(ValueError, match="swapped"):
        PointCollection(
            coords=xy,
            epochs=epochs,
            values=np.zeros((50, 12)),
            components=("LOS",),
            crs=wgs84,
        )


def test_projected_coordinates_are_not_range_checked(sites, epochs, utm32, rng):
    pc = PointCollection.from_xy(
        x=rng.uniform(6e5, 7e5, 1000),
        y=rng.uniform(5.3e6, 5.4e6, 1000),
        epochs=epochs,
        values=sites["v"],
        components=("LOS",),
        crs=utm32,
    )
    assert pc.n_sites == 1000


def test_from_lonlat_refuses_projected_crs(sites, epochs, utm32):
    with pytest.raises(ValueError, match="from_xy"):
        PointCollection.from_lonlat(
            lon=sites["lon"],
            lat=sites["lat"],
            epochs=epochs,
            values=sites["v"],
            components=("LOS",),
            crs=utm32,
        )


def test_from_xy_refuses_geographic_crs(sites, epochs, wgs84):
    with pytest.raises(ValueError, match="from_lonlat"):
        PointCollection.from_xy(
            x=sites["lon"],
            y=sites["lat"],
            epochs=epochs,
            values=sites["v"],
            components=("LOS",),
            crs=wgs84,
        )


def test_coordinate_arguments_are_keyword_only(sites, epochs, wgs84):
    with pytest.raises(TypeError):
        PointCollection.from_lonlat(
            sites["lon"],
            sites["lat"],
            epochs=epochs,
            values=sites["v"],
            components=("LOS",),
            crs=wgs84,
        )


def test_lonlat_length_mismatch(sites, epochs, wgs84):
    with pytest.raises(ValueError, match="equal length"):
        PointCollection.from_lonlat(
            lon=sites["lon"],
            lat=sites["lat"][:5],
            epochs=epochs,
            values=sites["v"],
            components=("LOS",),
            crs=wgs84,
        )


def test_known_limit_in_range_swap_is_not_caught(sites, epochs, wgs84):
    """Documents a limitation: a Munich-style swap is still valid degrees."""
    pc = PointCollection.from_lonlat(
        lon=sites["lat"],
        lat=sites["lon"],
        epochs=epochs,
        values=sites["v"],
        components=("LOS",),
        crs=wgs84,
    )
    assert pc.n_sites == 1000  # passes, wrongly


#### Per-site attributes
@pytest.fixture
def attrs(rng):
    return {
        "coh": rng.uniform(0, 1, 1000).astype(np.float32),
        "flag": rng.integers(0, 4, 1000).astype(np.uint8),
    }


def test_site_attrs_default_is_empty(los):
    assert dict(PointCollection(**los).site_attrs) == {}


def test_site_attrs_keep_dtype_and_are_not_copied(los, attrs):
    pc = PointCollection(**los, site_attrs=attrs)
    assert pc.site_attrs["flag"].dtype == np.uint8  # not cast to float
    assert pc.site_attrs["coh"].dtype == np.float32
    assert np.shares_memory(pc.site_attrs["coh"], attrs["coh"])


def test_site_attrs_work_as_masks(los, attrs):
    pc = PointCollection(**los, site_attrs=attrs)
    good = pc.site_attrs["coh"] > 0.7
    assert good.shape == (1000,) and good.dtype == bool
    assert pc.site_attrs["flag"][good].shape == (good.sum(),)


def test_site_attrs_cannot_be_rebound_or_extended(los, attrs):
    pc = PointCollection(**los, site_attrs=attrs)
    with pytest.raises(AttributeError):
        pc.site_attrs = {}
    with pytest.raises(TypeError):
        pc.site_attrs["new"] = np.zeros(1000)
    with pytest.raises(TypeError):
        del pc.site_attrs["coh"]


def test_site_attr_contents_can_be_edited_in_place(los, attrs):
    pc = PointCollection(**los, site_attrs=attrs)
    pc.site_attrs["flag"][:] = 7
    assert (attrs["flag"] == 7).all()  # reached the input


def test_callers_dict_is_copied(los, attrs):
    pc = PointCollection(**los, site_attrs=attrs)
    attrs["extra"] = np.zeros(1000)
    attrs.pop("coh")
    assert set(pc.site_attrs) == {"coh", "flag"}


def test_site_attr_wrong_length(los, attrs):
    attrs["flag"] = attrs["flag"][:10]
    with pytest.raises(ValueError, match="'flag'.*one value per site"):
        PointCollection(**los, site_attrs=attrs)


def test_site_attr_must_be_one_dimensional(los):
    with pytest.raises(ValueError, match="'two_d'"):
        PointCollection(**los, site_attrs={"two_d": np.zeros((1000, 2))})


@pytest.mark.parametrize("name", ["", "  ", 1, None])
def test_site_attr_names_must_be_nonempty_strings(los, name):
    with pytest.raises(TypeError, match="names"):
        PointCollection(**los, site_attrs={name: np.zeros(1000)})


def test_site_attrs_pass_through_the_named_constructors(
    sites, epochs, wgs84, utm32, attrs, rng
):
    a = PointCollection.from_lonlat(
        lon=sites["lon"],
        lat=sites["lat"],
        epochs=epochs,
        values=sites["v"],
        components=("LOS",),
        crs=wgs84,
        site_attrs=attrs,
    )
    b = PointCollection.from_xy(
        x=rng.uniform(6e5, 7e5, 1000),
        y=rng.uniform(5.3e6, 5.4e6, 1000),
        epochs=epochs,
        values=sites["v"],
        components=("LOS",),
        crs=utm32,
        site_attrs=attrs,
    )
    assert set(a.site_attrs) == set(b.site_attrs) == {"coh", "flag"}


def test_repr_counts_site_attrs(los, attrs):
    assert "2 site attrs" in repr(PointCollection(**los, site_attrs=attrs))
    assert "0 site attrs" in repr(PointCollection(**los))


#### Site names
def test_names_are_validated_not_coerced(epochs, utm32):
    def build(names):
        n = len(names)
        return PointCollection.from_xy(
            x=np.arange(n, dtype=float),
            y=np.zeros(n),
            epochs=epochs,
            values=np.ones((n, len(epochs), 1)),
            components=("LOS",),
            crs=utm32,
            site_attrs={"name": np.array(names)},
        )

    pc = build(["ARSA00AUT", "ZIMM", "GRAZ"])
    assert pc.site_attrs["name"].dtype == np.dtype("<U9")
    assert pc.site_index("ZIMM") == 1

    with pytest.raises(ValueError, match="at most 9 characters"):
        build(["TOOLONGNAME", "B", "C"])
    with pytest.raises(ValueError, match="must be unique"):
        build(["A", "A", "C"])
    with pytest.raises(ValueError, match="are empty"):
        build(["A", "  ", "C"])
    with pytest.raises(TypeError, match="must hold strings"):
        build([1, 2, 3])


def test_site_index_without_names(epochs, utm32):
    pc = PointCollection.from_xy(
        x=np.zeros(2),
        y=np.zeros(2),
        epochs=epochs,
        values=np.ones((2, len(epochs), 1)),
        components=("LOS",),
        crs=utm32,
    )
    with pytest.raises(ValueError, match="no site names"):
        pc.site_index("ARSA")


def test_site_index_on_a_missing_name(epochs, utm32):
    pc = PointCollection.from_xy(
        x=np.arange(2, dtype=float),
        y=np.zeros(2),
        epochs=epochs,
        values=np.ones((2, len(epochs), 1)),
        components=("LOS",),
        crs=utm32,
        site_attrs={"name": np.array(["ARSA", "ZIMM"])},
    )
    with pytest.raises(ValueError, match="site 'NOPE' not present"):
        pc.site_index("NOPE")


def test_samplers_take_extra_site_attrs(epochs, utm32):
    n = 60
    pc = PointCollection.from_xy(
        x=np.linspace(0.0, 1000.0, n),
        y=np.zeros(n),
        epochs=epochs,
        values=np.ones((n, len(epochs), 1)),
        components=("LOS",),
        crs=utm32,
    )
    at = pc.sample_at(
        x=np.array([100.0, 500.0]),
        y=np.zeros(2),
        radius_m=80,
        site_attrs={"name": ["ARSA", "ZIMM"]},
    )
    assert at.site_index("ZIMM") == 1
    assert "n_sites" in at.site_attrs  # what the sampler records survives

    along = pc.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)],
        spacing_m=500,
        swath_width_m=100,
        site_attrs={"name": ["P1", "P2", "P3"]},
    )
    assert along.site_index("P3") == 2
    assert "distance_m" in along.site_attrs


def test_extra_site_attrs_cannot_shadow_the_recorded_ones(epochs, utm32):
    n = 20
    pc = PointCollection.from_xy(
        x=np.linspace(0.0, 1000.0, n),
        y=np.zeros(n),
        epochs=epochs,
        values=np.ones((n, len(epochs), 1)),
        components=("LOS",),
        crs=utm32,
    )
    with pytest.raises(ValueError, match="may not override.*n_sites"):
        pc.sample_at(
            x=np.array([100.0]),
            y=np.zeros(1),
            radius_m=80,
            site_attrs={"n_sites": [1]},
        )
    with pytest.raises(ValueError, match="one value per station"):
        pc.sample_at(
            x=np.array([100.0, 500.0]),
            y=np.zeros(2),
            radius_m=80,
            site_attrs={"name": ["ONLYONE"]},
        )
    # scalar x and y sample one site, so each extra value must be one value
    one = pc.sample_at(x=100.0, y=0.0, radius_m=80, site_attrs={"name": "ARSA"})
    assert one.name == "ARSA"
    assert one.attrs["name"] == "ARSA"
    with pytest.raises(ValueError, match="must be one value"):
        pc.sample_at(x=100.0, y=0.0, radius_m=80, site_attrs={"name": ["A", "B"]})


# end of file
