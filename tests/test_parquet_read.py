import numpy as np
import pytest

pq = pytest.importorskip("pyarrow.parquet")
from ts4d import PointCollection
from ts4d.io.parquet import ParquetSource

RG = 1000
BOX = (10.6, 47.7, 10.9, 48.0)


def reads(src, **kw):
    """Read, return (collection, selection)."""
    sel = src.select(**{k: kw.pop(k) for k in ("bbox", "start", "stop", "every", "sites")
                        if k in kw})
    return src.read(sel, **kw), sel


@pytest.fixture
def mock(make_parquet, wgs84):
    f = make_parquet()
    with ParquetSource(f["path"]) as s:
        yield s, f["truth"], wgs84


#### Values land where they should
def test_read_everything_matches_the_truth(mock):
    src, t, crs = mock
    pc, sel = reads(src, crs=crs, components=("LOS",))
    assert isinstance(pc, PointCollection)
    assert pc.shape == (5000, 8, 1) and pc.values.dtype == np.float32
    assert np.array_equal(pc.values[:, :, 0], t["values"])           # chronological
    assert np.array_equal(pc.coords[:, 0], t["lon"])
    assert np.array_equal(pc.coords[:, 1], t["lat"])
    assert np.array_equal(pc.epochs, t["epochs"])


def test_spatial_and_temporal_subset_matches_the_truth(mock):
    src, t, crs = mock
    pc, sel = reads(src, bbox=BOX, start="2018-02", stop="2018-04", every=2,
                    crs=crs, components=("LOS",))
    assert 0 < pc.n_sites < 5000 and 0 < pc.n_epochs < 8
    assert np.array_equal(pc.values[:, :, 0], t["values"][np.ix_(sel.sites, sel.epoch_indices)])
    assert np.array_equal(pc.coords[:, 0], t["lon"][sel.sites])
    assert np.array_equal(pc.epochs, t["epochs"][sel.epoch_indices])
    assert (pc.coords[:, 0] >= BOX[0]).all() and (pc.coords[:, 0] <= BOX[2]).all()


def test_nulls_become_nan(make_parquet, wgs84):
    f = make_parquet(null_fraction=0.1)
    with ParquetSource(f["path"]) as src:
        pc, _ = reads(src, crs=wgs84, components=("LOS",))
    expected = np.where(f["truth"]["null_mask"], np.nan, f["truth"]["values"])
    assert np.array_equal(pc.values[:, :, 0], expected, equal_nan=True)
    assert np.isnan(pc.values).any()


def test_selection_across_several_row_groups_keeps_site_order(mock):
    src, t, crs = mock
    sites = np.array([4999, 0, 1500, 1001, 2999])                    # five different groups
    pc, sel = reads(src, sites=sites, crs=crs, components=("LOS",))
    assert sel.sites.tolist() == [0, 1001, 1500, 2999, 4999]
    assert np.array_equal(pc.coords[:, 0], t["lon"][sel.sites])


#### Only what is needed is read
def spy_on_reads(monkeypatch):
    calls, original = [], pq.ParquetFile.read_row_group

    def spy(self, i, columns=None, *args, **kwargs):
        calls.append((i, tuple(columns)))
        return original(self, i, columns, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", spy)
    return calls


def test_reads_only_the_touched_groups_and_the_chosen_columns(make_parquet, wgs84, monkeypatch):
    f = make_parquet(name="sorted.parquet", sort_by_lon=True)
    with ParquetSource(f["path"]) as src:
        src.coords                                   # build the index first
        calls = spy_on_reads(monkeypatch)
        sel = src.select(bbox=(10.5, 47.5, 10.6, 48.5), start="2018-02", every=2)
        pc = src.read(sel, crs=wgs84, components=("LOS",), attrs=["flag"])
    assert sel.row_groups.tolist() == [0]
    assert [i for i, _ in calls] == [0]              # one group, not five
    wanted = {src.epoch_columns[j] for j in sel.epoch_indices} | {"flag"}
    assert set(calls[0][1]) == wanted                # no other epoch, no other attribute
    assert pc.n_sites == sel.n_sites


def test_coordinates_are_not_read_a_second_time(make_parquet, wgs84, monkeypatch):
    f = make_parquet()
    with ParquetSource(f["path"]) as src:
        calls = spy_on_reads(monkeypatch)
        src.read(src.select(bbox=BOX), crs=wgs84, components=("LOS",))
    # The geometry column is read once per row group, by the index build,
    # and never again by read()
    assert sum("geometry" in cols for _, cols in calls) == src.n_row_groups


def test_empty_selection_reads_nothing_and_returns_an_empty_collection(make_parquet, wgs84, monkeypatch):
    f = make_parquet()
    with ParquetSource(f["path"]) as src:
        src.coords
        calls = spy_on_reads(monkeypatch)
        pc = src.read(src.select(sites=[]), crs=wgs84, components=("LOS",), attrs=["flag"])
    assert calls == []
    assert pc.shape == (0, 8, 1) and pc.site_attrs["flag"].shape == (0,)
    assert pc.site_attrs["flag"].dtype == np.uint8


def test_verbose_reports_each_row_group(mock, capsys):
    src, _, crs = mock
    src.read(src.select(), crs=crs, components=("LOS",), verbose=True)
    out = capsys.readouterr().out
    assert out.count("Reading row group") == 5 and "5/5" in out


#### Attributes
def test_attributes_keep_their_dtype(mock):
    src, t, crs = mock
    pc, sel = reads(src, bbox=BOX, crs=crs, components=("LOS",),
                    attrs=["flag", "defo_lin_EURA"])
    assert pc.site_attrs["flag"].dtype == np.uint8                   # not cast to float
    assert pc.site_attrs["defo_lin_EURA"].dtype == np.float32
    assert np.array_equal(pc.site_attrs["flag"], t["attrs"]["flag"][sel.sites])
    assert np.array_equal(pc.site_attrs["defo_lin_EURA"], t["attrs"]["defo_lin_EURA"][sel.sites])


def test_only_the_named_attributes_are_loaded(mock):
    src, _, crs = mock
    pc, _ = reads(src, crs=crs, components=("LOS",))
    assert dict(pc.site_attrs) == {}
    pc, _ = reads(src, crs=crs, components=("LOS",), attrs=["flag"])
    assert set(pc.site_attrs) == {"flag"}


def test_integer_attribute_with_nulls_becomes_float_with_nan(make_parquet, wgs84):
    f = make_parquet(flag_nulls=True)
    with ParquetSource(f["path"]) as src:
        pc, _ = reads(src, crs=wgs84, components=("LOS",), attrs=["flag"])
    flag, mask = pc.site_attrs["flag"], f["truth"]["flag_null_mask"]
    assert flag.dtype == np.float64 and mask.any()
    assert np.isnan(flag[mask]).all()
    assert np.array_equal(flag[~mask], f["truth"]["attrs"]["flag"][~mask])


def test_unknown_attribute_lists_the_available_ones(mock):
    src, _, crs = mock
    with pytest.raises(ValueError, match="'cohh'.*Available: height, flag"):
        reads(src, crs=crs, components=("LOS",), attrs=["cohh"])


def test_attrs_as_a_bare_string_is_refused(mock):
    src, _, crs = mock
    with pytest.raises(TypeError, match=r"Did you mean \['flag'\]"):
        reads(src, crs=crs, components=("LOS",), attrs="flag")


def test_repeated_attribute_names_are_loaded_once(mock):
    src, _, crs = mock
    pc, _ = reads(src, crs=crs, components=("LOS",), attrs=["flag", "flag"])
    assert list(pc.site_attrs) == ["flag"]


#### Height
def test_height_becomes_z_and_is_not_an_attribute(mock):
    src, t, crs = mock
    pc, sel = reads(src, bbox=BOX, crs=crs, components=("LOS",), height="height")
    assert np.array_equal(pc.coords[:, 2], t["attrs"]["height"][sel.sites].astype(np.float64))
    assert "height" not in pc.site_attrs


def test_height_can_also_be_an_attribute(mock):
    src, _, crs = mock
    pc, _ = reads(src, crs=crs, components=("LOS",), height="height", attrs=["height"])
    assert np.array_equal(pc.coords[:, 2], pc.site_attrs["height"].astype(np.float64))


def test_no_height_means_nan_z(mock):
    src, _, crs = mock
    pc, _ = reads(src, crs=crs, components=("LOS",))
    assert np.isnan(pc.coords[:, 2]).all()


def test_unknown_height_column(mock):
    src, _, crs = mock
    with pytest.raises(ValueError, match="height column 'elev'"):
        reads(src, crs=crs, components=("LOS",), height="elev")


#### crs and components are required, and checked
def test_components_are_required(mock):
    src, _, crs = mock
    with pytest.raises(TypeError):
        src.read(src.select(), crs=crs)


def test_crs_defaults_to_the_files_own(mock, monkeypatch):
    src, _, crs = mock
    monkeypatch.setattr(ParquetSource, "_crs_from_file_", lambda self: crs)
    pc = src.read(src.select(), components=("LOS",))
    assert pc.crs is crs


def test_explicit_crs_overrides_the_file(mock, monkeypatch, undefined_crs):
    src, _, _ = mock
    def boom(self):
        raise AssertionError("must not build the file's crs")
    monkeypatch.setattr(ParquetSource, "_crs_from_file_", boom)
    pc = src.read(src.select(), components=("LOS",), crs=undefined_crs)
    assert pc.crs is undefined_crs


def test_file_without_crs_needs_one_given(make_parquet, wgs84):
    f = make_parquet(crs="null")
    with ParquetSource(f["path"]) as src:
        with pytest.raises(ValueError, match="does not declare a CRS.*crs= must be given"):
            src.read(src.select(), components=("LOS",))


def test_file_without_geo_metadata_needs_one_given(make_parquet):
    with ParquetSource(make_parquet(geo_metadata=False)["path"]) as src:
        with pytest.raises(ValueError, match="crs= must be given"):
            src.read(src.select(), components=("LOS",))


def test_missing_gdal_is_reported_with_the_way_out(mock, monkeypatch):
    import builtins
    real = builtins.__import__
    def no_gdal(name, *a, **k):
        if name.startswith("osgeo"):
            raise ImportError("No module named 'osgeo'")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_gdal)
    src, _, _ = mock
    with pytest.raises(ImportError, match="Pass crs= explicitly"):
        src.read(src.select(), components=("LOS",))


@pytest.mark.parametrize("declared, geographic", [
    ("declared", True), ("absent", True), ("projected", False)])
def test_real_gdal_builds_the_files_crs(make_parquet, declared, geographic):
    pytest.importorskip("osgeo")
    f = make_parquet(crs=declared)
    with ParquetSource(f["path"]) as src:
        pc = src.read(src.select(), components=("LOS",))
    assert bool(pc.crs.srs.IsGeographic()) is geographic


def test_crs_as_a_string_is_refused(mock):
    src, _, _ = mock
    with pytest.raises(TypeError, match="GeoProjection"):
        src.read(src.select(), crs="EPSG:4326", components=("LOS",))


def test_wrong_number_of_components(mock):
    src, _, crs = mock
    with pytest.raises(ValueError, match="component labels"):
        src.read(src.select(), crs=crs, components=("E", "N", "U"))


def test_result_carries_the_given_crs_and_components(mock):
    src, _, crs = mock
    pc, _ = reads(src, crs=crs, components=("LOS",))
    assert pc.crs is crs and pc.components == ("LOS",)


def test_projected_crs_for_a_geographic_file_is_refused(mock, utm32):
    src, _, _ = mock
    with pytest.raises(ValueError, match="does not match the file.*geographic.*projected"):
        src.read(src.select(), crs=utm32, components=("LOS",))


@pytest.mark.parametrize("declared, kind", [
    ("declared", "geographic"), ("absent", "geographic"),
    ("projected", "projected"), ("null", "unknown")])
def test_file_crs_kind(make_parquet, declared, kind):
    f = make_parquet(crs=declared)
    with ParquetSource(f["path"]) as s:
        assert s.file_crs_kind == kind


def test_file_without_geo_metadata_has_unknown_crs_kind(make_parquet):
    with ParquetSource(make_parquet(geo_metadata=False)["path"]) as s:
        assert s.file_crs_kind == "unknown"


def test_projected_file_goes_through_from_xy(make_parquet, utm32, wgs84):
    f = make_parquet(crs="projected")        # declares UTM; the mock coordinates stay degrees
    with ParquetSource(f["path"]) as src:
        pc = src.read(src.select(), crs=utm32, components=("LOS",))
        assert pc.n_sites == 5000                                    # no range check on map units
        with pytest.raises(ValueError, match="does not match the file"):
            src.read(src.select(), crs=wgs84, components=("LOS",))


def test_file_with_unknown_crs_accepts_the_callers_crs(make_parquet, wgs84):
    f = make_parquet(crs="null")
    with ParquetSource(f["path"]) as src:
        pc = src.read(src.select(), crs=wgs84, components=("LOS",))
    assert pc.n_sites == 5000 and pc.crs is wgs84


def test_undefined_crs_is_always_accepted(mock, undefined_crs):
    src, _, _ = mock
    pc, _ = reads(src, crs=undefined_crs, components=("LOS",))
    assert pc.n_sites == 5000


#### Selection checks
def test_selection_from_another_file_is_refused(make_parquet, wgs84):
    a = make_parquet(name="a.parquet")["path"]
    b = make_parquet(name="b.parquet")["path"]
    with ParquetSource(a) as sa, ParquetSource(b) as sb:
        with pytest.raises(ValueError, match="different file"):
            sb.read(sa.select(), crs=wgs84, components=("LOS",))


def test_selection_must_be_a_selection(mock):
    src, _, crs = mock
    with pytest.raises(TypeError, match="Selection"):
        src.read(np.arange(10), crs=crs, components=("LOS",))


def test_unsupported_geometry_is_reported_before_any_read(make_parquet, wgs84):
    f = make_parquet(geometry="struct")
    with ParquetSource(f["path"]) as src:
        with pytest.raises(ValueError, match="not supported"):
            src.read(src.select(), crs=wgs84, components=("LOS",))


#### Size guard
def test_max_bytes_refuses_before_allocating(mock, monkeypatch):
    src, _, crs = mock
    sel = src.select()                                    # builds the coordinate index
    calls = spy_on_reads(monkeypatch)
    with pytest.raises(MemoryError, match=r"5,000 sites x 8 epochs.*max_bytes=.*every"):
        src.read(sel, crs=crs, components=("LOS",), max_bytes=1000)
    assert calls == []                                    # nothing was read


def test_max_bytes_counts_coordinates_cube_and_attributes(mock):
    src, _, crs = mock
    sel = src.select()
    exact = 5000 * 3 * 8 + 5000 * 8 * 4 + 5000 * 1          # coords, float32 cube, uint8 flag
    src.read(sel, crs=crs, components=("LOS",), attrs=["flag"], max_bytes=exact)
    with pytest.raises(MemoryError):
        src.read(sel, crs=crs, components=("LOS",), attrs=["flag"], max_bytes=exact - 1)


def test_max_bytes_defaults_to_no_limit(mock):
    import inspect
    src, _, crs = mock
    assert inspect.signature(ParquetSource.read).parameters["max_bytes"].default is None
    assert src.read(src.select(), crs=crs, components=("LOS",)).n_sites == 5000
