import numpy as np
import pytest

pq = pytest.importorskip("pyarrow.parquet")
from ts4d.io.parquet import ParquetSource, Selection

RG = 1000                       # rows per row group in the mock files


@pytest.fixture
def mock(make_parquet):
    f = make_parquet()                                   # unsorted: groups mix areas
    with ParquetSource(f["path"]) as s:
        yield s, f["truth"]


@pytest.fixture
def sorted_mock(make_parquet):
    f = make_parquet(name="sorted.parquet", sort_by_lon=True)   # groups are strips of longitude
    with ParquetSource(f["path"]) as s:
        yield s, f["truth"]


#### Coordinates: built in memory, from the geometry column only
def test_coords_match_the_geometry(mock):
    src, truth = mock
    assert np.array_equal(src.coords[:, 0], truth["lon"])
    assert np.array_equal(src.coords[:, 1], truth["lat"])


def test_coords_are_cached_and_read_only(mock):
    src, _ = mock
    assert src.coords is src.coords
    with pytest.raises(ValueError):
        src.coords[0, 0] = 0.0


def test_coords_read_only_the_geometry_column(make_parquet, monkeypatch):
    f = make_parquet()
    calls, original = [], pq.ParquetFile.read_row_group

    def spy(self, i, columns=None, *args, **kwargs):
        calls.append(columns)
        return original(self, i, columns, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", spy)
    with ParquetSource(f["path"]) as src:
        src.coords
    assert len(calls) == src.n_row_groups
    assert all(c == ["geometry"] for c in calls)


def test_nothing_is_written_next_to_the_data(make_parquet):
    f = make_parquet()
    before = sorted(p.name for p in f["path"].parent.iterdir())
    with ParquetSource(f["path"]) as src:
        src.select(bbox=(10.6, 47.6, 10.9, 47.9))
    assert sorted(p.name for p in f["path"].parent.iterdir()) == before


def test_extent(mock):
    src, t = mock
    assert src.extent == pytest.approx(
        (t["lon"].min(), t["lat"].min(), t["lon"].max(), t["lat"].max()))


def test_geometry_that_cannot_be_decoded(make_parquet):
    f = make_parquet(geometry="struct")
    with ParquetSource(f["path"]) as s:
        with pytest.raises(ValueError, match="not supported"):
            s.coords
        with pytest.raises(ValueError, match="not supported"):
            s.select(bbox=(10.6, 47.6, 10.9, 47.9))
        assert s.select().n_sites == 5000                # needs no coordinates


def test_without_geo_metadata_coords_are_unavailable(make_parquet):
    f = make_parquet(geo_metadata=False)
    with ParquetSource(f["path"]) as s:
        with pytest.raises(ValueError, match="not identified"):
            s.coords


#### The declared-bbox cross-check
def test_no_note_when_bbox_agrees(mock):
    src, _ = mock
    src.coords
    assert not any("bbox" in n for n in src.notes)


def test_swapped_declared_bbox_is_noticed(make_parquet):
    f = make_parquet(declared_bbox="swapped")
    with ParquetSource(f["path"]) as s:
        assert not any("bbox" in n for n in s.notes)     # unknown until coords are built
        s.coords
        assert any("swapped" in n for n in s.notes)
        assert "NOTE" in s.summary() and "swapped" in s.summary()


def test_no_declared_bbox_means_no_check(make_parquet):
    f = make_parquet(declared_bbox=None)
    with ParquetSource(f["path"]) as s:
        s.coords
        assert not any("bbox" in n for n in s.notes)


#### Selecting sites
def test_select_everything(mock):
    src, _ = mock
    sel = src.select()
    assert isinstance(sel, Selection)
    assert (sel.n_sites, sel.n_epochs) == (5000, 8)
    assert sel.row_groups.tolist() == [0, 1, 2, 3, 4]
    assert np.array_equal(sel.epochs, src.epochs)


def test_bbox_matches_a_brute_force_mask(mock):
    src, t = mock
    box = (10.6, 47.7, 10.9, 48.0)
    want = np.flatnonzero((t["lon"] >= box[0]) & (t["lon"] <= box[2]) &
                          (t["lat"] >= box[1]) & (t["lat"] <= box[3]))
    sel = src.select(bbox=box)
    assert np.array_equal(sel.sites, want) and len(want) > 0


def test_bbox_edges_are_inclusive(mock):
    src, t = mock
    i = 17
    x, y = t["lon"][i], t["lat"][i]
    assert i in src.select(bbox=(x, y, x, y)).sites


def test_row_groups_follow_the_sites(mock):
    src, _ = mock
    sel = src.select(bbox=(10.6, 47.7, 10.9, 48.0))
    assert np.array_equal(sel.row_groups, np.unique(sel.sites // RG))


def test_spatially_sorted_file_touches_fewer_row_groups(sorted_mock, mock):
    sorted_src, _ = sorted_mock
    unsorted_src, _ = mock
    box = (10.5, 47.5, 10.6, 48.5)                       # the westmost tenth
    assert sorted_src.select(bbox=box).row_groups.tolist() == [0]
    assert len(unsorted_src.select(bbox=box).row_groups) == 5     # every group


def test_empty_area_inside_the_extent_is_allowed(mock):
    src, _ = mock
    sel = src.select(bbox=(10.7, 47.7, 10.7 + 1e-9, 47.7 + 1e-9))
    assert sel.n_sites == 0 and len(sel.row_groups) == 0
    assert "0 of 5" in src.describe_selection(sel)


def test_bbox_that_misses_the_file_is_an_error(mock):
    src, _ = mock
    with pytest.raises(ValueError, match="swapped"):
        src.select(bbox=(47.6, 10.6, 47.9, 10.9))        # lat, lon, lat, lon


@pytest.mark.parametrize("bad", [
    (1, 2, 3), "abcd", (10.9, 47.7, 10.6, 48.0), (10.6, 48.0, 10.9, 47.7),
    (10.6, 47.7, np.nan, 48.0), (10.6, 47.7, np.inf, 48.0)])
def test_malformed_bbox(mock, bad):
    src, _ = mock
    with pytest.raises(ValueError):
        src.select(bbox=bad)


def test_explicit_sites_by_mask_and_by_index(mock):
    src, _ = mock
    mask = np.zeros(5000, bool); mask[[3, 10, 4999]] = True
    assert src.select(sites=mask).sites.tolist() == [3, 10, 4999]
    assert src.select(sites=[4999, 10, 3, 3]).sites.tolist() == [3, 10, 4999]


def test_sites_and_bbox_intersect(mock):
    src, t = mock
    box = (10.6, 47.7, 10.9, 48.0)
    in_box = src.select(bbox=box).sites
    both = src.select(bbox=box, sites=in_box[::2])
    assert np.array_equal(both.sites, in_box[::2])


@pytest.mark.parametrize("bad, exc", [
    (np.zeros(10, bool), ValueError),        # wrong mask length
    ([0, 5000], ValueError),                 # beyond N
    ([-1], ValueError),                      # negative
    ([0.5, 1.5], ValueError),                # not integers
    (np.zeros((2, 2), int), ValueError),     # not 1D
])
def test_bad_sites(mock, bad, exc):
    src, _ = mock
    with pytest.raises(exc):
        src.select(sites=bad)


#### Selecting epochs
def test_start_and_stop_are_half_open(mock):
    src, _ = mock
    sel = src.select(start=src.epochs[2], stop=src.epochs[5])
    assert sel.epoch_indices.tolist() == [2, 3, 4]
    assert np.array_equal(sel.epochs, src.epochs[2:5])


def test_date_strings_of_different_precision(mock):
    src, _ = mock                                        # epochs run Jan..Apr 2018
    assert src.select(start="2018-02").epochs[0] >= np.datetime64("2018-02-01")
    assert src.select(stop="2018-02-01").epochs[-1] < np.datetime64("2018-02-01")


def test_every(mock):
    src, _ = mock
    assert src.select(every=3).epoch_indices.tolist() == [0, 3, 6]
    assert src.select(start=src.epochs[1], every=2).epoch_indices.tolist() == [1, 3, 5, 7]


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2"])
def test_bad_every(mock, bad):
    src, _ = mock
    with pytest.raises(ValueError, match="every"):
        src.select(every=bad)


def test_no_epochs_in_range_is_an_error(mock):
    src, _ = mock
    with pytest.raises(ValueError, match="covers"):
        src.select(start="2030-01-01")


def test_unparseable_date(mock):
    src, _ = mock
    with pytest.raises(ValueError):
        src.select(start="not a date")


def test_epoch_selection_alone_needs_no_data_and_no_coordinates(make_parquet, monkeypatch):
    f = make_parquet()

    def boom(*args, **kwargs):
        raise AssertionError("a data read was attempted")

    with ParquetSource(f["path"]) as src:
        monkeypatch.setattr(pq.ParquetFile, "read_row_group", boom)
        sel = src.select(start="2018-02", every=2)
        assert sel.n_sites == 5000 and sel.n_epochs > 0


#### Selection object
def test_selection_arrays_are_read_only(mock):
    src, _ = mock
    sel = src.select(bbox=(10.6, 47.7, 10.9, 48.0))
    for arr in (sel.sites, sel.epochs, sel.epoch_indices, sel.row_groups):
        with pytest.raises(ValueError):
            arr[0] = arr[0]
    with pytest.raises(AttributeError):
        sel.sites = np.arange(3)


def test_selection_remembers_its_source_and_has_a_repr(mock):
    src, _ = mock
    sel = src.select(every=2)
    assert sel.source == src.path
    assert "5,000 sites x 4 epochs" in repr(sel)


#### describe_selection(): the cost before the read
def test_describe_numbers(sorted_mock):
    src, _ = sorted_mock
    sel = src.select(bbox=(10.5, 47.5, 10.6, 48.5), every=2)      # 1 group, 4 epochs
    text = src.describe_selection(sel)
    assert f"{sel.n_sites:,} of 5,000 sites, 4 of 8 epochs" in text
    assert "1 of 5 touched" in text
    assert "decodes about 16 kB" in text                          # 1000 rows x 4 x 4 B
    assert f"result holds {sel.n_sites * 4 * 4 / 1e3:.0f} kB" in text


#### Empty selections say so
def test_empty_selection_repr_says_empty(mock):
    src, _ = mock
    sel = src.select(bbox=(10.7, 47.7, 10.7 + 1e-9, 47.7 + 1e-9))
    assert "EMPTY" in repr(sel) and "0 sites" in repr(sel)


def test_empty_describe_says_nothing_to_read_and_quotes_the_extent(mock):
    src, _ = mock
    sel = src.select(bbox=(10.7, 47.7, 10.7 + 1e-9, 47.7 + 1e-9))   # builds coords
    text = src.describe_selection(sel)
    assert "nothing to read" in text and "no sites" in text
    assert "decodes about" not in text
    e = src.extent
    assert f"x {e[0]:g}..{e[2]:g}" in text and f"y {e[1]:g}..{e[3]:g}" in text


def test_describing_an_empty_selection_does_not_build_the_coordinates(mock):
    src, _ = mock
    sel = src.select(sites=[])                           # needs no coordinates
    assert sel.n_sites == 0
    text = src.describe_selection(sel)
    assert "nothing to read" in text
    assert "extent" not in text                          # not known, not built
    assert "coords" not in src.__dict__                  # still not built


def test_non_empty_describe_has_no_note(mock):
    src, _ = mock
    text = src.describe_selection(src.select(bbox=(10.6, 47.7, 10.9, 48.0)))
    assert "NOTE" not in text and "EMPTY" not in repr(src.select())


def test_empty_sites_list_and_empty_array(mock):
    src, _ = mock
    assert src.select(sites=[]).n_sites == 0
    assert src.select(sites=np.zeros(0, dtype=int)).n_sites == 0
