import numpy as np
import pytest

pq = pytest.importorskip("pyarrow.parquet")
from ts4d.io.parquet import ParquetSource


@pytest.fixture
def src(make_parquet):
    f = make_parquet()
    with ParquetSource(f["path"]) as s:
        yield s


#### Nothing but the footer is read
def test_reads_no_data(make_parquet, monkeypatch):
    f = make_parquet()

    def boom(*args, **kwargs):
        raise AssertionError("a data read was attempted")

    for name in ("read", "read_row_group", "read_row_groups", "iter_batches"):
        monkeypatch.setattr(pq.ParquetFile, name, boom)

    s = ParquetSource(f["path"])
    s.summary()
    s.compressed_nbytes()
    s.epoch_null_counts
    s.close()


#### Shape and row groups
def test_counts(src):
    assert (src.n_sites, src.n_epochs, src.n_row_groups) == (5000, 8, 5)


def test_row_group_table(src):
    assert src.row_group_rows.tolist() == [1000] * 5
    assert src.row_group_bounds.tolist() == [0, 1000, 2000, 3000, 4000, 5000]


def test_arrays_are_read_only(src):
    for arr in (src.epochs, src.row_group_rows, src.row_group_bounds):
        with pytest.raises(ValueError):
            arr[0] = arr[0]


def test_uneven_last_row_group(make_parquet):
    f = make_parquet(n=4500)
    with ParquetSource(f["path"]) as s:
        assert s.row_group_rows.tolist() == [1000, 1000, 1000, 1000, 500]
        assert s.row_group_bounds[-1] == 4500


#### Epochs
def test_epochs_are_chronological_even_if_the_file_is_not(make_parquet):
    f = make_parquet(shuffle_epochs=True)
    truth = f["truth"]
    assert truth["file_order"] != truth["names"]  # the file really is shuffled
    with ParquetSource(f["path"]) as s:
        assert np.array_equal(s.epochs, truth["epochs"])
        assert s.epoch_columns == tuple(truth["names"])
        assert any("not in chronological order" in n for n in s.notes)


def test_epoch_names_match_dates(src):
    for name, epoch in zip(src.epoch_columns, src.epochs):
        assert name == "D" + str(epoch).replace("-", "")


def test_invalid_epoch_date_is_an_error(make_parquet):
    f = make_parquet(bad_epoch_name=True)
    with pytest.raises(ValueError, match="not a valid date"):
        ParquetSource(f["path"])


#### Attributes and geometry
def test_attr_columns_exclude_epochs_and_geometry(src):
    assert src.attr_columns == {
        "height": "float",
        "flag": "uint8",
        "defo_lin_EURA": "float",
        "defo_plate_EURA": "float",
    }


def test_geometry_wkb_supported(src):
    assert src.geometry_column == "geometry"
    assert src.geometry_encoding == "WKB"
    assert src.geometry_supported


def test_native_geometry_encoding_flagged(make_parquet):
    f = make_parquet(geometry="struct")
    with ParquetSource(f["path"]) as s:
        assert not s.geometry_supported
        assert any("not supported" in n for n in s.notes)


def test_missing_geo_metadata(make_parquet):
    f = make_parquet(geo_metadata=False)
    with ParquetSource(f["path"]) as s:
        assert s.geometry_column is None
        assert s.file_crs_status == "unknown"
        assert any("geo" in n for n in s.notes)
        # geometry column is then just another column; nothing is guessed
        assert "geometry" in s.attr_columns


#### CRS: three different situations
def test_crs_declared(src):
    assert src.file_crs_status == "declared"
    assert src.file_crs_name == "EPSG:4326"
    assert src.file_crs["name"] == "WGS 84"


def test_crs_absent_means_crs84_by_spec(make_parquet):
    f = make_parquet(crs="absent")
    with ParquetSource(f["path"]) as s:
        assert s.file_crs_status == "default"
        assert s.file_crs_name == "OGC:CRS84"
        assert s.file_crs is None


def test_crs_null_means_unknown(make_parquet):
    f = make_parquet(crs="null")
    with ParquetSource(f["path"]) as s:
        assert s.file_crs_status == "unknown"
        assert s.file_crs_name is None
        assert any("unknown" in n for n in s.notes)


def test_file_bbox(src, make_parquet):
    f = make_parquet()
    t = f["truth"]
    with ParquetSource(f["path"]) as s:
        assert s.file_bbox == pytest.approx(
            (t["lon"].min(), t["lat"].min(), t["lon"].max(), t["lat"].max())
        )


#### Sizes
def test_cube_estimate(src):
    assert src.cube_nbytes == 5000 * 8 * 4  # float32


def test_size_properties(src):
    assert src.file_nbytes > 0
    assert src.encoded_nbytes > src.compressed_nbytes() > 0
    assert src.compression == "zstd"


#### Display
def test_summary_mentions_the_essentials(src):
    text = src.summary()
    for fragment in (
        "5,000",
        "5 row groups",
        "EPSG:4326",
        "WKB (supported)",
        "defo_lin_EURA",
        "median 12 d",
        "min 12, max 24",
    ):
        assert fragment in text, fragment


def test_repr(src):
    assert "5,000 sites" in repr(src) and "8 epochs" in repr(src)


#### Wording of the sizes
def test_summary_does_not_call_encoded_size_uncompressed(src):
    text = src.summary()
    assert "before the zstd codec" in text
    assert "uncompressed" not in text
    assert "in memory" in text


#### Null counts (from the footer statistics)
def test_null_counts_match_truth_in_chronological_order(make_parquet):
    f = make_parquet(null_fraction=0.1)
    with ParquetSource(f["path"]) as s:
        assert np.array_equal(s.epoch_null_counts, f["truth"]["null_counts"])
        assert s.epoch_null_counts.sum() > 0
        assert "nulls" in s.summary() and "NaN values are not counted" in s.summary()


def test_no_nulls(src):
    assert not src.epoch_null_counts.any()
    assert "none recorded" in src.summary()


def test_nan_values_are_not_nulls(make_parquet):
    f = make_parquet(nan_fraction=0.2)
    with ParquetSource(f["path"]) as s:
        assert not s.epoch_null_counts.any()  # NaN invisible here
        assert "NaN" in s.summary()


def test_statistics_not_recorded(make_parquet):
    f = make_parquet(statistics=False)
    with ParquetSource(f["path"]) as s:
        assert s.epoch_null_counts is None
        assert "not recorded" in s.summary()


def test_null_counts_are_read_only(make_parquet):
    f = make_parquet(null_fraction=0.1)
    with ParquetSource(f["path"]) as s:
        with pytest.raises(ValueError):
            s.epoch_null_counts[0] = 0


def test_columns_metadata_triggers_a_scale_factor_note(make_parquet, tmp_path):
    import pyarrow.parquet as pq

    f = make_parquet(name="plain.parquet")["path"]
    with ParquetSource(f) as s:
        assert not any("scale" in n for n in s.notes)
    table = pq.read_table(f)
    meta = dict(table.schema.metadata)
    meta[b"columns_metadata"] = b'{"D20200101": {"scale": 0.001}}'
    out = tmp_path / "scaled.parquet"
    pq.write_table(table.replace_schema_metadata(meta), out)
    with ParquetSource(out) as s:
        assert any(
            "does NOT apply scale factors" in n and "'scale'" in n for n in s.notes
        )


# end of file
