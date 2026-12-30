"""Shared fixtures.

CRS objects: ts4d.geoprojection.GeoProjection + GDAL are used if GDAL can be imported
(your machine); otherwise a small stand-in that offers the same three calls
PointCollection makes (`.srs`, `.srs.IsGeographic()`, `.srs.GetName()`).
"""

import sys
from pathlib import Path

import numpy as np

# The generators in tools/ are not part of the package, but the tutorial
# leans on them, so they are worth testing.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pytest

try:
    from osgeo import osr
    from ts4d.geoprojection import GeoProjection

    osr.UseExceptions()

    def _make(epsg):
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(epsg)
        return GeoProjection(srs)

    _WGS84, _UTM32, _UNDEFINED = _make(4326), _make(32632), GeoProjection()
    CRS_BACKEND = "real GDAL"

except ImportError:

    class _StubSRS:
        def __init__(self, name, geographic):
            self._name, self._geo = name, geographic

        def IsGeographic(self):
            return int(self._geo)

        def GetName(self):
            return self._name

    class _StubGeoProjection:
        def __init__(self, srs=None):
            self._srs = srs

        @property
        def srs(self):
            return self._srs

        def to_wkt(self):
            return "" if self._srs is None else self._srs.GetName()

        def __bool__(self):
            return self._srs is not None

    _WGS84 = _StubGeoProjection(_StubSRS("WGS 84", True))
    _UTM32 = _StubGeoProjection(_StubSRS("WGS 84 / UTM zone 32N", False))
    _UNDEFINED = _StubGeoProjection()
    CRS_BACKEND = "stand-in"


def pytest_report_header(config):
    return f"CRS backend: {CRS_BACKEND}"


@pytest.fixture
def wgs84():
    return _WGS84


@pytest.fixture
def utm32():
    return _UTM32


@pytest.fixture
def undefined_crs():
    return _UNDEFINED


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def epochs():
    return np.datetime64("2018-01-03") + np.arange(12) * np.timedelta64(6, "D")


@pytest.fixture
def sites(rng):
    """1000 sites around Munich, plus a LOS-like (N, T) array and an ENU cube."""
    n, t = 1000, 12
    return {
        "lon": rng.uniform(10.5, 11.5, n),
        "lat": rng.uniform(47.5, 48.5, n),
        "v": rng.normal(size=(n, t)).astype(np.float32),
        "cube": rng.normal(size=(n, t, 3)).astype(np.float32),
    }


#################### MOCK PARQUET FILES ####################
@pytest.fixture
def make_parquet(tmp_path):
    """Factory: write a small wide GeoParquet file shaped like a PS dataset.

    Returns a dict with the file `path` and the `truth` it was built from.
    Options let a test break one thing at a time.
    """
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    import json
    import struct

    def make(
        name="ps.parquet",
        n=5000,
        n_epochs=8,
        row_group_size=1000,
        crs="declared",
        geo_metadata=True,
        geometry="wkb",
        shuffle_epochs=True,
        compression="zstd",
        bad_epoch_name=False,
        null_fraction=0.0,
        nan_fraction=0.0,
        statistics=True,
        sort_by_lon=False,
        declared_bbox="auto",
        flag_nulls=False,
    ):
        rng = np.random.default_rng(1)

        # Epochs 12 days apart, with one gap of 24 days
        steps = np.full(n_epochs - 1, 12)
        if n_epochs >= 5:
            steps[3] = 24
        epochs = np.datetime64("2018-01-03") + np.concatenate([[0], np.cumsum(steps)])
        names = [f"D{str(e).replace('-', '')}" for e in epochs]
        file_order = (
            list(rng.permutation(n_epochs)) if shuffle_epochs else range(n_epochs)
        )

        lon, lat = rng.uniform(10.5, 11.5, n), rng.uniform(47.5, 48.5, n)
        values = rng.normal(size=(n, n_epochs)).astype(np.float32)

        # Gaps: true Parquet nulls, and/or NaN values (these are different)
        nulls = rng.random((n, n_epochs)) < null_fraction
        values[rng.random((n, n_epochs)) < nan_fraction] = np.nan

        if sort_by_lon:  # spatially coherent row groups
            o = np.argsort(lon)
            lon, lat, values, nulls = lon[o], lat[o], values[o], nulls[o]

        columns = {
            names[i]: pa.array(values[:, i], mask=nulls[:, i]) for i in file_order
        }
        if bad_epoch_name:
            columns["D20181332"] = values[:, 0]  # month 13

        if geometry == "wkb":
            columns["geometry"] = pa.array(
                [struct.pack("<BIdd", 1, 1, a, b) for a, b in zip(lon, lat)],
                type=pa.binary(),
            )
            encoding = "WKB"
        else:  # native struct
            columns["geometry"] = pa.StructArray.from_arrays(
                [pa.array(lon), pa.array(lat)], names=["x", "y"]
            )
            encoding = "point"

        # Attributes of mixed dtype, like the real file's
        attrs = {
            "height": rng.uniform(400, 600, n).astype(np.float32),
            "flag": rng.integers(0, 4, n).astype(np.uint8),
            "defo_lin_EURA": rng.normal(size=n).astype(np.float32),
            "defo_plate_EURA": rng.normal(size=n).astype(np.float32),
        }
        flag_null_mask = (rng.random(n) < 0.1) if flag_nulls else np.zeros(n, bool)
        columns.update(attrs)
        columns["flag"] = pa.array(attrs["flag"], mask=flag_null_mask)
        table = pa.table(columns)

        if geo_metadata:
            col_meta = {"encoding": encoding, "geometry_types": ["Point"]}
            if declared_bbox == "auto":
                col_meta["bbox"] = [lon.min(), lat.min(), lon.max(), lat.max()]
            elif declared_bbox == "swapped":  # a writer's mistake
                col_meta["bbox"] = [lat.min(), lon.min(), lat.max(), lon.max()]
            if crs == "declared":
                col_meta["crs"] = {
                    "type": "GeographicCRS",
                    "name": "WGS 84",
                    "id": {"authority": "EPSG", "code": 4326},
                }
            elif crs == "projected":  # coordinates stay degrees: tests routing only
                col_meta["crs"] = {
                    "type": "ProjectedCRS",
                    "name": "WGS 84 / UTM zone 32N",
                    "id": {"authority": "EPSG", "code": 32632},
                }
            elif crs == "null":
                col_meta["crs"] = None  # explicit: unknown
            # crs == "absent": no key at all -> spec default OGC:CRS84
            geo = {
                "version": "1.0.0",
                "primary_column": "geometry",
                "columns": {"geometry": col_meta},
            }
            table = table.replace_schema_metadata({"geo": json.dumps(geo)})

        path = tmp_path / name
        pq.write_table(
            table,
            path,
            row_group_size=row_group_size,
            compression=compression,
            write_statistics=statistics,
        )
        return {
            "path": path,
            "truth": {
                "lon": lon,
                "lat": lat,
                "values": values,
                "epochs": epochs,
                "names": names,
                "file_order": [names[i] for i in file_order],
                "null_counts": nulls.sum(axis=0),  # chronological
                "null_mask": nulls,
                "attrs": attrs,
                "flag_null_mask": flag_null_mask,
            },
        }

    return make


# end of file
