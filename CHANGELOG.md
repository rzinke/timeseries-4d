# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
uses [semantic versioning](https://semver.org/). While the major version is
0, the API may change in any release.

The version lives in `src/ts4d/__init__.py` as `__version__`, and
`pyproject.toml` reads it from there, so there is only one place to edit.
Check which version you are actually running with:

```python
import ts4d; print(ts4d.__version__, ts4d.__file__)
```

## [0.1.0] - 2026-12-21

First version with a number worth quoting. Everything below was built
across the sessions leading up to this point.

### Added

- `PointCollection`: N sites sharing one time axis, holding `coords` (N, 3),
  `times` (T,), `values` (N, T, K), optional `errors`, required `components`
  labels and `crs`, and a read-only mapping of per-site `site_attrs`.
  Constructors `from_lonlat` and `from_xy` make the coordinate order explicit
  at the call site; the raw `coords=` constructor range-checks a geographic
  CRS.
- `PointSeries`: one site, as returned by `pc[17]`. Validated through the
  same rules as a collection.
- Subsetting by site: `pc[mask]`, `pc[[3, 9]]` and `pc[2:6]` return a new
  collection; `pc[17]` returns a `PointSeries`. Every per-site array,
  `site_attrs` included, is cut together, and the result is always a copy.
- Subsetting by epoch: `pc.select_times(start=, stop=, every=)`, with the
  same half-open interval as the reader's `select`.
- Spatial query: `pc.within(x=, y=, radius_m=)` and
  `pc.distances_to(x=, y=)`. The radius is always in metres. A geographic
  CRS scales longitude by cos(latitude) at the query point; a projected CRS
  uses its own units, converted to metres; an undefined CRS is assumed to be
  metres, unless the coordinates sit inside the lon/lat envelope, which
  raises rather than guessing. `units=` overrides the inference.
- `ts4d.io.parquet.ParquetSource`: reads a wide GeoParquet file's footer
  only, and reports shape, row groups, epochs, attribute columns, CRS, bbox,
  sizes, compression and notes. `summary()` returns a printable overview,
  so use `print(src.summary())`.
- `ParquetSource.select(bbox=, start=, stop=, every=, sites=)` returns a
  `Selection`, and `describe(sel)` returns a printable report of what
  reading it would cost.
- `ParquetSource.read(selection, components=, crs=None, attrs=, height=,
  max_bytes=, verbose=)` loads a selection into a `PointCollection`, reading
  only the row groups the selection touches and only the columns asked for.
  `crs=None` builds the CRS the file declares.
- `ts4d.geoprojection.GeoProjection`: a copy of the class from the author's
  `geoimage_analysis`, vendored so this package stands alone. Needs GDAL,
  and is never imported automatically.
- `ts4d.io._wkb.points_to_array`: a pure-NumPy WKB point decoder, about
  2.5x faster than going through shapely.

- `tools/make_synthetic_ps.py`: writes a synthetic wide GeoParquet file
  shaped like a Sentinel-1 PS product, with a Mogi inflation source, a
  subsidence bowl, a regional gradient, atmospheric and white noise. The
  planted parameters are stored in the file under the metadata key
  `synthetic_truth`. Needs numpy and pyarrow only.

### Notes

- `import ts4d` needs NumPy only. `ts4d.io` additionally needs pyarrow, and
  only `ts4d.geoprojection` needs GDAL.
- The package applies no scale factors. If a file carries a
  `columns_metadata` entry, `ParquetSource` says so in its notes.
