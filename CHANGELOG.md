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

## [0.5.0] - 2026-12-21

### Added

- `PointCollection.reduce_sites(center=, error=, min_sites=)`: collapses
  every site into one `PointSeries` holding a centre and a spread per epoch.
  `center` is 'mean' or 'median'; `error` is 'standard_deviation' (ddof=1),
  'standard_error' (that divided by the root of the contributing count),
  'mad' (the median absolute deviation, scaled by 1.4826 so it is
  comparable with a standard deviation) or None. Epochs with fewer than
  `min_sites` contributing sites get NaN for the centre, and any epoch with
  fewer than two gets NaN for the error, because a spread across one site is
  unknown rather than zero. The result's `coords` is the centroid of the
  sites, which is a position where no scatterer exists, so `attrs` records
  `n_sites`, `center` and `error` to mark the series as derived.
- `PointSeries.epoch_attrs`: a read-only mapping of name to `(T,)` array,
  one value per epoch, parallel to `attrs` holding one value for the series.
  `reduce_sites` fills `n_contributing`, which is what converts a standard
  deviation into a standard error and back, and shows which epochs rest on
  two sites rather than five.

### Notes

- A spread across neighbouring sites measures only the noise that differs
  between them. Atmospheric delay is smooth over kilometres, so every site
  in a tight cluster carries the same atmospheric offset at each epoch and
  the spread says nothing about it. Error bars from a small cluster are
  optimistic; honest ones need a wider baseline or a reference area.

## [0.4.0] - 2026-12-21

### Added

- `PointCollection.nearest(x=, y=, radius_m=, units=)`: the single closest
  site, as a `PointSeries`. `radius_m` is required; if nothing is that
  close, it raises and says how far the nearest site actually is. Ties go to
  the lowest index. Deliberately asymmetric with `within`, which returns an
  empty collection instead of raising, because a `PointSeries` cannot be
  empty. It existed before 0.1.0, was removed, and is back after the
  round trip showed that the explicit `argmin` spelling was worse at the
  call site.

## [0.3.0] - 2026-12-21

### Changed

- "times" is now "epochs" everywhere, because `197 times` in a repr reads
  like multiplication. On `PointCollection` and `PointSeries`: the `times`
  property and the `times=` constructor argument are now `epochs`, `n_times`
  is `n_epochs`, and `select_times()` is `select_epochs()`.
- `Selection.times` (the dates) is now `Selection.epochs`, and what used to
  be `Selection.epochs` (positions into `ParquetSource.epochs`) is now
  `Selection.epoch_indices`. Before this, the same word meant dates on one
  object and indices on another.

## [0.2.0] - 2026-12-21

### Changed

- `ParquetSource.describe()` is now `ParquetSource.describe_selection()`.
  The old name read like it would describe the source itself, which is what
  `summary()` does. No alias is kept: while the major version is 0, names
  get fixed rather than carried.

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
  `Selection`, and `describe_selection(sel)` returns a printable report of
  what reading it would cost.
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
