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

## [0.33.1] - 2027-01-02

### Added

- `.gitignore`: `.DS_Store`, bytecode, the pytest and mypy caches, packaging
  and environment directories, and the two files `tools/` generates by
  default. The generators are committed and their output is not --
  `synthetic_ps.parquet` is 72 MB at 200,000 sites, and is reproducible from
  the generator beside it.

## [0.33.0] - 2027-01-02

### Changed

- `docs/tutorial.md`, which had reached 751 lines and a section numbered
  "6a", is split into six topical documents behind `docs/README.md`:
  reading, sampling, maps, referencing, trajectories and noise. The index
  carries the rules the package keeps. All 34 code blocks survive the split,
  counted before and after.

- The independence rule is updated: `ts4d.structure` can now measure the
  correlation rather than assume it away, but nothing applies it for you,
  and feeding a measured noise level into `errors` stays a decision you make.

### Added

- `tests/test_docs.py`: every python block in every document must parse,
  every relative link must resolve, and the index must link to each
  document. This was an ad-hoc script run by hand after each edit; with
  seven files and cross-links between them it belongs in the suite, since a
  split is exactly where links rot.

## [0.32.0] - 2027-01-02

### Added

- `ts4d.structure`: semivariograms, for measuring the spatial correlation
  that every uncertainty in this package has so far assumed away.
  `semivariogram(pc, component=, epoch=, model=)` bins half the squared
  difference of many site pairs against their separation and fits a model.
  `Semivariogram.noise` is the per-site one-sigma -- the number intended for
  `errors`. Validated against a synthetic field: nugget 3.98 against a true
  4.00, sill 40.15 against 40.00, noise 2.00 against 2.00.

  Five models: `exponential`, `gaussian`, `spherical`, `hole_effect` and
  `power_law`. The first four are recycled from the author's
  `geoimage-analysis`, whose constants make `rng` the practical range (95 %
  of the sill) rather than an e-folding length; a test pins that. The fifth
  is new and has no sill, which is the shape Hanssen (2001) reports for
  atmospheric delay -- a saturating model fitted to a fractal field returns
  whatever sill and range the fit needs.

  Semivariance, not the structure function: `gamma(0+)` is then the per-site
  noise variance and `gamma(inf)` the field variance, both directly.
  `Semivariogram.structure_function` gives `2 * gamma` for comparison with
  the turbulence literature.

- The saturating models take the *partial* sill rather than the sill, with a
  floor of zero, so a sill below the nugget is impossible. Fitting the sill
  directly is not safe: on a field of pure noise the curve is flat, only the
  difference is identifiable, and the fit returned a sill of 0.00 beneath a
  nugget of 4.05. `Semivariogram.sill` adds them back, and raises for
  `power_law`.

- `sample_pairs` enumerates the short range exhaustively with a k-d tree and
  samples at random beyond it, the radius chosen from the site density.
  Uniform sampling leaves single figures in the shortest bins -- 2, 1, 8 and
  17 pairs in one run -- which is exactly where the nugget is read, and the
  nugget came back as zero. Bins are log-spaced and start where there are
  pairs to bin, for the same reason.

- Bins are weighted by `gamma * sqrt(2 / count)`, the uncertainty of a mean
  of squares, since counts differ by orders of magnitude. `chi2_reduced` is
  reported on the same convention as elsewhere, and is what distinguishes a
  model that fits from one that does not: on a smooth field `exponential`
  returns 0.8 of the true noise with chi2 of 61, where `gaussian` recovers
  it with 2.7.

### Changed

- scipy is now a dependency, for the model fit. It is the only place in the
  package that needs a nonlinear optimiser.

## [0.31.0] - 2026-12-31

### Added

- `PointCollection.__iter__`, yielding one `PointSeries` per site in row
  order, each a copy carrying that row's `site_attrs` as its scalar `attrs`.
  So a named collection yields named series, and `enumerate` lines up with
  the rows of a fit made from it.

  Iterating already worked, through Python's fallback of calling
  `__getitem__` with 0, 1, 2 ... until `IndexError`. This makes it explicit
  rather than something to be discovered.

  No `__len__` alongside it, deliberately: `__len__` would make an empty
  collection falsy, so `if pc:` would quietly mean `if pc.n_sites:`. A test
  pins an empty collection as truthy.

## [0.30.0] - 2026-12-30

### Added

- `PointSeries.fit_trajectory` spells its parameters out in full rather than
  pointing at `PointCollection.fit_trajectory`, so `help()` on it answers
  without a second lookup. The two are kept in step by hand, and each says
  so.

- A test asserting that every parameter of every signature appears in its
  own docstring, wherever that docstring has a Parameters block. It covers
  8 methods today and is what keeps the duplication above from rotting: a
  parameter added to a signature and not to the text fails the suite. Tested
  against a deliberate omission to confirm it is not passing vacuously.

- `PointSeries.name`: this site's name, as a string rather than an array,
  since a series is one site. `pc[i]` already carried `site_attrs['name']`
  into `attrs`; this gives it a proper accessor and a None when absent.

- `PointSeries.fit_trajectory(model=, reference_epoch=, min_epochs=)`. The
  same arguments and the same solver as the collection's -- the series wraps
  itself in a one-site collection, which is the trick its constructor
  already uses to validate, and a test pins the result against fitting the
  same site through the collection.

  Returns a `Trajectory` holding one site, so parameters are read with a
  `[0]`. A result type of its own would be a second class to keep in step
  with the first for no gain but the index.

- `sample_at` takes `site_attrs=` in the scalar case too, where each value
  must be a single value rather than one per station, and lands in the
  series' `attrs`. So a sampled point can be named whether one or many are
  taken, and `name` is validated the same way in both.

## [0.29.0] - 2026-12-30

### Added

- Site names as a first-class attribute. `site_attrs['name']` is validated
  rather than coerced: at most `NAME_WIDTH` (9) characters, the current IGS
  site-code width as in `ARSA00AUT`; unique; no blanks; strings only. A
  numpy fixed-width string array truncates silently on assignment, which is
  exactly the failure this prevents.

- `PointCollection.site_index(name)` and `Trajectory.site_index(name)`,
  worded as `component_index` is. A `Trajectory` inherits names through the
  `site_attrs` it carried since 0.28.0, so a fit can be asked for a station
  by code.

- `sample_at` and `sample_along` take `site_attrs=`, merged with what they
  record themselves, so names can be attached without rebuilding the
  collection. Refuses a key the operation sets itself, a length that is not
  one value per station, and -- on `sample_at` -- scalar x and y, which
  return a `PointSeries` and have no site axis to attach to.

### Changed

- `fit_ramp` compares station names before coordinates where both sides
  carry them, and names the offenders: *"only in samples: WTZR; only in
  reference: KALA"*, or the same stations in a different order. The
  coordinate check already refused a mispairing, so this adds no guarantee
  -- it replaces a geometry complaint with the station code, which is the
  form the problem is actually diagnosed in. Names remain optional and an
  unnamed pair fits as before.

- `load_gnss` writes `site_attrs['name']` where it wrote `'station'`, so one
  key means a site's name everywhere.

## [0.28.0] - 2026-12-30

### Added

- `Trajectory.site_attrs`, carried over from the collection that was fitted,
  in the same row order as `values`. A fit made from `sample_at` or
  `sample_along` now keeps the provenance of its own rows -- `n_sites`,
  `sample_radius_m`, `distance_m` -- instead of leaving you holding the
  collection beside the fit and trusting that the two orders still agree.
  Read-only, like the collection's, and a copy, so editing one does not
  reach the other. A fit from a plain collection has none, and its repr
  says so by leaving the count out.

  This is what lets a fitted profile be plotted against `distance_m`, or a
  station's velocity be shown beside the `n_sites` that went into it, from
  the one object.

## [0.27.0] - 2026-12-30

### Removed

- `fit_trajectory_scan` and `TrajectoryScan`. Fitting a relaxation whose tau
  is unknown now has one way to do it: two `Relaxation` terms on the onset
  with tau that bracket the range, as MintPy writes it. The grid search was
  a second way to the same end, and a worse one -- it snapped tau to a grid,
  it cost one linear fit per candidate, and its per-site tau map was mostly
  noise wherever the misfit curve was flat.

- With the scan gone, `Trajectory` holds one model again, as it did before
  0.25.0: `models`, `n_models` and `model_index` are replaced by `model`,
  which no longer raises, and `evaluate` builds one design matrix for every
  site. The multi-model machinery existed only because a scan left sites
  fitted at different shapes.

### Changed

- Corrected the claim, in `Relaxation`'s docstring and the tutorial, that the
  two amplitudes of a bracket "mean little apart" and that the pair is not a
  way to measure tau. Measured: the ratio B/(A+B) runs monotonically from 0
  to 1 as the true tau goes from the first value to the second, so the pair
  carries the time constant. On a 20 mm signal with 0.5 mm noise, inverting
  that ratio recovered tau to within about 8 days, the same spread as fitting
  tau directly on the same realisations -- it is the same information. The
  amplitudes are individually poorly determined; their ratio is not.

## [0.26.0] - 2026-12-30

### Changed

- A `Relaxation` now names its parameter after its kind, its date *and* its
  tau -- `log_20181026_t60` rather than `log_20181026` -- so two relaxations
  on one onset with different tau are distinct terms. Before, they collided
  and `TrajectoryModel`'s uniqueness check rejected a legitimate model: the
  one MintPy writes as `--exp 20181026 60 120`, where two fixed tau bracket
  an unknown one and the linear amplitudes blend them. Two with the *same*
  tau on one onset really are collinear and still raise.

  The pair reaches decay shapes neither member has. Against data whose true
  tau is 85 days, a 60/120 bracket leaves 0.02 % of peak RMS misfit where
  either alone leaves 0.36 %. It is an approximation and not an identity: a
  sum of exponentials with distinct rates cannot equal an exponential of a
  third rate, and in 60-digit arithmetic the residual does not fall with
  finer sampling. Close between the two values, no better than one tau
  outside them.

- `Relaxation` takes `name=` to override that, as `Sinusoid` does. This is
  required when scanning tau, since otherwise the parameter is renamed at
  every candidate; `fit_trajectory_scan`'s error now says so and gives the
  call to write.

## [0.25.0] - 2026-12-29

### Added

- `fit_trajectory_scan(collection, model_for=, candidates=, ...)` ->
  `TrajectoryScan`: fits a model whose shape depends on one parameter --
  a relaxation time, a period, an unknown step date -- at every candidate
  value and keeps each site's best.

  This is what the terms taking their shape parameters as arguments buys. For
  a model linear in every parameter but one, the linear parameters are exact
  at any candidate value of the odd one out, so the search runs over that one
  alone: C linear fits rather than a nonlinear optimisation per site, with no
  initial guess to supply, no convergence to fail and no local minimum to
  settle into. 200,000 sites at 16 candidates takes 28 s.

  `best` (N, K) is the candidate each site chose, `misfit` (N, C, K) the whole
  curve, and `resolution()` the drop in misfit from worst candidate to best as
  a fraction of the worst. That last one is the point: on synthetic sites with
  a real 45-day relaxation it reads 0.96 and the chosen tau clusters at 41-50
  days; with no relaxation present it reads 0.005 and the chosen tau sprawls
  across the whole grid. `best` means nothing without it.

  `model_for` must return the same parameter names at every candidate, which
  is checked. The grid is the whole search -- no refinement step, so the
  answer is only as fine as `candidates`.

- `Trajectory` carries the shape each site was fitted with: `models`, the
  distinct models at least one site chose, and `model_index` (N, K) saying
  which site used which. An ordinary fit holds one and the index is all
  zeros. `evaluate` groups by it and builds one design matrix per model
  actually used, so a scanned fit reconstructs itself with no help.

  The models are held rather than the callable that built them so a
  `Trajectory` stays picklable -- a fit can be saved or handed to
  multiprocessing, which storing `model_for` would have broken for any
  `lambda`. Only the models some site chose are kept: a 25-candidate scan
  typically holds a handful.

  `model` is for the single-model case and raises when a fit holds several,
  rather than quietly returning one of them; `n_models` says which case you
  are in. `amplitude` and `phase` look up the period per model and gather it
  per site, so a scan over a *period* works too.

  `TrajectoryScan.evaluate` remains as a delegate to the trajectory's own.

- `ts4d.trajectories`: fitting a shape in time to every site at once.

  `TrajectoryModel` is a sum of terms -- `Polynomial`, `Sinusoid`, `Step`,
  `Relaxation` -- and each term declares its own parameter names and builds
  its own columns. Nothing assembles a design matrix by hand, and no two
  objects hold a list of names that could drift apart, so there is nothing to
  cross-check: the design matrix and the coefficients cannot disagree about
  which column is the sine, because the same object produced both. A term is
  anything with `names` and `columns(years)`, so custom shapes drop in.

- `PointCollection.fit_trajectory(model=, reference_epoch=, min_epochs=)` ->
  `Trajectory`, carrying `values` (N, P, K), the full `covariance`
  (N, P, P, K), `chi2_reduced` and `n_epochs`. `get(name)` and
  `get_error(name)` return plain numpy shaped for `to_grid`, with the same
  raise-on-missing wording as `get_component`. 200,000 sites x 197 epochs x 4
  parameters fits in 1.3 s.

  Per-site normal equations are accumulated in one pass with missing samples
  carrying zero weight, so gaps need no filling and no site is dropped for
  having them. A gappy site's parameters agree with a plain `lstsq` on its
  finite samples to one part in 1e9.

  Weighted by `errors` where the collection has them, with the same
  convention as `fit_ramp`: the covariance is the errors' own, inflated by
  the reduced chi-squared where that exceeds one. Unweighted the residuals
  set the scale and `chi2_reduced` is NaN. A test pins this by checking the
  reported error against the actual scatter over 3,000 realizations, and
  another by understating the errors tenfold and confirming the inflation
  recovers the right number.

- `Trajectory.amplitude(name)` and `Trajectory.phase(name)` for a seasonal
  term, propagated through the *off-diagonal* covariance rather than the two
  separate errors. This is what the full covariance is kept for. `phase` is
  in days from the reference epoch and wraps over one period, so it must not
  be averaged arithmetically; the tutorial shows the circular mean.

- `Trajectory.evaluate(epochs)` -> (N, T, K) at any epochs, for drawing a
  fitted curve through the data.

### Notes

- Every term here is nonlinear in *time* and linear in its *parameters*: the
  column for a relaxation is log(1 + dt/tau), but tau, the step dates and the
  periods are given rather than solved for, so the fit stays an ordinary
  linear least squares. Solving for a shape parameter profiles the linear
  parameters out and searches over tau alone; that belongs on top of this
  module, not inside it.

- A site with too few epochs, or whose normal equations are singular -- a
  step dated after the last epoch, say -- comes back NaN rather than raising.
  One unfittable site should not sink a scene of 200,000.

## [0.24.0] - 2026-12-29

### Changed

- `sample_along` takes `vertices=` in place of `start=` and `end=`, so one
  call covers a straight profile and a polyline that bends. Two corners is a
  line; more is a polyline, with distance measured along it rather than as
  the crow flies.

  Every site is projected onto its *nearest* point on the polyline, and its
  along-track distance is that point's arc length from the first vertex.
  Sampling each segment separately and concatenating the results, which is
  the obvious way to extend a straight profile, gets the bends wrong: a site
  near an interior vertex falls inside the swath of both segments and is
  counted twice on the inside of a bend, while the outside of the bend
  leaves a wedge that neither segment claims. Projecting gives every site
  exactly one place on the line, and a test asserts the counts add up to the
  collection across a right-angle bend.

### Added

- `ts4d.io.shapefile.read_polyline(path, feature=, part=)`: one line feature
  from any vector file OGR opens, as a `Polyline` of `vertices`, `crs_wkt`
  and `n_features`. The vertices go straight into `sample_along`.

  `crs_wkt` is there to be compared against `pc.crs.to_wkt()`, since a line
  stored in UTM read against lon/lat data gives a profile through the wrong
  place with nothing to signal it. `n_features` is there because files
  usually hold more than one line.

  GDAL is imported inside the reader, so importing the module costs nothing.
  The geometry handling is factored out of the file opening and is tested
  against a stand-in for OGR's interface, so multi-part lines, 3D lines and
  a polygon passed by mistake are all covered without GDAL installed.

## [0.23.0] - 2026-12-29

### Added

- `tools/make_synthetic_gnss.py`: a synthetic GNSS network over the same
  ground as the synthetic PS dataset, so the tutorial's reference tie runs
  on real data instead of a `gnss = ...` placeholder.

  Every signal is evaluated from `make_synthetic_ps.py` rather than
  reimplemented, so the two datasets cannot drift apart: the same Mogi
  source, the same subsidence bowl, the same regional gradient. What differs
  is what differs between the sensors — daily sampling rather than every
  twelve days, so the two have to be aligned with `at_epochs`; no
  atmospheric screen, since GNSS processing estimates the troposphere; no
  arbitrary datum, since GNSS sits in a global frame and an InSAR stack does
  not; and real formal errors, so `fit_ramp` has something to weight with.

  `make_gnss()` builds the arrays, the CLI writes an `.npz`, and
  `load_gnss(path, crs=)` reads it back as a `PointCollection`.
  `--error-optimism` divides the reported errors without touching the
  noise, which reproduces the way real GNSS formal errors understate
  time-correlated scatter and makes the reduced chi-squared climb
  accordingly.

- `tests/test_synthetic_gnss.py`, and `tests/conftest.py` now puts `tools/`
  on the path, since the tutorial leans on what is in there.

### Notes

- End to end on the full synthetic scene, the tie brings the InSAR onto the
  GNSS: the RMS of insar minus gnss at the stations falls from 8.41 mm to
  2.95 mm, with a median reduced chi-squared of 0.82. The residual is the
  curvature of the per-epoch atmospheric screen, which a plane cannot
  remove.

## [0.22.0] - 2026-12-29

### Changed

- The whole of `src`, `tests` and `tools` is formatted with `black` at its
  default 88 columns, with `target-version = ["py310"]` to match
  `requires-python`. `black` joins `mypy` in the `dev` group, in
  `requirements.yaml`, and in a test that runs `--check`.

  Two consequences worth knowing. Inline comments that were aligned into a
  column are now two spaces after the code, which black does not negotiate
  over. And black's magic trailing comma explodes call sites one argument
  per line wherever a trailing comma is present, not only signatures, which
  makes the source taller but reads the way the signatures already did.

### Notes

- `line-length` and `target-version` are recorded in `pyproject.toml`
  rather than tuned. Black's point is that nobody argues about formatting,
  and arguing about its settings is the same argument one level down.

## [0.21.0] - 2026-12-29

### Added

- Type annotations across the public API, and `ts4d.protocols` holding what
  they are written against.

  The `Literal` aliases are the point: `Estimator`, `ErrorKind`,
  `SpatialUnits` and `RampOrder` put the valid option strings in the
  signature, where an editor offers them as you type, instead of in a
  docstring you have to go and find. `EpochLike` deliberately excludes
  integers even though `np.datetime64` accepts them, so `epoch=2` is now
  refused by a checker as well as at runtime.

  `CRSLike` and `SpatialReferenceLike` are runtime-checkable Protocols
  stating the duck-typed CRS contract -- `srs`, `IsGeographic`, `GetName`,
  `to_wkt`, with `GetLinearUnits` optional -- which until now existed only
  in prose and had to be reconstructed from memory for every test stand-in.

- `mypy` configuration in `pyproject.toml`, in the `dev` dependency group
  and in `requirements.yaml`, and a test that runs it. Annotations nobody
  checks decay into comments that lie.

### Changed

- Signatures longer than a line are written one parameter per line.
- `PointCollection.__getitem__` has `@overload`s, so an integer key is known
  to give a `PointSeries` and a mask or slice a `PointCollection`. The
  checker found this: `within` and `nearest` could not otherwise prove their
  own return types.
- `PointSeries.__init__` no longer rebinds its parameters to arrays of a
  different type; the arrays get their own names. `ParquetSource.read`
  spells out the three constructor calls rather than unpacking a shared
  `**kwargs`, which could not be checked.

### Notes

- Shapes and dtypes stay in docstrings. `np.ndarray` carries neither, and
  `NDArray[np.float64]` carries only the dtype, so the part that actually
  matters -- that `coords` is (N, 3) -- has nowhere to live in the type
  system.
- mypy is not pinned to Python 3.10: NumPy's own stubs use 3.12 syntax and
  fail to parse under an older target. Runtime support for 3.10 rests on
  `requires-python` and `from __future__ import annotations`.

## [0.20.0] - 2026-12-29

### Changed

- Every `.py` file in `src`, `tools` and `tests` now ends with
  `# end of file`, which four of them already did. A test checks it, since a
  convention nobody checks is a convention that drifts.

## [0.19.0] - 2026-12-28

### Changed

- `ts4d.reference` is now `ts4d.referencing`, so
  `from ts4d.referencing import fit_ramp`.

  Modules here are named for the type they hold -- `collection` for
  `PointCollection`, `series` for `PointSeries`, `grid` for `Grid` -- so a
  file is findable from a class name. `reference` broke that by promising a
  `Reference` it does not define: it holds `fit_ramp`, an operation, with
  `Ramp` as the by-product. A gerund says that, and leaves room for the
  other referencing operations that belong beside it.

  `grid.py` keeps its name for the same reason: it defines `Grid`, which is
  where the type-module rule is cleanest.

## [0.18.0] - 2026-12-28

### Changed

- "extent" no longer means (xmin, ymin, xmax, ymax) anywhere. That order is
  now called `bounds`, following GDAL, and the word "extent" survives only
  as `Grid.imshow_extent`, where it always carries matplotlib's (left,
  right, bottom, top). One word had been doing both jobs, which is how an
  image ends up drawn across the wrong box.

  Renamed: `Grid.extent` to `Grid.bounds`, `ParquetSource.extent` to
  `ParquetSource.bounds`, and the `extent=` argument of
  `PointCollection.to_grid` to `bounds=`.

  `select(bbox=...)` and `ParquetSource.file_bbox` keep their names:
  "bbox" is the GeoParquet specification's own word for the declared value,
  and it already carries the same (xmin, ymin, xmax, ymax) order.

## [0.17.0] - 2026-12-28

### Added

- `Grid.imshow_extent`: the same four numbers as `extent`, reordered to
  (left, right, bottom, top) for matplotlib's `imshow`.

  Matplotlib uses the word "extent" for (left, right, bottom, top) while
  this package, GDAL and most bounding boxes use (xmin, ymin, xmax, ymax).
  Passing `Grid.extent` to `imshow` therefore draws the image across the
  wrong box, and anything else on the axes looks misplaced when it is the
  image that moved. `Grid.extent` keeps the package's order and its
  docstring now names the collision.

## [0.16.0] - 2026-12-28

### Added

- `get_field(component=, epoch=, view=False)` on `PointCollection`: one
  component at one epoch, as an (N,) array. Both selectors are keyword-only
  and required, so they cannot be transposed, and `epoch` is always a date
  rather than a position, since `epoch=2` would otherwise be ambiguous
  between the third epoch and a year.

  This is the shape `to_grid` consumes and the shape a scatter plot colours
  by, so it is usually what a call site wants. The long form
  `pc.values[:, pc.epoch_index(e), pc.component_index(c)]` still works and
  is what this does; it is just long enough that one reaches for a bare
  integer instead, which is where mistakes come from.

- `get_error_field(component=, epoch=)`, its counterpart for uncertainties,
  as `get_error` is to `get_component`.

### Notes

- `get_component` deliberately gained no `epoch=` argument. The split is by
  what comes back: `get_field` is one epoch and is a field, `get_component`
  is every epoch and is not. One way to ask each question.

## [0.15.0] - 2026-12-28

### Changed

- `PointSeries.component_index` now raises `ValueError` with the same wording
  as `PointCollection.component_index`, where it previously raised `KeyError`
  with a different message. The two classes disagreeing meant that
  `except ValueError` around code handling either one would catch the
  collection and miss the series. `ValueError` is what the sibling
  `epoch_index` raises on both classes, and what the rest of the package uses
  for bad arguments.

## [0.14.0] - 2026-12-28

### Added

- `get_error(name, view=False)` on both classes, the counterpart to
  `get_component` with the same signature: one component's uncertainty as an
  (N, T) array for a collection or a (T,) array for a series, a copy unless
  `view=True`. It raises when there are no errors, naming where they come
  from, rather than returning None for the caller to trip over.

## [0.13.0] - 2026-12-28

### Removed

- `PointCollection.lon` and `.lat`, added in 0.11.0. They were `x` and `y`
  with a CRS check, and the check was opt-in: anyone who would misread an
  easting as a longitude reaches for `x` anyway, so the protection was
  mostly illusory. The pair was also lopsided, guarding geographic
  coordinates while projected ones got nothing.

### Added

- `crs_kind` on both classes: 'geographic', 'projected' or 'undefined'. The
  explicit version of the question `lon` was answering implicitly, and it
  works for projected coordinates too:

      if pc.crs_kind != "geographic":
          raise ValueError("this plot assumes lon/lat")

## [0.12.0] - 2026-12-28

### Changed

- `coords` and the coordinate accessors (`x`, `y`, `z`, `lon`, `lat`) now
  return read-only views, on both classes. Positions were writable in place
  before, so `lon = pc.lon; lon += 1.0` silently moved every site in the
  collection, and `pc.coords[0, 0] = ...` quietly invalidated any distance,
  grid or profile already derived from it. A site's position is its identity;
  to change positions, build a new collection.

  `values` and `errors` stay editable in place, because correcting a
  measurement is an ordinary thing to want and does not change what the sites
  are. The rest of the package already froze its arrays -- `Selection`,
  `ParquetSource.coords` and `Ramp` -- so this makes `PointCollection`
  consistent with them rather than the exception.

  The views are taken without freezing the stored array, since the raw
  `coords=` constructor does not always copy what it is given and freezing a
  caller's own array would be rude.

### Notes

- `docs/tutorial.md` now says plainly that gridding is not needed to plot a
  map: `pcolormesh` requires a 2D array and cannot take a point cloud, but
  `ax.scatter(pc.x, pc.y, c=...)` can, and draws all 200,000 synthetic sites
  in about half a second. Grid when the point count reaches millions, when a
  continuous surface is wanted, or when the raster itself is needed.

## [0.11.0] - 2026-12-28

### Added

- Coordinate accessors on `PointCollection` and `PointSeries`: `x`, `y` and
  `z` for the three coordinate columns, as views rather than copies.
- `lon` and `lat` on `PointCollection`, the same columns but refusing when
  the coordinates cannot be degrees: always on a projected CRS, and on an
  undefined one whose coordinates fall outside the lon/lat envelope. The
  reasoning is the same as having `from_lonlat` and `from_xy` as separate
  constructors -- on a projected collection the first column is an easting,
  and returning it as a longitude would undo on the way out the care taken
  on the way in.
- `epoch_index(epoch)` on both classes, the companion to `component_index`,
  so one time slice reads as
  `pc.values[:, pc.epoch_index("2020-06-01"), pc.component_index("LOS")]`.
  An epoch that is absent raises and the message names the nearest one
  present; nothing is interpolated.
- `Grid.edges` and `Grid.centers`: cell boundaries and middles, so plotting
  needs no geotransform arithmetic. `edges` is what `pcolormesh` wants,
  `centers` what `contour` wants.
- `docs/tutorial.md` gains a plotting recipe and a section on reaching one
  epoch.

## [0.10.0] - 2026-12-27

### Added

- `docs/tutorial.md`: a walk through the package on the synthetic dataset,
  from opening the file to tying it to a reference network. Every number in
  it was produced by running the code, and it closes with the rules the
  package keeps.

- `PointCollection.at_epochs(epochs)`: restrict to exactly the epochs given,
  in that order. A restriction, not a resampling -- every epoch asked for
  must already be present. This is what aligns two collections recorded on
  different cadences before they can be compared:

      common = np.intersect1d(insar.epochs, gnss.epochs)
      insar, gnss = insar.at_epochs(common), gnss.at_epochs(common)

  Resampling one onto the other's dates would be temporal interpolation,
  which is a modelling decision and deliberately not something these classes
  do quietly.

- `ts4d.referencing`: tying a scattered field to an independent network.

  `fit_ramp(samples, reference, order=)` models the difference between two
  collections as a polynomial in position, fitted per epoch and component.
  `order='offset'` fits one constant and ties the datum only; `'plane'` adds
  gradients east and north and removes a long-wavelength ramp. `samples`
  comes from `sample_at` at the station coordinates, which is what makes the
  two line up element by element.

  `Ramp` holds `coefficients`, `covariance`, `chi2_reduced`, `n_stations`
  and the `origin` the polynomial is centred on, with `evaluate`,
  `uncertainty` and `apply`. Fitting and removing are separate acts: a wild
  gradient estimate means something is wrong with a station rather than with
  the ground, and the parameters are worth looking at before they are
  trusted.

  `Ramp.uncertainty` evaluates the fit covariance at any position, so the
  reference uncertainty is smallest at the station centroid and grows away
  from it. `apply` adds it in quadrature to whatever the collection already
  carried, so a site far from the network ends up with a larger error than
  one among the stations. That is the distance-dependent reference error,
  under independent errors, with nothing to estimate separately.

### Notes

- A fit needs one more station than it has parameters, so two for an offset
  and four for a plane. Fitting exactly as many as there are parameters gives
  a perfect fit with no residual and no way to tell that it is meaningless;
  such epochs are left NaN rather than filled in. Collinear stations cannot
  define a plane, and are refused the same way.
- Where the weighted fit's reduced chi-squared exceeds one, the covariance is
  inflated by it, keeping one honest uncertainty rather than two numbers to
  reconcile, and erring wide rather than narrow. With no errors on either
  side the fit is unweighted, its covariance comes from the misfit instead,
  and `chi2_reduced` is NaN to say that nothing tested the model.

## [0.9.0] - 2026-12-27

### Added

- `PointCollection.sample_along(start=, end=, spacing_m=, swath_width_m=,
  bin_width_m=, estimator=, error=, min_sites=, units=)`: a profile of
  stations along a line, each carrying its own timeseries.

  The same operation as `sample_at` with a different neighbourhood: each
  station gathers the sites inside a rectangle aligned with the line,
  `bin_width_m` along it and `swath_width_m` across, instead of inside a
  circle. `bin_width_m` defaults to `spacing_m`; wider overlaps, narrower
  warns, since sites in the gaps would contribute to nothing.

  Stations sit *on the line*, at distances of exactly 0, spacing, 2 x spacing
  and so on, with the first and last on the ends as asked. Their
  neighbourhoods therefore hang half off the line at each end and gather
  roughly half as many sites, which shows in `n_sites` and in a larger error
  rather than being hidden.

  `site_attrs` carries `distance_m`, `n_sites`, `bin_width_m` and
  `swath_width_m`. Because the stations share one epoch axis, the
  value-against-distance-against-time image is simply `values[:, :, k]`, with
  `site_attrs['distance_m']` on one axis and `epochs` on the other -- no new
  object is needed for it.

  A station that found no sites survives with its position, distance and a
  count of zero, so gaps along a profile stay where they belong.

### Changed

- The local Cartesian frame that `distances_to` works in is now shared with
  the profile projection (`_metric_offsets_`), so a distance query and a
  profile cannot disagree about where a site is.

### Notes

- Projection onto a profile line happens in a local frame centred on `start`,
  the same approximation `distances_to` uses. Over tens to a few hundred
  kilometres that costs a fraction of a percent. It is not a map projection
  and should not be used for a profile across a continent.

## [0.8.0] - 2026-12-27

### Added

- `PointCollection.to_grid(field, cell_size=, extent=, estimator=, error=,
  min_sites=)`: bins a per-site scalar onto a regular grid and returns a
  `Grid`.

  It takes any array with one value per site, so one call covers an epoch
  slice (`pc.values[:, t, k]`), a site attribute, or a quantity fitted per
  site later on. The epoch axis never enters, which is what keeps it cheap:
  gridding many epochs is many calls, by choice rather than by accident.

  Nothing is interpolated. A cell with no sites is NaN and its count is zero,
  so an empty cell cannot be read as a measured value.

- `ts4d.Grid`: a named tuple of `values`, `errors`, `counts`, `transform`,
  `crs` and `extent`, with `shape`, `cell_size` and `filled_fraction`.
  Rows run north to south and `transform` is a GDAL-style geotransform, so it
  passes straight to `SetGeoTransform`.

  This is deliberately a labelled bundle rather than a class with raster
  methods. ts4d holds irregular points; once values are on a grid, smoothing,
  gradients, masking and GeoTIFF export belong to raster tools, so the grid
  is handed over rather than grown into.

### Notes

- `cell_size` is in the collection's own coordinate units, which for a
  geographic CRS means degrees rather than metres. That follows the raster
  convention and keeps the geotransform usable, but a cell in a geographic
  CRS is not square on the ground.
- The far edges of the grid are closed, as the last bin of a histogram is, so
  a site sitting exactly on the north or east edge lands in the last cell
  instead of falling off the grid.

## [0.7.0] - 2026-12-23

### Added

- `PointCollection.sample_at(x=, y=, radius_m=, estimator=, error=,
  min_sites=, units=)`: samples the field at given positions, selecting the
  sites nearby and collapsing them in one operation. Scalars give a
  `PointSeries`, arrays give a `PointCollection` with one site per sample.

  The result sits at the position asked for, not at the centroid of the
  sites that contributed. Samples of different datasets at the same place
  therefore line up exactly, and samples along a profile stay on the line
  instead of wandering off it with the local scatterer distribution. Height
  is NaN, because a sample position has no elevation of its own.

  A sample that found no scatterers survives, with its position, radius, a
  site count of zero and NaN values, so grids and profiles keep their gaps
  where they belong instead of silently losing rows.

  The radius and the site count ride along: in `attrs` for a single sample,
  in `site_attrs` as `sample_radius_m` and `n_sites` for several, where any
  later subsetting cuts them together with the coordinates and values.
  `radius_m` may be one value or one per position.

### Changed

- `reduce_sites` and `sample_at` take `estimator=` where `reduce_sites`
  previously took `center=`. The old name shared a root with "centroid", and
  in a geospatial package an argument that can be read as a position is
  worth renaming. `estimator` also stays accurate if weighted or robust
  estimators are added later.

### Removed

- `PointSeries.bin_epochs`. Collapsing the epoch axis is not the same kind
  of operation as collapsing the site axis: sites in a cluster are
  approximately replicates of one signal, while epochs in a bin are samples
  of a signal that is changing, so averaging them is low-pass filtering and
  the dispersion of a filtered signal is not an uncertainty. Binning also
  destroys the residual autocorrelation that a noise model would be built
  from, and any parametric question is better answered by fitting all epochs
  than by fitting bin means. Where a time average is genuinely the quantity
  of interest, that is a modelling decision and belongs in a workflow rather
  than in this class.

## [0.6.0] - 2026-12-21

### Changed

- `errors` now means one thing everywhere: the uncertainty of the value
  beside it. Nothing else goes in that slot, so a plot can be read without
  knowing which estimator produced it.
- Following from that, `reduce_sites` no longer offers a choice between a
  spread and an uncertainty. `error` is now 'empirical' (the sites'
  disagreement divided by the root of the contributing count), 'robust' (the
  same from a scaled median absolute deviation) or None. 'empirical' is the
  default. The old 'standard_deviation', 'standard_error' and 'mad' options
  are gone; the first of those was a spread rather than an uncertainty,
  which was the ambiguity being removed.
- The sites' spread is still worth looking at, so it moved to
  `epoch_attrs['site_spread']`, where it cannot be mistaken for an
  uncertainty. `errors` equals `site_spread / sqrt(n_contributing)`.
- `epoch_attrs` entries may now be `(T,)` or `(T, K)`, so they can align
  with the component axis of `values` as `site_spread` does.
- `reduce_sites` records `attrs['error_model'] = 'independent'`.

### Added

- `PointSeries.bin_epochs(spacing=, width=, center=, error=, min_samples=)`:
  averages the series into time bins and returns a new `PointSeries` whose
  `epochs` are the bin centres. `spacing` and `width` are `np.timedelta64`
  rather than numbers, so no time unit is ever implied; `width` defaults to
  `spacing` and a narrower width raises, since it would leave epochs unused.
  A wider one makes overlapping bins. `error` is 'empirical' or
  'propagated', the same two sources as `reduce_sites`, applied to the epoch
  axis instead of the site axis. `attrs` keeps whatever the series already
  carried and adds `bin_spacing`, `bin_width`, `bin_center` and `bin_error`,
  so a chain of reductions stays readable.

### Notes

- Errors are combined as though samples were independent, at both steps.
  Correlated noise is always positive in geophysical data, so the result is
  optimistic rather than pessimistic. Accounting for it properly needs the
  correlation structure, which belongs in a sensor-specific workflow rather
  than in these classes.
- With `error='empirical'`, part of the disagreement between epochs in a bin
  is the ground actually moving. A wide bin over a steadily deforming target
  reports an uncertainty that is mostly signal; 'propagated' is the more
  meaningful choice there.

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
