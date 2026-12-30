# ts4d tutorial

A walk through the package on a synthetic dataset, from opening a 72 MB
GeoParquet file to tying it to a reference network. Every number below was
produced by running the code against `synthetic_ps.parquet`, so you can
follow along and check as you go.

The file holds 200,000 persistent scatterers over Greece, 197 epochs from
June 2016 to November 2022, with a Mogi inflation source planted at
21.40 E, 38.30 N and a subsidence bowl at 22.10 E, 37.30 N. What was planted
is recorded in the file itself, under the metadata key `synthetic_truth`.

---

## 1. Look before you read

Opening a file reads its footer only — no column data at all.

```python
from ts4d.io.parquet import ParquetSource

src = ParquetSource("synthetic_ps.parquet")
print(src.summary())
```

`summary()` returns a string rather than printing, so wrap it in `print`.
It tells you the shape, the row groups, the epoch cadence, the attribute
columns, the declared CRS, and any notes — such as the epoch columns not
being in chronological order, which the reader sorts out for you.

## 2. Choose before you decode

Parquet stores one column per date, so one site's whole timeseries is
scattered across as many column chunks as there are epochs. Reading a single
pixel therefore costs the same as reading everything near it. `select` picks
the rows and dates, and `describe_selection` tells you what reading them
will cost before you commit:

```python
sel = src.select(bbox=(21.30, 38.20, 21.50, 38.40))
print(src.describe_selection(sel))
```

```
Selection: 6,304 of 200,000 sites, 197 of 197 epochs
  epochs        2016-06-14 .. 2022-11-22
  row groups    7 of 7 touched
  reading       decodes about 157.60 MB of epoch data; the result holds 4.97 MB
```

Note the asymmetry: 157 MB decoded to produce 5 MB. That is the cost of the
columnar layout, and it is per row group rather than per site — which is why
the right move is to read a generous region **once** and then explore inside
it, rather than reading one pixel at a time.

## 3. Read a region

```python
pc = src.read(sel, components=("LOS",), attrs=["coh"], height="height")
```

```
<PointCollection 6,304 sites x 197 epochs x 1 comp (LOS),
 2016-06-14..2022-11-22, no errors, crs=WGS 84, 1 site attrs, 0.01 GB>
```

`components` is required, because the file cannot tell you what its numbers
mean. `crs` defaults to the one the file declares. `attrs` names the
attribute columns you want; `height` makes that column the z coordinate.
Nothing else is read.

A `PointCollection` is three axes: sites, epochs, components. Every per-site
array — coordinates, values, errors, each site attribute — is the same length
and is cut together by any subsetting, so they cannot get out of step.

## 4. Explore inside it

Restricting is cheap and changes nothing about the data:

```python
good = pc[pc.site_attrs["coh"] > 0.7]       # 6,304 -> 5,279 sites
near = pc.within(x=21.40, y=38.30, radius_m=500)      # (93, 197, 1)
```

`radius_m` is always metres, even though these coordinates are degrees — the
longitude scaling happens inside. An empty result is normal rather than an
error: scatterer coverage is patchy, and a circle can legitimately contain
nothing.

## 5. Sample the field at a point

Selecting nearby sites and averaging them is **one** operation, because the
position and the radius are part of what the sample is:

```python
s = pc.sample_at(x=21.40, y=38.30, radius_m=500)
```

```
<PointSeries at (21.4, 38.3, nan), 197 epochs x 1 comp (LOS),
 2016-06-14..2022-11-22, 5 attrs, 1 epoch attrs>

s.attrs                       {'n_sites': 93, 'sample_radius_m': 500.0, ...}
s.values[-1, 0] * 1000        36.61 mm
s.errors[-1, 0] * 1000         0.25 mm
s.epoch_attrs['n_contributing'] ranges 91 to 93
```

Three things worth noticing.

The result sits **at the position you asked for**, not at the centroid of the
sites that contributed. That is what lets you sample two datasets at the same
place and difference them element by element, and it is what section 8 depends
on. Height is NaN: a sample position has no elevation of its own.

`errors` means exactly one thing everywhere in this package — the uncertainty
of the value beside it. Here it is the sites' disagreement divided by the root
of the contributing count. The disagreement itself is a different quantity, so
it lives in `epoch_attrs['site_spread']` where it cannot be mistaken for an
uncertainty.

And `n_contributing` varies, because the data has gaps. 91 of 93 sites at some
epochs. That count is what converts between a standard deviation and a standard
error, and what tells you which epochs rest on less than the rest.

### A caveat on those error bars

They are honest about what they measure and optimistic about what you want.
Averaging 93 adjacent pixels suppresses noise that differs *between* pixels.
Atmospheric delay is smooth over kilometres, so every site in that circle
carries the same atmospheric offset at each epoch, and their disagreement says
nothing about it. Errors everywhere in this package assume independence, which
in geophysical data is always optimistic rather than pessimistic.

## 6. Map view: grid a time slice

Gridding takes **any array with one value per site** — an epoch slice, an
attribute, or a quantity you fit yourself later:

```python
g = pc.to_grid(pc.values[:, -1, 0], cell_size=0.002)
```

```
<Grid 100 x 100 cells of 0.002 x 0.002, 31.2% filled, with errors>
g.transform   (21.3, 0.002, 0.0, 38.4, 0.0, -0.002)
```

`Grid` is a named tuple of `values`, `errors`, `counts`, `transform`, `crs`
and `bounds`. Rows run north to south and `transform` is a GDAL geotransform,
so it goes straight to `SetGeoTransform`. This is the exit door: once values
are on a grid, smoothing, gradients, masking and GeoTIFF export belong to
raster tools.

Nothing is interpolated. 31.2% filled is not a failure — persistent
scatterers cluster on buildings and bare rock, so most cells genuinely hold
nothing, and `counts` says which. An empty cell is NaN, never a measured zero.

`cell_size` is in the collection's own coordinate units, so degrees here,
not metres.

### Plotting it

**You often do not need to grid at all.** `pcolormesh` draws quadrilaterals,
so it needs a 2D array and cannot take a point cloud. But a scatter can, and
for point data it is both simpler and more honest -- it shows you where the
scatterers actually are, which is information that gridding hides:

```python
ax.scatter(pc.x, pc.y, c=pc.site_attrs["coh"], s=0.5, linewidths=0)
```

All 200,000 sites draw in about half a second. Reach for a grid when the
point count gets into the millions, when you want a continuous surface rather
than dots, or when you need the raster itself for differencing, filtering or
export.

`Grid.edges` gives the cell boundaries, which is exactly what `pcolormesh`
wants — one more than the number of cells on each axis:

```python
import matplotlib.pyplot as plt

g = pc.to_grid(pc.site_attrs["coh"], cell_size=0.01)
x_edges, y_edges = g.edges

fig, ax = plt.subplots()
mesh = ax.pcolormesh(x_edges, y_edges, g.values, cmap="viridis")
fig.colorbar(mesh, ax=ax, label="coherence")

# degrees are not square on the ground: stretch y to match
ax.set_aspect(1 / np.cos(np.radians(np.mean(g.bounds[1::2]))))
```

For `imshow`, pass `imshow_extent` --- never `bounds`:

```python
ax.imshow(g.values, extent=g.imshow_extent, aspect="auto")
```

The package keeps two words for the same four numbers, on purpose.
`bounds` is (xmin, ymin, xmax, ymax), GDAL's order, the one `select(bbox=)`
takes. `extent` appears only as `imshow_extent`, and always carries
matplotlib's (left, right, bottom, top). Passing `g.bounds` to `imshow`
draws the image across the wrong box, and anything else on the axes --- a
profile line, say --- then looks misplaced when it is the image that moved.

Empty cells are NaN and `pcolormesh` leaves them blank, so holes in the
coverage show as holes rather than as zeros. `y_edges` descends, because row 0
is the northernmost; matplotlib handles that without complaint. Use
`g.centers` instead for `contour`, which wants cell middles.

## 6a. Getting at one epoch

`epoch_index` is the companion to `component_index`, so a single time slice
reads the same way a single component does:

```python
field = pc.get_field(component="LOS", epoch="2022-11-22")   # (200000,)
```

Both selectors are keyword-only and required, so there is no order to get
wrong. The long form says the same thing, and is what `get_field` does:

```python
pc.values[:, pc.epoch_index("2022-11-22"), pc.component_index("LOS")]
```

Nothing is interpolated: an epoch you do not have raises, and the message
names the nearest one you do. `epoch` is always a date, never a position --
`epoch=2` would otherwise be ambiguous between the third epoch and a year.

That slice is a per-site scalar, which is exactly what `to_grid` consumes and
what a scatter colours by:

```python
pc.to_grid(pc.get_field(component="LOS", epoch="2022-11-22"), cell_size=0.005)
```

For every epoch of one component, `get_component("LOS")` gives (N, T). The
names say which is which: a field is one epoch, a component is all of them.

Coordinates have accessors too: `x`, `y` and `z`, whatever the CRS. There is
no `lon`/`lat` pair, because it would be these two with an opt-in check, and
anyone who would misread an easting as a longitude reaches for `x` anyway.
Ask the CRS instead when it matters:

```python
pc.x, pc.y, pc.z              # always the coordinate columns
pc.crs_kind                   # 'geographic', 'projected' or 'undefined'
```

All of them, and `coords` itself, are **read-only views**. A site's position
is its identity: moving one in place would silently invalidate every distance,
grid and profile already derived from it, and `lon += offset` would move the
whole collection without saying so. Take a `.copy()` if you want to work on
the numbers. `values` and `errors` stay editable in place, because correcting
a measurement is ordinary and does not change what the sites are.

## 7. Profile across space and time

The same operation again, with a rectangular neighbourhood instead of a
circle:

```python
prof = pc.sample_along(vertices=[(21.30, 38.30), (21.50, 38.30)],
                       spacing_m=1000, swath_width_m=2000)
```

`vertices` takes two corners for a straight profile and more for a polyline
that bends — the same call either way, with distance measured along the line
rather than as the crow flies:

```python
bend = [(21.10, 38.30), (21.40, 38.30), (21.90, 37.60), (22.10, 37.30)]
dogleg = pc.sample_along(vertices=bend, spacing_m=3000, swath_width_m=6000)
```

That one runs 153 km through the inflating source and on to the subsiding
bowl, where a straight line between its ends would be 142 km.

Every site is projected onto its *nearest* point on the polyline. Sampling
each segment separately and concatenating the results — the obvious way to
extend a straight profile — gets the bends wrong: a site near an interior
vertex falls inside the swath of both segments and is counted twice on the
inside of a bend, while the outside of the bend leaves a wedge that neither
segment claims. Projecting gives every site exactly one place on the line.

If the line lives in a shapefile, read it:

```python
from ts4d.io.shapefile import read_polyline

line = read_polyline("refline.shp")          # or .geojson, .gpkg
prof = pc.sample_along(vertices=line.vertices,
                       spacing_m=1000, swath_width_m=2000)
```

`Polyline` also carries `crs_wkt` and `n_features`. The first is worth
comparing against `pc.crs.to_wkt()`: a line stored in UTM read against
lon/lat data gives a profile through the wrong place with nothing to signal
it. The second is there because files usually hold more than one line, and
`feature=` should be chosen knowingly.

```
<PointCollection 18 sites x 197 epochs x 1 comp (LOS), ... 4 site attrs>

distance   last epoch   sites
   0.0 km    -0.5 mm      2
   9.0 km    33.7 mm    230
  17.0 km    -8.4 mm      6
```

The Mogi source shows up as the bump at 9 km, and the site count jumps there
because a town sits on top of it — a fair imitation of why scatterer coverage
and the signal of interest so often coincide.

Stations sit on the line at distances of exactly 0, spacing, 2 × spacing, with
the first and last on the ends you gave. Their neighbourhoods therefore hang
half off the line and gather about half as many sites, which shows in
`n_sites` rather than being hidden.

**The thing you want to look at is already there.** The stations share one
epoch axis, so value against distance against time is simply:

```python
image = prof.values[:, :, 0]                      # (18, 197)
distance = prof.site_attrs["distance_m"]          # one axis
epochs = prof.epochs                              # the other
```

No separate object for it.

## 8. Tie to a reference network

An InSAR stack has no absolute datum and usually carries a long-wavelength
ramp. Given independent displacements at a few places — GNSS stations, already
projected into the same line of sight — the difference is modelled as a
polynomial in position and removed.

`tools/make_synthetic_gnss.py` writes a network to go with the PS dataset.
Every signal in it is evaluated from the model in `make_synthetic_ps.py`, so
it is the same ground — the same Mogi source, the same bowl, the same
regional gradient. What differs is what differs between the sensors: daily
sampling instead of every twelve days, no atmospheric screen, no arbitrary
datum, and real formal errors in `errors`.

```bash
python make_synthetic_gnss.py --out synthetic_gnss.npz
```

```python
import numpy as np
from make_synthetic_gnss import load_gnss
from ts4d.referencing import fit_ramp

gnss = load_gnss("synthetic_gnss.npz", crs=insar.crs)
```

The two were recorded on different cadences, so align them first. This is a
restriction, not a resampling — nothing is interpolated, and the 2,353 daily
GNSS epochs come down to the 197 the stack has:

```python
common = np.intersect1d(insar.epochs, gnss.epochs)
insar, gnss = insar.at_epochs(common), gnss.at_epochs(common)
```

Then sample the field at the station coordinates, which puts each sample
exactly on its station, and fit:

```python
samples = insar.sample_at(x=gnss.x, y=gnss.y, radius_m=3000)
ramp = fit_ramp(samples, gnss, order="plane")
corrected = ramp.apply(insar)
```

Fitting and removing are separate acts on purpose. A wild gradient estimate
means something is wrong with a station, not with the ground, so look at the
parameters before trusting them:

```python
ramp.coefficients[-1, 0]      # offset, d/dx, d/dy at the last epoch
ramp.chi2_reduced[-1, 0]      # does the model explain the disagreement?
ramp.n_stations[-1, 0]        # how many stations that epoch had
```

Run against the six synthetic stations, that brings the InSAR onto the GNSS:

```
                          before      after
insar minus gnss, mean     0.59 mm    0.00 mm
                   rms     8.41 mm    2.95 mm
reduced chi-squared, median              0.82
```

Two things in those numbers are worth reading.

A reduced chi-squared near one says the GNSS formal errors explain the
residual scatter — the fit is neither straining against understated
uncertainties nor coasting on overstated ones. Generate the network with
`--error-optimism 5` and it climbs to about 25, which is roughly what real
GNSS formal errors do, and the covariance is inflated to match.

The residual 2.95 mm is not a failure. A plane removes the constant and
linear parts of the per-epoch atmospheric screen in the PS data; that screen
is quadratic, so its curvature survives. Removing that needs a higher-order
model or more stations, and is a decision rather than a default.

### What the covariance buys you

`ramp.uncertainty(collection)` evaluates the fit covariance at any position.
It is smallest at the station centroid and grows away from it, so it *is* the
reference uncertainty as a function of distance from the network — with
nothing to estimate separately. `apply` adds it in quadrature to whatever the
collection already carried, so a site far from the stations ends up with a
larger error than one among them. Corrections are never free.

### Guards worth knowing about

A fit needs one more station than it has parameters: two for an offset, four
for a plane. Fitting exactly as many as there are parameters gives a perfect
fit with no residual and no way to tell that it is meaningless, so those
epochs are left NaN. Collinear stations cannot define a plane and are refused
the same way. An epoch where stations drop out falls back to NaN rather than
being fitted from too few.

Where the weighted fit's reduced chi-squared exceeds one, the covariance is
inflated by it — keeping one honest uncertainty rather than two numbers to
reconcile, and erring wide rather than narrow.

---

## 9. Fit a trajectory to every site

Gridding and profiling re-parameterize *space*. Fitting re-parameterizes
*time*: 197 epochs per site become four or five named parameters per site.

A model is a sum of terms, and each term names its own parameters:

```python
from ts4d.trajectories import TrajectoryModel, Polynomial, Sinusoid, Step, Relaxation

model = TrajectoryModel([
    Polynomial(degree=1),            # offset, velocity
    Sinusoid(),                      # annual_cos, annual_sin
])
print(model)
# <TrajectoryModel 4 parameters: offset, velocity, annual_cos, annual_sin>
```

Nothing here assembles a design matrix. The terms own the names, the model
concatenates them, and `model.design(epochs, reference_epoch=...)` is a
derived product you can look at but never have to build. That is the whole
point: there is no second list of names to keep in step, so the columns and
the coefficients cannot disagree about which one is the sine.

```python
fit = pc.fit_trajectory(model=model, reference_epoch="2016-06-14")
print(fit)
# <Trajectory 200000 sites x 4 params x 1 comp, 200000/200000 fitted, ref 2016-06-14>
```

That is 200,000 sites in 1.3 s. The normal equations for every site are
accumulated in a single pass, with missing samples carrying zero weight, so a
scene of gappy sites costs about what a gap-free one would and no site is
dropped for having holes.

Ask for a parameter by its name and get plain numpy back:

```python
vel = fit.get("velocity", component="LOS") * 1000        # (N,) mm/yr
err = fit.get_error("velocity", component="LOS") * 1000  # (N,) mm/yr
```

Which is exactly what `to_grid` wants, so the velocity map is one more line:

```python
grd = pc.to_grid(vel, cell_size=0.01)
# (286, 258), 88% filled, -19.1 to 8.9 mm/yr
```

At the bowl the fit returns −18.8 mm/yr and an annual amplitude of 5.8 mm.
The generator put −25 mm/yr and 8 mm of seasonal *into the ground*, then
projected them into the line of sight with the up look-vector, which is 0.736
there — so the LOS truth is −18.4 and 5.9, plus about −1.2 mm/yr of regional
gradient. Well away from both sources the fit reads −1.16 mm/yr, which is
that gradient alone. The median formal error on velocity is 0.31 mm/yr.

### Amplitude and phase

`annual_cos` and `annual_sin` are not what you want to look at. The pair is
fitted because it is linear in its parameters; the amplitude and phase come
back out:

```python
amp, amp_err = fit.amplitude("annual")   # both (N, K)
lag, lag_err = fit.phase("annual")       # days from the reference epoch
```

This is why the fit keeps the whole covariance and not just its diagonal. The
amplitude is √(cos² + sin²), so its uncertainty needs the covariance
*between* the two parameters; the separate errors alone give the wrong number.
For 200,000 sites and four parameters the full covariance is 26 MB, against
6 MB for the diagonal.

**`phase` wraps.** It runs over one period, so a site whose peak sits near the
reference epoch returns values just above 0 and just below 365.25 in equal
measure. Do not average them arithmetically — that returns about half a year
for a signal that peaks on day zero. Use a circular mean:

```python
lag_mean = np.angle(np.mean(np.exp(2j * np.pi * lag / 365.25))) * 365.25 / (2 * np.pi)
```

### Weighting, and whether to believe it

With `errors` on the collection the fit is weighted and the covariance is
theirs, inflated by the reduced chi-squared wherever that exceeds one —
exactly the convention `fit_ramp` uses. Weighting the synthetic scene by its
own white-noise model gives a median χ²ᵥ of 6.8, which is correct and
informative: the generator also puts a smooth atmospheric screen into every
epoch, that screen is not in the per-sample errors, and a trajectory model
cannot absorb it. The errors are understated by about √6.8, and the reported
covariance is scaled up to match rather than believed.

Without `errors` the residuals set the scale and `chi2_reduced` is NaN, there
being nothing to compare the scatter against.

### Nonlinear in time, linear in parameters

Steps and relaxations are shapes in time, but given their dates and time
constants they are still ordinary least squares:

```python
model = TrajectoryModel([
    Polynomial(degree=1),
    Sinusoid(),
    Step(epoch="2019-07-04"),                              # a jump
    Relaxation(epoch="2019-07-04", tau_days=30.0),         # log(1 + dt/tau)
])
```

`tau_days` is given rather than fitted, which is what keeps the fit linear.

### Two time constants instead of one

If you do not know τ, you do not have to search for it. Put two relaxations on
the same onset with τ that bracket the plausible range, and let the linear
amplitudes blend them — which is what MintPy's `--exp 20181026 60 120` does:

```python
model = TrajectoryModel([
    Polynomial(degree=1),
    Sinusoid(),
    Step(epoch="2018-10-26"),
    Relaxation(epoch="2018-10-26", tau_days=60.0),
    Relaxation(epoch="2018-10-26", tau_days=120.0),
])
# parameters: ..., log_20181026_t60, log_20181026_t120
```

A `Relaxation` names itself after its kind, its date *and* its τ, so the two
are distinct terms. Two with the same τ on one onset really are collinear and
still raise.

The pair reaches decay shapes neither member has. Fitting data whose true τ is
85 days with a 60/120 bracket leaves 0.02 % of peak RMS misfit, against 0.36 %
for either alone. **This is an approximation, not an identity** — a sum of
exponentials with distinct rates can never equal an exponential of a third
rate, and the residual does not fall with finer sampling or higher precision.
It is a very close approximation *between* the two values, and no better than a
single τ outside them, so bracket the range you believe.

The two amplitudes are strongly anti-correlated, so neither means much alone —
for the log form especially, since log(1 + t/τ) is log(t) − log(τ) once t is
well past τ, so the two columns differ by little more than a constant that the
offset absorbs.

Their *ratio* does mean something. B/(A+B) runs monotonically from 0 at τ = 60
to 1 at τ = 120, so the pair carries the time constant too. On a 20 mm signal
with 0.5 mm noise, inverting that ratio recovered τ to within about 8 days —
the same spread as fitting τ directly, because it is the same information. At
2 mm noise both are poor, which is the data's limit and not the method's.

So the bracket is not a way of hiding τ: it is a way of fitting displacements
without committing to one, while leaving τ readable from the ratio if you want
it.

A term is anything with a `names` property and a `columns(years)` method
returning one column per name, so your own shapes drop straight in.

## The rules this package keeps

**`errors` means one thing.** The uncertainty of the value beside it, never a
spread, never a different quantity. You can read a plot without knowing which
estimator produced it. Descriptive statistics such as the sites' spread live
elsewhere, under their own names.

**Positions are where you asked.** A sample sits at its query point, a profile
station on its line, a grid cell at its cell. Never at the centroid of
whatever happened to be nearby. That is what makes two datasets comparable at
the same place.

**Nothing is interpolated, in space or in time.** An empty grid cell is NaN
with a count of zero. An epoch you do not have cannot be conjured from the
ones you do. Resampling is a modelling decision and belongs in your workflow,
not quietly inside a class.

**Gaps survive.** An empty sample, station or cell keeps its position, its
radius and a count of zero, so a hole in a profile or a grid stays where it
belongs instead of vanishing from the output.

**Errors assume independence, everywhere.** Correlated noise is always
positive in geophysical data, so every uncertainty here is optimistic rather
than pessimistic. Accounting for it properly needs the correlation structure,
which belongs in a sensor-specific workflow — these classes stay agnostic.
