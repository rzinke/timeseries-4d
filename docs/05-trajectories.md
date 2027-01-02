# Fitting trajectories

> Part of the [ts4d documentation](README.md). The code here runs against
> `synthetic_ps.parquet`, which `tools/make_synthetic_ps.py` generates, and
> every number was produced by running it.

## Fit a trajectory to every site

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

A fit also carries the `site_attrs` of the collection it came from, in the
same row order, so a fitted profile or a set of sampled stations keeps its own
provenance:

```python
stations = pc.sample_at(x=xs, y=ys, radius_m=500)
fit = stations.fit_trajectory(model=model)

fit.site_attrs["n_sites"]        # how many sites went into each station
fit.get("velocity", component="LOS")
```

No need to hold the collection beside the fit and trust that the two row
orders still agree.

### Naming sites

Geodesy identifies a station by its code, not by its row, so `name` is a
site attribute the package knows about. Both samplers take it:

```python
stations = pc.sample_at(
    x=xs, y=ys, radius_m=500,
    site_attrs={"name": ["ARSA", "ZIMM", "GRAZ00DEU"]},
)
fit = stations.fit_trajectory(model=model)

fit.get("velocity", component="LOS")[fit.site_index("ZIMM")]
```

`site_index` reads like `component_index` and `epoch_index`, and errors the
same way when a name is absent. Names are validated rather than coerced:
at most nine characters (the current IGS width, as in `ARSA00AUT`), unique,
and no blanks. Nine characters is a fixed-width numpy string array, which
truncates silently on its own -- hence the check rather than a cast.

`load_gnss` in `tools/make_synthetic_gnss.py` writes the same key, so a GNSS
network arrives already named.

A single site knows its own name and can fit itself:

```python
ts = pc.sample_at(x=21.8167, y=38.3011, radius_m=240,
                  site_attrs={"name": "ARSA"})
ts.name                                     # 'ARSA', a string not an array

fit = ts.fit_trajectory(model=model)
fit.get("velocity", component="LOS")[0]     # one site, so index 0
```

`pc[i]` carries the name over too. The fit returns a `Trajectory` holding one
site rather than a type of its own, so its parameters are read with a `[0]`:
a second result class would be one more thing to keep in step with the first,
for no gain but the index.

A collection iterates over its sites, each as a `PointSeries`:

```python
for station in stations:
    ax.scatter(station.epochs, station.get_component("LOS"),
               label=station.name)
```

Row order, so `enumerate(stations)` lines up with the rows of a fit made from
it. There is deliberately no `__len__`: it would make an empty collection
falsy, so `if pc:` would quietly mean `if pc.n_sites:`. Ask `n_sites`.

Where both sides of `fit_ramp` carry names, it compares them before it
compares coordinates:

```
samples and reference name different stations
  (only in samples: WTZR; only in reference: KALA)
```

The coordinate check already refused a mispairing, so this is not a new
guarantee -- it is the same refusal with the station named, which is the
form a geodesist can act on. Names stay optional and an unnamed pair fits
exactly as before.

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

