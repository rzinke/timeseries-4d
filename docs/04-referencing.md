# Referencing to a network

> Part of the [ts4d documentation](README.md). The code here runs against
> `synthetic_ps.parquet`, which `tools/make_synthetic_ps.py` generates, and
> every number was produced by running it.

## Tie to a reference network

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

