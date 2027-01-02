# ts4d documentation

A walk through the package on a synthetic dataset, from opening a 72 MB
GeoParquet file to tying it to a reference network. Every number below was
produced by running the code against `synthetic_ps.parquet`, so you can
follow along and check as you go.

The file holds 200,000 persistent scatterers over Greece, 197 epochs from
June 2016 to November 2022, with a Mogi inflation source planted at
21.40 E, 38.30 N and a subsidence bowl at 22.10 E, 37.30 N. What was planted
is recorded in the file itself, under the metadata key `synthetic_truth`.

---

## The guide, in order

| | |
|---|---|
| [Reading data](01-reading.md) | Inspect a file, choose a subset, read it into memory |
| [Sampling points and profiles](02-sampling.md) | A timeseries at a place, and along a line |
| [Maps and time slices](03-maps.md) | Grid a single epoch and plot it |
| [Referencing to a network](04-referencing.md) | Tie each epoch to reference stations |
| [Fitting trajectories](05-trajectories.md) | Replace the epoch axis with named parameters |
| [Measuring the noise](06-noise.md) | Semivariograms, and what the uncertainties assume |

Read them in order the first time. Each one runs against the same synthetic
file and picks up where the last left off.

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
than pessimistic. `ts4d.structure` can now measure that correlation rather
than assume it away — see [Measuring the noise](06-noise.md) — but nothing
applies it for you. Feeding a measured noise level back into `errors` stays
a decision you make, not one a class makes quietly.
