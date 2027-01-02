# Reading data

> Part of the [ts4d documentation](README.md). The code here runs against
> `synthetic_ps.parquet`, which `tools/make_synthetic_ps.py` generates, and
> every number was produced by running it.

## Look before you read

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

## Choose before you decode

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

## Read a region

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

## Explore inside it

Restricting is cheap and changes nothing about the data:

```python
good = pc[pc.site_attrs["coh"] > 0.7]       # 6,304 -> 5,279 sites
near = pc.within(x=21.40, y=38.30, radius_m=500)      # (93, 197, 1)
```

`radius_m` is always metres, even though these coordinates are degrees — the
longitude scaling happens inside. An empty result is normal rather than an
error: scatterer coverage is patchy, and a circle can legitimately contain
nothing.

