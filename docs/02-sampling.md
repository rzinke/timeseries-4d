# Sampling points and profiles

> Part of the [ts4d documentation](README.md). The code here runs against
> `synthetic_ps.parquet`, which `tools/make_synthetic_ps.py` generates, and
> every number was produced by running it.

## Sample the field at a point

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
place and difference them element by element, and it is what referencing depends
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

## Profile across space and time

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

