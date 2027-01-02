# Maps and time slices

> Part of the [ts4d documentation](README.md). The code here runs against
> `synthetic_ps.parquet`, which `tools/make_synthetic_ps.py` generates, and
> every number was produced by running it.

## Map view: grid a time slice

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

## Getting at one epoch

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

