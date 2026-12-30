# timeseries-4d (`ts4d`)

Scattered 3D points, each carrying a displacement timeseries, stored as plain
NumPy arrays.

    src/ts4d/
        collection.py    PointCollection: N sites sharing one time axis
        series.py        PointSeries: one site (what pc[17] returns)
        grid.py          Grid: a regular raster binned from scattered sites
        referencing.py   fit_ramp / Ramp: tie a field to an independent network
        trajectories.py  TrajectoryModel / Trajectory: fit a shape in time per site
        geoprojection.py GeoProjection (needs GDAL; never imported automatically)
        io/              readers and stores (needs pyarrow)
            parquet.py   ParquetSource: inspect, select and read a wide GeoParquet file
            shapefile.py read_polyline: a profile line from OGR (needs GDAL)
    docs/
        tutorial.md      a walk through the package on a synthetic dataset
    tools/
        make_synthetic_ps.py     writes that dataset
        make_synthetic_gnss.py   and a GNSS network over the same ground

## Layering

Dependencies point one way:

    core (numpy only)  <-  io (pyarrow)  <-  later: geo / analysis (GDAL, scipy)

`ts4d` itself never imports GDAL. A `crs` is any object shaped like the
project's `GeoProjection` (`.srs`, `.to_wkt()`).

## Development

    conda env create -f requirements.yaml
    conda activate ts4d
    pip install -e .
    pytest

pytest is a developer-only dependency (`[dependency-groups]` in
`pyproject.toml`). Without conda: `pip install -e . --group dev`.
