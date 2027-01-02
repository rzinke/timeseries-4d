# timeseries-4d (`ts4d`)

Scattered 3D points, each carrying a displacement timeseries, stored as plain
NumPy arrays.

    src/ts4d/
        collection.py    PointCollection: N sites sharing one time axis
        series.py        PointSeries: one site (what pc[17] returns)
        grid.py          Grid: a regular raster binned from scattered sites
        referencing.py   fit_ramp / Ramp: tie a field to an independent network
        trajectories.py  TrajectoryModel / Trajectory: fit a shape in time per site
        structure.py     semivariogram: measure the spatial correlation of one epoch
        geoprojection.py GeoProjection (needs GDAL; never imported automatically)
        io/              readers and stores (needs pyarrow)
            parquet.py   ParquetSource: inspect, select and read a wide GeoParquet file
            shapefile.py read_polyline: a profile line from OGR (needs GDAL)
    docs/
        README.md        the documentation index and the rules the package keeps
        01-reading.md    inspect a file, choose a subset, read it into memory
        02-sampling.md   a timeseries at a place, and along a line
        03-maps.md       grid a single epoch and plot it
        04-referencing.md  tie each epoch to reference stations
        05-trajectories.md replace the epoch axis with named parameters
        06-noise.md      semivariograms, and what the uncertainties assume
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
