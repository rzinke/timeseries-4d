# -*- coding: utf-8 -*-
"""Grid: a regular raster binned from scattered sites.

This is the exit door from the scattered world. ts4d holds irregular points;
once values are on a regular grid, the useful operations (smoothing,
gradients, masking, differencing, writing a GeoTIFF) belong to raster tools,
so this module hands over an array, a geotransform and a CRS rather than
growing raster methods of its own.

Nothing here interpolates. A cell with no sites in it is NaN, and the count
of contributing sites is reported alongside, so an empty cell can never be
mistaken for a measured zero.
"""

from typing import NamedTuple

from .protocols import CRSLike, ErrorKind, Estimator

import numpy as np

# Scales a median absolute deviation to estimate the same thing as a standard
# deviation, matching PointCollection.MAD_TO_SIGMA.
MAD_TO_SIGMA = 1.4826


class Grid(NamedTuple):
    """A regular grid of binned values, north-up.

    Attributes
    ----------
    values : (ny, nx) float64
        The binned statistic, NaN where no site contributed. Row 0 is the
        northernmost, as GDAL and most raster tools expect.
    errors : (ny, nx) float64 | None
        Uncertainty of each cell's value, NaN where fewer than two sites
        contributed. None if no error was asked for.
    counts : (ny, nx) int64
        Sites that contributed to each cell.
    transform : tuple of 6 floats
        GDAL-style geotransform: (x_min, dx, 0, y_max, 0, -dy). Pass it
        straight to gdal.Dataset.SetGeoTransform.
    crs : GeoProjection
        Carried through from the collection; the cell sizes are in this CRS's
        own units, not metres.
    bounds : tuple of 4 floats
        (x_min, y_min, x_max, y_max) of the grid's outer edges, following
        GDAL's sense of the word and matching `select(bbox=...)`.

        The word "extent" appears in this package only as `imshow_extent`,
        and there it always carries matplotlib's meaning of (left, right,
        bottom, top). Keeping the two words apart is deliberate: they name
        the same four numbers in different orders, and one name for both is
        how an image ends up drawn across the wrong box.
    """

    values: np.ndarray
    errors: np.ndarray | None
    counts: np.ndarray
    transform: tuple
    crs: CRSLike
    bounds: tuple

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape

    @property
    def cell_size(self) -> tuple[float, float]:
        """(dx, dy), both positive, in the CRS's own units."""
        return (self.transform[1], -self.transform[5])

    @property
    def imshow_extent(self) -> tuple[float, float, float, float]:
        """(left, right, bottom, top): what matplotlib's `imshow` wants.

        The same four numbers as `bounds`, reordered. This is the only
        place the word "extent" appears in the package, and it always
        carries matplotlib's meaning:

            ax.imshow(g.values, bounds=g.imshow_extent)

        Row 0 of `values` is the northernmost, which is what `imshow`
        assumes with its default `origin="upper"`. For geographic
        coordinates pass `aspect="auto"` and set the aspect yourself, or the
        default square pixels will squash the map.
        """
        x_min, y_min, x_max, y_max = self.bounds
        return (x_min, x_max, y_min, y_max)

    @property
    def edges(self) -> tuple[np.ndarray, np.ndarray]:
        """(x_edges, y_edges), nx+1 and ny+1 long: cell boundaries.

        What `pcolormesh` wants. `y_edges` descends, because row 0 is the
        northernmost, and matplotlib handles that without complaint.
        """
        x_min, dx, _, y_max, _, neg_dy = self.transform
        ny, nx = self.values.shape
        return (x_min + np.arange(nx + 1) * dx, y_max + np.arange(ny + 1) * neg_dy)

    @property
    def centers(self) -> tuple[np.ndarray, np.ndarray]:
        """(x_centers, y_centers), nx and ny long: cell middles.

        What `contour` wants. Spelled the way matplotlib and NumPy spell it,
        rather than the way the rest of this package's prose does.
        """
        x_edges, y_edges = self.edges
        return (0.5 * (x_edges[:-1] + x_edges[1:]), 0.5 * (y_edges[:-1] + y_edges[1:]))

    @property
    def filled_fraction(self) -> float:
        """Fraction of cells that hold at least one site."""
        return float((self.counts > 0).mean()) if self.counts.size else 0.0

    def __repr__(self):
        ny, nx = self.values.shape
        dx, dy = self.cell_size
        return (
            f"<Grid {ny} x {nx} cells of {dx:g} x {dy:g}, "
            f"{self.filled_fraction:.1%} filled, "
            f"{'with' if self.errors is not None else 'no'} errors>"
        )


def _cell_statistic_(
    cell: np.ndarray,
    field: np.ndarray,
    n_cells: int,
    estimator: Estimator,
    error: ErrorKind | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Per-cell statistic and uncertainty, from flat cell indices.

    `cell` holds one cell index per site, `field` the value at that site;
    both have had their NaNs removed already. Returns value, error and count
    arrays of length `n_cells`, with NaN where a cell has nothing to say.

    Written with bincount and one sort rather than a loop, so a million sites
    over a large grid stays fast, and with NumPy alone, because the core of
    this package does not depend on SciPy.
    """
    counts = np.bincount(cell, minlength=n_cells)
    with np.errstate(invalid="ignore", divide="ignore"):
        sums = np.bincount(cell, weights=field, minlength=n_cells)
        mean = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)

    if estimator == "median":
        value = _grouped_median_(cell, field, n_cells, counts)
    else:
        value = mean

    if error is None:
        return value, None, counts

    if error == "robust":
        # Deviations from each cell's own median, then the median of those
        centre = (
            value
            if estimator == "median"
            else _grouped_median_(cell, field, n_cells, counts)
        )
        deviation = np.abs(field - centre[cell])
        sigma = MAD_TO_SIGMA * _grouped_median_(cell, deviation, n_cells, counts)
    else:
        # Sample standard deviation from the sums of values and of squares
        with np.errstate(invalid="ignore", divide="ignore"):
            sq = np.bincount(cell, weights=field**2, minlength=n_cells)
            var = (sq - counts * mean**2) / np.maximum(counts - 1, 1)
        sigma = np.sqrt(np.maximum(var, 0.0))

    with np.errstate(invalid="ignore", divide="ignore"):
        errors = sigma / np.sqrt(np.maximum(counts, 1))
    # A spread across one site is unknown, not zero
    errors[counts < 2] = np.nan
    return value, errors, counts


def _grouped_median_(cell, field, n_cells, counts):
    """Median of `field` within each cell, without a Python loop.

    Sorting by (cell, value) puts every cell's values together and in order,
    so each median is an index lookup rather than a separate call.
    """
    out = np.full(n_cells, np.nan)
    if len(cell) == 0:
        return out
    order = np.lexsort((field, cell))
    sorted_cell, sorted_field = cell[order], field[order]
    present = np.flatnonzero(counts > 0)
    starts = np.searchsorted(sorted_cell, present, side="left")
    k = counts[present]
    lower = sorted_field[starts + (k - 1) // 2]
    upper = sorted_field[starts + k // 2]  # same element when k is odd
    out[present] = 0.5 * (lower + upper)
    return out


# end of file
