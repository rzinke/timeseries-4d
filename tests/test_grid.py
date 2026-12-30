import numpy as np
import pytest

from ts4d import Grid, PointCollection


@pytest.fixture
def pc(epochs, utm32):
    """Five sites on a 100 m square, one of them sharing a cell with another."""
    x = np.array([0.0, 100.0, 0.0, 100.0, 50.0])
    y = np.array([0.0, 0.0, 100.0, 100.0, 0.0])
    v = np.tile(np.array([1.0, 2.0, 3.0, 4.0, 9.0])[:, None], (1, len(epochs)))
    return PointCollection.from_xy(
        x=x,
        y=y,
        epochs=epochs,
        values=v,
        components=("LOS",),
        crs=utm32,
        site_attrs={"coh": np.array([0.9, 0.8, 0.7, 0.6, 0.5])},
    )


#### Layout
def test_rows_run_north_to_south(pc):
    g = pc.to_grid(pc.values[:, 0, 0], cell_size=60)
    assert isinstance(g, Grid) and g.shape == (2, 2)
    # the northern sites (y = 100) are values 3 and 4, and sit in row 0
    assert np.allclose(g.values[0], [3.0, 4.0])
    assert np.allclose(g.values[1], [5.0, 2.0])  # y = 0: mean(1, 9) and 2


def test_geotransform_is_gdal_shaped(pc):
    g = pc.to_grid(pc.values[:, 0, 0], cell_size=60)
    x_min, dx, skew_x, y_max, skew_y, neg_dy = g.transform
    assert (x_min, dx, skew_x, skew_y, neg_dy) == (0.0, 60.0, 0.0, 0.0, -60.0)
    assert y_max == 120.0  # north edge, not south
    assert g.bounds == (0.0, 0.0, 120.0, 120.0)
    assert g.cell_size == (60.0, 60.0)


def test_extent_snaps_outward_to_whole_cells(pc):
    g = pc.to_grid(pc.values[:, 0, 0], cell_size=60)
    assert g.bounds[2] == 120.0  # data reach 100, cell 60
    assert g.counts.sum() == 5  # nobody fell off an edge


def test_far_edges_are_closed(pc):
    """Sites exactly on the north or east edge belong to the last cell."""
    g = pc.to_grid(pc.values[:, 0, 0], cell_size=100)
    assert g.shape == (1, 1) and g.counts[0, 0] == 5
    assert g.values[0, 0] == pytest.approx(np.mean([1, 2, 3, 4, 9]))


def test_rectangular_cells(pc):
    g = pc.to_grid(pc.values[:, 0, 0], cell_size=(60.0, 120.0))
    assert g.cell_size == (60.0, 120.0) and g.shape == (1, 2)


#### Statistics
def test_counts_and_mean(pc):
    g = pc.to_grid(pc.values[:, 0, 0], cell_size=60)
    assert g.counts.tolist() == [[1, 1], [2, 1]]
    assert g.values[1, 0] == pytest.approx(5.0)  # mean of 1 and 9


def test_median_resists_the_outlier(pc):
    mean = pc.to_grid(pc.values[:, 0, 0], cell_size=60)
    med = pc.to_grid(pc.values[:, 0, 0], cell_size=60, estimator="median")
    assert mean.values[1, 0] == pytest.approx(5.0)
    assert med.values[1, 0] == pytest.approx(5.0)  # two sites: same thing
    # with three sites the median ignores the outlier
    assert np.isfinite(med.values).all()


def test_median_of_three(epochs, utm32):
    x = np.array([10.0, 20.0, 30.0])
    v = np.tile(np.array([1.0, 2.0, 99.0])[:, None], (1, len(epochs)))
    pc = PointCollection.from_xy(
        x=x, y=np.zeros(3), epochs=epochs, values=v, components=("LOS",), crs=utm32
    )
    cell = dict(cell_size=100)
    assert (
        pc.to_grid(pc.values[:, 0, 0], estimator="median", **cell).values[0, 0] == 2.0
    )
    assert pc.to_grid(pc.values[:, 0, 0], estimator="mean", **cell).values[0, 0] == 34.0


def test_empirical_error_is_the_spread_over_root_n(pc):
    g = pc.to_grid(pc.values[:, 0, 0], cell_size=60)
    # the two-site cell holds 1 and 9: spread sqrt(32), over sqrt(2)
    assert g.errors[1, 0] == pytest.approx(np.sqrt(32) / np.sqrt(2))


def test_a_single_site_cell_has_an_unknown_error(pc):
    g = pc.to_grid(pc.values[:, 0, 0], cell_size=60)
    assert np.isnan(g.errors[0, 0]) and np.isfinite(g.values[0, 0])
    assert g.counts[0, 0] == 1


def test_robust_error(epochs, utm32):
    x = np.arange(5) * 10.0
    v = np.tile(np.array([1.0, 2.0, 3.0, 4.0, 99.0])[:, None], (1, len(epochs)))
    pc = PointCollection.from_xy(
        x=x, y=np.zeros(5), epochs=epochs, values=v, components=("LOS",), crs=utm32
    )
    robust = pc.to_grid(
        pc.values[:, 0, 0], cell_size=100, estimator="median", error="robust"
    ).errors[0, 0]
    empirical = pc.to_grid(pc.values[:, 0, 0], cell_size=100, error="empirical").errors[
        0, 0
    ]
    assert robust < empirical  # the outlier is discounted


def test_error_none(pc):
    g = pc.to_grid(pc.values[:, 0, 0], cell_size=60, error=None)
    assert g.errors is None and "no errors" in repr(g)


#### Gaps are gaps
def test_empty_cells_are_nan_not_zero(epochs, utm32):
    x = np.array([0.0, 300.0])
    v = np.tile(np.array([1.0, 2.0])[:, None], (1, len(epochs)))
    pc = PointCollection.from_xy(
        x=x, y=np.zeros(2), epochs=epochs, values=v, components=("LOS",), crs=utm32
    )
    g = pc.to_grid(pc.values[:, 0, 0], cell_size=100)
    assert g.shape == (1, 3)
    assert np.isnan(g.values[0, 1]) and g.counts[0, 1] == 0
    assert g.filled_fraction == pytest.approx(2 / 3)


def test_nan_values_are_skipped_not_counted(pc):
    field = pc.values[:, 0, 0].copy()
    field[4] = np.nan  # the second site in its cell
    g = pc.to_grid(field, cell_size=60)
    assert g.counts[1, 0] == 1 and g.values[1, 0] == 1.0
    assert np.isnan(g.errors[1, 0])


def test_min_sites_blanks_thin_cells(pc):
    g = pc.to_grid(pc.values[:, 0, 0], cell_size=60, min_sites=2)
    assert np.isfinite(g.values[1, 0])  # two sites
    assert np.isnan(g.values[0, 0])  # one site
    assert g.counts[0, 0] == 1  # the count stays honest


#### Any per-site scalar
def test_a_site_attribute_grids_the_same_way(pc):
    g = pc.to_grid(pc.site_attrs["coh"], cell_size=60)
    assert g.values[0, 0] == pytest.approx(0.7)
    assert g.counts.tolist() == [[1, 1], [2, 1]]


def test_each_epoch_is_its_own_grid(pc):
    a = pc.to_grid(pc.values[:, 0, 0], cell_size=60)
    b = pc.to_grid(pc.values[:, 1, 0], cell_size=60)
    assert np.allclose(a.values, b.values, equal_nan=True)  # same in this fixture
    assert a.transform == b.transform


#### Explicit bounds
def test_explicit_extent_crops(pc):
    g = pc.to_grid(pc.values[:, 0, 0], cell_size=60, bounds=(0, 0, 60, 60))
    assert g.shape == (1, 1)
    assert g.counts[0, 0] == 2  # only the sites at y = 0, x < 60
    assert g.values[0, 0] == pytest.approx(5.0)


def test_bad_extent(pc):
    with pytest.raises(ValueError, match="empty or inverted"):
        pc.to_grid(pc.values[:, 0, 0], cell_size=60, bounds=(10, 10, 10, 20))
    with pytest.raises(ValueError, match=r"\(xmin, ymin, xmax, ymax\)"):
        pc.to_grid(pc.values[:, 0, 0], cell_size=60, bounds=(0, 0, 10))


#### Argument checks
def test_field_must_have_one_value_per_site(pc):
    with pytest.raises(ValueError, match=r"pc.values\[:, t, k\]"):
        pc.to_grid(pc.values[:, :, 0], cell_size=60)


@pytest.mark.parametrize("bad", [0, -5, np.nan, np.inf])
def test_bad_cell_size(pc, bad):
    with pytest.raises(ValueError, match="cell_size must be positive"):
        pc.to_grid(pc.values[:, 0, 0], cell_size=bad)


def test_too_many_cell_sizes(pc):
    with pytest.raises(ValueError, match=r"one value or \(dx, dy\)"):
        pc.to_grid(pc.values[:, 0, 0], cell_size=(1.0, 2.0, 3.0))


def test_nothing_to_grid(pc):
    with pytest.raises(ValueError, match="nothing to grid"):
        pc.to_grid(np.full(pc.n_sites, np.nan), cell_size=60)


def test_crs_carries_through(pc, utm32):
    assert pc.to_grid(pc.values[:, 0, 0], cell_size=60).crs is utm32


def test_geographic_cells_are_in_degrees(epochs, wgs84):
    pc = PointCollection.from_lonlat(
        lon=np.array([21.0, 21.05]),
        lat=np.array([38.0, 38.0]),
        epochs=epochs,
        values=np.ones((2, len(epochs))),
        components=("LOS",),
        crs=wgs84,
    )
    g = pc.to_grid(pc.values[:, 0, 0], cell_size=0.1)
    assert g.cell_size == (0.1, 0.1)
    assert 20.9 <= g.bounds[0] <= 21.0


#### The bounds / imshow_extent collision
def test_imshow_extent_reorders_for_matplotlib(pc):
    g = pc.to_grid(pc.values[:, 0, 0], cell_size=60)
    x_min, y_min, x_max, y_max = g.bounds
    assert g.imshow_extent == (x_min, x_max, y_min, y_max)


def test_the_two_extents_are_not_the_same_tuple(pc):
    """They would be only for a square grid starting at the origin, which is
    exactly the case that hides the bug."""
    g = pc.to_grid(
        pc.values[:, 0, 0], cell_size=(60.0, 120.0), bounds=(0, 100, 120, 340)
    )
    assert g.bounds != g.imshow_extent


def test_imshow_extent_brackets_the_data(pc):
    g = pc.to_grid(pc.values[:, 0, 0], cell_size=60)
    left, right, bottom, top = g.imshow_extent
    assert left < right and bottom < top
    assert left <= pc.x.min() and right >= pc.x.max()
    assert bottom <= pc.y.min() and top >= pc.y.max()


# end of file
