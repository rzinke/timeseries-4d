import numpy as np
import pytest

from ts4d import PointCollection, PointSeries


@pytest.fixture
def grid(epochs, utm32):
    """A 5 x 5 grid of sites 100 m apart, values equal to the site index."""
    xs, ys = np.meshgrid(
        np.arange(5) * 100.0 + 500_000, np.arange(5) * 100.0 + 5_000_000
    )
    v = np.tile(np.arange(25.0)[:, None], (1, len(epochs)))
    return PointCollection.from_xy(
        x=xs.ravel(),
        y=ys.ravel(),
        epochs=epochs,
        values=v,
        components=("LOS",),
        crs=utm32,
        site_attrs={"coh": np.linspace(0.5, 0.95, 25)},
    )


#### A single sample
def test_single_sample_sits_where_it_was_asked_for(grid):
    s = grid.sample_at(x=500_040, y=5_000_030, radius_m=100)
    assert isinstance(s, PointSeries)
    # not the centroid of the contributing sites, which is elsewhere
    assert np.allclose(s.coords[:2], [500_040, 5_000_030])
    assert np.isnan(s.coords[2])  # no elevation


def test_single_sample_records_its_radius_and_count(grid):
    s = grid.sample_at(x=500_000, y=5_000_000, radius_m=150)
    a = dict(s.attrs)
    assert a["sample_radius_m"] == 150 and a["n_sites"] == 4
    assert a["estimator"] == "mean" and a["error"] == "empirical"
    assert s.epoch_attrs["n_contributing"].tolist() == [4] * s.n_epochs


def test_single_sample_averages_the_sites_inside(grid):
    s = grid.sample_at(x=500_000, y=5_000_000, radius_m=150)
    # sites 0, 1, 5 and 6: values 0, 1, 5, 6
    assert np.allclose(s.values[:, 0], np.mean([0, 1, 5, 6]))
    assert np.allclose(s.errors[:, 0], np.std([0, 1, 5, 6], ddof=1) / 2.0)


def test_an_empty_sample_keeps_its_position(grid):
    s = grid.sample_at(x=400_000, y=5_000_000, radius_m=50)
    assert np.allclose(s.coords[:2], [400_000, 5_000_000])
    assert np.isnan(s.values).all()
    assert dict(s.attrs)["n_sites"] == 0
    assert s.epoch_attrs["n_contributing"].tolist() == [0] * s.n_epochs


#### Several samples
def test_several_samples_give_a_collection_at_the_asked_positions(grid):
    xs = np.array([500_000.0, 500_200.0, 400_000.0])
    ys = np.array([5_000_000.0, 5_000_200.0, 5_000_000.0])
    out = grid.sample_at(x=xs, y=ys, radius_m=150)
    assert isinstance(out, PointCollection) and out.n_sites == 3
    assert np.allclose(out.coords[:, 0], xs)
    assert np.allclose(out.coords[:, 1], ys)
    assert np.isnan(out.coords[:, 2]).all()


def test_several_samples_record_radius_and_count_per_sample(grid):
    out = grid.sample_at(
        x=np.array([500_000.0, 400_000.0]),
        y=np.array([5_000_000.0, 5_000_000.0]),
        radius_m=150,
    )
    assert out.site_attrs["n_sites"].tolist() == [4, 0]
    assert np.allclose(out.site_attrs["sample_radius_m"], 150)


def test_a_gap_survives_so_grids_keep_their_holes(grid):
    out = grid.sample_at(
        x=np.array([500_000.0, 400_000.0]),
        y=np.array([5_000_000.0, 5_000_000.0]),
        radius_m=150,
    )
    assert np.isfinite(out.values[0]).all()
    assert np.isnan(out.values[1]).all()  # the hole stays in place


def test_per_sample_attributes_survive_subsetting(grid):
    xs = np.array([500_000.0, 500_200.0, 400_000.0])
    out = grid.sample_at(x=xs, y=np.full(3, 5_000_000.0), radius_m=150)
    kept = out[out.site_attrs["n_sites"] > 0]
    assert kept.n_sites == 2
    assert kept.site_attrs["sample_radius_m"].shape == (2,)


def test_radius_may_vary_between_samples(grid):
    out = grid.sample_at(
        x=np.array([500_000.0, 500_000.0]),
        y=np.array([5_000_000.0, 5_000_000.0]),
        radius_m=np.array([50.0, 150.0]),
    )
    assert out.site_attrs["n_sites"].tolist() == [1, 4]
    assert out.site_attrs["sample_radius_m"].tolist() == [50.0, 150.0]


#### Consistency with the pieces it replaces
def test_a_sample_matches_within_then_reduce_except_for_position(grid):
    s = grid.sample_at(x=500_040, y=5_000_030, radius_m=120)
    old = grid.within(x=500_040, y=5_000_030, radius_m=120).reduce_sites()
    assert np.allclose(s.values, old.values, equal_nan=True)
    assert np.allclose(s.errors, old.errors, equal_nan=True)
    assert not np.allclose(s.coords[:2], old.coords[:2])  # the whole point


def test_estimator_and_error_options_carry_through(grid):
    med = grid.sample_at(
        x=500_000, y=5_000_000, radius_m=150, estimator="median", error="robust"
    )
    assert np.allclose(med.values[:, 0], np.median([0, 1, 5, 6]))
    assert dict(med.attrs)["estimator"] == "median"
    none = grid.sample_at(x=500_000, y=5_000_000, radius_m=150, error=None)
    assert none.errors is None


def test_min_sites_blanks_a_thin_sample(grid):
    s = grid.sample_at(x=500_000, y=5_000_000, radius_m=50, min_sites=2)
    assert dict(s.attrs)["n_sites"] == 1  # the count is still honest
    assert np.isnan(s.values).all()  # but the value is withheld


def test_sampling_after_a_quality_cut(grid):
    """Filtering is a restriction, so it composes before the collapse."""
    at = dict(x=500_200, y=5_000_200, radius_m=150)
    whole = grid.sample_at(**at)
    good = grid[grid.site_attrs["coh"] > 0.7].sample_at(**at)
    assert 0 < dict(good.attrs)["n_sites"] < dict(whole.attrs)["n_sites"]
    assert not np.allclose(good.values, whole.values)


#### Argument checks
def test_mismatched_x_and_y(grid):
    with pytest.raises(ValueError, match="matching 1D arrays"):
        grid.sample_at(x=np.array([1.0, 2.0]), y=np.array([1.0]), radius_m=100)


def test_wrong_number_of_radii(grid):
    with pytest.raises(ValueError, match="one value or one per position"):
        grid.sample_at(
            x=np.array([500_000.0, 500_100.0]),
            y=np.array([5_000_000.0, 5_000_000.0]),
            radius_m=np.array([50.0, 100.0, 150.0]),
        )


@pytest.mark.parametrize("bad", [0, -5, np.nan])
def test_bad_radius(grid, bad):
    with pytest.raises(ValueError, match="radius_m must be positive"):
        grid.sample_at(x=500_000, y=5_000_000, radius_m=bad)


def test_bad_estimator_and_error(grid):
    with pytest.raises(ValueError, match="estimator must be 'mean'"):
        grid.sample_at(x=500_000, y=5_000_000, radius_m=100, estimator="avg")
    with pytest.raises(ValueError, match="error must be 'empirical'"):
        grid.sample_at(x=500_000, y=5_000_000, radius_m=100, error="scatter")


def test_arguments_are_keyword_only(grid):
    with pytest.raises(TypeError):
        grid.sample_at(500_000, 5_000_000, 100)


# end of file
