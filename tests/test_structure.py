"""Semivariograms: the fitted nugget must recover a noise level that was
put in, because that is the number it exists to produce."""

import numpy as np
import pytest

from ts4d import PointCollection
from ts4d.structure import (
    MODELS,
    Semivariogram,
    exponential,
    gaussian,
    hole_effect,
    power_law,
    sample_pairs,
    semivariogram,
    spherical,
)

EPOCHS = np.array(["2019-01-01", "2019-01-13"], dtype="datetime64[D]")


def _field(rng, n, screen_sigma, noise_sigma, length_m, size_m=100_000.0):
    """Sites with a smooth correlated screen plus independent noise, both
    of known size."""
    x = rng.uniform(0, size_m, n)
    y = rng.uniform(0, size_m, n)
    k = rng.normal(0, 1 / length_m, (300, 2))
    phase = rng.uniform(0, 2 * np.pi, 300)
    screen = np.cos(2 * np.pi * (k @ np.vstack([x, y])) + phase[:, None]).sum(0)
    screen *= screen_sigma / screen.std()
    return x, y, screen + rng.normal(0, noise_sigma, n)


def _collection(x, y, values, utm32):
    return PointCollection.from_xy(
        x=x,
        y=y,
        epochs=EPOCHS,
        values=np.stack([values, values], 1)[:, :, None],
        components=("LOS",),
        crs=utm32,
    )


#### The models themselves
def test_rng_is_the_practical_range():
    """The constants inside the models exist to make `rng` the distance at
    which 95 % of the sill is reached, so one number compares across them."""
    r = 100.0
    assert exponential(r, 1.0, 0.0, r) == pytest.approx(0.95, abs=0.01)
    assert gaussian(r, 1.0, 0.0, r) == pytest.approx(0.95, abs=0.01)
    assert spherical(np.array([r]), 1.0, 0.0, r)[0] == pytest.approx(1.0)


def test_every_model_starts_at_the_nugget():
    for name, (function, names) in MODELS.items():
        values = (1.0, 0.25, 50.0) if "psill" in names else (0.25, 0.01, 1.5)
        at_zero = np.asarray(function(np.array([0.0]), *values)).ravel()[0]
        assert at_zero == pytest.approx(0.25 if "psill" in names else 0.25)


def test_saturating_models_level_off_and_the_power_law_does_not():
    far = np.array([1e7])
    for name in ("exponential", "gaussian", "spherical"):
        reached = np.asarray(MODELS[name][0](far, 1.0, 0.25, 50.0)).ravel()[0]
        assert reached == pytest.approx(1.25, rel=1e-6)
    assert power_law(far, 0.25, 0.01, 5 / 3)[0] > 1e6


def test_hole_effect_overshoots():
    h = np.linspace(1.0, 300.0, 400)
    assert hole_effect(h, 1.0, 0.0, 100.0).max() > 1.05


#### Pair sampling
def test_dense_short_range_finds_close_pairs(utm32):
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 100_000.0, 20_000), rng.uniform(0, 100_000.0, 20_000)
    _, _, dense = sample_pairs(x, y, n_pairs=200_000, seed=0)
    _, _, plain = sample_pairs(x, y, n_pairs=200_000, dense_short_range=False, seed=0)
    # the whole point: uniform pairs are almost never close together
    assert (dense < 1000).sum() > 50 * max((plain < 1000).sum(), 1)


def test_pairs_respect_their_distance_bounds(utm32):
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 10_000.0, 2_000), rng.uniform(0, 10_000.0, 2_000)
    i, j, d = sample_pairs(
        x, y, n_pairs=50_000, min_distance=500.0, max_distance=2_000.0
    )
    assert d.min() >= 500.0 and d.max() <= 2_000.0
    assert (i == j).sum() == 0  # a self-pair has zero semivariance


def test_pair_sampling_checks_its_arguments():
    with pytest.raises(ValueError, match="matching 1-D arrays"):
        sample_pairs(np.zeros(3), np.zeros(4), n_pairs=10)
    with pytest.raises(ValueError, match="at least two sites"):
        sample_pairs(np.zeros(1), np.zeros(1), n_pairs=10)
    with pytest.raises(ValueError, match="n_pairs must be positive"):
        sample_pairs(np.zeros(5), np.zeros(5), n_pairs=0)


#### What it is for: recovering a known noise level
def test_the_nugget_recovers_the_noise_that_was_put_in(utm32):
    rng = np.random.default_rng(1)
    x, y, values = _field(
        rng, 40_000, screen_sigma=6.0, noise_sigma=2.0, length_m=15_000.0
    )
    sv = semivariogram(
        _collection(x, y, values, utm32),
        component="LOS",
        epoch="2019-01-01",
        model="gaussian",
        n_pairs=400_000,
        n_bins=18,
    )
    assert sv.noise == pytest.approx(2.0, abs=0.15)
    assert sv.get("nugget") == pytest.approx(4.0, abs=0.5)
    assert sv.sill == pytest.approx(40.0, rel=0.1)


def test_a_field_of_pure_noise_has_no_partial_sill(utm32):
    rng = np.random.default_rng(2)
    x, y = rng.uniform(0, 100_000.0, 30_000), rng.uniform(0, 100_000.0, 30_000)
    sv = semivariogram(
        _collection(x, y, rng.normal(0, 2.0, 30_000), utm32),
        component="LOS",
        epoch="2019-01-01",
        n_pairs=200_000,
    )
    assert sv.get("psill") == pytest.approx(0.0, abs=0.5)
    assert sv.noise == pytest.approx(2.0, abs=0.15)
    # fitting the sill directly would allow a sill below the nugget here
    assert sv.sill >= sv.get("nugget") - 1e-9


def test_chi2_tells_a_fitting_model_from_a_misfitting_one(utm32):
    """A smooth screen is Gaussian-shaped; the exponential is too steep at
    the origin and eats into the nugget. chi2 is what says so."""
    rng = np.random.default_rng(1)
    x, y, values = _field(rng, 40_000, 6.0, 2.0, 15_000.0)
    pc = _collection(x, y, values, utm32)
    kw = dict(component="LOS", epoch="2019-01-01", n_pairs=400_000, n_bins=18)
    good = semivariogram(pc, model="gaussian", **kw)
    poor = semivariogram(pc, model="exponential", **kw)
    assert good.chi2_reduced < poor.chi2_reduced
    assert abs(good.noise - 2.0) < abs(poor.noise - 2.0)


#### The container
def test_parameters_are_asked_for_by_name(utm32):
    rng = np.random.default_rng(3)
    x, y, values = _field(rng, 20_000, 5.0, 1.0, 20_000.0)
    sv = semivariogram(
        _collection(x, y, values, utm32),
        component="LOS",
        epoch="2019-01-01",
        n_pairs=200_000,
    )
    assert isinstance(sv, Semivariogram)
    assert sv.names == ("psill", "nugget", "rng")
    assert sv.get("nugget") == sv.values[1]
    assert sv.get_error("nugget") == sv.errors[1]
    with pytest.raises(ValueError, match="no parameter 'sill'"):
        sv.get("sill")  # it is derived, not fitted
    with pytest.raises(ValueError, match="no parameter 'wobble'"):
        sv.get_error("wobble")


def test_the_power_law_has_no_sill(utm32):
    rng = np.random.default_rng(4)
    x, y, values = _field(rng, 20_000, 5.0, 1.0, 200_000.0)
    sv = semivariogram(
        _collection(x, y, values, utm32),
        component="LOS",
        epoch="2019-01-01",
        model="power_law",
        n_pairs=200_000,
    )
    assert sv.names == ("nugget", "scale", "exponent")
    with pytest.raises(ValueError, match="no sill"):
        sv.sill
    with pytest.raises(ValueError, match="no parameter 'rng'"):
        sv.get("rng")


def test_structure_function_is_twice_the_semivariance(utm32):
    rng = np.random.default_rng(5)
    x, y, values = _field(rng, 10_000, 4.0, 1.0, 20_000.0)
    sv = semivariogram(
        _collection(x, y, values, utm32),
        component="LOS",
        epoch="2019-01-01",
        n_pairs=100_000,
    )
    assert np.array_equal(sv.structure_function, 2.0 * sv.gamma)


def test_evaluate_and_repr(utm32):
    rng = np.random.default_rng(6)
    x, y, values = _field(rng, 10_000, 4.0, 1.0, 20_000.0)
    sv = semivariogram(
        _collection(x, y, values, utm32),
        component="LOS",
        epoch="2019-01-01",
        n_pairs=100_000,
    )
    assert sv.evaluate(sv.lag).shape == sv.lag.shape
    assert sv.evaluate(0.0) == pytest.approx(sv.get("nugget"))
    assert "exponential" in repr(sv) and "pairs" in repr(sv)


def test_bins_carry_their_counts_and_uncertainties(utm32):
    rng = np.random.default_rng(7)
    x, y, values = _field(rng, 20_000, 4.0, 1.0, 20_000.0)
    sv = semivariogram(
        _collection(x, y, values, utm32),
        component="LOS",
        epoch="2019-01-01",
        n_pairs=200_000,
        n_bins=15,
    )
    assert sv.counts.sum() > 0
    usable = sv.counts >= 30
    assert sv.sigma[usable] == pytest.approx(
        sv.gamma[usable] * np.sqrt(2.0 / sv.counts[usable])
    )
    assert (np.diff(sv.lag[np.isfinite(sv.lag)]) > 0).all()


#### Refusals
def test_an_unknown_model(utm32):
    rng = np.random.default_rng(8)
    x, y, values = _field(rng, 5_000, 4.0, 1.0, 20_000.0)
    with pytest.raises(ValueError, match="no model 'quadratic'"):
        semivariogram(
            _collection(x, y, values, utm32),
            component="LOS",
            epoch="2019-01-01",
            model="quadratic",
        )


def test_an_epoch_with_almost_no_finite_sites(utm32):
    rng = np.random.default_rng(9)
    x, y = rng.uniform(0, 1000.0, 50), rng.uniform(0, 1000.0, 50)
    values = np.full(50, np.nan)
    values[0] = 1.0
    with pytest.raises(ValueError, match="finite site"):
        semivariogram(
            _collection(x, y, values, utm32), component="LOS", epoch="2019-01-01"
        )


def test_too_few_bins_for_the_model(utm32):
    rng = np.random.default_rng(10)
    x, y, values = _field(rng, 3_000, 4.0, 1.0, 20_000.0, size_m=10_000.0)
    pc = _collection(x, y, values, utm32)
    with pytest.raises(ValueError, match="usable pairs"):
        semivariogram(
            pc, component="LOS", epoch="2019-01-01", n_pairs=20, min_pairs=1_000
        )
    with pytest.raises(ValueError, match="usable bin"):
        semivariogram(
            pc,
            component="LOS",
            epoch="2019-01-01",
            n_pairs=50_000,
            n_bins=3,
            min_pairs=20_000,
        )


def test_nan_sites_are_dropped_not_fitted(utm32):
    """A NaN at this epoch removes the site from every pair it would form.
    Compared against the same field without holes, so this measures the NaN
    handling and not how well the model fits."""
    rng = np.random.default_rng(11)
    x, y, values = _field(rng, 20_000, 4.0, 1.5, 20_000.0)
    holed = values.copy()
    holed[rng.random(len(holed)) < 0.3] = np.nan

    kw = dict(component="LOS", epoch="2019-01-01", model="gaussian", n_pairs=300_000)
    whole = semivariogram(_collection(x, y, values, utm32), **kw)
    gappy = semivariogram(_collection(x, y, holed, utm32), **kw)
    assert np.isfinite(gappy.gamma[gappy.counts > 0]).all()
    assert gappy.noise == pytest.approx(whole.noise, rel=0.15)
    assert gappy.counts.sum() < whole.counts.sum()


def test_the_wrong_model_shape_biases_the_nugget(utm32):
    """The trap worth its own test: the nugget is an extrapolation of the
    fitted shape back to zero, so a model too steep at the origin eats into
    it. chi2 is what tells you."""
    rng = np.random.default_rng(12)
    x, y, values = _field(rng, 40_000, 6.0, 2.0, 15_000.0)
    pc = _collection(x, y, values, utm32)
    kw = dict(component="LOS", epoch="2019-01-01", n_pairs=400_000, n_bins=18)
    fitting = semivariogram(pc, model="gaussian", **kw)
    steep = semivariogram(pc, model="exponential", **kw)
    assert fitting.noise == pytest.approx(2.0, abs=0.15)
    assert steep.noise < 0.9 * fitting.noise
    assert steep.chi2_reduced > fitting.chi2_reduced


# end of file
