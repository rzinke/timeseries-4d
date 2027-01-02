"""Trajectory models and the per-site fit."""

import numpy as np
import pytest

from ts4d import PointCollection
from ts4d.trajectories import (
    DAYS_PER_YEAR,
    Polynomial,
    Relaxation,
    Sinusoid,
    Step,
    Trajectory,
    TrajectoryModel,
)

REF = "2019-01-01"


@pytest.fixture
def dates():
    """Three years at 12 days, as a real stack would be."""
    return np.datetime64(REF) + np.arange(0, 1095, 12) * np.timedelta64(1, "D")


def _collection(
    dates, parameters, model, utm32, *, n=400, noise=0.5, seed=0, gaps=0.0, errors=True
):
    """`n` sites built from known `parameters`, so the fit has a truth to
    be checked against."""
    rng = np.random.default_rng(seed)
    G = model.design(dates, reference_epoch=REF)
    clean = G @ np.asarray(parameters, dtype=float)
    values = clean[None, :] + rng.normal(0, noise, (n, len(dates)))
    if gaps:
        values[rng.random(values.shape) < gaps] = np.nan
    return PointCollection.from_xy(
        x=np.arange(n, dtype=float),
        y=np.zeros(n),
        epochs=dates,
        values=values[:, :, None],
        errors=(np.full((n, len(dates), 1), noise) if errors else None),
        components=("LOS",),
        crs=utm32,
    )


#### Terms name their own parameters
def test_polynomial_names():
    assert Polynomial(degree=0).names == ("offset",)
    assert Polynomial(degree=1).names == ("offset", "velocity")
    assert Polynomial(degree=2).names == ("offset", "velocity", "acceleration")
    assert Polynomial(degree=3).names[-1] == "t3"


def test_sinusoid_names_itself_from_its_period():
    assert Sinusoid().names == ("annual_cos", "annual_sin")
    assert Sinusoid(period_days=182.625).names[0] == "semiannual_cos"
    assert Sinusoid(period_days=60.0).names == ("p60d_cos", "p60d_sin")
    assert Sinusoid(period_days=60.0, name="tide").names == ("tide_cos", "tide_sin")


def test_dated_terms_carry_their_date():
    assert Step("2019-07-04").names == ("step_20190704",)
    assert Relaxation("2019-07-04", tau_days=30.0).names == ("log_20190704_t30",)
    assert Relaxation("2019-07-04", tau_days=30.0, kind="exp").names == (
        "exp_20190704_t30",
    )
    assert Relaxation("2019-07-04", tau_days=80.5).names == ("log_20190704_t80.5",)
    assert Relaxation("2019-07-04", tau_days=30.0, name="afterslip").names == (
        "afterslip",
    )


def test_two_relaxations_on_one_onset_are_distinct_terms():
    """MintPy's '--exp 20181026 60 120': two fixed tau at one onset, whose
    amplitudes blend them. Before tau was in the name these collided."""
    model = TrajectoryModel(
        [
            Polynomial(degree=1),
            Relaxation("2018-10-26", tau_days=60.0),
            Relaxation("2018-10-26", tau_days=120.0),
        ]
    )
    assert model.names == (
        "offset",
        "velocity",
        "log_20181026_t60",
        "log_20181026_t120",
    )


def test_the_same_relaxation_twice_is_still_refused():
    """Same onset, same kind, same tau really is collinear."""
    with pytest.raises(ValueError, match="unique across terms"):
        TrajectoryModel(
            [
                Relaxation("2018-10-26", tau_days=60.0),
                Relaxation("2018-10-26", tau_days=60.0),
            ]
        )


def test_a_two_tau_blend_fits_a_tau_it_does_not_contain(dates, utm32):
    """The point of the pair: it reaches decay shapes neither member has.
    An approximation, not an identity, so this checks it is close, not exact."""
    bracket = TrajectoryModel(
        [
            Polynomial(degree=1),
            Relaxation("2019-01-01", tau_days=60.0),
            Relaxation("2019-01-01", tau_days=120.0),
        ]
    )
    between = TrajectoryModel(
        [Polynomial(degree=1), Relaxation("2019-01-01", tau_days=85.0)]
    )
    target = between.design(dates, reference_epoch=REF) @ np.array([5.0, -25.0, 20.0])
    G = bracket.design(dates, reference_epoch=REF)
    blended, *_ = np.linalg.lstsq(G, target, rcond=None)
    misfit = np.abs(target - G @ blended).max()
    assert 0.0 < misfit < 0.01 * np.abs(target).max()


def test_bad_term_arguments():
    with pytest.raises(ValueError, match="zero or more"):
        Polynomial(degree=-1)
    with pytest.raises(TypeError, match="must be an integer"):
        Polynomial(degree=1.5)
    with pytest.raises(ValueError, match="period_days must be positive"):
        Sinusoid(period_days=0.0)
    with pytest.raises(ValueError, match="tau_days must be positive"):
        Relaxation("2019-07-04", tau_days=-1.0)
    with pytest.raises(ValueError, match="kind must be"):
        Relaxation("2019-07-04", tau_days=30.0, kind="linear")
    with pytest.raises(ValueError, match="Step epoch is not a date"):
        Step("the fourth of July")


#### The model owns the names, so nothing can disagree with it
def test_the_model_concatenates_its_terms_names():
    m = TrajectoryModel([Polynomial(degree=1), Sinusoid(), Step("2019-07-04")])
    assert m.names == (
        "offset",
        "velocity",
        "annual_cos",
        "annual_sin",
        "step_20190704",
    )
    assert m.n_parameters == len(m) == 5


def test_duplicate_names_raise_rather_than_fitting_a_singular_model():
    with pytest.raises(ValueError, match="unique across terms.*annual_cos"):
        TrajectoryModel([Sinusoid(), Sinusoid()])
    with pytest.raises(ValueError, match="step_20190704"):
        TrajectoryModel([Step("2019-07-04"), Step("2019-07-04")])


def test_a_model_needs_a_term():
    with pytest.raises(ValueError, match="at least one term"):
        TrajectoryModel([])


def test_a_non_term_is_refused():
    with pytest.raises(TypeError, match="not a term"):
        TrajectoryModel([object()])


def test_the_design_matrix_has_one_column_per_name(dates):
    m = TrajectoryModel([Polynomial(degree=2), Sinusoid(), Step("2019-07-04")])
    G = m.design(dates, reference_epoch=REF)
    assert G.shape == (len(dates), m.n_parameters)


def test_the_step_column_is_zero_before_and_one_from_the_epoch(dates):
    G = TrajectoryModel([Step("2019-07-04")]).design(dates, reference_epoch=REF)
    before = dates < np.datetime64("2019-07-04")
    assert (G[before, 0] == 0.0).all()
    assert (G[~before, 0] == 1.0).all()


def test_relaxation_is_zero_before_its_onset_and_grows_after(dates):
    for kind in ("log", "exp"):
        G = TrajectoryModel(
            [Relaxation("2019-07-04", tau_days=30.0, kind=kind)]
        ).design(dates, reference_epoch=REF)
        after = dates > np.datetime64("2019-07-04")
        assert (G[~after, 0] == 0.0).all()
        assert (np.diff(G[after, 0]) > 0).all()  # monotonic, never settles back
    # exp approaches one and stops; log keeps climbing past it
    exp = TrajectoryModel([Relaxation("2019-01-01", tau_days=30.0, kind="exp")]).design(
        dates, reference_epoch=REF
    )
    assert exp[-1, 0] == pytest.approx(1.0, abs=1e-9)
    log = TrajectoryModel([Relaxation("2019-01-01", tau_days=30.0, kind="log")]).design(
        dates, reference_epoch=REF
    )
    assert log[-1, 0] > 2.0


def test_velocity_is_per_year(dates):
    """One year after the reference epoch the velocity column reads 1.0."""
    G = TrajectoryModel([Polynomial(degree=1)]).design(
        np.array(
            [
                np.datetime64(REF),
                np.datetime64(REF) + np.timedelta64(int(DAYS_PER_YEAR), "D"),
            ]
        ),
        reference_epoch=REF,
    )
    assert G[0, 1] == pytest.approx(0.0)
    assert G[1, 1] == pytest.approx(1.0, abs=1e-3)


#### The fit recovers what was put in
TRUTH = [5.0, -25.0, 8.0, 0.0]


@pytest.fixture
def model():
    return TrajectoryModel([Polynomial(degree=1), Sinusoid()])


def test_parameters_come_back(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    for name, truth in zip(model.names, TRUTH):
        assert np.nanmean(fit.get(name, component="LOS")) == pytest.approx(
            truth, abs=0.15
        )


def test_the_reported_errors_match_the_actual_scatter(dates, model, utm32):
    """The test that says the covariance is right: over many independent
    realizations the spread of an estimate equals its reported error."""
    pc = _collection(dates, TRUTH, model, utm32, n=3000)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    for name in model.names:
        scatter = np.nanstd(fit.get(name, component="LOS"))
        reported = np.nanmedian(fit.get_error(name, component="LOS"))
        assert reported == pytest.approx(scatter, rel=0.12)


def test_gaps_need_no_filling(dates, model, utm32):
    """Every site has a different gap pattern and all of them still fit."""
    pc = _collection(dates, TRUTH, model, utm32, gaps=0.25, seed=3)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    assert np.isfinite(fit.values).all()
    assert (fit.n_epochs[:, 0] < len(dates)).all()
    assert np.nanmean(fit.get("velocity", component="LOS")) == pytest.approx(
        -25.0, abs=0.3
    )


def test_a_gappy_fit_agrees_with_a_plain_lstsq_on_the_same_site(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=20, gaps=0.3, seed=4)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    G = model.design(dates, reference_epoch=REF)
    for i in range(pc.n_sites):
        d = pc.values[i, :, 0]
        keep = np.isfinite(d)
        expected, *_ = np.linalg.lstsq(G[keep], d[keep], rcond=None)
        assert fit.values[i, :, 0] == pytest.approx(expected, rel=1e-9)


def test_weighting_reaches_the_covariance(dates, model, utm32):
    """Half the epochs precise, half junk: the weighted fit must report a
    smaller error than the unweighted one, not merely a better estimate."""
    rng = np.random.default_rng(7)
    G = model.design(dates, reference_epoch=REF)
    sigma = np.where(np.arange(len(dates)) < len(dates) // 2, 0.2, 20.0)
    d = (G @ np.array(TRUTH))[None, :] + rng.normal(0, sigma, (1, len(dates)))
    common = dict(
        x=np.zeros(1),
        y=np.zeros(1),
        epochs=dates,
        values=d[:, :, None],
        components=("LOS",),
        crs=utm32,
    )
    weighted = PointCollection.from_xy(
        errors=np.tile(sigma, (1, 1))[:, :, None], **common
    ).fit_trajectory(model=model, reference_epoch=REF)
    plain = PointCollection.from_xy(**common).fit_trajectory(
        model=model, reference_epoch=REF
    )
    assert (
        weighted.get_error("velocity")[0, 0] < 0.25 * plain.get_error("velocity")[0, 0]
    )


def test_chi2_is_about_one_when_the_errors_are_honest(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=2000, noise=0.5)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    assert np.nanmedian(fit.chi2_reduced) == pytest.approx(1.0, abs=0.1)


def test_chi2_is_nan_without_errors_to_weight_with(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, errors=False)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    assert np.isnan(fit.chi2_reduced).all()
    assert np.isfinite(fit.values).all()  # still fitted, just unweighted


def test_understated_errors_inflate_the_covariance(dates, model, utm32):
    """Claim 10x better precision than the data supports and chi2 catches it;
    the reported error is inflated rather than believed."""
    rng = np.random.default_rng(11)
    G = model.design(dates, reference_epoch=REF)
    d = (G @ np.array(TRUTH))[None, :] + rng.normal(0, 1.0, (500, len(dates)))
    pc = PointCollection.from_xy(
        x=np.arange(500.0),
        y=np.zeros(500),
        epochs=dates,
        values=d[:, :, None],
        errors=np.full((500, len(dates), 1), 0.1),
        components=("LOS",),
        crs=utm32,
    )
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    assert np.nanmedian(fit.chi2_reduced) == pytest.approx(100.0, rel=0.2)
    scatter = np.nanstd(fit.get("velocity", component="LOS"))
    reported = np.nanmedian(fit.get_error("velocity", component="LOS"))
    assert reported == pytest.approx(scatter, rel=0.15)


#### Amplitude and phase need the off-diagonal covariance
def test_amplitude_and_phase_recover_a_known_lag(dates, utm32):
    model = TrajectoryModel([Polynomial(degree=0), Sinusoid()])
    lag, amp = 90.0, 8.0
    turns = 2 * np.pi * lag / DAYS_PER_YEAR
    pc = _collection(
        dates,
        [0.0, amp * np.cos(turns), amp * np.sin(turns)],
        model,
        utm32,
        n=500,
        noise=0.5,
    )
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    got_amp, amp_err = fit.amplitude("annual")
    got_phase, phase_err = fit.phase("annual")
    assert np.median(got_amp) == pytest.approx(amp, abs=0.1)
    assert np.median(got_phase) == pytest.approx(lag, abs=1.0)
    assert np.median(amp_err) == pytest.approx(np.std(got_amp), rel=0.2)
    assert np.median(phase_err) == pytest.approx(np.std(got_phase), rel=0.2)


def test_amplitude_accepts_the_cycle_or_either_parameter(dates, utm32):
    model = TrajectoryModel([Polynomial(degree=0), Sinusoid()])
    pc = _collection(dates, [0.0, 8.0, 0.0], model, utm32, n=50)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    first = fit.amplitude("annual")[0]
    for alias in ("annual_cos", "annual_sin"):
        assert np.array_equal(fit.amplitude(alias)[0], first, equal_nan=True)


def test_amplitude_error_uses_the_covariance_not_just_the_diagonal(dates, utm32):
    """Dropping the off-diagonal term would give a different number; this
    pins the propagation to the full form."""
    model = TrajectoryModel([Polynomial(degree=1), Sinusoid()])
    pc = _collection(dates, TRUTH, model, utm32, n=200, seed=5)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    i, j = fit.parameter_index("annual_cos"), fit.parameter_index("annual_sin")
    assert np.abs(fit.covariance[:, i, j, 0]).max() > 0.0
    a, b = fit.values[:, i, 0], fit.values[:, j, 0]
    va, vb = fit.covariance[:, i, i, 0], fit.covariance[:, j, j, 0]
    cab = fit.covariance[:, i, j, 0]
    amp = np.hypot(a, b)
    full = np.sqrt((a**2 * va + b**2 * vb + 2 * a * b * cab) / amp**2)
    assert fit.amplitude("annual")[1][:, 0] == pytest.approx(full)


def test_phase_needs_a_real_sinusoid(dates, utm32):
    model = TrajectoryModel([Polynomial(degree=1)])
    pc = _collection(dates, [5.0, -25.0], model, utm32, n=10)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    with pytest.raises(ValueError, match="no sinusoid"):
        fit.amplitude("annual")


#### Asking by name
def test_unknown_names_raise(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=10)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    with pytest.raises(ValueError, match="no parameter 'wobble'"):
        fit.get("wobble")
    with pytest.raises(ValueError, match="no parameter 'wobble'"):
        fit.get_error("wobble")
    with pytest.raises(ValueError, match="no component 'EW'"):
        fit.get("velocity", component="EW")


def test_get_returns_plain_numpy_ready_for_gridding(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=30)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    assert fit.get("velocity").shape == (30, 1)
    assert fit.get("velocity", component="LOS").shape == (30,)
    grd = pc.to_grid(fit.get("velocity", component="LOS"), cell_size=5.0)
    assert np.isfinite(grd.values).any()


def test_get_returns_a_copy_not_a_view(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=10)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    got = fit.get("velocity")
    got[:] = 0.0
    assert not np.array_equal(fit.get("velocity"), got)


def test_errors_are_the_square_root_of_the_covariance_diagonal(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=40)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    assert fit.errors.shape == (40, fit.n_parameters, 1)
    for p, name in enumerate(model.names):
        assert fit.errors[:, p, 0] == pytest.approx(np.sqrt(fit.covariance[:, p, p, 0]))
        assert fit.get_error(name, component="LOS") == pytest.approx(
            fit.errors[:, p, 0]
        )


#### Sites that cannot be fitted
def test_too_few_epochs_gives_nan_rather_than_raising(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=6, seed=9)
    values = pc.values.copy()
    values[0, 3:, 0] = np.nan  # three samples left, four parameters
    pc = PointCollection.from_xy(
        x=pc.x,
        y=pc.y,
        epochs=dates,
        values=values,
        errors=pc.errors,
        components=("LOS",),
        crs=utm32,
    )
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    assert np.isnan(fit.values[0]).all()
    assert fit.n_epochs[0, 0] == 3
    assert np.isfinite(fit.values[1:]).all()  # the rest are unaffected


def test_a_step_after_the_last_epoch_is_singular_and_reported_as_nan(dates, utm32):
    model = TrajectoryModel([Polynomial(degree=1), Step("2030-01-01")])
    pc = _collection(dates, [5.0, -25.0, 0.0], model, utm32, n=5)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    assert np.isnan(fit.values).all()


def test_min_epochs_must_leave_a_degree_of_freedom(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=5)
    with pytest.raises(ValueError, match="at least 5 for a model with 4"):
        pc.fit_trajectory(model=model, reference_epoch=REF, min_epochs=4)


def test_min_epochs_drops_the_sparse_sites(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=200, gaps=0.5, seed=12)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF, min_epochs=60)
    fitted = np.isfinite(fit.values[:, 0, 0])
    assert (fit.n_epochs[fitted, 0] >= 60).all()
    assert (fit.n_epochs[~fitted, 0] < 60).all()


def test_a_model_wider_than_the_stack_raises(utm32):
    short = np.datetime64(REF) + np.arange(3) * np.timedelta64(12, "D")
    model = TrajectoryModel([Polynomial(degree=1), Sinusoid()])
    pc = PointCollection.from_xy(
        x=np.zeros(1),
        y=np.zeros(1),
        epochs=short,
        values=np.ones((1, 3, 1)),
        components=("LOS",),
        crs=utm32,
    )
    with pytest.raises(ValueError, match="3 epochs, fewer than the 5"):
        pc.fit_trajectory(model=model)


#### Reference epoch and evaluation
def test_the_offset_is_the_value_at_the_reference_epoch(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=400, noise=0.2)
    late = str(dates[len(dates) // 2].astype("datetime64[D]"))
    first = pc.fit_trajectory(model=model, reference_epoch=REF)
    middle = pc.fit_trajectory(model=model, reference_epoch=late)
    years = (np.datetime64(late) - np.datetime64(REF)) / np.timedelta64(1, "D")
    expected = TRUTH[0] + TRUTH[1] * years / DAYS_PER_YEAR
    assert np.nanmean(middle.get("offset")) == pytest.approx(expected, abs=0.2)
    # the velocity does not care where time is measured from
    assert np.nanmean(middle.get("velocity")) == pytest.approx(
        np.nanmean(first.get("velocity")), abs=0.05
    )


def test_reference_epoch_defaults_to_the_first(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=10)
    fit = pc.fit_trajectory(model=model)
    assert fit.reference_epoch == dates[0].astype("datetime64[D]")


def test_evaluate_reproduces_the_data_it_was_fitted_to(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=50, noise=0.01)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    modelled = fit.evaluate(dates)
    assert modelled.shape == (50, len(dates), 1)
    assert np.abs(modelled - pc.values).max() < 0.1


def test_evaluate_takes_any_epochs(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=10)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    daily = np.datetime64(REF) + np.arange(0, 1095) * np.timedelta64(1, "D")
    assert fit.evaluate(daily).shape == (10, len(daily), 1)


#### Housekeeping
def test_repr_says_what_was_fitted(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=10)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    text = repr(fit)
    assert "10 sites" in text and "4 params" in text and "chi2r" in text
    assert isinstance(fit, Trajectory)


def test_the_fit_carries_the_collection_s_geometry(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=10)
    fit = pc.fit_trajectory(model=model, reference_epoch=REF)
    assert np.array_equal(fit.coords, pc.coords, equal_nan=True)
    assert fit.components == pc.components
    assert fit.crs is pc.crs
    assert np.array_equal(fit.epochs, pc.epochs)


def test_term_reprs_round_trip_their_settings():
    assert repr(Polynomial(degree=2)) == "Polynomial(degree=2)"
    assert "365.25" in repr(Sinusoid())
    assert "2019-07-04" in repr(Step("2019-07-04"))
    assert "tau_days=30" in repr(Relaxation("2019-07-04", tau_days=30.0))
    assert "4 parameters" in repr(TrajectoryModel([Polynomial(degree=1), Sinusoid()]))


#### The fit keeps the provenance of its rows
def test_site_attrs_are_carried_from_the_collection(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=12)
    sampled = pc.sample_at(x=np.array([2.0, 7.0]), y=np.zeros(2), radius_m=3.0)
    fit = sampled.fit_trajectory(model=model, reference_epoch=REF)
    assert set(fit.site_attrs) == set(sampled.site_attrs)
    for name, arr in sampled.site_attrs.items():
        assert np.array_equal(fit.site_attrs[name], arr)
    # the thing this is for: n_sites without holding the collection
    assert fit.site_attrs["n_sites"].shape == (fit.n_sites,)


def test_a_profile_fit_keeps_its_distances(dates, utm32):
    """site_attrs carries distance_m, so a fitted profile can be plotted
    against distance without the collection beside it."""
    n = 40
    pc = PointCollection.from_xy(
        x=np.linspace(0.0, 1000.0, n),
        y=np.zeros(n),
        epochs=dates,
        values=np.ones((n, len(dates), 1)),
        components=("LOS",),
        crs=utm32,
    )
    prof = pc.sample_along(
        vertices=[(0.0, 0.0), (1000.0, 0.0)], spacing_m=250, swath_width_m=100
    )
    fit = prof.fit_trajectory(
        model=TrajectoryModel([Polynomial(degree=0)]), reference_epoch=REF
    )
    assert np.array_equal(fit.site_attrs["distance_m"], prof.site_attrs["distance_m"])
    assert fit.get("offset", component="LOS").shape == (
        len(fit.site_attrs["distance_m"]),
    )


def test_site_attrs_is_read_only_and_a_copy(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=12)
    sampled = pc.sample_at(x=np.array([2.0]), y=np.zeros(1), radius_m=3.0)
    fit = sampled.fit_trajectory(model=model, reference_epoch=REF)
    with pytest.raises(TypeError):
        fit.site_attrs["new"] = np.zeros(1)
    # editing the collection afterwards must not change the fit
    sampled.site_attrs["n_sites"][0] = 999
    assert fit.site_attrs["n_sites"][0] != 999


def test_a_plain_collection_fit_has_no_site_attrs(dates, model, utm32):
    fit = _collection(dates, TRUTH, model, utm32, n=5).fit_trajectory(
        model=model, reference_epoch=REF
    )
    assert dict(fit.site_attrs) == {}
    assert "site attrs" not in repr(fit)


def test_repr_counts_site_attrs_when_there_are_any(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=12)
    sampled = pc.sample_at(x=np.array([2.0]), y=np.zeros(1), radius_m=3.0)
    fit = sampled.fit_trajectory(model=model, reference_epoch=REF)
    assert "site attrs" in repr(fit)


def test_a_fit_can_be_asked_for_a_site_by_name(dates, model, utm32):
    pc = _collection(dates, TRUTH, model, utm32, n=30)
    stations = pc.sample_at(
        x=np.array([2.0, 12.0, 22.0]),
        y=np.zeros(3),
        radius_m=3.0,
        site_attrs={"name": ["ARSA", "ZIMM", "GRAZ00DEU"]},
    )
    fit = stations.fit_trajectory(model=model, reference_epoch=REF)
    assert fit.site_index("ZIMM") == 1
    assert fit.get("velocity", component="LOS")[fit.site_index("GRAZ00DEU")] == (
        pytest.approx(fit.get("velocity", component="LOS")[2])
    )
    with pytest.raises(ValueError, match="site 'NOPE' not present"):
        fit.site_index("NOPE")


def test_site_index_on_a_fit_without_names(dates, model, utm32):
    fit = _collection(dates, TRUTH, model, utm32, n=5).fit_trajectory(
        model=model, reference_epoch=REF
    )
    with pytest.raises(ValueError, match="no site names"):
        fit.site_index("ARSA")


# end of file
