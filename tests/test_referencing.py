import numpy as np
import pytest

from ts4d import PointCollection
from ts4d.referencing import Ramp, fit_ramp

# A known ramp: 5 mm offset, +2 mm/km east, -1 mm/km north
TRUTH = (0.005, 2e-6, -1e-6)


def _pair(
    epochs,
    utm32,
    *,
    n=5,
    sigma=0.001,
    noise=0.0,
    order="plane",
    seed=0,
    collinear=False,
):
    """An InSAR-like collection carrying TRUTH over a GNSS-like one."""
    if collinear:
        sx = np.linspace(0, 10_000, n)
        sy = np.zeros(n)
    else:
        angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
        sx = 5000 + 5000 * np.cos(angle)
        sy = 5000 + 5000 * np.sin(angle)
    ox, oy = sx.mean(), sy.mean()
    a, b, c = TRUTH
    ramp = a + b * (sx - ox) + c * (sy - oy)
    if order == "offset":
        ramp = np.full(n, a)

    T = len(epochs)
    gnss_v = np.tile(np.linspace(0, 0.03, T), (n, 1))[:, :, None]
    insar_v = gnss_v + ramp[:, None, None]
    if noise:
        rng = np.random.default_rng(seed)
        insar_v = insar_v + rng.normal(0, noise, insar_v.shape)

    kw = dict(epochs=epochs, components=("LOS",), crs=utm32)
    gnss = PointCollection.from_xy(x=sx, y=sy, values=gnss_v, **kw)
    errors = None if sigma is None else np.full_like(insar_v, sigma)
    insar = PointCollection.from_xy(x=sx, y=sy, values=insar_v, errors=errors, **kw)
    return insar, gnss


#### Recovering a known ramp
def test_a_plane_is_recovered(epochs, utm32):
    insar, gnss = _pair(epochs, utm32)
    r = fit_ramp(insar, gnss, order="plane")
    assert isinstance(r, Ramp)
    assert np.allclose(r.coefficients[:, 0, :], TRUTH)
    assert r.n_stations[:, 0].tolist() == [5] * insar.n_epochs


def test_an_offset_is_recovered(epochs, utm32):
    insar, gnss = _pair(epochs, utm32, order="offset")
    r = fit_ramp(insar, gnss, order="offset")
    assert r.coefficients.shape[2] == 1
    assert np.allclose(r.coefficients[:, 0, 0], TRUTH[0])


def test_applying_it_nulls_the_difference(epochs, utm32):
    insar, gnss = _pair(epochs, utm32)
    corrected = fit_ramp(insar, gnss).apply(insar)
    assert np.allclose(corrected.values, gnss.values, atol=1e-12)


def test_the_origin_is_the_station_centroid(epochs, utm32):
    insar, gnss = _pair(epochs, utm32)
    r = fit_ramp(insar, gnss)
    assert np.allclose(r.origin, (insar.coords[:, 0].mean(), insar.coords[:, 1].mean()))


#### Uncertainty
def test_uncertainty_grows_away_from_the_network(epochs, utm32):
    insar, gnss = _pair(epochs, utm32)
    r = fit_ramp(insar, gnss)
    centre = PointCollection.from_xy(
        x=np.array([5000.0]),
        y=np.array([5000.0]),
        epochs=epochs,
        values=np.zeros((1, len(epochs))),
        components=("LOS",),
        crs=utm32,
    )
    far = PointCollection.from_xy(
        x=np.array([60_000.0]),
        y=np.array([5000.0]),
        epochs=epochs,
        values=np.zeros((1, len(epochs))),
        components=("LOS",),
        crs=utm32,
    )
    assert r.uncertainty(centre)[0, 0, 0] < r.uncertainty(far)[0, 0, 0]
    # the offset term alone: sigma / sqrt(n) at the centroid
    assert r.uncertainty(centre)[0, 0, 0] == pytest.approx(0.001 / np.sqrt(5), rel=1e-6)


def test_the_correction_adds_its_uncertainty_in_quadrature(epochs, utm32):
    insar, gnss = _pair(epochs, utm32)
    r = fit_ramp(insar, gnss)
    corrected = r.apply(insar)
    expected = np.hypot(insar.errors, r.uncertainty(insar))
    assert np.allclose(corrected.errors, expected)
    assert (corrected.errors > insar.errors).all()  # never free


def test_a_collection_without_errors_gains_the_ramp_uncertainty(epochs, utm32):
    insar, gnss = _pair(epochs, utm32)
    bare = PointCollection.from_xy(
        x=insar.coords[:, 0],
        y=insar.coords[:, 1],
        epochs=epochs,
        values=insar.values,
        components=("LOS",),
        crs=utm32,
    )
    corrected = fit_ramp(insar, gnss).apply(bare)
    assert corrected.errors is not None
    assert np.allclose(corrected.errors, fit_ramp(insar, gnss).uncertainty(bare))


#### Reduced chi-squared
def test_chi2_is_near_one_when_the_errors_are_right(epochs, utm32):
    insar, gnss = _pair(epochs, utm32, n=40, sigma=0.002, noise=0.002, seed=1)
    r = fit_ramp(insar, gnss)
    assert 0.5 < np.median(r.chi2_reduced[:, 0]) < 2.0


def test_understated_errors_inflate_the_covariance(epochs, utm32):
    honest, gnss = _pair(epochs, utm32, n=40, sigma=0.002, noise=0.002, seed=2)
    optimistic = PointCollection.from_xy(
        x=honest.coords[:, 0],
        y=honest.coords[:, 1],
        epochs=epochs,
        values=honest.values,
        errors=honest.errors / 10,
        components=("LOS",),
        crs=utm32,
    )
    r_bad = fit_ramp(optimistic, gnss)
    assert np.median(r_bad.chi2_reduced[:, 0]) > 10  # the warning sign
    # inflation keeps the reported uncertainty close to the honest one
    r_ok = fit_ramp(honest, gnss)
    ratio = r_bad.uncertainty(gnss)[0, 0, 0] / r_ok.uncertainty(gnss)[0, 0, 0]
    assert 0.5 < ratio < 2.0


def test_an_unweighted_fit_reports_no_chi2(epochs, utm32):
    insar, gnss = _pair(epochs, utm32, sigma=None, noise=0.001, seed=3)
    r = fit_ramp(insar, gnss)
    assert np.isnan(r.chi2_reduced).all()  # nothing to test against
    assert np.isfinite(r.covariance).all()  # but still an uncertainty
    assert "unweighted" in repr(r)


#### Degrees of freedom
def test_a_plane_needs_four_stations(epochs, utm32):
    insar, gnss = _pair(epochs, utm32, n=3)
    with pytest.raises(ValueError, match="needs at least 4 stations"):
        fit_ramp(insar, gnss, order="plane")
    insar, gnss = _pair(epochs, utm32, n=4)
    assert np.isfinite(fit_ramp(insar, gnss, order="plane").coefficients).all()


def test_an_offset_needs_two_stations(epochs, utm32):
    insar, gnss = _pair(epochs, utm32, n=1, order="offset")
    with pytest.raises(ValueError, match="needs at least 2 stations"):
        fit_ramp(insar, gnss, order="offset")


def test_an_outage_drops_that_epoch_below_the_minimum(epochs, utm32):
    insar, gnss = _pair(epochs, utm32, n=4)
    values = insar.values.copy()
    values[0, 0, 0] = np.nan  # one station out, one epoch
    broken = PointCollection.from_xy(
        x=insar.coords[:, 0],
        y=insar.coords[:, 1],
        epochs=epochs,
        values=values,
        errors=insar.errors,
        components=("LOS",),
        crs=utm32,
    )
    r = fit_ramp(broken, gnss)
    assert r.n_stations[0, 0] == 3 and np.isnan(r.coefficients[0, 0]).all()
    assert r.n_stations[1, 0] == 4 and np.isfinite(r.coefficients[1, 0]).all()


def test_collinear_stations_cannot_define_a_plane(epochs, utm32):
    insar, gnss = _pair(epochs, utm32, n=6, collinear=True)
    r = fit_ramp(insar, gnss, order="plane")
    assert np.isnan(r.coefficients).all()  # refused, not guessed
    # but an offset is still identifiable from them
    assert np.isfinite(fit_ramp(insar, gnss, order="offset").coefficients).all()


#### Guards
def test_epochs_must_match(epochs, utm32):
    insar, gnss = _pair(epochs, utm32)
    with pytest.raises(ValueError, match="share an epoch axis"):
        fit_ramp(insar, gnss.select_epochs(every=2))


def test_positions_must_match(epochs, utm32):
    insar, gnss = _pair(epochs, utm32)
    moved = PointCollection.from_xy(
        x=gnss.coords[:, 0] + 1.0,
        y=gnss.coords[:, 1],
        epochs=epochs,
        values=gnss.values,
        components=("LOS",),
        crs=utm32,
    )
    with pytest.raises(ValueError, match="different positions"):
        fit_ramp(insar, moved)


def test_station_counts_must_match(epochs, utm32):
    insar, gnss = _pair(epochs, utm32)
    with pytest.raises(ValueError, match="one site each per station"):
        fit_ramp(insar, gnss[:3])


def test_components_must_match(epochs, utm32):
    insar, gnss = _pair(epochs, utm32)
    other = PointCollection.from_xy(
        x=gnss.coords[:, 0],
        y=gnss.coords[:, 1],
        epochs=epochs,
        values=gnss.values,
        components=("E",),
        crs=utm32,
    )
    with pytest.raises(ValueError, match="components differ"):
        fit_ramp(insar, other)


def test_bad_order(epochs, utm32):
    insar, gnss = _pair(epochs, utm32)
    with pytest.raises(ValueError, match="order must be one of"):
        fit_ramp(insar, gnss, order="quadratic")


def test_apply_checks_epochs_and_components(epochs, utm32):
    insar, gnss = _pair(epochs, utm32)
    r = fit_ramp(insar, gnss)
    with pytest.raises(ValueError, match="different epochs"):
        r.apply(insar.select_epochs(every=2))


def test_apply_carries_site_attributes(epochs, utm32):
    insar, gnss = _pair(epochs, utm32)
    tagged = PointCollection.from_xy(
        x=insar.coords[:, 0],
        y=insar.coords[:, 1],
        epochs=epochs,
        values=insar.values,
        components=("LOS",),
        crs=utm32,
        site_attrs={"coh": np.linspace(0.5, 0.9, insar.n_sites)},
    )
    out = fit_ramp(insar, gnss).apply(tagged)
    assert np.allclose(out.site_attrs["coh"], tagged.site_attrs["coh"])


def test_coefficients_are_read_only(epochs, utm32):
    r = fit_ramp(*_pair(epochs, utm32))
    with pytest.raises(ValueError):
        r.coefficients[0, 0, 0] = 1.0


#### Station names, where both sides carry them
def _named(x, y, values, names, epochs, crs):
    return PointCollection.from_xy(
        x=x,
        y=y,
        epochs=epochs,
        values=values,
        errors=np.full((len(x), values.shape[1], 1), 1.0),
        components=("LOS",),
        crs=crs,
        site_attrs={"name": np.array(names)},
    )


def test_names_that_agree_fit_as_usual(epochs, utm32, rng):
    x = np.array([0.0, 1000.0, 2000.0, 1500.0])
    y = np.array([0.0, 500.0, 0.0, 1500.0])
    names = ["ARSA", "ZIMM", "GRAZ", "WTZR"]
    v = rng.normal(0, 1, (4, len(epochs), 1))
    ramp = fit_ramp(
        _named(x, y, v, names, epochs, utm32),
        _named(x, y, v - 0.5, names, epochs, utm32),
    )
    assert ramp.n_stations[:, 0].tolist() == [4] * len(epochs)


def test_a_station_present_on_one_side_only_is_named(epochs, utm32, rng):
    x = np.array([0.0, 1000.0, 2000.0, 1500.0])
    y = np.array([0.0, 500.0, 0.0, 1500.0])
    v = rng.normal(0, 1, (4, len(epochs), 1))
    with pytest.raises(
        ValueError, match="only in samples: WTZR.*only in reference: KALA"
    ):
        fit_ramp(
            _named(x, y, v, ["ARSA", "ZIMM", "GRAZ", "WTZR"], epochs, utm32),
            _named(x, y, v - 0.5, ["ARSA", "ZIMM", "GRAZ", "KALA"], epochs, utm32),
        )


def test_the_same_stations_in_a_different_order_are_refused(epochs, utm32, rng):
    x = np.array([0.0, 1000.0, 2000.0, 1500.0])
    y = np.array([0.0, 500.0, 0.0, 1500.0])
    names = ["ARSA", "ZIMM", "GRAZ", "WTZR"]
    v = rng.normal(0, 1, (4, len(epochs), 1))
    p = [2, 0, 3, 1]
    with pytest.raises(ValueError, match="different orders"):
        fit_ramp(
            _named(x, y, v, names, epochs, utm32),
            _named(x[p], y[p], v[p] - 0.5, [names[i] for i in p], epochs, utm32),
        )


def test_unnamed_collections_still_work(epochs, utm32, rng):
    """Names are optional; without them the coordinate check stands alone."""
    x = np.array([0.0, 1000.0, 2000.0, 1500.0])
    y = np.array([0.0, 500.0, 0.0, 1500.0])
    v = rng.normal(0, 1, (4, len(epochs), 1))
    plain = lambda vv: PointCollection.from_xy(
        x=x,
        y=y,
        epochs=epochs,
        values=vv,
        errors=np.full((4, len(epochs), 1), 1.0),
        components=("LOS",),
        crs=utm32,
    )
    assert fit_ramp(plain(v), plain(v - 0.5)).n_stations[:, 0].tolist() == [4] * len(
        epochs
    )


# end of file
