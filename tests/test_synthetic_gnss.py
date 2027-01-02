"""The GNSS generator in tools/, which the tutorial's reference tie needs."""

import numpy as np
import pytest

import make_synthetic_gnss as gnss_tool
import make_synthetic_ps as ps
from ts4d import PointCollection


@pytest.fixture
def data():
    return gnss_tool.make_gnss(every_days=30)


#### Shape and sampling
def test_shapes_line_up(data):
    n, t = len(data["names"]), len(data["epochs"])
    assert data["values"].shape == (n, t, 1)
    assert data["errors"].shape == (n, t, 1)
    assert data["lon"].shape == data["lat"].shape == (n,)


def test_sampling_is_regular_and_covers_the_ps_span(data):
    steps = np.diff(data["epochs"]).astype("timedelta64[D]").astype(int)
    assert set(steps) == {30}
    assert data["epochs"][0] == ps.START_DATE
    assert data["epochs"][-1] <= ps.epoch_dates(197)[-1]


def test_daily_by_default():
    daily = gnss_tool.make_gnss()
    steps = np.diff(daily["epochs"]).astype("timedelta64[D]").astype(int)
    assert set(steps) == {1}


def test_the_epochs_do_not_match_the_ps_stack():
    """Which is the point: they have to be aligned, not assumed."""
    daily = gnss_tool.make_gnss()
    ps_dates = ps.epoch_dates(197)
    common = np.intersect1d(daily["epochs"], ps_dates)
    assert len(common) == len(ps_dates) < len(daily["epochs"])


#### The signal is the PS model, not a separate invention
def test_the_inflating_station_rises_and_the_bowl_subsides(data):
    names = list(data["names"])
    last = data["values"][:, -1, 0]
    assert last[names.index("MOGI")] > 0.01  # metres of uplift in LOS
    assert last[names.index("BOWL")] < -0.05  # metres of subsidence


def test_a_quiet_station_stays_near_zero(data):
    names = list(data["names"])
    quiet = data["values"][names.index("NEST"), :, 0]
    assert np.abs(quiet).max() < 0.02


def test_the_signal_follows_the_mogi_volume_history():
    """Shape in time comes from make_synthetic_ps, so the two agree."""
    dates = ps.epoch_dates(197)
    signal, _ = gnss_tool.station_signal([21.41], [38.32], dates)
    dv = ps.volume_history(dates)
    # the inflation stops in early 2021: so does the station
    assert dv[-1] == pytest.approx(dv[-20], rel=1e-9)
    late = np.diff(signal[0, -20:])
    assert np.abs(late).max() < 0.002


def test_no_atmospheric_screen(data):
    """Stations far apart should not move together, as InSAR epochs do."""
    v = data["values"][:, :, 0]
    detrended = v - v.mean(axis=1, keepdims=True)
    corr = np.corrcoef(detrended)
    off = corr[~np.eye(len(corr), dtype=bool)]
    assert np.abs(off).max() < 0.95  # no common mode forced on them


#### Errors
def test_errors_are_reported_and_plausible(data):
    e = data["errors"][:, :, 0]
    assert (e > 0.002).all() and (e < 0.006).all()  # a few mm in LOS
    assert np.allclose(e, e[:, [0]])  # constant per station


def test_error_optimism_shrinks_the_reported_error_only():
    honest = gnss_tool.make_gnss(every_days=30, seed=7)
    rosy = gnss_tool.make_gnss(every_days=30, seed=7, error_optimism=5.0)
    assert np.allclose(rosy["values"], honest["values"])  # same noise
    assert np.allclose(rosy["errors"] * 5.0, honest["errors"])


#### Round trip
def test_load_gnss_gives_a_point_collection(tmp_path, data, wgs84):
    path = tmp_path / "gnss.npz"
    np.savez_compressed(path, **data)
    pc = gnss_tool.load_gnss(path, crs=wgs84)
    assert isinstance(pc, PointCollection)
    assert pc.n_sites == len(data["names"])
    assert pc.n_epochs == len(data["epochs"])
    assert pc.components == ("LOS",)
    assert np.allclose(pc.values, data["values"])
    assert np.allclose(pc.errors, data["errors"])
    assert np.allclose(pc.x, data["lon"])
    assert list(pc.site_attrs["name"]) == list(data["names"])
    assert pc.site_index("BOWL") == list(data["names"]).index("BOWL")


def test_a_loaded_network_can_be_aligned_and_tied(tmp_path, data, wgs84):
    """The whole point: it is usable as the reference in fit_ramp."""
    from ts4d.referencing import fit_ramp

    path = tmp_path / "gnss.npz"
    np.savez_compressed(path, **data)
    gnss = gnss_tool.load_gnss(path, crs=wgs84)

    # stand in for the InSAR: the same truth plus an offset and a tilt
    tilt = 0.004 * (gnss.x - 21.4) + 0.002
    fake = PointCollection.from_lonlat(
        lon=gnss.x,
        lat=gnss.y,
        epochs=gnss.epochs,
        values=gnss.values + tilt[:, None, None],
        errors=gnss.errors,
        components=("LOS",),
        crs=wgs84,
    )
    ramp = fit_ramp(fake, gnss, order="plane")
    assert np.isfinite(ramp.coefficients).all()
    corrected = ramp.apply(fake)
    residual = corrected.values - gnss.values
    assert np.abs(residual).max() < np.abs(tilt).max() / 10


# end of file
