import numpy as np
import pytest

from ts4d import PointCollection, PointSeries


@pytest.fixture
def three(epochs, wgs84):
    """Three sites, four epochs, with two gaps in the third site."""
    v = np.array([[1.0, 2, 3, 4], [3.0, 4, 5, 6], [2.0, 3, np.nan, np.nan]])
    return PointCollection.from_lonlat(
        lon=np.array([21.0, 21.1, 21.2]),
        lat=np.full(3, 38.0),
        epochs=epochs[:4],
        values=v,
        components=("LOS",),
        crs=wgs84,
        site_attrs={"coh": np.array([0.9, 0.8, 0.7])},
    )


#### The statistics themselves
def test_errors_hold_the_uncertainty_of_the_value_not_the_spread(three):
    s = three.reduce_sites()
    assert isinstance(s, PointSeries)
    assert np.allclose(s.values[:, 0], [2.0, 3.0, 4.0, 5.0])
    # epoch 0: 1, 3, 2 -> spread 1 over 3 sites -> 1/sqrt(3)
    # epoch 2: 3, 5    -> spread sqrt(2) over 2 sites -> 1.0
    assert np.allclose(s.errors[:, 0], [1 / np.sqrt(3), 1 / np.sqrt(3), 1.0, 1.0])


def test_the_spread_itself_is_kept_separately(three):
    """The sites' disagreement is descriptive, so it cannot sit in errors."""
    s = three.reduce_sites()
    spread = s.epoch_attrs["site_spread"]
    assert np.allclose(spread[:, 0], [1.0, 1.0, np.sqrt(2), np.sqrt(2)])
    counts = s.epoch_attrs["n_contributing"]
    assert np.allclose(spread[:, 0] / np.sqrt(counts), s.errors[:, 0])


def test_robust_error_comes_from_a_scaled_mad(three):
    s = three.reduce_sites(estimator="median", error="robust")
    # epoch 0: median 2, |deviations| 1, 1, 0 -> median 1 -> x1.4826 / sqrt(3)
    assert np.allclose(
        s.errors[:, 0],
        [
            1.4826 / np.sqrt(3),
            1.4826 / np.sqrt(3),
            1.4826 / np.sqrt(2),
            1.4826 / np.sqrt(2),
        ],
    )
    assert PointCollection.MAD_TO_SIGMA == 1.4826


def test_median_centre(epochs, wgs84):
    # One site far away: the mean follows it, the median does not
    v = np.array([[1.0, 1.0], [2.0, 2.0], [99.0, 99.0]])
    pc = PointCollection.from_lonlat(
        lon=np.array([21.0, 21.1, 21.2]),
        lat=np.full(3, 38.0),
        epochs=epochs[:2],
        values=v,
        components=("LOS",),
        crs=wgs84,
    )
    assert np.allclose(pc.reduce_sites(estimator="median").values[:, 0], [2.0, 2.0])
    assert np.allclose(pc.reduce_sites(estimator="mean").values[:, 0], [34.0, 34.0])


def test_error_none_leaves_errors_unset(three):
    s = three.reduce_sites(error=None)
    assert s.errors is None and dict(s.attrs)["error"] == "none"


#### Gaps
def test_one_contributing_site_gives_an_unknown_spread(epochs, wgs84):
    v = np.array([[1.0, 2.0], [np.nan, 4.0]])
    pc = PointCollection.from_lonlat(
        lon=np.array([21.0, 21.1]),
        lat=np.full(2, 38.0),
        epochs=epochs[:2],
        values=v,
        components=("LOS",),
        crs=wgs84,
    )
    s = pc.reduce_sites()
    assert s.values[0, 0] == 1.0  # the measurement is kept
    assert np.isnan(s.errors[0, 0])  # the spread is unknown, not 0
    assert s.epoch_attrs["n_contributing"].tolist() == [1, 2]
    assert np.isnan(s.epoch_attrs["site_spread"][0, 0])


def test_an_epoch_with_no_sites_at_all(epochs, wgs84):
    v = np.array([[np.nan, 2.0], [np.nan, 4.0]])
    pc = PointCollection.from_lonlat(
        lon=np.array([21.0, 21.1]),
        lat=np.full(2, 38.0),
        epochs=epochs[:2],
        values=v,
        components=("LOS",),
        crs=wgs84,
    )
    s = pc.reduce_sites()  # must not warn under -W error
    assert np.isnan(s.values[0, 0]) and np.isnan(s.errors[0, 0])
    assert s.epoch_attrs["n_contributing"].tolist() == [0, 2]


def test_min_sites_blanks_thin_epochs(three):
    s = three.reduce_sites(min_sites=3)
    assert np.allclose(s.values[:2, 0], [2.0, 3.0])
    assert np.isnan(s.values[2:, 0]).all()  # only 2 sites there
    assert s.epoch_attrs["n_contributing"].tolist() == [3, 3, 2, 2]


def test_min_sites_does_not_rescue_a_one_site_spread(epochs, wgs84):
    v = np.array([[1.0, 2.0], [np.nan, 4.0]])
    pc = PointCollection.from_lonlat(
        lon=np.array([21.0, 21.1]),
        lat=np.full(2, 38.0),
        epochs=epochs[:2],
        values=v,
        components=("LOS",),
        crs=wgs84,
    )
    assert np.isnan(pc.reduce_sites(min_sites=1).errors[0, 0])


#### What the result carries
def test_coords_are_the_centroid(three):
    s = three.reduce_sites()
    assert np.allclose(s.coords[:2], [21.1, 38.0])
    assert np.isnan(s.coords[2])  # no heights were given


def test_provenance_is_recorded(three):
    s = three.reduce_sites(estimator="median", error="robust")
    assert dict(s.attrs)["n_sites"] == 3
    assert dict(s.attrs)["estimator"] == "median"
    assert dict(s.attrs)["error"] == "robust"
    assert dict(s.attrs)["error_model"] == "independent"
    assert "4 attrs" in repr(s) and "2 epoch attrs" in repr(s)


def test_epochs_components_and_crs_carry_over(three):
    s = three.reduce_sites()
    assert np.array_equal(s.epochs, three.epochs)
    assert s.components == three.components and s.crs is three.crs


def test_site_attrs_do_not_carry_over(three):
    """A mean coherence would be a different quantity, so it is not invented."""
    assert "coh" not in three.reduce_sites().attrs


def test_several_components(epochs, wgs84):
    v = np.zeros((3, 4, 2))
    v[:, :, 0] = np.array([[1.0, 2, 3, 4], [3.0, 4, 5, 6], [2.0, 3, 4, 5]])
    v[:, :, 1] = 10.0
    pc = PointCollection.from_lonlat(
        lon=np.array([21.0, 21.1, 21.2]),
        lat=np.full(3, 38.0),
        epochs=epochs[:4],
        values=v,
        components=("E", "U"),
        crs=wgs84,
    )
    s = pc.reduce_sites()
    assert s.values.shape == (4, 2)
    assert np.allclose(s.values[:, 0], [2.0, 3.0, 4.0, 5.0])
    assert np.allclose(s.values[:, 1], 10.0)
    assert np.allclose(s.errors[:, 1], 0.0)  # identical sites agree
    assert s.epoch_attrs["site_spread"].shape == (4, 2)


#### Argument checks
def test_unknown_centre_and_error(three):
    with pytest.raises(ValueError, match="estimator must be 'mean' or 'median'"):
        three.reduce_sites(estimator="average")
    with pytest.raises(ValueError, match="error must be 'empirical', 'robust'"):
        three.reduce_sites(error="standard_deviation")


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2"])
def test_bad_min_sites(three, bad):
    with pytest.raises(ValueError, match="min_sites must be an integer >= 1"):
        three.reduce_sites(min_sites=bad)


def test_arguments_are_keyword_only(three):
    with pytest.raises(TypeError):
        three.reduce_sites("mean")


def test_empty_collection(three):
    with pytest.raises(ValueError, match="no sites to reduce"):
        three[[]].reduce_sites()


#### epoch_attrs on PointSeries
def test_epoch_attrs_must_be_one_value_per_epoch(epochs, wgs84):
    ok = dict(
        coords=[21.0, 38.0],
        epochs=epochs[:4],
        values=np.zeros(4),
        components=("LOS",),
        crs=wgs84,
    )
    s = PointSeries(**ok, epoch_attrs={"n": np.arange(4)})
    assert s.epoch_attrs["n"].tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError, match=r"has shape \(3,\), expected \(4,\)"):
        PointSeries(**ok, epoch_attrs={"n": np.arange(3)})
    with pytest.raises(TypeError, match="non-empty strings"):
        PointSeries(**ok, epoch_attrs={"": np.arange(4)})


def test_epoch_attrs_are_read_only_and_keep_dtype(three):
    s = three.reduce_sites()
    assert s.epoch_attrs["n_contributing"].dtype.kind == "i"
    with pytest.raises(TypeError):
        s.epoch_attrs["n_contributing"] = np.zeros(4)


def test_epoch_attrs_default_to_empty(three):
    assert dict(three[0].epoch_attrs) == {}


# end of file
