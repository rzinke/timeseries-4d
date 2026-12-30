# -*- coding: utf-8 -*-
"""Write a synthetic GNSS network to go with the synthetic PS dataset.

The point is that it is *the same ground*. Every signal here is evaluated
from the model in `make_synthetic_ps.py` -- the same Mogi source, the same
subsidence bowl, the same regional gradient -- so differencing the two
datasets leaves only the things that differ between the sensors, which is
what a reference tie is supposed to remove.

What differs from the PS data, on purpose:

* Daily sampling rather than every twelve days, so the two have to be
  aligned with `at_epochs` before they can be compared. Nothing is
  interpolated to make that go away.
* No atmospheric screen. GNSS processing estimates the troposphere, so its
  residual is small and roughly white, where InSAR carries a smooth screen
  that is most of its epoch-to-epoch scatter. That difference is exactly
  what the tie removes.
* No arbitrary datum. GNSS sits in a global reference frame; an InSAR stack
  does not, which is the other half of what the tie fixes.
* Real formal errors, carried in `errors`, so `fit_ramp` has something to
  weight with.

Displacement is in metres, in the same line of sight as the PS data, using
the same look vectors. Projecting east/north/up into the line of sight is a
separate concern and is assumed already done.

    python make_synthetic_gnss.py --out synthetic_gnss.npz

Then, in analysis code:

    from make_synthetic_gnss import load_gnss
    gnss = load_gnss("synthetic_gnss.npz", crs=my_crs)

Needs numpy, and ts4d for `load_gnss` only.
"""

from __future__ import annotations

import argparse

import numpy as np

import make_synthetic_ps as ps

# Stations sit near the towns of the PS scene, because a tie needs
# scatterers within sampling distance of each one. Offsets of a few
# hundredths of a degree keep them off the exact town centres, as real
# monuments are.
STATIONS = {
    "MOGI": (21.41, 38.32),  # on the inflating source
    "BOWL": (22.11, 37.32),  # on the subsiding bowl
    "NWST": (20.62, 39.08),
    "NEST": (22.44, 39.18),
    "SWST": (20.92, 37.12),
    "CENT": (21.16, 38.94),
}

# Daily scatter of a GNSS position solution, in metres. East and north are
# better determined than up, which is why the up term dominates once it is
# projected into a line of sight that is mostly vertical.
NOISE_ENU_M = (0.0015, 0.0015, 0.0050)


def station_signal(lon, lat, dates):
    """Noise-free LOS displacement at one position, from the PS model.

    Evaluated from `make_synthetic_ps`, not reimplemented, so the two
    datasets cannot drift apart.
    """
    lon = np.atleast_1d(np.asarray(lon, dtype=np.float64))
    lat = np.atleast_1d(np.asarray(lat, dtype=np.float64))
    los_e, los_n, los_u, _ = ps.look_vectors(lon, lat)
    years = (dates - dates[0]).astype("timedelta64[D]").astype(float) / 365.25

    # Inflation: amplitude per unit volume, times the volume history
    mogi = ps.mogi_los_per_unit_volume(lon, lat, los_e, los_n, los_u)[:, None]
    mogi = mogi * ps.volume_history(dates)[None, :]

    # Subsidence bowl, mostly vertical, with its annual term
    m_lat, m_lon = ps.metres_per_degree(np.mean(ps.BBOX[1::2]))
    bx = (lon - ps.BOWL["lon"]) * m_lon
    by = (lat - ps.BOWL["lat"]) * m_lat
    shape = np.exp(-0.5 * (bx**2 + by**2) / ps.BOWL["sigma_m"] ** 2) * los_u
    bowl = shape[:, None] * ps.BOWL["rate_m_per_yr"] * years[None, :] + (
        shape * ps.BOWL["seasonal_m"]
    )[:, None] * np.sin(2 * np.pi * (years[None, :] - 0.15))

    # The regional gradient the PS scene carries
    rate = -0.0015 + 0.0012 * (lon - ps.BBOX[0]) / (ps.BBOX[2] - ps.BBOX[0])
    regional = rate[:, None] * years[None, :]

    return mogi + bowl + regional, (los_e, los_n, los_u)


def make_gnss(
    *,
    stations=None,
    start=None,
    stop=None,
    every_days=1,
    noise_enu_m=NOISE_ENU_M,
    error_optimism=1.0,
    seed=20261229,
):
    """Build the arrays of a synthetic GNSS network.

    Parameters
    ----------
    stations : dict of name -> (lon, lat)
        Defaults to `STATIONS`.
    start, stop : date-like
        Defaults to the span of the PS dataset.
    every_days : int
        Sampling interval. 1 is daily, as GNSS solutions usually are.
    noise_enu_m : (east, north, up)
        Daily scatter of a position solution, in metres, before projection
        into the line of sight.
    error_optimism : float
        Divides the reported `errors` without changing the actual noise.
        1.0 is honest. Real GNSS formal errors understate the scatter by
        something like five, because they ignore time-correlated noise; set
        this to 5 and `fit_ramp` will report a reduced chi-squared near 25
        and inflate its covariance accordingly, which is the behaviour worth
        being able to reproduce.
    seed : int
        For the noise.

    Returns
    -------
    dict
        `names`, `lon`, `lat`, `epochs`, `values` (n, T, 1) and `errors`.
    """
    stations = STATIONS if stations is None else stations
    start = ps.START_DATE if start is None else np.datetime64(start, "D")
    if stop is None:
        stop = ps.epoch_dates(197)[-1]
    stop = np.datetime64(stop, "D")

    step = np.timedelta64(int(every_days), "D")
    dates = np.arange(start, stop + np.timedelta64(1, "D"), step)
    dates = dates.astype("datetime64[D]")
    names = list(stations)
    lon = np.array([stations[k][0] for k in names], dtype=np.float64)
    lat = np.array([stations[k][1] for k in names], dtype=np.float64)

    signal, (los_e, los_n, los_u) = station_signal(lon, lat, dates)

    # White noise per component, projected into the line of sight. The
    # components are independent, so they add in quadrature through the
    # projection, which is what also sets the reported error.
    sigma_e, sigma_n, sigma_u = noise_enu_m
    sigma_los = np.sqrt(
        (sigma_e * los_e) ** 2 + (sigma_n * los_n) ** 2 + (sigma_u * los_u) ** 2
    )
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, signal.shape) * sigma_los[:, None]

    values = (signal + noise)[:, :, None]
    errors = np.repeat(sigma_los[:, None], len(dates), axis=1)
    errors = (errors / float(error_optimism))[:, :, None]

    return {
        "names": np.array(names),
        "lon": lon,
        "lat": lat,
        "epochs": dates,
        "values": values,
        "errors": errors,
    }


def load_gnss(path, *, crs, component="LOS"):
    """Read a file written by this tool into a PointCollection.

    `crs` is required and must describe the station coordinates, which are
    longitude and latitude on WGS84. It is not stored in the file because
    this tool deliberately does not depend on GDAL.
    """
    from ts4d import PointCollection

    with np.load(path, allow_pickle=False) as data:
        return PointCollection.from_lonlat(
            lon=data["lon"],
            lat=data["lat"],
            epochs=data["epochs"],
            values=data["values"],
            errors=data["errors"],
            components=(component,),
            crs=crs,
            site_attrs={"station": data["names"]},
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="synthetic_gnss.npz")
    ap.add_argument("--every-days", type=int, default=1)
    ap.add_argument("--error-optimism", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    data = make_gnss(
        every_days=args.every_days,
        error_optimism=args.error_optimism,
        seed=args.seed,
    )
    np.savez_compressed(args.out, **data)

    print(f"Wrote {args.out}")
    print(f"  {len(data['names'])} stations, {len(data['epochs'])} epochs")
    print(
        f"  {data['epochs'][0]} .. {data['epochs'][-1]}, " f"every {args.every_days} d"
    )
    print(
        f"  LOS error {data['errors'].min() * 1000:.2f}"
        f"-{data['errors'].max() * 1000:.2f} mm"
    )
    for name, lo, la in zip(data["names"], data["lon"], data["lat"]):
        print(f"    {name}  {lo:.2f} E  {la:.2f} N")


if __name__ == "__main__":
    main()


# end of file
