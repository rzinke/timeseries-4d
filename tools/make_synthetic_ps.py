# -*- coding: utf-8 -*-
"""Write a synthetic wide GeoParquet file shaped like a Sentinel-1 PS dataset.

The point is to have something with a *known* answer in it: a Mogi inflation
source, a subsidence bowl with a seasonal term, a regional velocity gradient,
atmospheric noise per epoch and white noise per site. Anything you fit should
come back close to the numbers printed at the end, which are also stored in
the file's own metadata under the key 'synthetic_truth'.

Layout mirrors a real product: one row per scatterer, one float32 column per
epoch named D<YYYYMMDD>, a WKB point geometry column, GeoParquet 'geo'
metadata, and the usual per-site attributes.

Units: metres for displacement, metres per year for velocities.

    python make_synthetic_ps.py --sites 400000 --out synthetic_ps.parquet

Needs numpy and pyarrow only. No GDAL: the UTM conversion is done here with
the standard series, which is good to a centimetre or so.
"""

import argparse
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# ---------------------------------------------------------------- constants
# WGS84, and UTM zone 34N (central meridian 21 E) which covers 18-24 E
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
UTM_K0 = 0.9996
UTM_ZONE = 34
UTM_LON0 = -183.0 + 6.0 * UTM_ZONE  # 21.0 for zone 34
POISSON = 0.25  # elastic half-space

# The real file this imitates: 20.14-22.72 E, 36.73-39.59 N, 197 epochs
# from 2016-06-14 to 2022-11-22, row groups of 2**19 rows.
BBOX = (20.14, 36.73, 22.72, 39.59)
START_DATE = np.datetime64("2016-06-14")

# Where the signals are, and how big
MOGI = dict(lon=21.40, lat=38.30, depth_m=5000.0)
BOWL = dict(
    lon=22.10, lat=37.30, sigma_m=10000.0, rate_m_per_yr=-0.025, seasonal_m=0.008
)


# ------------------------------------------------------------------ helpers
def metres_per_degree(lat_deg):
    """Metres per degree of latitude and of longitude near this latitude.

    The standard local approximation to WGS84. Good to about a metre per
    degree, which is far below anything that matters here.
    """
    phi = np.radians(lat_deg)
    m_lat = 111132.92 - 559.82 * np.cos(2 * phi) + 1.175 * np.cos(4 * phi)
    m_lon = 111412.84 * np.cos(phi) - 93.5 * np.cos(3 * phi)
    return m_lat, m_lon


def lonlat_to_utm(lon, lat):
    """Forward UTM (zone 34N) without pyproj or GDAL.

    The usual series expansion from Snyder. Returns easting, northing in
    metres. Only valid in the northern hemisphere, which is where this
    synthetic scene sits.
    """
    e2 = WGS84_F * (2 - WGS84_F)
    ep2 = e2 / (1 - e2)
    phi, lam = np.radians(lat), np.radians(lon)
    lam0 = np.radians(UTM_LON0)

    sin_p, cos_p, tan_p = np.sin(phi), np.cos(phi), np.tan(phi)
    N = WGS84_A / np.sqrt(1 - e2 * sin_p**2)
    T = tan_p**2
    C = ep2 * cos_p**2
    A = (lam - lam0) * cos_p

    # Meridional arc length
    M = WGS84_A * (
        (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * phi
        - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * np.sin(2 * phi)
        + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * np.sin(4 * phi)
        - (35 * e2**3 / 3072) * np.sin(6 * phi)
    )

    easting = (
        UTM_K0
        * N
        * (
            A
            + (1 - T + C) * A**3 / 6
            + (5 - 18 * T + T**2 + 72 * C - 58 * ep2) * A**5 / 120
        )
        + 500000.0
    )
    northing = UTM_K0 * (
        M
        + N
        * tan_p
        * (
            A**2 / 2
            + (5 - T + 9 * C + 4 * C**2) * A**4 / 24
            + (61 - 58 * T + T**2 + 600 * C - 330 * ep2) * A**6 / 720
        )
    )
    return easting, northing


def epoch_dates(n_epochs):
    """Dates with a 12-day median step, one 24-day gap and two 6-day steps.

    Built to match the real file's reported statistics rather than a perfect
    12-day cadence, because a real stack never has one.
    """
    steps = np.full(n_epochs - 1, 12)
    if n_epochs >= 20:
        steps[n_epochs // 3] = 24  # a missed acquisition
        steps[n_epochs // 5] = 6  # two passes close together
        steps[2 * n_epochs // 3] = 6
    return START_DATE + np.concatenate([[0], np.cumsum(steps)])


def volume_history(dates):
    """Cumulative volume change of the Mogi source, in m^3 per epoch.

    Quiet inflation, then an episode that accelerates in mid-2019 and stops
    in early 2021. That kink is the interesting part: a single linear fit
    over the whole period will miss it.
    """
    yrs = (dates - dates[0]).astype("timedelta64[D]").astype(float) / 365.25
    t1, t2 = 3.0, 4.6  # 2019-06 and 2021-02, roughly
    slow, fast = 0.4e6, 3.0e6  # m^3 per year
    dv = np.where(
        yrs < t1,
        slow * yrs,
        np.where(yrs < t2, slow * t1 + fast * (yrs - t1), slow * t1 + fast * (t2 - t1)),
    )
    return dv


def mogi_los_per_unit_volume(lon, lat, los_e, los_n, los_u):
    """LOS displacement at each site for a 1 m^3 volume change.

    Mogi (1958): a point pressure source in an elastic half-space.
        u_r = (1 - nu) dV r / (pi (r^2 + d^2)^(3/2))
        u_z = (1 - nu) dV d / (pi (r^2 + d^2)^(3/2))
    Horizontal distances come from the local degree scaling, which is plenty
    at these distances.
    """
    m_lat, m_lon = metres_per_degree(MOGI["lat"])
    dx = (lon - MOGI["lon"]) * m_lon
    dy = (lat - MOGI["lat"]) * m_lat
    r = np.hypot(dx, dy)
    d = MOGI["depth_m"]
    denom = np.pi * (r**2 + d**2) ** 1.5
    common = (1.0 - POISSON) / denom
    u_r, u_z = common * r, common * d
    # Split the radial component into east and north; at r = 0 it vanishes
    with np.errstate(invalid="ignore", divide="ignore"):
        u_e = np.where(r > 0, u_r * dx / r, 0.0)
        u_n = np.where(r > 0, u_r * dy / r, 0.0)
    return u_e * los_e + u_n * los_n + u_z * los_u


def look_vectors(lon, lat):
    """Unit vector from ground to satellite, for a descending pass.

    Sentinel-1 descending, right-looking: the satellite sits roughly east of
    the target, up at 90 - theta. Incidence grows across the swath from about
    30 degrees in near range to 46 in far range, so the vector varies per
    site, as it does in a real product.
    """
    span = BBOX[2] - BBOX[0]
    across = (lon - BBOX[0]) / span  # 0 near range, 1 far
    theta = np.radians(30.0 + 16.0 * across)  # incidence
    heading = np.radians(190.0)  # descending track
    look_az = heading - np.pi / 2  # right-looking
    # Ground -> satellite points opposite the look direction, and upward
    az = look_az + np.pi
    los_e = np.sin(theta) * np.sin(az)
    los_n = np.sin(theta) * np.cos(az)
    los_u = np.cos(theta)
    return (
        los_e.astype(np.float32),
        (
            np.full_like(los_e, los_n, np.float32)
            if np.ndim(los_n) == 0
            else los_n.astype(np.float32)
        ),
        los_u.astype(np.float32),
        theta,
    )


# ------------------------------------------------------------------ scatter
def scatterer_positions(rng, n, centres):
    """Draw n sites with a clustered, hole-ridden footprint.

    Real PS data is not a uniform cloud: it is dense on buildings and bare
    rock, absent over water, forest and farmland. Rejection sampling against
    a density field gives the same character, which matters because it is why
    a small bbox can legitimately come back empty.
    """
    lon_out = np.empty(0)
    lat_out = np.empty(0)
    cluster_out = np.empty(0, dtype=np.int32)

    rate = 0.05  # guess, then measure
    while len(lon_out) < n:
        k = int((n - len(lon_out)) / max(rate, 0.002) * 1.2) + 1000
        lon = rng.uniform(BBOX[0], BBOX[2], k)
        lat = rng.uniform(BBOX[1], BBOX[3], k)

        # Background density plus a Gaussian blob per "town"
        density = np.full(k, 0.020)
        nearest = np.full(k, -1, dtype=np.int32)
        for i, (clon, clat, csig, camp) in enumerate(centres):
            d2 = ((lon - clon) / csig) ** 2 + ((lat - clat) / csig) ** 2
            contrib = camp * np.exp(-0.5 * d2)
            closer = contrib > density
            nearest[closer] = i
            density = np.maximum(density, contrib)

        # Two lakes: no scatterers at all
        for hlon, hlat, hr in [(21.75, 38.95, 0.18), (20.70, 37.55, 0.12)]:
            inside = np.hypot(lon - hlon, lat - hlat) < hr
            density[inside] = 0.0

        keep = rng.random(k) < density
        rate = max(keep.mean(), 1e-4)  # for the next batch
        lon_out = np.concatenate([lon_out, lon[keep]])
        lat_out = np.concatenate([lat_out, lat[keep]])
        cluster_out = np.concatenate([cluster_out, nearest[keep]])

    return lon_out[:n], lat_out[:n], cluster_out[:n]


# Displacement is stored to the nearest 2**-14 m (61 micrometres). No PS
# product resolves anywhere near that, so nothing physical is lost -- but
# rounding to a binary step zeroes the low mantissa bits, which is what lets
# BYTE_STREAM_SPLIT plus zstd compress the file. Unrounded float32 noise is
# incompressible and the file comes out larger than the raw array.
QUANTUM_M = 2.0**-14


def build_group(rng, n, dates, dv, centres, atmos, quantize=True):
    """One row group: positions, attributes and the full timeseries."""
    lon, lat, cluster_id = scatterer_positions(rng, n, centres)
    los_e, los_n, los_u, theta = look_vectors(lon, lat)
    m_lat, m_lon = metres_per_degree(np.mean(BBOX[1::2]))

    # --- topography: a couple of smooth ridges plus roughness
    height = (
        900 * np.exp(-0.5 * (((lon - 21.0) / 0.5) ** 2 + ((lat - 38.6) / 0.6) ** 2))
        + 600 * np.exp(-0.5 * (((lon - 22.3) / 0.4) ** 2 + ((lat - 37.2) / 0.5) ** 2))
        + rng.normal(0, 40, n)
        + 80
    )

    # --- coherence: high in the clusters, low on the open ground
    coh = np.clip(0.45 + 0.4 * (cluster_id >= 0) + rng.normal(0, 0.12, n), 0.25, 0.98)

    # --- the signals, each as (amplitude per site) x (history per epoch)
    yrs = (dates - dates[0]).astype("timedelta64[D]").astype(float) / 365.25

    mogi_amp = mogi_los_per_unit_volume(lon, lat, los_e, los_n, los_u)
    mogi = mogi_amp[:, None] * dv[None, :]

    bx = (lon - BOWL["lon"]) * m_lon
    by = (lat - BOWL["lat"]) * m_lat
    bowl_shape = np.exp(-0.5 * (bx**2 + by**2) / BOWL["sigma_m"] ** 2)
    # Subsidence is mostly vertical, so project with the up component
    bowl_amp = bowl_shape * los_u
    bowl = bowl_amp[:, None] * BOWL["rate_m_per_yr"] * yrs[None, :] + (
        bowl_amp * BOWL["seasonal_m"]
    )[:, None] * np.sin(2 * np.pi * (yrs[None, :] - 0.15))

    # --- a gentle regional gradient, as a tectonic field would look
    regional_rate = -0.0015 + 0.0012 * (lon - BBOX[0]) / (BBOX[2] - BBOX[0])
    regional = regional_rate[:, None] * yrs[None, :]

    # --- atmosphere: a smooth screen per epoch, same for every site nearby
    xn = ((lon - BBOX[0]) / (BBOX[2] - BBOX[0]) - 0.5).astype(np.float32)
    yn = ((lat - BBOX[1]) / (BBOX[3] - BBOX[1]) - 0.5).astype(np.float32)
    basis = np.stack([np.ones(n, np.float32), xn, yn, xn * xn, yn * yn, xn * yn])
    atmosphere = (basis.T @ atmos).astype(np.float32)

    # --- white noise, worse where coherence is low
    sigma = (0.0015 / coh).astype(np.float32)
    white = rng.normal(0, 1, (n, len(dates))).astype(np.float32) * sigma[:, None]

    values = (mogi + bowl + regional + atmosphere + white).astype(np.float32)
    if quantize:
        values = (np.round(values / QUANTUM_M) * QUANTUM_M).astype(np.float32)

    # A few per-site dropouts, as unwrapping failures leave behind
    holes = rng.random(values.shape) < 0.002
    values[holes] = np.nan

    # --- the velocity a straight line through all of it would give
    t = yrs - yrs.mean()
    defo_lin = ((values * t).sum(axis=1) / (t**2).sum()).astype(np.float32)

    easting, northing = lonlat_to_utm(lon, lat)
    across = (lon - BBOX[0]) / (BBOX[2] - BBOX[0])

    attrs = {
        "lon": lon.astype(np.float32),
        "lat": lat.astype(np.float32),
        "height": height.astype(np.float32),
        "utm_x": easting.astype(np.float32),
        "utm_y": northing.astype(np.float32),
        "range": (across * 25000 + 800000).astype(np.float32),
        "azimuth": ((BBOX[3] - lat) / (BBOX[3] - BBOX[1]) * 60000).astype(np.float32),
        "swath": np.clip((across * 3).astype(np.uint8) + 1, 1, 3),
        "burst": ((BBOX[3] - lat) / (BBOX[3] - BBOX[1]) * 27).astype(np.uint8),
        "cluster_id": cluster_id,
        "flag": rng.integers(0, 4, n).astype(np.uint8),
        "type": np.where(cluster_id >= 0, 1, 2).astype(np.uint8),
        "ulos_e": los_e,
        "ulos_n": los_n,
        "ulos_u": los_u,
        "coh": coh.astype(np.float32),
        "topo": rng.normal(0, 2.0, n).astype(np.float32),
        "defo_lin": defo_lin,
        "calibration": rng.normal(0, 0.001, n).astype(np.float32),
        # Referenced to Eurasia: add a plate term so the two differ, as they do
        "defo_lin_EURA": (defo_lin + 0.0008).astype(np.float32),
        "defo_plate_EURA": np.full(n, 0.0008, np.float32),
    }
    return lon, lat, values, attrs


def wkb_points(lon, lat):
    """Pack lon/lat into little-endian WKB point records (21 bytes each)."""
    n = len(lon)
    raw = np.zeros((n, 21), np.uint8)
    raw[:, 0] = 1  # little endian
    raw[:, 1] = 1  # geometry type: point
    raw[:, 5:13] = np.ascontiguousarray(lon, np.float64).view(np.uint8).reshape(n, 8)
    raw[:, 13:21] = np.ascontiguousarray(lat, np.float64).view(np.uint8).reshape(n, 8)
    offsets = pa.array(np.arange(0, 21 * (n + 1), 21, dtype=np.int32), pa.int32())
    return pa.BinaryArray.from_buffers(
        pa.binary(), n, [None, offsets.buffers()[1], pa.py_buffer(raw.tobytes())]
    )


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sites", type=int, default=400_000)
    ap.add_argument("--epochs", type=int, default=197)
    ap.add_argument("--row-group-size", type=int, default=2**16)
    ap.add_argument("--out", default="synthetic_ps.parquet")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--compression", default="zstd")
    ap.add_argument(
        "--no-quantize",
        action="store_true",
        help="store full float32 noise; makes the file much larger",
    )
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    dates = epoch_dates(args.epochs)
    dv = volume_history(dates)
    names = [f"D{str(d).replace('-', '')}" for d in dates]

    # Column order is shuffled, as it is in the real file: a reader must sort
    # the epochs itself rather than trusting the file's order.
    order = rng.permutation(args.epochs)

    # Towns: lon, lat, sigma in degrees, peak density
    centres = [
        (21.40, 38.30, 0.030, 0.95),  # on top of the Mogi source
        (22.10, 37.30, 0.035, 0.92),  # on top of the bowl
        (20.60, 39.10, 0.040, 0.85),
        (21.90, 38.70, 0.028, 0.80),
        (20.90, 37.10, 0.032, 0.75),
        (22.45, 39.20, 0.026, 0.70),
        (21.15, 38.95, 0.022, 0.65),
        (22.30, 38.10, 0.024, 0.60),
    ]

    # One atmospheric screen per epoch, shared by every site
    atmos = rng.normal(0, 1, (6, args.epochs)).astype(np.float32)
    atmos *= np.array(
        [[0.006], [0.010], [0.010], [0.004], [0.004], [0.004]], np.float32
    )
    atmos[:, 0] = 0.0  # the reference epoch is clean

    writer = None
    written = 0
    bounds = [np.inf, np.inf, -np.inf, -np.inf]
    try:
        while written < args.sites:
            n = min(args.row_group_size, args.sites - written)
            lon, lat, values, attrs = build_group(
                rng, n, dates, dv, centres, atmos, quantize=not args.no_quantize
            )
            bounds = [
                min(bounds[0], lon.min()),
                min(bounds[1], lat.min()),
                max(bounds[2], lon.max()),
                max(bounds[3], lat.max()),
            ]

            cols = {"geometry": wkb_points(lon, lat)}
            cols.update(attrs)
            for j in order:  # epoch columns, out of order
                cols[names[j]] = values[:, j]
            table = pa.table(cols)

            if writer is None:
                geo = {
                    "version": "1.0.0",
                    "primary_column": "geometry",
                    "columns": {
                        "geometry": {
                            "encoding": "WKB",
                            "geometry_types": ["Point"],
                            "bbox": list(BBOX),
                            "crs": {
                                "type": "GeographicCRS",
                                "name": "WGS 84",
                                "id": {"authority": "EPSG", "code": 4326},
                            },
                        }
                    },
                }
                truth = {
                    "generator": "make_synthetic_ps.py",
                    "seed": args.seed,
                    "units": "metres for displacement, m/yr for velocities",
                    "mogi": {
                        **MOGI,
                        "poisson": POISSON,
                        "dV_m3_per_yr_before_2019_06": 0.4e6,
                        "dV_m3_per_yr_2019_06_to_2021_02": 3.0e6,
                        "dV_m3_per_yr_after_2021_02": 0.0,
                        "total_dV_m3": float(dv[-1]),
                    },
                    "bowl": BOWL,
                    "regional_los_rate_m_per_yr": [-0.0015, -0.0003],
                    "noise": {
                        "white_sigma_m": "0.0015 / coh",
                        "atmosphere": "smooth quadratic screen per epoch",
                        "nan_fraction": 0.002,
                        "quantum_m": QUANTUM_M if not args.no_quantize else None,
                    },
                    "geometry": "Sentinel-1 descending, incidence 30-46 deg",
                }
                schema = table.schema.with_metadata(
                    {"geo": json.dumps(geo), "synthetic_truth": json.dumps(truth)}
                )
                writer = pq.ParquetWriter(
                    args.out,
                    schema,
                    compression=args.compression,
                    use_byte_stream_split=names,
                    version="2.6",
                )
            writer.write_table(
                table.cast(writer.schema), row_group_size=args.row_group_size
            )
            written += n
            print(f"  {written:,} / {args.sites:,} sites", end="\r", flush=True)
    finally:
        if writer is not None:
            writer.close()

    print(f"\nWrote {args.out}: {written:,} sites x {args.epochs} epochs")
    print(
        f"  bounds      {bounds[0]:.3f} {bounds[1]:.3f} "
        f"{bounds[2]:.3f} {bounds[3]:.3f}"
    )
    print(
        f"  Mogi source {MOGI['lon']} E {MOGI['lat']} N, "
        f"{MOGI['depth_m']/1000:.1f} km deep, total dV "
        f"{dv[-1]/1e6:.2f} x 10^6 m^3"
    )
    print(
        f"  bowl        {BOWL['lon']} E {BOWL['lat']} N, "
        f"{BOWL['rate_m_per_yr']*1000:.0f} mm/yr peak LOS"
    )


if __name__ == "__main__":
    main()


# end of file
