# -*- coding: utf-8 -*-
"""PointCollection: many sites that share one time axis."""

from types import MappingProxyType

import numpy as np


#################### POINT COLLECTION ####################
class PointCollection:
    """A set of N sites, each carrying a timeseries of K components.

    Stored as plain arrays, never as a list of per-site objects:

        coords      (N, 3)     float64   x, y, z of each site (z is NaN if unknown)
        times       (T,)       datetime64[D], strictly increasing
        values      (N, T, K)  float
        errors      (N, T, K)  float | None
        components  (K,)       labels for the last axis of `values`
        crs        GeoProjection  what the numbers in `coords` mean
        site_attrs  {name: (N,)}  per-site quantities of any dtype

    `components` says what each entry on the last axis *is*, e.g.
    ("E", "N", "U"), ("E", "U"), or ("LOS",). Order is free; code should look
    components up by name, never by position. Labels are free text for now,
    must be unique, and are required.

    `site_attrs` holds per-site quantities (coherence, quality flags, ...)
    as a read-only mapping of name -> (N,) array. Each array keeps its own
    dtype and is not copied. Names cannot be added or removed after
    construction, but the arrays' contents can be edited in place.

    `coords` columns are always (x, y, z): x is longitude or easting, y is
    latitude or northing. This is "traditional GIS order" and is independent
    of the axis order that a CRS definition may declare (EPSG:4326 officially
    lists latitude first). Whoever transforms coordinates with GDAL later must
    set OAMS_TRADITIONAL_GIS_ORDER on the SpatialReference objects involved.

    Build one with:
        PointCollection.from_lonlat(lon=..., lat=...)   geographic coordinates
        PointCollection.from_xy(x=..., y=...)           map units (e.g. UTM)
        PointCollection(coords=...)                     raw (N, 2|3) array

    All sites share the same `times`. A missing measurement is NaN.

    The arrays are exposed read-only as *attributes* (you cannot rebind
    `pc.values`), but their contents can still be changed in place
    (`pc.values[0, :, 0] = 0`). So shapes can never drift out of agreement,
    while the numbers stay editable.
    """

    def __init__(
        self, *, coords, times, values, components, crs, errors=None,
        site_attrs=None,
    ):
        """
        Parameters
        ----------
        coords : array-like, (N, 2) or (N, 3)
            Site positions as (x, y[, z]). A missing third column is filled
            with NaN. Prefer `from_lonlat` / `from_xy`, which make the meaning
            of each column explicit at the call site.
        times : array-like of datetime64, (T,)
            Epochs, strictly increasing.
        values : array-like, (N, T) or (N, T, K)
            Displacement. A 2D array is treated as K = 1.
        components : sequence of str, length K
            Label for each entry on the last axis of `values`, e.g.
            ("E", "N", "U") or ("LOS",). Required, unique, free text.
        crs : GeoProjection
            Coordinate reference system of `coords`. Required. Pass an empty
            `GeoProjection()` to state explicitly that it is unknown.
        errors : array-like | None
            Same shape as `values`. Not allocated unless provided.
        site_attrs : dict[str, array-like] | None
            Per-site attributes, each of shape (N,). Dtypes are kept
            (a uint8 flag stays uint8). The dict is copied; the arrays
            are not.

        Nothing is copied if the input is already an array of the right
        dtype, so a memory-mapped array stays memory-mapped.
        """
        # Coerce everything to arrays first; check how they fit together once,
        # at the end (`_validate_`), so no attribute needs to be set in a
        # particular order.
        coords = np.asarray(coords, dtype=np.float64)
        if coords.ndim == 2 and coords.shape[1] == 2:
            # No height supplied: append a column of NaN ("unknown", not 0,
            # which would claim sea level). np.column_stack makes a new array.
            coords = np.column_stack([coords, np.full(len(coords), np.nan)])

        self._coords = coords
        self._times = np.asarray(times, dtype="datetime64[D]")
        self._values = self._as_cube_(values)
        self._errors = None if errors is None else self._as_cube_(errors)
        self._components = self._as_labels_(components)
        self._crs = self._check_crs_(crs)
        self._site_attrs = self._as_attrs_(site_attrs)

        self._validate_()

    ## Alternative constructors: the name says what the columns are
    @classmethod
    def from_lonlat(
        cls, *, lon, lat, height=None, times, values, components, crs,
        errors=None, site_attrs=None,
    ):
        """Build from geographic coordinates (degrees).

        Every coordinate argument is keyword-only (note the bare `*`), so a
        swap has to be written out as `lon=lats` to happen at all.
        """
        crs = cls._check_crs_(crs)

        # Calling this constructor declares the coordinates geographic.
        # A projected CRS contradicts that, so refuse it.
        if cls._crs_kind_(crs) == "projected":
            raise ValueError(
                "from_lonlat needs a geographic crs, but the crs given is "
                "projected (map units). Use from_xy for projected coordinates."
            )

        coords = cls._stack_xyz_(lon, lat, height, "lon", "lat")

        # The caller has told us these are lon/lat, so the range check is
        # valid even when the CRS is undefined.
        cls._check_lonlat_ranges_(coords[:, 0], coords[:, 1])

        return cls(
            coords=coords, times=times, values=values,
            components=components, crs=crs, errors=errors,
            site_attrs=site_attrs,
        )

    @classmethod
    def from_xy(
        cls, *, x, y, height=None, times, values, components, crs,
        errors=None, site_attrs=None,
    ):
        """Build from projected coordinates (easting, northing) in map units."""
        crs = cls._check_crs_(crs)

        # The reverse mix-up: degrees passed as if they were map units.
        if cls._crs_kind_(crs) == "geographic":
            raise ValueError(
                "from_xy is for projected coordinates, but the crs given is "
                "geographic. Use from_lonlat for longitude/latitude."
            )

        coords = cls._stack_xyz_(x, y, height, "x", "y")

        return cls(
            coords=coords, times=times, values=values,
            components=components, crs=crs, errors=errors,
            site_attrs=site_attrs,
        )

    ## Construction helpers
    @staticmethod
    def _stack_xyz_(x, y, height, x_name, y_name) -> np.ndarray:
        """Join separate x, y (and optional height) vectors into (N, 3)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        if x.ndim != 1 or y.shape != x.shape:
            raise ValueError(
                f"{x_name} and {y_name} must be 1D arrays of equal length, "
                f"got shapes {x.shape} and {y.shape}"
            )

        if height is None:
            z = np.full(len(x), np.nan)          # unknown height
        else:
            z = np.asarray(height, dtype=np.float64)
            if z.shape != x.shape:
                raise ValueError(
                    f"height must have the same shape as {x_name} "
                    f"{x.shape}, got {z.shape}"
                )

        return np.column_stack([x, y, z])

    @staticmethod
    def _check_lonlat_ranges_(lon, lat):
        """Reject values that cannot be degrees of longitude/latitude.

        Only a backstop: it catches a swap when a longitude exceeds 90, but a
        swapped pair for, say, Munich (11.6 E, 48.1 N) is still valid.
        Comparisons with NaN are False, so missing values pass.
        """
        if np.any(np.abs(lat) > 90):
            raise ValueError(
                "latitude has values beyond +-90 degrees. "
                "Were longitude and latitude swapped?"
            )
        if np.any(np.abs(lon) > 360):
            raise ValueError(
                "longitude has values beyond +-360 degrees. "
                "Were easting and longitude confused?"
            )

    @staticmethod
    def _check_crs_(crs):
        """Accept a GeoProjection (or anything shaped like one).

        Duck-typed on purpose: it needs `.srs` (an osr.SpatialReference or
        None) and `.to_wkt()`. That avoids importing the class here, and a
        bare string such as "EPSG:4326" is refused with an explanation.
        """
        if not (hasattr(crs, "srs") and hasattr(crs, "to_wkt")):
            raise TypeError(
                f"crs must be a GeoProjection, got {type(crs).__name__}. "
                f"Pass GeoProjection() to state explicitly that it is unknown."
            )
        return crs

    @staticmethod
    def _crs_kind_(crs) -> str:
        """'undefined', 'geographic' (degrees) or 'projected' (anything else)."""
        if crs.srs is None:
            return "undefined"
        return "geographic" if crs.srs.IsGeographic() else "projected"

    @staticmethod
    def _as_attrs_(attrs) -> dict:
        """Return per-site attributes as a new dict of name -> array.

        The dict is a new object (later changes to the caller's dict do not
        reach this collection). The arrays are not copied and keep their
        own dtype.
        """
        if attrs is None:
            return {}
        out = {}
        for name, arr in dict(attrs).items():
            if not isinstance(name, str) or name.strip() == "":
                raise TypeError(
                    f"site attribute names must be non-empty strings, "
                    f"got {name!r}"
                )
            out[name] = np.asarray(arr)
        return out

    @staticmethod
    def _as_cube_(arr) -> np.ndarray:
        """Return a 3D floating-point array (N, T, K) without copying if
        possible. Integers are cast to float32; floats are left alone."""
        arr = np.asarray(arr)
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        return arr

    @staticmethod
    def _as_labels_(labels) -> tuple:
        """Return component labels as a tuple of str.

        A bare string is refused on purpose: "ENU" would be read as
        ("E", "N", "U") but "LOS" as ("L", "O", "S"). Be explicit.
        """
        if isinstance(labels, str):
            raise TypeError(
                f"components must be a sequence of labels, not the string "
                f"{labels!r}. Did you mean ({labels!r},)?"
            )
        labels = tuple(labels)
        for label in labels:
            if not isinstance(label, str) or label.strip() == "":
                raise TypeError(
                    f"component labels must be non-empty strings, got {label!r}"
                )
        return labels

    def _validate_(self):
        """Check that the arrays agree with each other. Called once, at the
        end of `__init__`, so no attribute needs to be set in a special order.
        """
        if self._coords.ndim != 2 or self._coords.shape[1] != 3:
            raise ValueError(
                f"coords must have shape (N, 2) or (N, 3), "
                f"got {self._coords.shape}"
            )

        # If the CRS is geographic, the first two columns are degrees
        if self._crs_kind_(self._crs) == "geographic":
            self._check_lonlat_ranges_(self._coords[:, 0], self._coords[:, 1])

        if self._times.ndim != 1:
            raise ValueError(f"times must be 1D, got {self._times.ndim}D")

        if np.isnat(self._times).any():
            raise ValueError("times contains NaT (missing dates)")

        if np.any(np.diff(self._times) <= np.timedelta64(0, "D")):
            raise ValueError("times must be strictly increasing")

        if self._values.ndim != 3:
            raise ValueError(
                f"values must have shape (N, T) or (N, T, K), "
                f"got {self._values.shape}"
            )

        expected = (len(self._coords), len(self._times))
        if self._values.shape[:2] != expected:
            raise ValueError(
                f"values has shape {self._values.shape}, but "
                f"{len(self._coords)} sites and {len(self._times)} times "
                f"require ({expected[0]}, {expected[1]}, K)"
            )

        if self._errors is not None and self._errors.shape != self._values.shape:
            raise ValueError(
                f"errors has shape {self._errors.shape}, "
                f"must match values {self._values.shape}"
            )

        if len(self._components) != self._values.shape[2]:
            raise ValueError(
                f"{len(self._components)} component labels "
                f"{self._components} given for {self._values.shape[2]} "
                f"components in values"
            )

        if len(set(self._components)) != len(self._components):
            raise ValueError(
                f"component labels must be unique, got {self._components}"
            )

        for name, arr in self._site_attrs.items():
            if arr.shape != (len(self._coords),):
                raise ValueError(
                    f"site attribute {name!r} has shape {arr.shape}, "
                    f"expected ({len(self._coords)},): one value per site"
                )

    ## Arrays (read-only attributes)
    @property
    def coords(self) -> np.ndarray:
        return self._coords

    @property
    def times(self) -> np.ndarray:
        return self._times

    @property
    def values(self) -> np.ndarray:
        return self._values

    @property
    def errors(self) -> np.ndarray | None:
        return self._errors

    @property
    def components(self) -> tuple:
        return self._components

    @property
    def crs(self):
        return self._crs

    @property
    def site_attrs(self):
        """Per-site attributes: a read-only mapping of name -> (N,) array.

        You cannot add or remove names (`pc.site_attrs["new"] = ...` fails),
        but you can edit an array's contents in place.
        """
        return MappingProxyType(self._site_attrs)

    ## Components, by name
    def component_index(self, name: str) -> int:
        """Position of a component on the last axis. Errors if it is absent."""
        if name not in self._components:
            raise ValueError(
                f"component '{name}' not present. "
                f"Use one of {', '.join(self._components)}"
            )
        return self._components.index(name)

    def get_component(self, name: str, view: bool = False) -> np.ndarray:
        """Retrieve one component as an (N, T) array.

        Parameters
        ----------
        name : str
            Component label.
        view : bool
            If True, return a view of `values` (edits write through).
            Otherwise return a copy.
        """
        arr = self._values[:, :, self.component_index(name)]
        return arr if view else arr.copy()

    ## Shape and size
    @property
    def n_sites(self) -> int:
        return self._values.shape[0]

    @property
    def n_times(self) -> int:
        return self._values.shape[1]

    @property
    def n_components(self) -> int:
        return self._values.shape[2]

    @property
    def shape(self) -> tuple[int, int, int]:
        return self._values.shape

    @property
    def nbytes(self) -> int:
        total = self._coords.nbytes + self._times.nbytes + self._values.nbytes
        if self._errors is not None:
            total += self._errors.nbytes
        return total

    ## Subsetting
    def __getitem__(self, key):
        """Pick sites. The result is always a copy, never a view of this one.

        pc[17]            -> PointSeries (one site)
        pc[mask]          -> PointCollection, mask is a bool array of length N
        pc[[3, 9, 12]]    -> PointCollection, in the order given
        pc[100:200]       -> PointCollection (still a copy)

        Coordinates, values, errors and every site attribute are cut together,
        so they cannot get out of step. Times, components and crs are shared
        (they are immutable-by-convention labels, not per-site data).
        Indexing is by site only: `pc[3, 5]` is refused. Use `pc.values`
        for the 3D array when you want to slice time.
        """
        if isinstance(key, tuple):
            raise TypeError(
                "index sites only, e.g. pc[mask] or pc[17]; to slice time "
                "or components, use pc.values[...]")

        if isinstance(key, (int, np.integer)) and not isinstance(key, (bool, np.bool_)):
            from .series import PointSeries         # here, not at the top:
            i = int(key)                            # series imports collection
            if not -self.n_sites <= i < self.n_sites:
                raise IndexError(
                    f"site {i} is out of range for {self.n_sites} sites")
            return PointSeries(
                coords=self._coords[i].copy(), times=self._times,
                values=self._values[i].copy(),
                errors=None if self._errors is None else self._errors[i].copy(),
                components=self._components, crs=self._crs,
                attrs={k: v[i] for k, v in self._site_attrs.items()})

        if isinstance(key, slice):
            idx = np.arange(self.n_sites)[key]
        else:
            idx = np.asarray(key)
            if idx.size == 0:                       # [] is float64 to NumPy
                idx = idx.astype(np.intp)
            if idx.dtype == bool:
                if idx.shape != (self.n_sites,):
                    raise IndexError(
                        f"a boolean mask must have shape ({self.n_sites},), "
                        f"got {idx.shape}")
            elif not np.issubdtype(idx.dtype, np.integer):
                raise TypeError(
                    f"index with an int, slice, integer array or boolean "
                    f"mask, got dtype {idx.dtype}")
            elif idx.ndim != 1:
                raise IndexError("an index array must be 1D")

        # Fancy indexing with an array always copies
        return PointCollection(
            coords=self._coords[idx], times=self._times,
            values=self._values[idx],
            errors=None if self._errors is None else self._errors[idx],
            components=self._components, crs=self._crs,
            site_attrs={k: v[idx] for k, v in self._site_attrs.items()})

    def select_times(self, *, start=None, stop=None, every=None):
        """Keep some epochs, for all sites. Returns a new collection (a copy).

        Same vocabulary as the file reader's `select`:

        start, stop : date-like | None
            Keep epochs in the half-open interval [start, stop). Anything
            NumPy reads as a day works: "2019-03", "2019-03-15", a date.
        every : int | None
            Then keep every n-th of the epochs that are left.

        Sites, components, crs and site attributes carry over unchanged. At
        least one epoch must remain: zero epochs raises, because a
        collection without a time axis is almost always a mistake.
        (`pc[...]` picks sites; this picks epochs.)
        """
        keep = np.ones(self.n_times, dtype=bool)
        if start is not None:
            keep &= self._times >= np.datetime64(start, "D")
        if stop is not None:
            keep &= self._times < np.datetime64(stop, "D")
        idx = np.flatnonzero(keep)
        if every is not None:
            if isinstance(every, (bool, np.bool_)) or \
                    not isinstance(every, (int, np.integer)) or every < 1:
                raise ValueError(f"every must be an integer >= 1, got {every!r}")
            idx = idx[::every]
        if idx.size == 0:
            raise ValueError(
                f"no epochs between start={start!r} and stop={stop!r}. "
                f"This collection spans {self._times[0]} to {self._times[-1]}"
                if self.n_times else "this collection has no epochs")

        return PointCollection(
            coords=self._coords.copy(), times=self._times[idx],
            values=self._values[:, idx],            # an index array: a copy
            errors=None if self._errors is None else self._errors[:, idx],
            components=self._components, crs=self._crs,
            site_attrs={k: v.copy() for k, v in self._site_attrs.items()})

    ## Spatial queries
    def _coord_units_(self, units=None) -> str:
        """Decide how to read the coordinate numbers: 'degrees' or 'linear'.

        `units` overrides everything ('deg' or 'm'). Otherwise the CRS
        decides. An undefined CRS is assumed to be metres, because something
        has to be assumed -- but if every coordinate sits inside the lon/lat
        envelope the numbers are almost certainly degrees, and reading a
        500 m radius as 500 degrees would quietly search the whole planet.
        So that case refuses instead of guessing.
        """
        if units is not None:
            if units not in ("deg", "m"):
                raise ValueError(
                    f"units must be 'deg' (degrees) or 'm' (linear), "
                    f"got {units!r}"
                )
            return "degrees" if units == "deg" else "linear"

        kind = self._crs_kind_(self._crs)
        if kind == "geographic":
            return "degrees"
        if kind == "projected":
            return "linear"

        # Undefined CRS. Real projected eastings run from about 160,000 to
        # 834,000 in UTM, so they cannot sit inside the lon/lat envelope.
        x, y = self._coords[:, 0], self._coords[:, 1]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.any() and np.all(np.abs(y[ok]) <= 90) and np.all(np.abs(x[ok]) <= 360):
            raise ValueError(
                "this collection's crs is undefined and its coordinates fall "
                "inside the lon/lat envelope (|y| <= 90, |x| <= 360), so they "
                "are probably degrees rather than metres. Pass units='deg' to "
                "treat them as degrees, or units='m' to insist on metres"
            )
        return "linear"

    def _linear_units_(self) -> float:
        """Metres per coordinate unit for a projected CRS (1.0 if unknown).

        Most projected CRSs are metres, but some are US survey feet, and GDAL
        knows the factor. The CRS is duck-typed, so a CRS object without
        GetLinearUnits is taken at face value as metres.
        """
        getter = getattr(getattr(self._crs, "srs", None), "GetLinearUnits", None)
        if getter is None:
            return 1.0
        try:
            scale = float(getter())
        except Exception:          # a CRS that cannot answer is taken as metres
            return 1.0
        return scale if scale > 0 else 1.0

    def distances_to(self, *, x, y, units=None) -> np.ndarray:
        """Distance in metres from (x, y) to every site, shape (N,).

        Sites with a missing coordinate give NaN. For a geographic CRS the
        longitude difference is scaled by cos(latitude) at the query point,
        using the standard local approximation to WGS84: good to roughly a
        metre per degree, and wrong by about 0.1 % ten kilometres away from
        the query latitude. For a projected CRS the distance is euclidean in
        the CRS's own units, converted to metres.
        """
        reading = self._coord_units_(units)
        dx = self._coords[:, 0] - x
        dy = self._coords[:, 1] - y

        if reading == "degrees":
            # The query point must itself be a plausible lon/lat pair
            self._check_lonlat_ranges_(np.asarray(x), np.asarray(y))
            # Shortest way round the globe, so a query beside the
            # antimeridian does not measure the long way round
            dx = (dx + 180.0) % 360.0 - 180.0
            phi = np.radians(y)
            # Metres per degree on WGS84 near this latitude
            m_per_lat = (111132.92 - 559.82 * np.cos(2 * phi)
                         + 1.175 * np.cos(4 * phi))
            m_per_lon = 111412.84 * np.cos(phi) - 93.5 * np.cos(3 * phi)
            dx, dy = dx * m_per_lon, dy * m_per_lat
        else:
            scale = self._linear_units_()
            dx, dy = dx * scale, dy * scale

        return np.hypot(dx, dy)

    def within(self, *, x, y, radius_m, units=None):
        """Every site within `radius_m` metres of (x, y), as a new collection.

        The radius is always in metres, whatever the coordinates are in, so
        it cannot be mistaken for degrees. An empty result is allowed: the
        point may simply sit in a gap. See `distances_to` for how distance is
        measured, and `__getitem__` for what the copy contains.
        """
        self._check_radius_(radius_m)
        d = self.distances_to(x=x, y=y, units=units)
        return self[np.isfinite(d) & (d <= radius_m)]

    @staticmethod
    def _check_radius_(radius_m):
        """A radius must be a positive, finite number of metres."""
        if isinstance(radius_m, (bool, np.bool_)) or \
                not isinstance(radius_m, (int, float, np.integer, np.floating)):
            raise TypeError(
                f"radius_m must be a number of metres, got {radius_m!r}")
        if not np.isfinite(radius_m) or radius_m <= 0:
            raise ValueError(
                f"radius_m must be positive and finite, got {radius_m!r}")

    ## Display
    def _crs_name_(self) -> str:
        """Short human-readable CRS name for the repr."""
        if self._crs_kind_(self._crs) == "undefined":
            return "undefined"
        return self._crs.srs.GetName() or "unnamed"

    def __repr__(self):
        span = (
            f"{self._times[0]}..{self._times[-1]}"
            if self.n_times > 0 else "no epochs"
        )
        err = "with errors" if self._errors is not None else "no errors"
        return (
            f"<PointCollection {self.n_sites:,} sites x {self.n_times} times "
            f"x {self.n_components} comp ({', '.join(self._components)}), "
            f"{span}, {err}, crs={self._crs_name_()}, "
            f"{len(self._site_attrs)} site attrs, "
            f"{self.nbytes / 1e9:.2f} GB>"
        )


# end of file
