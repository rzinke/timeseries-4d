# -*- coding: utf-8 -*-
"""PointCollection: many sites that share one time axis."""

from types import MappingProxyType

import numpy as np


#################### POINT COLLECTION ####################
class PointCollection:
    """A set of N sites, each carrying a timeseries of K components.

    Stored as plain arrays, never as a list of per-site objects:

        coords      (N, 3)     float64   x, y, z of each site (z is NaN if unknown)
        epochs       (T,)       datetime64[D], strictly increasing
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

    All sites share the same `epochs`. A missing measurement is NaN.

    The arrays are exposed read-only as *attributes* (you cannot rebind
    `pc.values`), but their contents can still be changed in place
    (`pc.values[0, :, 0] = 0`). So shapes can never drift out of agreement,
    while the numbers stay editable.
    """

    def __init__(
        self, *, coords, epochs, values, components, crs, errors=None,
        site_attrs=None,
    ):
        """
        Parameters
        ----------
        coords : array-like, (N, 2) or (N, 3)
            Site positions as (x, y[, z]). A missing third column is filled
            with NaN. Prefer `from_lonlat` / `from_xy`, which make the meaning
            of each column explicit at the call site.
        epochs : array-like of datetime64, (T,)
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
        self._epochs = np.asarray(epochs, dtype="datetime64[D]")
        self._values = self._as_cube_(values)
        self._errors = None if errors is None else self._as_cube_(errors)
        self._components = self._as_labels_(components)
        self._crs = self._check_crs_(crs)
        self._site_attrs = self._as_attrs_(site_attrs)

        self._validate_()

    ## Alternative constructors: the name says what the columns are
    @classmethod
    def from_lonlat(
        cls, *, lon, lat, height=None, epochs, values, components, crs,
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
            coords=coords, epochs=epochs, values=values,
            components=components, crs=crs, errors=errors,
            site_attrs=site_attrs,
        )

    @classmethod
    def from_xy(
        cls, *, x, y, height=None, epochs, values, components, crs,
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
            coords=coords, epochs=epochs, values=values,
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

        if self._epochs.ndim != 1:
            raise ValueError(f"epochs must be 1D, got {self._epochs.ndim}D")

        if np.isnat(self._epochs).any():
            raise ValueError("epochs contains NaT (missing dates)")

        if np.any(np.diff(self._epochs) <= np.timedelta64(0, "D")):
            raise ValueError("epochs must be strictly increasing")

        if self._values.ndim != 3:
            raise ValueError(
                f"values must have shape (N, T) or (N, T, K), "
                f"got {self._values.shape}"
            )

        expected = (len(self._coords), len(self._epochs))
        if self._values.shape[:2] != expected:
            raise ValueError(
                f"values has shape {self._values.shape}, but "
                f"{len(self._coords)} sites and {len(self._epochs)} epochs "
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
    def epochs(self) -> np.ndarray:
        return self._epochs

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
    def n_epochs(self) -> int:
        return self._values.shape[1]

    @property
    def n_components(self) -> int:
        return self._values.shape[2]

    @property
    def shape(self) -> tuple[int, int, int]:
        return self._values.shape

    @property
    def nbytes(self) -> int:
        total = self._coords.nbytes + self._epochs.nbytes + self._values.nbytes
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
                coords=self._coords[i].copy(), epochs=self._epochs,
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
            coords=self._coords[idx], epochs=self._epochs,
            values=self._values[idx],
            errors=None if self._errors is None else self._errors[idx],
            components=self._components, crs=self._crs,
            site_attrs={k: v[idx] for k, v in self._site_attrs.items()})

    def select_epochs(self, *, start=None, stop=None, every=None):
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
        keep = np.ones(self.n_epochs, dtype=bool)
        if start is not None:
            keep &= self._epochs >= np.datetime64(start, "D")
        if stop is not None:
            keep &= self._epochs < np.datetime64(stop, "D")
        idx = np.flatnonzero(keep)
        if every is not None:
            if isinstance(every, (bool, np.bool_)) or \
                    not isinstance(every, (int, np.integer)) or every < 1:
                raise ValueError(f"every must be an integer >= 1, got {every!r}")
            idx = idx[::every]
        if idx.size == 0:
            raise ValueError(
                f"no epochs between start={start!r} and stop={stop!r}. "
                f"This collection spans {self._epochs[0]} to {self._epochs[-1]}"
                if self.n_epochs else "this collection has no epochs")

        return PointCollection(
            coords=self._coords.copy(), epochs=self._epochs[idx],
            values=self._values[:, idx],            # an index array: a copy
            errors=None if self._errors is None else self._errors[:, idx],
            components=self._components, crs=self._crs,
            site_attrs={k: v.copy() for k, v in self._site_attrs.items()})

    ## Reduction across sites
    # The scaling that makes a median absolute deviation comparable with a
    # standard deviation for normally distributed data. Without it the two
    # `error` options would not be interchangeable in the same slot.
    MAD_TO_SIGMA = 1.4826

    def reduce_sites(self, *, center="mean", error="standard_deviation",
                     min_sites=1):
        """Collapse every site into one PointSeries: a centre and a spread.

        Parameters
        ----------
        center : {'mean', 'median'}
            The statistic for `values`. 'median' resists the handful of
            sites that an unwrapping error has sent somewhere else.
        error : {'standard_deviation', 'standard_error', 'mad'} or None
            The statistic for `errors`, which describes something different
            in each case. 'standard_deviation' (ddof=1) is how much the sites
            disagree with each other. 'standard_error' is that divided by the
            square root of the contributing count: how well the centre itself
            is known. 'mad' is the median absolute deviation, scaled by
            1.4826 so it is comparable with a standard deviation; it is the
            robust partner for center='median'. None leaves `errors` unset.
        min_sites : int
            Epochs with fewer than this many contributing sites get NaN for
            the centre. The error needs at least two sites whatever this
            says, because a spread across one site is not zero, it is
            unknown.

        Returns
        -------
        PointSeries
            `coords` is the centroid of the contributing sites, which is a
            position where no scatterer exists: this is a derived series,
            not a measurement. `attrs` records `n_sites`, `center` and
            `error` to say so, and `epoch_attrs['n_contributing']` holds the
            count behind each epoch, which is also what converts a standard
            deviation into a standard error and back.

        Notes
        -----
        A spread across neighbouring sites measures the noise that differs
        between them. The atmospheric delay does not: it is smooth over
        kilometres, so every site in a small cluster carries the same
        atmospheric offset at each epoch and the spread says nothing about
        it. Error bars from a tight cluster are therefore optimistic.
        """
        from .series import PointSeries           # series imports collection

        if center not in ("mean", "median"):
            raise ValueError(
                f"center must be 'mean' or 'median', got {center!r}")
        if error is not None and error not in (
                "standard_deviation", "standard_error", "mad"):
            raise ValueError(
                f"error must be 'standard_deviation', 'standard_error', "
                f"'mad' or None, got {error!r}")
        if isinstance(min_sites, (bool, np.bool_)) or \
                not isinstance(min_sites, (int, np.integer)) or min_sites < 1:
            raise ValueError(
                f"min_sites must be an integer >= 1, got {min_sites!r}")
        if self.n_sites == 0:
            raise ValueError("this collection has no sites to reduce")

        values = self._values
        good = np.isfinite(values)
        # Sites valid in every component, so the count means one thing
        counts = good.all(axis=2).sum(axis=0)              # (T,)
        enough_centre = counts >= min_sites
        enough_error = counts >= 2

        centre = self._nan_stat_(center, values)
        centre[~enough_centre] = np.nan

        errors = None
        if error is not None:
            if error == "mad":
                deviation = np.abs(values - self._nan_stat_("median", values))
                errors = self.MAD_TO_SIGMA * self._nan_stat_("median", deviation)
            else:
                errors = self._nan_stat_("std", values)
                if error == "standard_error":
                    # counts is (T,); broadcast it across the components
                    errors = errors / np.sqrt(np.maximum(counts, 1))[:, None]
            errors[~enough_error] = np.nan

        # Centroid of the sites that have a position at all
        coords = self._nan_stat_("mean", self._coords[:, None, :])[0]

        return PointSeries(
            coords=coords, epochs=self._epochs, values=centre, errors=errors,
            components=self._components, crs=self._crs,
            attrs={"n_sites": self.n_sites, "center": center,
                   "error": "none" if error is None else error},
            epoch_attrs={"n_contributing": counts})

    @staticmethod
    def _nan_stat_(which, arr):
        """nanmean / nanmedian / nanstd over axis 0, without the warnings.

        NumPy warns on an all-NaN slice and on a one-sample standard
        deviation, and both are ordinary here: an epoch can lose every site
        to a gap. The result is NaN either way, which is what the caller
        wants, so the warning is suppressed rather than allowed to surface as
        an error under `-W error`.
        """
        import warnings
        fn = {"mean": np.nanmean, "median": np.nanmedian, "std": np.nanstd}[which]
        kwargs = {"ddof": 1} if which == "std" else {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.asarray(fn(arr, axis=0, **kwargs), dtype=np.float64)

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

    def nearest(self, *, x, y, radius_m, units=None):
        """The single closest site to (x, y), as a PointSeries.

        `radius_m` is required and is not a hint: if the closest site lies
        further away than that, this raises rather than handing back a site
        from somewhere else entirely, which is what a mistyped coordinate
        looks like. The error says how far the nearest site actually is.
        Ties go to the lowest index.

        Note the deliberate asymmetry with `within`, which returns an empty
        collection when nothing is in range. A PointSeries cannot be empty,
        so there would be nothing to hand back. Where an empty neighbourhood
        is an ordinary outcome you want to test for rather than an error,
        use `within`.
        """
        self._check_radius_(radius_m)
        if self.n_sites == 0:
            raise ValueError("this collection has no sites")

        d = self.distances_to(x=x, y=y, units=units)
        # NaN would win an argmin, so park missing coordinates at infinity
        i = int(np.argmin(np.where(np.isfinite(d), d, np.inf)))
        if not np.isfinite(d[i]):
            raise ValueError(
                f"no site within {self._fmt_distance_(radius_m)} of "
                f"({x}, {y}): every site has a missing coordinate")
        if d[i] > radius_m:
            raise ValueError(
                f"no site within {self._fmt_distance_(radius_m)} of "
                f"({x}, {y}); the nearest is {self._fmt_distance_(d[i])} away")
        return self[i]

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

    @staticmethod
    def _fmt_distance_(metres: float) -> str:
        """Metres below a kilometre, kilometres above it."""
        if metres < 1000:
            return f"{metres:,.0f} m"
        return f"{metres / 1000:,.1f} km"

    ## Display
    def _crs_name_(self) -> str:
        """Short human-readable CRS name for the repr."""
        if self._crs_kind_(self._crs) == "undefined":
            return "undefined"
        return self._crs.srs.GetName() or "unnamed"

    def __repr__(self):
        span = (
            f"{self._epochs[0]}..{self._epochs[-1]}"
            if self.n_epochs > 0 else "no epochs"
        )
        err = "with errors" if self._errors is not None else "no errors"
        return (
            f"<PointCollection {self.n_sites:,} sites x {self.n_epochs} epochs "
            f"x {self.n_components} comp ({', '.join(self._components)}), "
            f"{span}, {err}, crs={self._crs_name_()}, "
            f"{len(self._site_attrs)} site attrs, "
            f"{self.nbytes / 1e9:.2f} GB>"
        )


# end of file
