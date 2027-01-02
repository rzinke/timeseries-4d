# -*- coding: utf-8 -*-
"""PointCollection: many sites that share one time axis."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from types import MappingProxyType

import numpy as np

from typing import TYPE_CHECKING, overload

from .protocols import (
    ArrayLike,
    CRSLike,
    EpochLike,
    ErrorKind,
    Estimator,
    SpatialUnits,
)

if TYPE_CHECKING:  # imported for annotations only
    from .grid import Grid
    from .series import PointSeries


#################### POINT COLLECTION ####################
#: The site attribute that names a site. Geodesy identifies a station by its
#: code far more often than by its row, so this one key gets special
#: treatment: it is validated, kept unique, and carried through operations.
NAME_KEY = "name"

#: Width of a site name. Nine is the current IGS convention -- four for the
#: site, one for the monument, three for the country, as in ARSA00AUT. Names
#: longer than this raise rather than being silently truncated, which is what
#: a fixed-width numpy string array does on its own.
NAME_WIDTH = 9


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
        self,
        *,
        coords: ArrayLike,
        epochs: ArrayLike,
        values: ArrayLike,
        components: Sequence[str],
        crs: CRSLike,
        errors: ArrayLike | None = None,
        site_attrs: Mapping[str, ArrayLike] | None = None,
    ) -> None:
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
        cls,
        *,
        lon: ArrayLike,
        lat: ArrayLike,
        height: ArrayLike | None = None,
        epochs: ArrayLike,
        values: ArrayLike,
        components: Sequence[str],
        crs: CRSLike,
        errors: ArrayLike | None = None,
        site_attrs: Mapping[str, ArrayLike] | None = None,
    ) -> "PointCollection":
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
            coords=coords,
            epochs=epochs,
            values=values,
            components=components,
            crs=crs,
            errors=errors,
            site_attrs=site_attrs,
        )

    @classmethod
    def from_xy(
        cls,
        *,
        x: ArrayLike,
        y: ArrayLike,
        height: ArrayLike | None = None,
        epochs: ArrayLike,
        values: ArrayLike,
        components: Sequence[str],
        crs: CRSLike,
        errors: ArrayLike | None = None,
        site_attrs: Mapping[str, ArrayLike] | None = None,
    ) -> "PointCollection":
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
            coords=coords,
            epochs=epochs,
            values=values,
            components=components,
            crs=crs,
            errors=errors,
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
            z = np.full(len(x), np.nan)  # unknown height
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
                    f"site attribute names must be non-empty strings, " f"got {name!r}"
                )
            arr = np.asarray(arr)
            if name == NAME_KEY:
                arr = PointCollection._as_names_(arr)
            out[name] = arr
        return out

    @staticmethod
    def _merge_attrs_(recorded: dict, extra, n: int) -> dict:
        """Recorded site attributes plus the caller's, checked for length and
        for collisions with the names this operation sets itself."""
        if not extra:
            return recorded
        extra = dict(extra)
        clash = sorted(set(extra) & set(recorded))
        if clash:
            raise ValueError(
                f"site_attrs may not override what this operation records: "
                f"{', '.join(clash)}"
            )
        for key, arr in extra.items():
            arr = np.asarray(arr)
            if arr.shape[:1] != (n,):
                raise ValueError(
                    f"site_attrs['{key}'] must have one value per station, "
                    f"expected {n}, got {arr.shape[0] if arr.ndim else 'a scalar'}"
                )
        return {**recorded, **extra}

    @staticmethod
    def _merge_scalars_(recorded: dict, extra) -> dict:
        """As `_merge_attrs_`, for the one-site case: each value is a single
        scalar, since a PointSeries has one site and so one of each."""
        if not extra:
            return recorded
        extra = dict(extra)
        clash = sorted(set(extra) & set(recorded))
        if clash:
            raise ValueError(
                f"site_attrs may not override what this operation records: "
                f"{', '.join(clash)}"
            )
        out = {}
        for key, value in extra.items():
            arr = np.asarray(value)
            if arr.size != 1:
                raise ValueError(
                    f"site_attrs['{key}'] must be one value, because scalar "
                    f"x and y sample one site; got {arr.size}"
                )
            if key == NAME_KEY:
                arr = PointCollection._as_names_(arr.reshape(1))
            out[key] = arr.reshape(())[()] if arr.ndim else arr[()]
        return {**recorded, **out}

    @staticmethod
    def _as_names_(arr) -> np.ndarray:
        """Site names, as a fixed-width unicode array of NAME_WIDTH.

        Validated rather than coerced: a name too long would be truncated
        without complaint by numpy, and two sites with one name would make
        `site_index` ambiguous. Both are far likelier to be a mistake than
        an intention.
        """
        if arr.dtype.kind not in ("U", "S"):
            raise TypeError(
                f"site attribute '{NAME_KEY}' must hold strings, got dtype "
                f"{arr.dtype}"
            )
        flat = [str(v) for v in np.asarray(arr).ravel().tolist()]
        long = sorted({v for v in flat if len(v) > NAME_WIDTH})
        if long:
            raise ValueError(
                f"site names must be at most {NAME_WIDTH} characters, got "
                f"{', '.join(repr(v) for v in long)}. Nine is the IGS site "
                f"code width (ARSA00AUT)"
            )
        empty = sum(1 for v in flat if not v.strip())
        if empty:
            raise ValueError(f"{empty} site name(s) are empty")
        duplicates = sorted({v for v in flat if flat.count(v) > 1})
        if duplicates:
            raise ValueError(
                f"site names must be unique, got duplicate "
                f"{', '.join(repr(v) for v in duplicates)}"
            )
        return np.asarray(arr, dtype=f"<U{NAME_WIDTH}")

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
                f"coords must have shape (N, 2) or (N, 3), " f"got {self._coords.shape}"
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
            raise ValueError(f"component labels must be unique, got {self._components}")

        for name, arr in self._site_attrs.items():
            if arr.shape != (len(self._coords),):
                raise ValueError(
                    f"site attribute {name!r} has shape {arr.shape}, "
                    f"expected ({len(self._coords)},): one value per site"
                )

    ## Arrays (read-only attributes)
    @property
    def coords(self) -> np.ndarray:
        """Positions, (N, 3), as a read-only view.

        A site's position is its identity: moving one in place would silently
        invalidate every distance, grid and profile already derived from it,
        and `lon += offset` on a view would move the whole collection without
        saying so. To change positions, build a new collection.

        `values` and `errors` stay editable in place, because correcting a
        measurement is an ordinary thing to want to do and does not change
        what the sites are.
        """
        return self._readonly_(self._coords)

    @staticmethod
    def _readonly_(arr: np.ndarray) -> np.ndarray:
        """A view that cannot be written through, leaving the base alone.

        Freezing the stored array itself would freeze the caller's array too,
        since the constructor does not always copy what it is given.
        """
        view = arr.view()
        view.flags.writeable = False
        return view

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
    def components(self) -> tuple[str, ...]:
        return self._components

    @property
    def crs(self) -> CRSLike:
        return self._crs

    @property
    def site_attrs(self) -> Mapping[str, np.ndarray]:
        """Per-site attributes: a read-only mapping of name -> (N,) array.

        You cannot add or remove names (`pc.site_attrs["new"] = ...` fails),
        but you can edit an array's contents in place.
        """
        return MappingProxyType(self._site_attrs)

    ## Components, by name
    ## Coordinate accessors
    @property
    def x(self) -> np.ndarray:
        """Easting or longitude, (N,). A read-only view, as `coords` is."""
        return self._readonly_(self._coords[:, 0])

    @property
    def y(self) -> np.ndarray:
        """Northing or latitude, (N,). A read-only view, as `coords` is."""
        return self._readonly_(self._coords[:, 1])

    @property
    def z(self) -> np.ndarray:
        """Height, (N,), NaN where unknown. A read-only view."""
        return self._readonly_(self._coords[:, 2])

    @property
    def crs_kind(self) -> str:
        """'geographic', 'projected' or 'undefined'.

        What `x` and `y` actually mean, so code that only makes sense for one
        of them can say so explicitly:

            if pc.crs_kind != "geographic":
                raise ValueError("this plot assumes lon/lat")

        There is deliberately no `lon`/`lat` pair. They would be `x` and `y`
        with a check, and such a check is opt-in -- anyone who would misread
        an easting as a longitude reaches for `x` anyway. Asking the CRS is
        the honest version of the same question, and it works for projected
        coordinates too, which a `lon`/`lat` pair never would.
        """
        return self._crs_kind_(self._crs)

    def epoch_index(self, epoch: EpochLike) -> int:
        """Position of an epoch on the time axis. Errors if it is absent.

        The companion to `component_index`, so a single slice reads as
        `pc.values[:, pc.epoch_index("2020-06-01"), pc.component_index("LOS")]`.
        Nothing is interpolated: an epoch you do not have is an error, not the
        nearest one you do.
        """
        wanted = np.datetime64(epoch, "D")
        i = int(np.searchsorted(self._epochs, wanted))
        if i >= self.n_epochs or self._epochs[i] != wanted:
            span = (
                f"{self._epochs[0]} .. {self._epochs[-1]}"
                if self.n_epochs
                else "no epochs"
            )
            raise ValueError(
                f"epoch {wanted} is not in this collection, which holds "
                f"{self.n_epochs} epochs over {span}. The nearest is "
                f"{self._epochs[min(i, self.n_epochs - 1)]}"
                if self.n_epochs
                else f"epoch {wanted} is not in this collection, which has none"
            )
        return i

    def component_index(self, name: str) -> int:
        """Position of a component on the last axis. Errors if it is absent."""
        if name not in self._components:
            raise ValueError(
                f"component '{name}' not present. "
                f"Use one of {', '.join(self._components)}"
            )
        return self._components.index(name)

    def site_index(self, name: str) -> int:
        """Position of a named site on the first axis. Errors if it is absent.

        Names come from `site_attrs['name']`, which `sample_at` and
        `sample_along` will set for you.
        """
        names = self._site_attrs.get(NAME_KEY)
        if names is None:
            raise ValueError(
                f"this collection has no site names. Pass "
                f"site_attrs={{'{NAME_KEY}': [...]}} to sample_at, "
                f"sample_along or the constructor"
            )
        where = np.flatnonzero(names == name)
        if where.size == 0:
            shown = ", ".join(str(v) for v in names[:8])
            more = ", ..." if len(names) > 8 else ""
            raise ValueError(f"site '{name}' not present. Use one of {shown}{more}")
        return int(where[0])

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

    def get_error(self, name: str, view: bool = False) -> np.ndarray:
        """Retrieve one component's uncertainty as an (N, T) array.

        The counterpart to `get_component`, with the same signature: a copy
        unless `view=True`. Raises when the collection has no errors, rather
        than returning None for the caller to trip over.
        """
        if self._errors is None:
            raise ValueError(
                "this collection has no errors. They are set by the "
                "constructor, or produced by a reduction such as "
                "reduce_sites, sample_at or sample_along"
            )
        arr = self._errors[:, :, self.component_index(name)]
        return arr if view else arr.copy()

    ## One epoch's worth
    def get_field(
        self,
        *,
        component: str,
        epoch: EpochLike,
        view: bool = False,
    ) -> np.ndarray:
        """One component at one epoch, as an (N,) array: a spatial field.

        Both selectors are keyword-only and required, so they cannot be
        transposed. The long form says the same thing --

            pc.values[:, pc.epoch_index(epoch), pc.component_index(name)]

        -- but reading it takes a moment and writing it invites a bare
        integer, which is where mistakes come from.

        This is the shape `to_grid` consumes and the shape a scatter plot
        colours by, so it is usually what you want at a call site:

            pc.to_grid(pc.get_field(component="LOS", epoch="2022-11-22"),
                       cell_size=0.005)

        `epoch` is a date, never a position: `epoch=2` would otherwise be
        ambiguous between the third epoch and a year. Use `epoch_index` when
        you already have the position.

        A copy unless `view=True`. For every epoch of one component use
        `get_component`, which is not a field and does not pretend to be.
        """
        arr = self._values[:, self.epoch_index(epoch), self.component_index(component)]
        return arr if view else arr.copy()

    def get_error_field(
        self,
        *,
        component: str,
        epoch: EpochLike,
        view: bool = False,
    ) -> np.ndarray:
        """One component's uncertainty at one epoch, as an (N,) array.

        The counterpart to `get_field`, as `get_error` is to
        `get_component`. Raises when the collection has no errors.
        """
        if self._errors is None:
            raise ValueError(
                "this collection has no errors. They are set by the "
                "constructor, or produced by a reduction such as "
                "reduce_sites, sample_at or sample_along"
            )
        arr = self._errors[:, self.epoch_index(epoch), self.component_index(component)]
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
    @overload
    def __getitem__(self, key: int | np.integer) -> "PointSeries": ...

    @overload
    def __getitem__(
        self, key: slice | Sequence[int] | Sequence[bool] | np.ndarray
    ) -> "PointCollection": ...

    def __getitem__(self, key) -> "PointSeries | PointCollection":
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
                "or components, use pc.values[...]"
            )

        if isinstance(key, (int, np.integer)) and not isinstance(key, (bool, np.bool_)):
            from .series import PointSeries  # here, not at the top:

            i = int(key)  # series imports collection
            if not -self.n_sites <= i < self.n_sites:
                raise IndexError(f"site {i} is out of range for {self.n_sites} sites")
            return PointSeries(
                coords=self._coords[i].copy(),
                epochs=self._epochs,
                values=self._values[i].copy(),
                errors=None if self._errors is None else self._errors[i].copy(),
                components=self._components,
                crs=self._crs,
                attrs={k: v[i] for k, v in self._site_attrs.items()},
            )

        if isinstance(key, slice):
            idx = np.arange(self.n_sites)[key]
        else:
            idx = np.asarray(key)
            if idx.size == 0:  # [] is float64 to NumPy
                idx = idx.astype(np.intp)
            if idx.dtype == bool:
                if idx.shape != (self.n_sites,):
                    raise IndexError(
                        f"a boolean mask must have shape ({self.n_sites},), "
                        f"got {idx.shape}"
                    )
            elif not np.issubdtype(idx.dtype, np.integer):
                raise TypeError(
                    f"index with an int, slice, integer array or boolean "
                    f"mask, got dtype {idx.dtype}"
                )
            elif idx.ndim != 1:
                raise IndexError("an index array must be 1D")

        # Fancy indexing with an array always copies
        return PointCollection(
            coords=self._coords[idx],
            epochs=self._epochs,
            values=self._values[idx],
            errors=None if self._errors is None else self._errors[idx],
            components=self._components,
            crs=self._crs,
            site_attrs={k: v[idx] for k, v in self._site_attrs.items()},
        )

    def __iter__(self) -> Iterator["PointSeries"]:
        """Iterate over the sites, each as a `PointSeries`, in row order.

            for station in stations:
                ax.scatter(station.epochs, station.get_component("LOS"),
                           label=station.name)

        Each one is a copy, as `pc[i]` is, and carries that row's
        `site_attrs` as its scalar `attrs` -- so a named collection yields
        named series.

        Iterating worked before this existed, because Python falls back to
        calling `__getitem__` with 0, 1, 2 ... until `IndexError`. This says
        so explicitly rather than leaving it to be discovered, and it is the
        natural way to walk a handful of stations.

        No `__len__` to go with it: that would make an empty collection
        falsy, so `if pc:` would quietly mean `if pc.n_sites:`. Ask
        `n_sites` for the count.
        """
        for i in range(self._values.shape[0]):
            yield self[i]

    def select_epochs(
        self,
        *,
        start: EpochLike | None = None,
        stop: EpochLike | None = None,
        every: int | None = None,
    ) -> "PointCollection":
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
            if (
                isinstance(every, (bool, np.bool_))
                or not isinstance(every, (int, np.integer))
                or every < 1
            ):
                raise ValueError(f"every must be an integer >= 1, got {every!r}")
            idx = idx[::every]
        if idx.size == 0:
            raise ValueError(
                f"no epochs between start={start!r} and stop={stop!r}. "
                f"This collection spans {self._epochs[0]} to {self._epochs[-1]}"
                if self.n_epochs
                else "this collection has no epochs"
            )

        return PointCollection(
            coords=self._coords.copy(),
            epochs=self._epochs[idx],
            values=self._values[:, idx],  # an index array: a copy
            errors=None if self._errors is None else self._errors[:, idx],
            components=self._components,
            crs=self._crs,
            site_attrs={k: v.copy() for k, v in self._site_attrs.items()},
        )

    ## Reduction across sites
    # Scales a median absolute deviation to estimate the same thing as a
    # standard deviation, for normally distributed data.
    MAD_TO_SIGMA = 1.4826

    def reduce_sites(
        self,
        *,
        estimator: Estimator = "mean",
        error: ErrorKind | None = "empirical",
        min_sites: int = 1,
    ) -> "PointSeries":
        """Collapse every site into one PointSeries: a value and its uncertainty.

        Parameters
        ----------
        estimator : {'mean', 'median'}
            The statistic for `values`. 'median' resists the handful of sites
            that an unwrapping error has sent somewhere else.
        error : {'empirical', 'robust'} or None
            Where the uncertainty comes from. 'empirical' measures how much
            the sites disagree and divides by the root of the contributing
            count. 'robust' does the same from a median absolute deviation,
            which is the companion for estimator='median'. None leaves `errors`
            unset.

            Whichever is chosen, `errors` holds one thing: the uncertainty of
            the value beside it. The spread of the sites themselves is a
            different quantity, and it goes to
            `epoch_attrs['site_spread']` where it cannot be mistaken for one.
        min_sites : int
            Epochs with fewer than this many contributing sites get NaN for
            the value. The uncertainty needs at least two sites whatever this
            says, because a spread across one site is unknown, not zero.

        Returns
        -------
        PointSeries
            `coords` is the centroid of the sites, a position where no
            scatterer exists: this is a derived series, not a measurement,
            and `attrs` records `n_sites`, `estimator` and `error` to say so.
            `epoch_attrs` carries `n_contributing` and `site_spread`.

        Notes
        -----
        Errors are combined as though the sites were independent, which is
        the only assumption the data alone supports. Correlated noise is
        always positive in geophysical data, so this is optimistic rather
        than pessimistic. The atmospheric delay in particular is smooth over
        kilometres, so every site in a tight cluster shares it and the sites'
        disagreement says nothing about it.
        """
        from .series import PointSeries  # series imports collection

        self._check_collapse_args_(estimator, error, min_sites)
        if self.n_sites == 0:
            raise ValueError("this collection has no sites to reduce")

        centre, spread, errors, counts = self._collapse_(
            self._values, estimator, error, min_sites
        )

        coords = self._nan_stat_("mean", self._coords[:, None, :])[0]

        return PointSeries(
            coords=coords,
            epochs=self._epochs,
            values=centre,
            errors=errors,
            components=self._components,
            crs=self._crs,
            attrs={
                "n_sites": self.n_sites,
                "estimator": estimator,
                "error": "none" if error is None else error,
                "error_model": "independent",
            },
            epoch_attrs={"n_contributing": counts, "site_spread": spread},
        )

    def _collapse_(self, values, estimator, error, min_sites):
        """Collapse a (n, T, K) block of sites to (T, K), with its spread.

        Returns the centre, the sites' spread, the uncertainty of the centre
        and the contributing count per epoch. Shared by `reduce_sites` and
        `sample_at` so the statistics cannot drift apart.
        """
        if len(values) == 0:  # a sample that found nothing
            shape = (self.n_epochs, self.n_components)
            nan = np.full(shape, np.nan)
            return nan, nan.copy(), nan.copy(), np.zeros(self.n_epochs, np.int64)

        # Sites valid in every component, so the count means one thing
        counts = np.isfinite(values).all(axis=2).sum(axis=0)  # (T,)
        root_n = np.sqrt(np.maximum(counts, 1))[:, None]
        enough_value = counts >= min_sites
        enough_error = counts >= 2

        centre = self._nan_stat_(estimator, values)
        centre[~enough_value] = np.nan

        # The spread of the sites: descriptive, never an uncertainty
        spread = self._nan_stat_("std", values)
        spread[~enough_error] = np.nan

        errors = None
        if error is not None:
            if error == "robust":
                deviation = np.abs(values - self._nan_stat_("median", values))
                sigma = self.MAD_TO_SIGMA * self._nan_stat_("median", deviation)
            else:
                sigma = spread
            errors = sigma / root_n
            errors[~enough_error] = np.nan

        return centre, spread, errors, counts

    @staticmethod
    def _check_collapse_args_(estimator, error, min_sites):
        """Shared argument checks for the two collapsing operations."""
        if estimator not in ("mean", "median"):
            raise ValueError(f"estimator must be 'mean' or 'median', got {estimator!r}")
        if error is not None and error not in ("empirical", "robust"):
            raise ValueError(
                f"error must be 'empirical', 'robust' or None, got {error!r}"
            )
        if (
            isinstance(min_sites, (bool, np.bool_))
            or not isinstance(min_sites, (int, np.integer))
            or min_sites < 1
        ):
            raise ValueError(f"min_sites must be an integer >= 1, got {min_sites!r}")

    def sample_along(
        self,
        *,
        vertices: ArrayLike,
        spacing_m: float,
        swath_width_m: float,
        bin_width_m: float | None = None,
        estimator: Estimator = "mean",
        error: ErrorKind | None = "empirical",
        min_sites: int = 1,
        units: SpatialUnits | None = None,
        site_attrs: Mapping[str, ArrayLike] | None = None,
    ) -> "PointCollection":
        """Sample along a line or polyline: a profile of stations.

        The same operation as `sample_at`, with a different neighbourhood.
        Each station sits on the line and gathers the sites inside a
        rectangle aligned with it -- `bin_width_m` along the line,
        `swath_width_m` across it -- rather than inside a circle.

        Parameters
        ----------
        vertices : (V, 2) array-like
            Two or more corners, in this collection's coordinate units
            (degrees for a geographic CRS). Two makes a straight profile;
            more makes a polyline that bends at each interior vertex.
        spacing_m : float
            Distance between station centres along the line, in metres,
            measured along the polyline rather than in a straight line.
        swath_width_m : float
            Full width of the swath. Sites further than half of this from
            the line are ignored.
        bin_width_m : float | None
            Extent of each station's neighbourhood along the line. Defaults
            to `spacing_m`, which makes the stations abut. Wider makes them
            overlap, which smooths the profile but leaves neighbouring
            stations correlated. Narrower leaves gaps along the line, which
            warns, since sites in the gaps contribute to nothing.
        estimator, error, min_sites, units
            As in `sample_at`.

        Returns
        -------
        PointCollection
            One site per station, positioned *on the line* at its own
            along-track distance, so the stations follow the polyline and the
            distances between them are exactly `spacing_m`. Height is NaN.

            `site_attrs` carries `distance_m` along the line, `n_sites`, and
            the two widths. Because the stations share one epoch axis, the
            thing you want to look at -- value against distance against time
            -- is `values[:, :, k]`, with `site_attrs['distance_m']` on one
            axis and `epochs` on the other.

            A station that found no sites survives, with its position,
            distance and a count of zero, so gaps along the profile stay
            where they belong.

        Notes
        -----
        Every site is projected onto its *nearest* point on the polyline,
        and its along-track distance is that point's arc length from the
        first vertex. Sampling each segment separately and concatenating the
        results, which is the obvious way to extend a straight profile, gets
        the bends wrong: a site near an interior vertex falls inside the
        swath of both segments and is counted twice on the inside of a bend,
        while the outside of the bend leaves a wedge that neither segment
        claims. Projecting onto the nearest segment gives every site exactly
        one place on the line.

        Projection happens in a local Cartesian frame centred on the first
        vertex, the same approximation `distances_to` uses. Over profile
        lengths of tens to a few hundred kilometres that costs a fraction of
        a percent; it is not a map projection and should not be used to draw
        a profile across a continent.

        Stations start at the first vertex and step by `spacing_m`, so their
        distances are exactly 0, spacing, 2 x spacing and so on, and the
        first sits on the start of the line as asked. That means the end
        stations' neighbourhoods hang half off the line and gather roughly
        half as many sites as the rest, which shows up in `n_sites` and in a
        larger error rather than being hidden.
        """
        import warnings

        self._check_collapse_args_(estimator, error, min_sites)
        for name, value in (
            ("spacing_m", spacing_m),
            ("swath_width_m", swath_width_m),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite, got {value!r}")
        bin_width_m = spacing_m if bin_width_m is None else bin_width_m
        if not np.isfinite(bin_width_m) or bin_width_m <= 0:
            raise ValueError(
                f"bin_width_m must be positive and finite, got {bin_width_m!r}"
            )
        if bin_width_m < spacing_m:
            warnings.warn(
                f"bin_width_m ({bin_width_m:g}) is narrower than spacing_m "
                f"({spacing_m:g}), so sites in the gaps between stations "
                f"contribute to nothing",
                stacklevel=2,
            )

        verts = np.asarray(vertices, dtype=np.float64)
        if verts.ndim != 2 or verts.shape[1] != 2 or len(verts) < 2:
            raise ValueError(
                f"vertices must be a (V, 2) array of at least two corners, "
                f"got shape {verts.shape}"
            )

        # Work in metres from the first vertex. Taking the other vertices
        # through the same frame keeps them consistent with the site offsets,
        # whatever the CRS.
        x0, y0 = float(verts[0, 0]), float(verts[0, 1])
        site_dx, site_dy = self._metric_offsets_(x0, y0, units)
        per_x, per_y = self._coordinate_scales_(y0, units)
        node = np.column_stack([(verts[:, 0] - x0) * per_x, (verts[:, 1] - y0) * per_y])

        seg = np.diff(node, axis=0)  # (S, 2)
        seg_len = np.hypot(seg[:, 0], seg[:, 1])  # (S,)
        if not (seg_len > 0).all():
            raise ValueError(
                "consecutive vertices must differ; the polyline has a "
                "zero-length segment"
            )
        cumulative = np.concatenate([[0.0], np.cumsum(seg_len)])
        length = float(cumulative[-1])

        # Project every site onto each segment, then keep the nearest: one
        # place on the line per site, so bends neither double-count nor drop.
        site = np.column_stack([site_dx, site_dy])
        along = np.empty((len(seg), self.n_sites))
        across = np.empty_like(along)
        for i in range(len(seg)):
            rel = site - node[i]
            t = np.clip((rel @ seg[i]) / seg_len[i] ** 2, 0.0, 1.0)
            closest = node[i] + t[:, None] * seg[i]
            across[i] = np.hypot(*(site - closest).T)
            along[i] = cumulative[i] + t * seg_len[i]
        with np.errstate(invalid="ignore"):
            nearest_seg = np.nanargmin(
                np.where(np.isfinite(across), across, np.inf), axis=0
            )
        rows = np.arange(self.n_sites)
        site_along = along[nearest_seg, rows]
        site_across = across[nearest_seg, rows]
        in_swath = (
            np.isfinite(site_along)
            & np.isfinite(site_across)
            & (site_across <= swath_width_m / 2.0)
        )

        n_stations = int(np.floor(length / spacing_m)) + 1
        distance = np.arange(n_stations, dtype=np.float64) * spacing_m

        half = bin_width_m / 2.0
        centres, errors, n_sites = [], [], []
        for d in distance:
            picked = in_swath & (site_along >= d - half) & (site_along < d + half)
            c, _, e, _ = self._collapse_(
                self._values[picked], estimator, error, min_sites
            )
            centres.append(c)
            errors.append(e)
            n_sites.append(int(picked.sum()))

        # Station positions, back in the collection's own coordinates, so
        # they lie on the polyline rather than at the centroid of their sites
        place = np.searchsorted(cumulative, distance, side="right") - 1
        place = np.clip(place, 0, len(seg) - 1)
        frac = (distance - cumulative[place]) / seg_len[place]
        here = node[place] + frac[:, None] * seg[place]
        coords = np.column_stack(
            [
                x0 + here[:, 0] / per_x,
                y0 + here[:, 1] / per_y,
                np.full(n_stations, np.nan),
            ]
        )

        return PointCollection(
            coords=coords,
            epochs=self._epochs,
            values=np.array(centres),
            errors=None if error is None else np.array(errors),
            components=self._components,
            crs=self._crs,
            site_attrs=self._merge_attrs_(
                {
                    "distance_m": distance,
                    "n_sites": np.array(n_sites, dtype=np.int64),
                    "bin_width_m": np.full(n_stations, float(bin_width_m)),
                    "swath_width_m": np.full(n_stations, float(swath_width_m)),
                },
                site_attrs,
                n_stations,
            ),
        )

    def _coordinate_scales_(self, lat, units=None):
        """Metres per unit of x and of y, near `lat`: the inverse of what
        turns a coordinate difference into a distance."""
        if self._coord_units_(units) == "degrees":
            return self._degree_scales_(lat)
        scale = self._linear_units_()
        return scale, scale

    ## Fitting
    def fit_trajectory(
        self,
        *,
        model,
        reference_epoch=None,
        min_epochs: int | None = None,
    ):
        """Fit a trajectory model to every site.

        Parameters
        ----------
        model : TrajectoryModel
            The shape to fit. It owns the parameter names, so the fit can be
            asked for 'velocity' rather than for a column number.
        reference_epoch : str | np.datetime64 | datetime.date | None
            Where time is measured from, so `offset` is the value there and
            `velocity` is per year from there. Defaults to the first epoch.
            Worth choosing deliberately: the offset and its error both refer
            to this date, and a reference outside the data extrapolates.
        min_epochs : int | None
            Fewest finite samples a site needs before it is fitted at all.
            Defaults to one more than the number of parameters, which is the
            fewest that leaves a degree of freedom.

        Returns
        -------
        Trajectory
            Parameters and their full covariance for every site. A site with
            too few epochs, or whose normal equations are singular, comes back
            NaN rather than raising: one bad site should not sink the scene.

        Notes
        -----
        Weighted by `errors` where this collection has them, unweighted
        otherwise, with the same convention as `fit_ramp`: with uncertainties
        the covariance is theirs, inflated by the reduced chi-squared where
        that exceeds one; without them the residuals set the scale and
        `chi2_reduced` is NaN, there being nothing to compare against.

        Every site is fitted from whichever of its epochs are finite, so gaps
        need no filling and no site is dropped for having them. A site's
        parameters are solved from its own normal equations, accumulated for
        all sites in one pass -- which is why a scene of gappy sites costs
        about what a gap-free one does.
        """
        from .trajectories import _fit_trajectory_

        return _fit_trajectory_(
            collection=self,
            model=model,
            reference_epoch=reference_epoch,
            min_epochs=min_epochs,
        )

    ## Gridding
    def to_grid(
        self,
        field: ArrayLike,
        *,
        cell_size: float | tuple[float, float],
        bounds: tuple[float, float, float, float] | None = None,
        estimator: Estimator = "mean",
        error: ErrorKind | None = "empirical",
        min_sites: int = 1,
    ) -> "Grid":
        """Bin a per-site scalar onto a regular grid.

        Takes any value that has one number per site, so one call covers an
        epoch slice (`pc.values[:, t, k]`), a site attribute, or a quantity
        fitted per site later on. The epoch axis never enters, which is what
        keeps this cheap: gridding 197 epochs is 197 of these, by choice,
        rather than by accident.

        Parameters
        ----------
        field : array-like, (N,)
            One value per site. NaN sites are skipped, not counted.
        cell_size : float or (float, float)
            Cell size in the collection's **own coordinate units** -- degrees
            for a geographic CRS, not metres. One value makes square cells,
            a pair makes (dx, dy). This follows the raster convention, so the
            geotransform drops straight into GDAL, but it does mean a cell is
            not square on the ground in a geographic CRS.
        bounds : (xmin, ymin, xmax, ymax) | None
            Area to grid. Defaults to the collection's own bounds, expanded
            outward to whole cells.
        estimator : {'mean', 'median'}
            The statistic for each cell.
        error : {'empirical', 'robust'} or None
            Uncertainty of each cell's value, as in `reduce_sites`. NaN for
            cells with fewer than two sites.
        min_sites : int
            Cells with fewer than this many sites are left NaN.

        Returns
        -------
        Grid
            A named tuple of values, errors, counts, geotransform, crs and
            bounds. Nothing is interpolated: an empty cell is NaN and its
            count is zero, so it cannot be read as a measured value.
        """
        from .grid import Grid, _cell_statistic_

        self._check_collapse_args_(estimator, error, min_sites)

        field = np.asarray(field, dtype=np.float64)
        if field.shape != (self.n_sites,):
            raise ValueError(
                f"field must have one value per site, shape "
                f"({self.n_sites},), got {field.shape}. For one epoch pass "
                f"pc.values[:, t, k]"
            )

        cells = np.atleast_1d(np.asarray(cell_size, dtype=np.float64))
        if cells.size == 1:
            dx = dy = float(cells[0])
        elif cells.size == 2:
            dx, dy = float(cells[0]), float(cells[1])
        else:
            raise ValueError(
                f"cell_size must be one value or (dx, dy), got {cell_size!r}"
            )
        if not np.isfinite([dx, dy]).all() or dx <= 0 or dy <= 0:
            raise ValueError(
                f"cell_size must be positive and finite, got {cell_size!r}"
            )

        x, y = self._coords[:, 0], self._coords[:, 1]
        usable = np.isfinite(x) & np.isfinite(y) & np.isfinite(field)

        if bounds is None:
            if not usable.any():
                raise ValueError(
                    "no site has both a position and a value, so there is "
                    "nothing to grid"
                )
            x_min = np.floor(x[usable].min() / dx) * dx
            y_min = np.floor(y[usable].min() / dy) * dy
            x_max = np.ceil(x[usable].max() / dx) * dx
            y_max = np.ceil(y[usable].max() / dy) * dy
        else:
            given = tuple(float(v) for v in bounds)
            if len(given) != 4:
                raise ValueError(
                    f"bounds must be (xmin, ymin, xmax, ymax), got {bounds!r}"
                )
            x_min, y_min, x_max, y_max = given
            if x_max <= x_min or y_max <= y_min:
                raise ValueError(f"bounds is empty or inverted: {given!r}")

        nx = max(int(np.ceil((x_max - x_min) / dx)), 1)
        ny = max(int(np.ceil((y_max - y_min) / dy)), 1)
        x_max, y_max = x_min + nx * dx, y_min + ny * dy

        # Which sites the grid covers. The far edges are closed, as the last
        # bin of a histogram is: the bounds was derived to cover the data, so
        # a site sitting exactly on x_max or y_min belongs to the last cell
        # rather than falling out of the grid.
        inside = usable & (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)

        # Column from the west edge, row from the NORTH edge: raster order
        col = np.clip(np.floor((x[inside] - x_min) / dx), 0, nx - 1)
        row = np.clip(np.floor((y_max - y[inside]) / dy), 0, ny - 1)

        flat = row.astype(np.int64) * nx + col.astype(np.int64)
        value, errors, counts = _cell_statistic_(
            flat, field[inside], nx * ny, estimator, error
        )

        value = value.reshape(ny, nx)
        counts = counts.reshape(ny, nx).astype(np.int64)
        value[counts < min_sites] = np.nan
        if errors is not None:
            errors = errors.reshape(ny, nx)
            errors[counts < min_sites] = np.nan

        return Grid(
            values=value,
            errors=errors,
            counts=counts,
            transform=(x_min, dx, 0.0, y_max, 0.0, -dy),
            crs=self._crs,
            bounds=(x_min, y_min, x_max, y_max),
        )

    ## Sampling
    def sample_at(
        self,
        *,
        x: ArrayLike,
        y: ArrayLike,
        radius_m: ArrayLike,
        estimator: Estimator = "mean",
        error: ErrorKind | None = "empirical",
        min_sites: int = 1,
        units: SpatialUnits | None = None,
        site_attrs: Mapping[str, ArrayLike] | None = None,
    ) -> "PointSeries | PointCollection":
        """Sample the field at given positions, averaging the sites nearby.

        Selecting the sites and collapsing them is one operation, not two,
        because the position and the radius are part of what the sample *is*
        and are lost if the two steps are split.

        Parameters
        ----------
        x, y : float or array-like
            Where to sample, in this collection's coordinates. Scalars give
            one sample, arrays give one per position.
        radius_m : float or array-like
            Sample radius in metres, as in `within`. A scalar applies to every
            position; an array lets the radius vary from sample to sample.
        estimator, error, min_sites
            As in `reduce_sites`.
        units : {'deg', 'm'} or None
            As in `distances_to`.

        Returns
        -------
        PointSeries if x and y are scalars, otherwise PointCollection
            The result sits at the position asked for, not at the centroid of
            the sites that contributed, so samples of different datasets at
            the same place line up exactly and samples along a profile stay on
            the line. Height is NaN: a sample position has no elevation.

            A sample that found no scatterers survives, with a position, a
            radius, a site count of zero and NaN values -- which is what keeps
            the gaps in a grid or a profile where they belong.

            The radius and the number of contributing sites ride along: in
            `attrs` for a single sample, in `site_attrs` ('sample_radius_m'
            and 'n_sites') for several, where later subsetting cuts them
            together with everything else.

        Notes
        -----
        Cost is one distance pass over every site per sample, so sampling a
        dense grid against a large collection is quadratic. Read a region
        first and sample within it.
        """
        from .series import PointSeries  # series imports collection

        self._check_collapse_args_(estimator, error, min_sites)

        single = np.isscalar(x) and np.isscalar(y)
        xs = np.atleast_1d(np.asarray(x, dtype=np.float64))
        ys = np.atleast_1d(np.asarray(y, dtype=np.float64))
        if xs.shape != ys.shape or xs.ndim != 1:
            raise ValueError(
                f"x and y must be scalars or matching 1D arrays, got shapes "
                f"{np.shape(x)} and {np.shape(y)}"
            )
        radii = np.atleast_1d(np.asarray(radius_m, dtype=np.float64))
        if radii.size == 1:
            radii = np.repeat(radii, len(xs))
        elif radii.shape != xs.shape:
            raise ValueError(
                f"radius_m must be one value or one per position, got "
                f"{radii.shape} for {xs.shape} positions"
            )
        for r in radii:
            self._check_radius_(float(r))

        centres, errors, n_sites, counts = [], [], [], []
        for xi, yi, ri in zip(xs, ys, radii):
            d = self.distances_to(x=xi, y=yi, units=units)
            picked = np.isfinite(d) & (d <= ri)
            c, _, e, k = self._collapse_(
                self._values[picked], estimator, error, min_sites
            )
            centres.append(c)
            errors.append(e)
            n_sites.append(int(picked.sum()))
            counts.append(k)

        values = np.array(centres)  # (M, T, K)
        errs = None if error is None else np.array(errors)
        # z is unknown: a sample position has no elevation of its own
        coords = np.column_stack([xs, ys, np.full(len(xs), np.nan)])

        if single:
            return PointSeries(
                coords=coords[0],
                epochs=self._epochs,
                values=values[0],
                errors=None if errs is None else errs[0],
                components=self._components,
                crs=self._crs,
                attrs=self._merge_scalars_(
                    {
                        "n_sites": n_sites[0],
                        "sample_radius_m": float(radii[0]),
                        "estimator": estimator,
                        "error": "none" if error is None else error,
                        "error_model": "independent",
                    },
                    site_attrs,
                ),
                epoch_attrs={"n_contributing": counts[0]},
            )

        return PointCollection(
            coords=coords,
            epochs=self._epochs,
            values=values,
            errors=errs,
            components=self._components,
            crs=self._crs,
            site_attrs=self._merge_attrs_(
                {
                    "sample_radius_m": radii,
                    "n_sites": np.array(n_sites, dtype=np.int64),
                },
                site_attrs,
                len(xs),
            ),
        )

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

    def at_epochs(self, epochs: ArrayLike) -> "PointCollection":
        """Restrict to exactly these epochs, in the order given.

        A restriction, not a resampling: every epoch asked for must already
        be present, and nothing is interpolated. This is what aligns two
        collections that were recorded on different cadences -- a daily GNSS
        series and a 12-day InSAR stack, say -- before they can be compared
        site by site and epoch by epoch:

            common = np.intersect1d(insar.epochs, gnss.epochs)
            insar, gnss = insar.at_epochs(common), gnss.at_epochs(common)

        Resampling one onto the other's dates would be temporal
        interpolation, which is a modelling decision and deliberately not
        something this class will do quietly.
        """
        wanted = np.asarray(epochs, dtype="datetime64[D]")
        if wanted.ndim != 1:
            raise ValueError(f"epochs must be 1D, got {wanted.ndim}D")
        if len(wanted) == 0:
            raise ValueError(
                "no epochs given; a collection without a time axis is almost "
                "always a mistake"
            )

        idx = np.searchsorted(self._epochs, wanted)
        idx = np.clip(idx, 0, max(self.n_epochs - 1, 0))
        missing = wanted[self._epochs[idx] != wanted] if self.n_epochs else wanted
        if len(missing):
            raise ValueError(
                f"{len(missing)} of {len(wanted)} epochs are not in this "
                f"collection, starting with {missing[0]}. Nothing is "
                f"interpolated: restrict to the epochs you have, e.g. "
                f"np.intersect1d(a.epochs, b.epochs)"
            )

        return PointCollection(
            coords=self._coords.copy(),
            epochs=self._epochs[idx],
            values=self._values[:, idx],
            errors=None if self._errors is None else self._errors[:, idx],
            components=self._components,
            crs=self._crs,
            site_attrs={k: v.copy() for k, v in self._site_attrs.items()},
        )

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
                    f"units must be 'deg' (degrees) or 'm' (linear), " f"got {units!r}"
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
        except Exception:  # a CRS that cannot answer is taken as metres
            return 1.0
        return scale if scale > 0 else 1.0

    def distances_to(
        self,
        *,
        x: float,
        y: float,
        units: SpatialUnits | None = None,
    ) -> np.ndarray:
        """Distance in metres from (x, y) to every site, shape (N,).

        Sites with a missing coordinate give NaN. For a geographic CRS the
        longitude difference is scaled by cos(latitude) at the query point,
        using the standard local approximation to WGS84: good to roughly a
        metre per degree, and wrong by about 0.1 % ten kilometres away from
        the query latitude. For a projected CRS the distance is euclidean in
        the CRS's own units, converted to metres.
        """
        dx, dy = self._metric_offsets_(x, y, units)
        return np.hypot(dx, dy)

    def _metric_offsets_(self, x, y, units=None):
        """Offsets of every site from (x, y), in metres: (dx, dy).

        East and north positive. This is the local Cartesian frame that both
        `distances_to` and the profile projection work in, kept in one place
        so the two cannot disagree. For a geographic CRS the scaling is the
        standard local approximation to WGS84 at the given latitude; for a
        projected CRS it is the CRS's own units converted to metres.
        """
        reading = self._coord_units_(units)
        dx = self._coords[:, 0] - x
        dy = self._coords[:, 1] - y

        if reading == "degrees":
            # The reference point must itself be a plausible lon/lat pair
            self._check_lonlat_ranges_(np.asarray(x), np.asarray(y))
            # Shortest way round the globe, so a point beside the
            # antimeridian is not measured the long way round
            dx = (dx + 180.0) % 360.0 - 180.0
            m_per_lon, m_per_lat = self._degree_scales_(y)
            dx, dy = dx * m_per_lon, dy * m_per_lat
        else:
            scale = self._linear_units_()
            dx, dy = dx * scale, dy * scale

        return dx, dy

    @staticmethod
    def _degree_scales_(lat):
        """Metres per degree of longitude and of latitude, near `lat`."""
        phi = np.radians(lat)
        m_per_lat = 111132.92 - 559.82 * np.cos(2 * phi) + 1.175 * np.cos(4 * phi)
        m_per_lon = 111412.84 * np.cos(phi) - 93.5 * np.cos(3 * phi)
        return m_per_lon, m_per_lat

    def within(
        self,
        *,
        x: float,
        y: float,
        radius_m: float,
        units: SpatialUnits | None = None,
    ) -> "PointCollection":
        """Every site within `radius_m` metres of (x, y), as a new collection.

        The radius is always in metres, whatever the coordinates are in, so
        it cannot be mistaken for degrees. An empty result is allowed: the
        point may simply sit in a gap. See `distances_to` for how distance is
        measured, and `__getitem__` for what the copy contains.
        """
        self._check_radius_(radius_m)
        d = self.distances_to(x=x, y=y, units=units)
        return self[np.isfinite(d) & (d <= radius_m)]

    def nearest(
        self,
        *,
        x: float,
        y: float,
        radius_m: float,
        units: SpatialUnits | None = None,
    ) -> "PointSeries":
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
                f"({x}, {y}): every site has a missing coordinate"
            )
        if d[i] > radius_m:
            raise ValueError(
                f"no site within {self._fmt_distance_(radius_m)} of "
                f"({x}, {y}); the nearest is {self._fmt_distance_(d[i])} away"
            )
        return self[i]

    @staticmethod
    def _check_radius_(radius_m):
        """A radius must be a positive, finite number of metres."""
        if isinstance(radius_m, (bool, np.bool_)) or not isinstance(
            radius_m, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"radius_m must be a number of metres, got {radius_m!r}")
        if not np.isfinite(radius_m) or radius_m <= 0:
            raise ValueError(f"radius_m must be positive and finite, got {radius_m!r}")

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
            if self.n_epochs > 0
            else "no epochs"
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
