# -*- coding: utf-8 -*-
"""PointSeries: one site and its timeseries.

Usually obtained as `pc[17]` from a PointCollection (always a copy), but it
can also be built directly with keyword arguments.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
import numpy as np

from .protocols import ArrayLike, CRSLike, EpochLike

from .collection import PointCollection


class PointSeries:
    """One site: a position, a time axis and (T, K) values.

    Attributes (read-only; the arrays can be edited in place)
    ---------------------------------------------------------
    coords : (3,) float64 (x, y, z), z NaN if unknown. x = lon/easting.
    epochs  : (T,) datetime64[D], strictly increasing
    values : (T, K) displacement
    errors : (T, K) | None
    components : tuple of K labels
    crs    : GeoProjection
    attrs  : read-only mapping name -> 0-d value (one value for the series)
    epoch_attrs : read-only mapping name -> (T,) or (T, K) array, aligned
                  with the epoch axis of `values`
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
        attrs: Mapping[str, object] | None = None,
        epoch_attrs: Mapping[str, ArrayLike] | None = None,
    ) -> None:
        # Arrays get their own names rather than rebinding the arguments: a
        # parameter that changes type halfway through a function is harder to
        # read and impossible for a type checker to follow.
        xyz = np.asarray(coords, dtype=np.float64)
        if xyz.shape == (2,):
            xyz = np.append(xyz, np.nan)
        if xyz.shape != (3,):
            raise ValueError(f"coords must have shape (2,) or (3,), got {xyz.shape}")

        vals = np.asarray(values)
        if vals.ndim == 1:  # (T,) means K = 1
            vals = vals[:, None]
        if vals.ndim != 2:
            raise ValueError(f"values must have shape (T,) or (T, K), got {vals.shape}")

        errs = None
        if errors is not None:
            errs = np.asarray(errors)
            if errs.ndim == 1:
                errs = errs[:, None]

        scalars = (
            {}
            if attrs is None
            else {k: np.asarray(v)[()] for k, v in dict(attrs).items()}
        )
        for name, value in scalars.items():
            if np.ndim(value) != 0:
                raise ValueError(
                    f"attribute {name!r} must be a single value per site, "
                    f"got shape {np.shape(value)}"
                )

        per_epoch = (
            {}
            if epoch_attrs is None
            else {k: np.asarray(v) for k, v in dict(epoch_attrs).items()}
        )
        n_epochs = len(np.asarray(epochs))
        n_comp = vals.shape[1]
        for name, arr in per_epoch.items():
            if not isinstance(name, str) or name.strip() == "":
                raise TypeError(
                    f"epoch attribute names must be non-empty strings, " f"got {name!r}"
                )
            if arr.shape not in ((n_epochs,), (n_epochs, n_comp)):
                raise ValueError(
                    f"epoch attribute {name!r} has shape {arr.shape}, "
                    f"expected ({n_epochs},) or ({n_epochs}, {n_comp}): it "
                    f"must align with the epoch axis of values"
                )

        # One set of rules for both classes: build a throwaway one-site
        # collection from views of the same arrays. It checks shapes, time
        # order, labels and (for a geographic crs) lon/lat ranges, and raises
        # the same errors. Nothing is copied.
        probe = PointCollection(
            coords=xyz[None, :],
            epochs=epochs,
            values=vals[None],
            errors=None if errs is None else errs[None],
            components=components,
            crs=crs,
        )

        self._coords = probe.coords[0]
        self._epochs = probe.epochs
        self._values = probe.values[0]
        self._errors = None if probe.errors is None else probe.errors[0]
        self._components = probe.components
        self._crs = probe.crs
        self._attrs = scalars
        self._epoch_attrs = per_epoch

    ## Read-only attributes
    @property
    def coords(self) -> np.ndarray:
        """Position, (3,), as a read-only view: a site's position is its
        identity. `values` and `errors` stay editable in place."""
        view = self._coords.view()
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
    def attrs(self) -> Mapping[str, np.ndarray]:
        """Read-only mapping name -> value for this site."""
        return MappingProxyType(self._attrs)

    @property
    def epoch_attrs(self) -> Mapping[str, np.ndarray]:
        """Read-only mapping name -> (T,) array, one value per epoch."""
        return MappingProxyType(self._epoch_attrs)

    ## Shape
    @property
    def n_epochs(self) -> int:
        return self._values.shape[0]

    @property
    def n_components(self) -> int:
        return self._values.shape[1]

    @property
    def shape(self) -> tuple[int, int]:
        return self._values.shape

    ## Coordinate accessors
    @property
    def x(self) -> float:
        """Easting or longitude."""
        return self._coords[0]

    @property
    def y(self) -> float:
        """Northing or latitude."""
        return self._coords[1]

    @property
    def z(self) -> float:
        """Height, NaN where unknown."""
        return self._coords[2]

    @property
    def crs_kind(self) -> str:
        """'geographic', 'projected' or 'undefined': what x and y mean."""
        from .collection import PointCollection

        return PointCollection._crs_kind_(self._crs)

    def epoch_index(self, epoch: EpochLike) -> int:
        """Position of an epoch on the time axis. Errors if it is absent."""
        wanted = np.datetime64(epoch, "D")
        i = int(np.searchsorted(self._epochs, wanted))
        if i >= self.n_epochs or self._epochs[i] != wanted:
            raise ValueError(
                f"epoch {wanted} is not in this series, which holds "
                f"{self.n_epochs} epochs over {self._epochs[0]} .. "
                f"{self._epochs[-1]}"
            )
        return i

    def component_index(self, name: str) -> int:
        """Position of a component on the last axis. Errors if it is absent.

        Same exception and wording as PointCollection's, so code that
        handles either class can catch one thing.
        """
        if name not in self._components:
            raise ValueError(
                f"component '{name}' not present. "
                f"Use one of {', '.join(self._components)}"
            )
        return self._components.index(name)

    def get_component(self, name: str, view: bool = False) -> np.ndarray:
        """One component as a (T,) array: a copy unless view=True."""
        arr = self._values[:, self.component_index(name)]
        return arr if view else arr.copy()

    def get_error(self, name: str, view: bool = False) -> np.ndarray:
        """One component's uncertainty as a (T,) array: a copy unless view.

        The counterpart to `get_component`. Raises when the series has no
        errors, rather than returning None for the caller to trip over.
        """
        if self._errors is None:
            raise ValueError(
                "this series has no errors. They are set by the constructor, "
                "or produced by a reduction such as reduce_sites"
            )
        arr = self._errors[:, self.component_index(name)]
        return arr if view else arr.copy()

    def __repr__(self):
        x, y, z = self._coords
        span = (
            f"{self._epochs[0]}..{self._epochs[-1]}" if self.n_epochs else "no epochs"
        )
        return (
            f"<PointSeries at ({x:.5g}, {y:.5g}, {z:.5g}), "
            f"{self.n_epochs} epochs x {self.n_components} comp "
            f"({', '.join(self._components)}), {span}, "
            f"{len(self._attrs)} attrs, "
            f"{len(self._epoch_attrs)} epoch attrs>"
        )


# end of file
