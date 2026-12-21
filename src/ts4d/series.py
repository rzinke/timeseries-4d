# -*- coding: utf-8 -*-
"""PointSeries: one site and its timeseries.

Usually obtained as `pc[17]` from a PointCollection (always a copy), but it
can also be built directly with keyword arguments.
"""

from types import MappingProxyType

import numpy as np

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
    epoch_attrs : read-only mapping name -> (T,) array (one value per epoch)
    """

    def __init__(self, *, coords, epochs, values, components, crs,
                 errors=None, attrs=None, epoch_attrs=None):
        coords = np.asarray(coords, dtype=np.float64)
        if coords.shape == (2,):
            coords = np.append(coords, np.nan)
        if coords.shape != (3,):
            raise ValueError(
                f"coords must have shape (2,) or (3,), got {coords.shape}")

        values = np.asarray(values)
        if values.ndim == 1:                        # (T,) means K = 1
            values = values[:, None]
        if values.ndim != 2:
            raise ValueError(
                f"values must have shape (T,) or (T, K), got {values.shape}")
        if errors is not None:
            errors = np.asarray(errors)
            if errors.ndim == 1:
                errors = errors[:, None]

        attrs = {} if attrs is None else {k: np.asarray(v)[()] for k, v in dict(attrs).items()}
        for name, v in attrs.items():
            if np.ndim(v) != 0:
                raise ValueError(
                    f"attribute {name!r} must be a single value per site, "
                    f"got shape {np.shape(v)}")

        epoch_attrs = ({} if epoch_attrs is None
                       else {k: np.asarray(v) for k, v in dict(epoch_attrs).items()})
        n_epochs = len(np.asarray(epochs))
        for name, arr in epoch_attrs.items():
            if not isinstance(name, str) or name.strip() == "":
                raise TypeError(
                    f"epoch attribute names must be non-empty strings, "
                    f"got {name!r}")
            if arr.shape != (n_epochs,):
                raise ValueError(
                    f"epoch attribute {name!r} has shape {arr.shape}, "
                    f"expected ({n_epochs},): one value per epoch")

        # One set of rules for both classes: build a throwaway one-site
        # collection from views of the same arrays. It checks shapes, time
        # order, labels and (for a geographic crs) lon/lat ranges, and raises
        # the same errors. Nothing is copied.
        probe = PointCollection(
            coords=coords[None, :], epochs=epochs, values=values[None],
            errors=None if errors is None else errors[None],
            components=components, crs=crs)

        self._coords = probe.coords[0]
        self._epochs = probe.epochs
        self._values = probe.values[0]
        self._errors = None if probe.errors is None else probe.errors[0]
        self._components = probe.components
        self._crs = probe.crs
        self._attrs = attrs
        self._epoch_attrs = epoch_attrs

    ## Read-only attributes
    @property
    def coords(self): return self._coords

    @property
    def epochs(self): return self._epochs

    @property
    def values(self): return self._values

    @property
    def errors(self): return self._errors

    @property
    def components(self): return self._components

    @property
    def crs(self): return self._crs

    @property
    def attrs(self):
        """Read-only mapping name -> value for this site."""
        return MappingProxyType(self._attrs)

    @property
    def epoch_attrs(self):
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
    def shape(self) -> tuple:
        return self._values.shape

    def component_index(self, name: str) -> int:
        if name not in self._components:
            raise KeyError(
                f"no component {name!r}; available: {self._components}")
        return self._components.index(name)

    def get_component(self, name: str, view: bool = False) -> np.ndarray:
        """One component as a (T,) array: a copy unless view=True."""
        arr = self._values[:, self.component_index(name)]
        return arr if view else arr.copy()

    def __repr__(self):
        x, y, z = self._coords
        span = (f"{self._epochs[0]}..{self._epochs[-1]}"
                if self.n_epochs else "no epochs")
        return (f"<PointSeries at ({x:.5g}, {y:.5g}, {z:.5g}), "
                f"{self.n_epochs} epochs x {self.n_components} comp "
                f"({', '.join(self._components)}), {span}, "
                f"{len(self._attrs)} attrs, "
                f"{len(self._epoch_attrs)} epoch attrs>")


# end of file
