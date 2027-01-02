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
    def name(self) -> str | None:
        """This site's name, or None if it has none.

        A string rather than an array: a series is one site, so its name is
        one value. `pc[i]` carries it over from the collection's
        `site_attrs['name']`, and `sample_at` sets it when asked.
        """
        from .collection import NAME_KEY

        value = self._attrs.get(NAME_KEY)
        return None if value is None else str(value)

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

    def fit_trajectory(self, *, model, reference_epoch=None, min_epochs=None):
        """Fit a trajectory model to this one series.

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
            Fewest finite samples this series needs before it is fitted at
            all. Defaults to one more than the number of parameters, which
            is the fewest that leaves a degree of freedom.

        Returns
        -------
        Trajectory
            Holding one site, so its parameters are read with a `[0]`:

                fit = ts.fit_trajectory(model=model)
                fit.get("velocity", component="LOS")[0]

            A one-site `Trajectory` rather than a type of its own, because a
            second result class would be one more thing to keep in step with
            the first for no gain but the index. Too few finite epochs, or
            singular normal equations, give NaN rather than raising.

            This series' `attrs` come along as one-element `site_attrs`, so a
            named series gives a fit that answers `site_index`.

        Notes
        -----
        Weighted by `errors` where this series has them, unweighted
        otherwise, with the same convention as `fit_ramp`: with uncertainties
        the covariance is theirs, inflated by the reduced chi-squared where
        that exceeds one; without them the residuals set the scale and
        `chi2_reduced` is NaN, there being nothing to compare against.

        Fitted from whichever epochs are finite, so gaps need no filling.

        The same solver as `PointCollection.fit_trajectory`, reached by
        wrapping this series in a one-site collection: fitting a site here
        and through its collection gives identical values and covariance.
        This docstring is kept in step with that one by hand, so a change
        there wants a change here.
        """
        from .collection import PointCollection
        from .trajectories import _fit_trajectory_

        # The same throwaway-collection trick `__init__` uses to validate:
        # one site, built from views, carrying this series' scalars as
        # one-element site attributes so the fit keeps them.
        one = PointCollection(
            coords=self._coords[None, :],
            epochs=self._epochs,
            values=self._values[None],
            errors=None if self._errors is None else self._errors[None],
            components=self._components,
            crs=self._crs,
            site_attrs={k: np.array([v]) for k, v in self._attrs.items()},
        )
        return _fit_trajectory_(
            collection=one,
            model=model,
            reference_epoch=reference_epoch,
            min_epochs=min_epochs,
        )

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
