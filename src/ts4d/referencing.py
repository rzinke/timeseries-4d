# -*- coding: utf-8 -*-
"""Referencing: tying a scattered field to an independent network.

Named for the activity rather than for a type, unlike `collection`, `series`
and `grid`, because that is what it holds: `fit_ramp` is the operation and
`Ramp` is its by-product. Further referencing operations belong here.

An InSAR stack has no absolute datum and usually carries a long-wavelength
ramp from orbital and reference-frame error. Given independent displacements
at a few locations -- GNSS stations, in the same component and already
projected into the same line of sight -- the difference between the two is
modelled as a low-order polynomial in position and removed.

Fitting and removing are two acts, kept separate on purpose: a wild gradient
estimate means something is wrong with a station, not with the ground, and
you want to see the parameters before you trust them.

Errors are treated as independent, at every step. Correlated noise is always
positive in geophysical data, so the uncertainties here are optimistic rather
than pessimistic.
"""

from __future__ import annotations

import numpy as np

from .protocols import CRSLike, RampOrder, SpatialUnits

from .collection import PointCollection

# Parameters in each model, and the minimum stations we will fit it from.
# One more station than parameters, so there is always at least one degree of
# freedom and the reduced chi-squared is defined: a fit with none of those is
# perfect by construction and tells you nothing.
_ORDERS = {"offset": 1, "plane": 3}


class Ramp:
    """A low-order polynomial in position, fitted per epoch.

    Built by `fit_ramp`, never by hand.

    Attributes (read-only)
    ----------------------
    coefficients : (T, K, p) float64
        Per epoch and component. For 'offset' the single term is the value at
        `origin`; for 'plane' they are (offset, d/dx, d/dy) with the gradients
        per metre east and north of `origin`. NaN where an epoch had too few
        stations to fit.
    covariance : (T, K, p, p) float64
        Covariance of those coefficients, already inflated by the reduced
        chi-squared where that exceeds one (see `chi2_reduced`).
    chi2_reduced : (T, K) float64
        Weighted residual per degree of freedom. Near one, the station
        uncertainties explain their disagreement with the model. Much above
        one, either the uncertainties are understated or a polynomial of this
        order is the wrong shape. NaN when no uncertainties were available to
        weight with, since then there is nothing to compare against.
    n_stations : (T, K) int64
        Stations that contributed to each fit.
    origin : (float, float)
        Coordinates the polynomial is centred on, the mean station position.
        Centring keeps the normal equations conditioned and makes the offset
        term mean something.
    """

    __slots__ = (
        "_coefficients",
        "_covariance",
        "_chi2",
        "_n_stations",
        "_origin",
        "_order",
        "_epochs",
        "_components",
        "_crs",
    )

    def __init__(
        self,
        *,
        coefficients: np.ndarray,
        covariance: np.ndarray,
        chi2_reduced: np.ndarray,
        n_stations: np.ndarray,
        origin: tuple[float, float],
        order: RampOrder,
        epochs: np.ndarray,
        components: tuple[str, ...],
        crs: CRSLike,
    ) -> None:
        self._coefficients = coefficients
        self._covariance = covariance
        self._chi2 = chi2_reduced
        self._n_stations = n_stations
        self._origin = origin
        self._order = order
        self._epochs = epochs
        self._components = components
        self._crs = crs
        for arr in (self._coefficients, self._covariance, self._chi2, self._n_stations):
            arr.flags.writeable = False

    @property
    def coefficients(self) -> np.ndarray:
        return self._coefficients

    @property
    def covariance(self) -> np.ndarray:
        return self._covariance

    @property
    def chi2_reduced(self) -> np.ndarray:
        return self._chi2

    @property
    def n_stations(self) -> np.ndarray:
        return self._n_stations

    @property
    def origin(self) -> tuple[float, float]:
        return self._origin

    @property
    def order(self) -> RampOrder:
        return self._order

    @property
    def epochs(self) -> np.ndarray:
        return self._epochs

    @property
    def components(self) -> tuple[str, ...]:
        return self._components

    @property
    def crs(self) -> CRSLike:
        return self._crs

    ## Using it
    def _design_(self, collection, units=None):
        """Design matrix for every site of `collection`: (N, p)."""
        dx, dy = collection._metric_offsets_(*self._origin, units)
        if self._order == "offset":
            return np.ones((len(dx), 1))
        return np.column_stack([np.ones(len(dx)), dx, dy])

    def evaluate(
        self,
        collection: "PointCollection",
        *,
        units: SpatialUnits | None = None,
    ) -> np.ndarray:
        """The ramp at every site of `collection`: (N, T, K)."""
        A = self._design_(collection, units)
        # (N, p) against (T, K, p) -> (N, T, K)
        return np.einsum("np,tkp->ntk", A, self._coefficients)

    def uncertainty(
        self,
        collection: "PointCollection",
        *,
        units: SpatialUnits | None = None,
    ) -> np.ndarray:
        """Standard error of the ramp at every site: (N, T, K).

        From the fit covariance, so it is smallest near the station centroid
        and grows away from it -- which is the reference uncertainty as a
        function of distance from the network, under independent errors.
        """
        A = self._design_(collection, units)
        var = np.einsum("np,tkpq,nq->ntk", A, self._covariance, A)
        return np.sqrt(np.maximum(var, 0.0))

    def apply(
        self,
        collection: "PointCollection",
        *,
        units: SpatialUnits | None = None,
    ) -> PointCollection:
        """Subtract this ramp from a collection, carrying its uncertainty.

        The corrected values are `collection.values - ramp`. The ramp's own
        uncertainty is added in quadrature to whatever the collection already
        carried, so a site far from the reference network ends up with a
        larger error than one among the stations.
        """
        if not np.array_equal(collection.epochs, self._epochs):
            raise ValueError(
                "this ramp was fitted on different epochs than the "
                "collection it is being applied to; align them first with "
                "at_epochs"
            )
        if tuple(collection.components) != tuple(self._components):
            raise ValueError(
                f"components differ: the ramp was fitted for "
                f"{self._components} and this collection has "
                f"{tuple(collection.components)}"
            )

        ramp = self.evaluate(collection, units=units)
        sigma = self.uncertainty(collection, units=units)
        errors = (
            sigma if collection.errors is None else np.hypot(collection.errors, sigma)
        )

        return PointCollection(
            coords=collection.coords.copy(),
            epochs=collection.epochs,
            values=collection.values - ramp,
            errors=errors,
            components=collection.components,
            crs=collection.crs,
            site_attrs={k: v.copy() for k, v in collection.site_attrs.items()},
        )

    def __repr__(self):
        fitted = int(np.isfinite(self._coefficients[:, :, 0]).sum())
        total = self._coefficients.shape[0] * self._coefficients.shape[1]
        # Check rather than suppress: nanmedian of an all-NaN array warns,
        # and "no weighted fit happened" is a normal state here
        finite = self._chi2[np.isfinite(self._chi2)]
        chi_text = (
            "unweighted"
            if finite.size == 0
            else f"median chi2r {np.median(finite):.2f}"
        )
        return (
            f"<Ramp '{self._order}' over {self._epochs[0]}.."
            f"{self._epochs[-1]}, {fitted}/{total} fitted, {chi_text}>"
        )


def fit_ramp(
    samples: PointCollection,
    reference: PointCollection,
    *,
    order: RampOrder = "plane",
    units: SpatialUnits | None = None,
) -> "Ramp":
    """Fit the difference between two collections as a ramp in position.

    Parameters
    ----------
    samples : PointCollection
        The field being corrected, sampled at the reference positions -- use
        `sample_at` with the station coordinates, which puts each sample
        exactly on its station so the two line up element by element.
    reference : PointCollection
        The independent measurements, in the same component and the same
        sense. Must have the same positions, epochs and components as
        `samples`.
    order : {'offset', 'plane'}
        'offset' fits one constant, which ties the datum only. 'plane' adds
        gradients east and north, which also removes a long-wavelength ramp.
    units : {'deg', 'm'} or None
        As in `distances_to`.

    Returns
    -------
    Ramp
        Fitted per epoch and component. Epochs with fewer than
        (parameters + 1) usable stations are left NaN rather than fitted
        without a degree of freedom to check them.

    Notes
    -----
    Weights come from the two collections' errors in quadrature, treating
    them as independent. With no errors on either side the fit is unweighted
    and its covariance is scaled by the a posteriori variance instead, which
    assumes the model is right rather than testing it -- `chi2_reduced` is
    NaN in that case to say so.

    Where the weighted fit's reduced chi-squared exceeds one, the covariance
    is inflated by it. That keeps a single honest uncertainty rather than two
    numbers to reconcile, and it errs toward wider rather than narrower.
    """
    if order not in _ORDERS:
        raise ValueError(f"order must be one of {sorted(_ORDERS)}, got {order!r}")
    n_params = _ORDERS[order]
    minimum = n_params + 1

    if not np.array_equal(samples.epochs, reference.epochs):
        raise ValueError(
            f"samples and reference must share an epoch axis: "
            f"{samples.n_epochs} and {reference.n_epochs} epochs. Align them "
            f"first, e.g. with at_epochs on the common epochs"
        )
    if tuple(samples.components) != tuple(reference.components):
        raise ValueError(
            f"components differ: {tuple(samples.components)} and "
            f"{tuple(reference.components)}"
        )
    if samples.n_sites != reference.n_sites:
        raise ValueError(
            f"samples and reference must have one site each per station: "
            f"{samples.n_sites} and {reference.n_sites}"
        )
    if samples.n_sites < minimum:
        raise ValueError(
            f"order={order!r} needs at least {minimum} stations "
            f"({n_params} parameters plus one degree of freedom), "
            f"got {samples.n_sites}"
        )
    # Names first where both carry them: the coordinate check below already
    # refuses a mispairing, but it reports a geometry problem when the real
    # one is that a station is missing or out of order, and it cannot say
    # which station. A geodesist knows the site by its code.
    from .collection import NAME_KEY

    sample_names = samples.site_attrs.get(NAME_KEY)
    reference_names = reference.site_attrs.get(NAME_KEY)
    if sample_names is not None and reference_names is not None:
        if not np.array_equal(sample_names, reference_names):
            only_samples = sorted(
                set(sample_names.tolist()) - set(reference_names.tolist())
            )
            only_reference = sorted(
                set(reference_names.tolist()) - set(sample_names.tolist())
            )
            if only_samples or only_reference:
                detail = []
                if only_samples:
                    detail.append(f"only in samples: {', '.join(only_samples)}")
                if only_reference:
                    detail.append(f"only in reference: {', '.join(only_reference)}")
                raise ValueError(
                    f"samples and reference name different stations "
                    f"({'; '.join(detail)})"
                )
            raise ValueError(
                f"samples and reference hold the same stations in different "
                f"orders: samples {', '.join(sample_names.tolist())} against "
                f"reference {', '.join(reference_names.tolist())}"
            )

    if not np.allclose(samples.coords[:, :2], reference.coords[:, :2], equal_nan=True):
        raise ValueError(
            "samples and reference are at different positions. Sample the "
            "field at the station coordinates with sample_at, which puts "
            "each sample exactly on its station"
        )

    origin = (
        float(np.nanmean(samples.coords[:, 0])),
        float(np.nanmean(samples.coords[:, 1])),
    )
    dx, dy = samples._metric_offsets_(*origin, units)
    design = (
        np.ones((samples.n_sites, 1))
        if order == "offset"
        else np.column_stack([np.ones(samples.n_sites), dx, dy])
    )

    residual = samples.values - reference.values  # (N, T, K)
    variance = np.zeros_like(residual)
    weighted = False
    for errs in (samples.errors, reference.errors):
        if errs is not None:
            variance = variance + np.nan_to_num(errs, nan=0.0) ** 2
            weighted = True

    T, K = samples.n_epochs, samples.n_components
    coefficients = np.full((T, K, n_params), np.nan)
    covariance = np.full((T, K, n_params, n_params), np.nan)
    chi2 = np.full((T, K), np.nan)
    n_used = np.zeros((T, K), dtype=np.int64)

    for t in range(T):
        for k in range(K):
            r = residual[:, t, k]
            ok = np.isfinite(r)
            if weighted:
                v = variance[:, t, k]
                ok &= np.isfinite(v) & (v > 0)
            n_used[t, k] = ok.sum()
            if n_used[t, k] < minimum:
                continue

            A = design[ok]
            w = 1.0 / variance[ok, t, k] if weighted else np.ones(int(ok.sum()))
            AtW = A.T * w
            normal = AtW @ A
            try:
                inverse = np.linalg.inv(normal)
            except np.linalg.LinAlgError:
                # Collinear stations: a plane is not identifiable from them
                continue
            p = inverse @ (AtW @ r[ok])
            misfit = r[ok] - A @ p
            dof = int(ok.sum()) - n_params

            if weighted:
                reduced = float((w * misfit**2).sum() / dof)
                chi2[t, k] = reduced
                # One honest uncertainty: widen when the scatter says the
                # stated errors were too small, never narrow.
                inverse = inverse * max(reduced, 1.0)
            else:
                # Nothing to test the model against, so the spread of the
                # misfit is all the covariance can be built from
                inverse = inverse * float((misfit**2).sum() / dof)

            coefficients[t, k] = p
            covariance[t, k] = inverse

    return Ramp(
        coefficients=coefficients,
        covariance=covariance,
        chi2_reduced=chi2,
        n_stations=n_used,
        origin=origin,
        order=order,
        epochs=samples.epochs,
        components=tuple(samples.components),
        crs=samples.crs,
    )


# end of file
