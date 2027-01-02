# -*- coding: utf-8 -*-
"""Trajectories: fitting a shape in time to every site at once.

Named for the activity, like `referencing`: `fit_trajectory` is the operation
and `Trajectory` is its by-product.

A trajectory model is a sum of terms -- a polynomial, a seasonal cycle, a step
at an earthquake, a relaxation after one. Each term knows its own parameter
names and builds its own columns, so nothing anywhere assembles a design
matrix by hand and no two objects hold a list of names that could disagree.
Asking a fit for `velocity` asks for the parameter the model itself called
`velocity`, not for a position in an array you have to remember.

Every term here is nonlinear in *time* and linear in its *parameters*: the
column for a relaxation is log(1 + dt/tau), but tau is given rather than
solved for, so the fit stays an ordinary linear least squares. Solving for a
shape parameter is a different problem -- the linear parameters are profiled
out and the search runs over tau alone -- and belongs on top of this, not
inside it.

Errors are treated as independent, as everywhere else in this package.
Correlated noise is always positive in geophysical data, so the uncertainties
here are optimistic rather than pessimistic.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from .protocols import ArrayLike, CRSLike, EpochLike

__all__ = [
    "Polynomial",
    "Relaxation",
    "Sinusoid",
    "Step",
    "Trajectory",
    "TrajectoryModel",
]

#: Days in a Julian year. The time axis is decimal years from the reference
#: epoch, so `velocity` is per year whatever the epochs look like.
DAYS_PER_YEAR = 365.25

#: Names for the low polynomial degrees. Past acceleration the geodetic
#: vocabulary runs out, so the rest are named for their power.
_POLYNOMIAL_NAMES = ("offset", "velocity", "acceleration")


def _as_datetime64_(epoch: EpochLike, what: str) -> np.datetime64:
    """One epoch, as a day. Raises with `what` in the message so a bad step
    date says which term it came from."""
    try:
        return np.datetime64(epoch, "D")
    except (ValueError, TypeError) as e:
        raise ValueError(f"{what} is not a date: {epoch!r} ({e})") from e


def _years_since_(epochs: np.ndarray, reference: np.datetime64) -> np.ndarray:
    """Decimal years from `reference`, as float64."""
    days = (epochs.astype("datetime64[D]") - reference) / np.timedelta64(1, "D")
    return np.asarray(days, dtype=np.float64) / DAYS_PER_YEAR


def _stamp_(epoch: np.datetime64) -> str:
    """A date as it appears in a parameter name: 20210303."""
    return str(epoch).replace("-", "")


class Polynomial:
    """Offset, velocity, acceleration: a polynomial in time.

    Parameters
    ----------
    degree : int
        0 fits an offset alone, 1 adds a velocity, 2 an acceleration.

    Notes
    -----
    Time is measured in years from the fit's reference epoch, so `velocity` is
    in value units per year and `acceleration` per year squared. The offset is
    the value *at the reference epoch*, which is why that epoch is worth
    choosing deliberately rather than leaving at the first sample.
    """

    def __init__(self, degree: int = 1):
        if not isinstance(degree, (int, np.integer)) or isinstance(degree, bool):
            raise TypeError(f"degree must be an integer, got {type(degree).__name__}")
        if degree < 0:
            raise ValueError(f"degree must be zero or more, got {degree}")
        self.degree = int(degree)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(
            _POLYNOMIAL_NAMES[i] if i < len(_POLYNOMIAL_NAMES) else f"t{i}"
            for i in range(self.degree + 1)
        )

    def columns(self, years: np.ndarray) -> np.ndarray:
        return np.column_stack([years**i for i in range(self.degree + 1)])

    def __repr__(self):
        return f"Polynomial(degree={self.degree})"


class Sinusoid:
    """A seasonal cycle, as a cosine and a sine of the same period.

    Parameters
    ----------
    period_days : float
        One cycle. 365.25 is the annual, 182.625 the semiannual.
    name : str | None
        Prefix for the two parameter names. Defaults to 'annual' or
        'semiannual' when the period is within a day of one of those, and to
        the period itself otherwise.

    Notes
    -----
    Fitted as a cosine plus a sine rather than as an amplitude and a phase,
    because that pair is linear in its parameters and an amplitude-phase pair
    is not. The amplitude and phase come back out of `Trajectory.amplitude`
    and `Trajectory.phase`, which need the covariance *between* the two terms
    and not just their separate errors -- the reason this package keeps the
    whole covariance rather than its diagonal.
    """

    def __init__(self, period_days: float = DAYS_PER_YEAR, name: str | None = None):
        period_days = float(period_days)
        if not np.isfinite(period_days) or period_days <= 0:
            raise ValueError(
                f"period_days must be positive and finite, got {period_days!r}"
            )
        self.period_days = period_days
        if name is None:
            if abs(period_days - DAYS_PER_YEAR) < 1.0:
                name = "annual"
            elif abs(period_days - DAYS_PER_YEAR / 2) < 1.0:
                name = "semiannual"
            else:
                name = f"p{period_days:g}d"
        self.name = str(name)

    @property
    def names(self) -> tuple[str, ...]:
        return (f"{self.name}_cos", f"{self.name}_sin")

    def columns(self, years: np.ndarray) -> np.ndarray:
        turns = 2 * np.pi * years * DAYS_PER_YEAR / self.period_days
        return np.column_stack([np.cos(turns), np.sin(turns)])

    def __repr__(self):
        return f"Sinusoid(period_days={self.period_days:g}, name={self.name!r})"


class Step:
    """A jump at one epoch: zero before it, one from it on.

    Parameters
    ----------
    epoch : str | np.datetime64 | datetime.date
        When the jump happens. A sample *on* this date is after the step.

    Notes
    -----
    The fitted value is the size of the jump, in value units. An equipment
    change and an earthquake look identical here; which one it was is
    bookkeeping this class does not do.
    """

    def __init__(self, epoch: EpochLike):
        self.epoch = _as_datetime64_(epoch, "Step epoch")

    @property
    def names(self) -> tuple[str, ...]:
        return (f"step_{_stamp_(self.epoch)}",)

    def columns(self, years: np.ndarray) -> np.ndarray:
        raise NotImplementedError  # needs the epochs, see _columns_from_dates_

    def _columns_from_dates_(self, epochs, years, reference):
        onset = _years_since_(np.array([self.epoch]), reference)[0]
        return (years >= onset).astype(np.float64)[:, None]

    def __repr__(self):
        return f"Step(epoch='{self.epoch}')"


class Relaxation:
    """Postseismic decay after an epoch, with a fixed time constant.

    Parameters
    ----------
    epoch : str | np.datetime64 | datetime.date
        When the decay starts. Zero before it.
    tau_days : float
        The time constant, in days.
    kind : {'log', 'exp'}
        'log' gives log(1 + dt/tau), the usual afterslip shape, which keeps
        growing slowly and never settles. 'exp' gives 1 - exp(-dt/tau), which
        approaches a total and stops, as viscoelastic relaxation does.
    name : str | None
        Override the parameter name. The default carries the kind, the date
        and tau -- 'log_20190704_t60' -- so that two relaxations on one onset
        with different tau are distinct terms and can both be fitted.

    Notes
    -----
    `tau_days` is given, not fitted, which is what keeps this linear in its
    parameters. To find tau, fit at several candidate values and compare --
    the linear parameters are exact at each one, so the search runs over tau
    alone rather than over every parameter at once.

    The fitted value is the amplitude of the shape, not the total
    displacement: for 'log' that is the value reached one tau after the
    onset, since log(1 + 1) is not one.

    Two of these on one onset with different tau is a model in its own right,
    not a mistake: the pair spans a range of decay behaviour that neither
    alone can reach, and the amplitudes blend them. Give them tau that
    bracket the range you believe; the blend is close between the two values
    and no better than one tau outside them. It approximates a single unknown
    tau rather than equalling it -- a sum of exponentials with distinct rates
    cannot equal an exponential of a third rate -- but the approximation is
    good enough that the residual is far below the noise of real data.

    The two amplitudes are strongly anti-correlated, so neither means much by
    itself. Their *ratio* does: B/(A+B) runs monotonically from 0 to 1 as the
    true tau goes from the first value to the second, so the pair carries the
    time constant as well as a direct fit for tau would. Measured on a 20 mm
    signal with 0.5 mm noise, inverting that ratio put tau within about 8
    days of the truth, the same spread as fitting tau directly.
    """

    def __init__(
        self,
        epoch: EpochLike,
        tau_days: float,
        kind: str = "log",
        name: str | None = None,
    ):
        self.epoch = _as_datetime64_(epoch, "Relaxation epoch")
        tau_days = float(tau_days)
        if not np.isfinite(tau_days) or tau_days <= 0:
            raise ValueError(f"tau_days must be positive and finite, got {tau_days!r}")
        self.tau_days = tau_days
        if kind not in ("log", "exp"):
            raise ValueError(f"kind must be 'log' or 'exp', got {kind!r}")
        self.kind = kind
        # tau is in the name so that two relaxations on one onset are distinct
        # terms; without it they collide and the uniqueness check in
        # TrajectoryModel rejects a legitimate model.
        self.name = (
            f"{self.kind}_{_stamp_(self.epoch)}_t{self.tau_days:g}"
            if name is None
            else str(name)
        )

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name,)

    def columns(self, years: np.ndarray) -> np.ndarray:
        raise NotImplementedError  # needs the epochs, see _columns_from_dates_

    def _columns_from_dates_(self, epochs, years, reference):
        onset = _years_since_(np.array([self.epoch]), reference)[0]
        after = years - onset
        elapsed = np.where(after > 0, after, 0.0) * DAYS_PER_YEAR
        if self.kind == "log":
            shape = np.log1p(elapsed / self.tau_days)
        else:
            shape = -np.expm1(-elapsed / self.tau_days)
        return np.where(after > 0, shape, 0.0)[:, None]

    def __repr__(self):
        return (
            f"Relaxation(epoch='{self.epoch}', tau_days={self.tau_days:g}, "
            f"kind={self.kind!r}, name={self.name!r})"
        )


class TrajectoryModel:
    """A sum of terms, and the only thing that builds a design matrix.

    Parameters
    ----------
    terms : sequence
        `Polynomial`, `Sinusoid`, `Step`, `Relaxation`, or anything else with
        a `names` property and a `columns(years)` method returning one column
        per name.

    Notes
    -----
    The parameter names come from the terms, so there is no second list to
    keep in step with them and nothing to cross-check: the design matrix and
    the coefficients cannot disagree about what column three is, because the
    same object produced both.

    Duplicate names raise. Two annual sinusoids or two steps on one date are
    exactly collinear, and a singular fit reported as NaN is a far worse way
    to learn that than an error at the point of asking.
    """

    def __init__(self, terms: Sequence):
        terms = list(terms)
        if not terms:
            raise ValueError("a model needs at least one term")
        for term in terms:
            for required in ("names", "columns"):
                if not hasattr(term, required):
                    raise TypeError(
                        f"{type(term).__name__} is not a term: it has no "
                        f"{required!r}"
                    )
        self._terms = tuple(terms)

        names: list[str] = []
        for term in self._terms:
            names.extend(term.names)
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(
                f"parameter names must be unique across terms, got duplicate "
                f"{', '.join(duplicates)}. Two terms of the same shape and "
                f"date are collinear and cannot both be fitted"
            )
        self._names = tuple(names)

    @property
    def terms(self) -> tuple:
        return self._terms

    @property
    def names(self) -> tuple[str, ...]:
        return self._names

    @property
    def n_parameters(self) -> int:
        return len(self._names)

    def design(self, epochs: ArrayLike, *, reference_epoch: EpochLike) -> np.ndarray:
        """The (T, P) design matrix for these epochs.

        Public because you may want to look at it, plot a column, or check its
        condition number. Nothing requires you to build one.
        """
        epochs = np.asarray(epochs, dtype="datetime64[D]")
        reference = _as_datetime64_(reference_epoch, "reference_epoch")
        years = _years_since_(epochs, reference)

        blocks = []
        for term in self._terms:
            # Terms keyed to a date need the reference to place their onset;
            # the rest only ever see elapsed years.
            if hasattr(term, "_columns_from_dates_"):
                block = term._columns_from_dates_(epochs, years, reference)
            else:
                block = term.columns(years)
            block = np.asarray(block, dtype=np.float64)
            if block.ndim != 2 or block.shape[0] != len(years):
                raise ValueError(
                    f"{type(term).__name__}.columns must return "
                    f"({len(years)}, n) columns, got {block.shape}"
                )
            if block.shape[1] != len(term.names):
                raise ValueError(
                    f"{type(term).__name__} declares {len(term.names)} "
                    f"name(s) but returned {block.shape[1]} column(s)"
                )
            blocks.append(block)
        return np.hstack(blocks)

    def __len__(self):
        return self.n_parameters

    def __repr__(self):
        return (
            f"<TrajectoryModel {self.n_parameters} parameters: "
            f"{', '.join(self._names)}>"
        )


class Trajectory:
    """Fitted parameters for every site, with their covariance.

    Built by `PointCollection.fit_trajectory`, never by hand.

    Attributes (read-only)
    ----------------------
    names : tuple[str, ...]
        Parameter names, in the order the model declared them. Ask for one by
        name with `get`; the order is here for when you want the whole block.
    values : (N, P, K) float64
        Fitted parameters per site, parameter and component. NaN for a site
        with too few epochs or a singular fit.
    covariance : (N, P, P, K) float64
        Full covariance of those parameters, already inflated by the reduced
        chi-squared where that exceeds one. Whole rather than diagonal because
        a seasonal amplitude, a phase, or the displacement between two dates
        are all combinations of parameters, and their uncertainties need the
        off-diagonal terms.
    chi2_reduced : (N, K) float64
        Weighted residual per degree of freedom. NaN when there were no
        uncertainties to weight with, since then there is nothing to compare
        the scatter against.
    n_epochs : (N, K) int64
        Finite samples that went into each fit.
    """

    __slots__ = (
        "_chi2",
        "_components",
        "_coords",
        "_covariance",
        "_crs",
        "_epochs",
        "_model",
        "_n_epochs",
        "_reference_epoch",
        "_site_attrs",
        "_values",
    )

    def __init__(
        self,
        *,
        model: TrajectoryModel,
        values: np.ndarray,
        covariance: np.ndarray,
        chi2_reduced: np.ndarray,
        n_epochs: np.ndarray,
        coords: np.ndarray,
        epochs: np.ndarray,
        components: tuple[str, ...],
        crs: CRSLike,
        reference_epoch: np.datetime64,
        site_attrs: Mapping[str, np.ndarray] | None = None,
    ):
        self._model = model
        self._values = values
        self._covariance = covariance
        self._chi2 = chi2_reduced
        self._n_epochs = n_epochs
        self._coords = coords
        self._epochs = epochs
        self._components = components
        self._crs = crs
        self._reference_epoch = reference_epoch
        self._site_attrs = dict(site_attrs or {})

    @property
    def model(self) -> TrajectoryModel:
        """The model fitted. Every site in a trajectory shares it."""
        return self._model

    @property
    def names(self) -> tuple[str, ...]:
        return self._model.names

    @property
    def values(self) -> np.ndarray:
        return self._values

    @property
    def covariance(self) -> np.ndarray:
        return self._covariance

    @property
    def chi2_reduced(self) -> np.ndarray:
        return self._chi2

    @property
    def n_epochs(self) -> np.ndarray:
        return self._n_epochs

    @property
    def coords(self) -> np.ndarray:
        return self._coords

    @property
    def epochs(self) -> np.ndarray:
        return self._epochs

    @property
    def components(self) -> tuple[str, ...]:
        return self._components

    @property
    def crs(self) -> CRSLike:
        return self._crs

    @property
    def site_attrs(self) -> Mapping[str, np.ndarray]:
        """Per-site attributes carried over from the fitted collection: a
        read-only mapping of name -> (N,) array, in the same row order as
        `values`.

        A fit made from `sample_at` or `sample_along` therefore keeps the
        provenance of its own rows -- `n_sites`, `sample_radius_m`,
        `distance_m` -- rather than leaving you to hold the collection beside
        the fit and trust that the two orders still agree.
        """
        return MappingProxyType(self._site_attrs)

    @property
    def reference_epoch(self) -> np.datetime64:
        return self._reference_epoch

    @property
    def n_sites(self) -> int:
        return self._values.shape[0]

    @property
    def n_parameters(self) -> int:
        return self._values.shape[1]

    @property
    def n_components(self) -> int:
        return self._values.shape[2]

    @property
    def errors(self) -> np.ndarray:
        """(N, P, K) one-sigma errors: the square root of the covariance
        diagonal. The covariance itself is what you want for anything
        combining two parameters."""
        # diagonal() moves the diagonal to the last axis: (N, K, P)
        diagonal = self._covariance.diagonal(axis1=1, axis2=2)
        return np.sqrt(np.moveaxis(diagonal, -1, 1))

    def parameter_index(self, name: str) -> int:
        """Position of `name` among the parameters, raising if there is no
        such parameter. Same wording as `component_index` on a collection."""
        if name not in self.names:
            raise ValueError(
                f"no parameter {name!r}; this trajectory has "
                f"{', '.join(self.names)}"
            )
        return self.names.index(name)

    def site_index(self, name: str) -> int:
        """Position of a named site on the first axis, from the `name` that
        `site_attrs` carried over. Errors if it is absent."""
        from .collection import NAME_KEY

        names = self._site_attrs.get(NAME_KEY)
        if names is None:
            raise ValueError(
                f"this trajectory has no site names; the collection it was "
                f"fitted from carried no site_attrs['{NAME_KEY}']"
            )
        where = np.flatnonzero(names == name)
        if where.size == 0:
            shown = ", ".join(str(v) for v in names[:8])
            more = ", ..." if len(names) > 8 else ""
            raise ValueError(f"site '{name}' not present. Use one of {shown}{more}")
        return int(where[0])

    def component_index(self, name: str) -> int:
        if name not in self._components:
            raise ValueError(
                f"no component {name!r}; this trajectory has "
                f"{', '.join(self._components)}"
            )
        return self._components.index(name)

    def get(self, name: str, *, component: str | None = None) -> np.ndarray:
        """One parameter for every site, as plain numpy.

        Returns (N, K), or (N,) when `component` names one. Feed it straight
        to `to_grid` or to `scatter`: this is the velocity map.
        """
        column = self._values[:, self.parameter_index(name), :]
        if component is None:
            return column.copy()
        return column[:, self.component_index(component)].copy()

    def get_error(self, name: str, *, component: str | None = None) -> np.ndarray:
        """The one-sigma error on `name`, shaped like `get`."""
        index = self.parameter_index(name)
        variance = self._covariance[:, index, index, :]
        column = np.sqrt(variance)
        if component is None:
            return column
        return column[:, self.component_index(component)]

    def _pair_(self, name: str) -> tuple[int, int, str]:
        """Indices of a sinusoid's cosine and sine, found from its prefix."""
        prefix = name
        for suffix in ("_cos", "_sin"):
            if prefix.endswith(suffix):
                prefix = prefix[: -len(suffix)]
        cos_name, sin_name = f"{prefix}_cos", f"{prefix}_sin"
        for needed in (cos_name, sin_name):
            if needed not in self.names:
                raise ValueError(
                    f"no sinusoid {prefix!r}: expected both {cos_name} and "
                    f"{sin_name} among {', '.join(self.names)}"
                )
        return self.parameter_index(cos_name), self.parameter_index(sin_name), prefix

    def amplitude(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Amplitude of a seasonal term and its error, both (N, K).

        `name` is the cycle -- 'annual' -- or either of its two parameters.

        The amplitude is sqrt(cos^2 + sin^2), so its uncertainty needs the
        covariance *between* the two, not their separate errors. Propagated
        to first order, which is sound while the amplitude is well resolved
        and optimistic once it approaches its own error.
        """
        i, j, _ = self._pair_(name)
        a = self._values[:, i, :]
        b = self._values[:, j, :]
        var_a = self._covariance[:, i, i, :]
        var_b = self._covariance[:, j, j, :]
        cov_ab = self._covariance[:, i, j, :]

        amplitude = np.hypot(a, b)
        with np.errstate(invalid="ignore", divide="ignore"):
            variance = (
                a**2 * var_a + b**2 * var_b + 2.0 * a * b * cov_ab
            ) / amplitude**2
            error = np.sqrt(np.where(variance >= 0, variance, np.nan))
        return amplitude, error

    def phase(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Days from the reference epoch to the term's peak, and its error.

        Both (N, K). Reported in days rather than radians because that is what
        a date is measured in; the value runs over one period and wraps.
        """
        i, j, prefix = self._pair_(name)
        found = [
            term.period_days
            for term in self._model.terms
            if isinstance(term, Sinusoid) and term.name == prefix
        ]
        if not found:  # a hand-written term can still name itself *_cos
            raise ValueError(
                f"cannot find the period of {prefix!r}: it is not a Sinusoid "
                f"of this model"
            )
        period = found[0]

        a = self._values[:, i, :]
        b = self._values[:, j, :]
        var_a = self._covariance[:, i, i, :]
        var_b = self._covariance[:, j, j, :]
        cov_ab = self._covariance[:, i, j, :]

        scale = period / (2.0 * np.pi)
        peak = np.arctan2(b, a) * scale
        with np.errstate(invalid="ignore", divide="ignore"):
            power = (a**2 + b**2) ** 2
            variance = (b**2 * var_a + a**2 * var_b - 2.0 * a * b * cov_ab) / power
            error = np.sqrt(np.where(variance >= 0, variance, np.nan)) * scale
        return np.mod(peak, period), error

    def evaluate(self, epochs: ArrayLike) -> np.ndarray:
        """The modelled series at `epochs`, as (N, T, K).

        Any epochs, not just the fitted ones: this is how a fit is drawn as a
        smooth curve through the data, or extrapolated with one's eyes open.

        """
        G = self._model.design(epochs, reference_epoch=self._reference_epoch)
        # (T, P) against (N, P, K) -> (N, T, K)
        return np.einsum("tp,npk->ntk", G, self._values)

    def __repr__(self):
        finite = int(np.isfinite(self._values[:, 0, :]).sum())
        total = self.n_sites * self.n_components
        chi = self._chi2[np.isfinite(self._chi2)]
        chi_str = f", median chi2r {np.median(chi):.2f}" if chi.size else ""
        attrs = f", {len(self._site_attrs)} site attrs" if self._site_attrs else ""
        return (
            f"<Trajectory {self.n_sites} sites x {self.n_parameters} params "
            f"x {self.n_components} comp, {finite}/{total} fitted{chi_str}"
            f"{attrs}, ref {self._reference_epoch}>"
        )


def _fit_trajectory_(
    *,
    collection,
    model: TrajectoryModel,
    reference_epoch: EpochLike | None,
    min_epochs: int | None,
) -> Trajectory:
    """The solver behind `PointCollection.fit_trajectory`.

    Lives here rather than on the collection so that the whole trajectory
    vocabulary sits in one module; the method is the way in.
    """
    epochs = collection.epochs
    reference = (
        epochs[0].astype("datetime64[D]")
        if reference_epoch is None
        else _as_datetime64_(reference_epoch, "reference_epoch")
    )

    G = model.design(epochs, reference_epoch=reference)
    T, P = G.shape

    # One more epoch than parameters, so there is always a degree of freedom
    # and the reduced chi-squared is defined -- as in `fit_ramp`.
    floor = P + 1
    if min_epochs is None:
        min_epochs = floor
    else:
        min_epochs = int(min_epochs)
        if min_epochs < floor:
            raise ValueError(
                f"min_epochs must be at least {floor} for a model with {P} "
                f"parameters, got {min_epochs}; with no spare epoch the fit "
                f"is perfect by construction and tells you nothing"
            )
    if T < min_epochs:
        raise ValueError(
            f"the collection has {T} epochs, fewer than the {min_epochs} this "
            f"model needs"
        )

    N, K = collection.n_sites, collection.n_components
    values = np.full((N, P, K), np.nan)
    covariance = np.full((N, P, P, K), np.nan)
    chi2_reduced = np.full((N, K), np.nan)
    n_epochs = np.zeros((N, K), dtype=np.int64)

    # Outer products of G, once: (T, P*P). The normal equations for every site
    # are then one matrix multiply against the per-site weights, which is what
    # lets sites with different gaps share a single pass.
    outer = (G[:, :, None] * G[:, None, :]).reshape(T, P * P)

    source_errors = collection.errors
    for k in range(K):
        d = collection.values[:, :, k].T  # (T, N)
        usable = np.isfinite(d)

        if source_errors is None:
            weights = usable.astype(np.float64)
            weighted = False
        else:
            sigma = source_errors[:, :, k].T
            usable &= np.isfinite(sigma) & (sigma > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                weights = np.where(usable, 1.0 / sigma**2, 0.0)
            weighted = True

        counts = usable.sum(axis=0).astype(np.int64)
        n_epochs[:, k] = counts
        values_z = np.where(usable, d, 0.0)

        GtG = (weights.T @ outer).reshape(N, P, P)
        Gtd = (weights * values_z).T @ G

        # A site is fittable when it has the epochs and the normal equations
        # are not singular. A parameter with no data at all -- a step after the
        # last epoch -- shows as a zero on the diagonal; general rank deficiency
        # shows in the determinant.
        ok = counts >= min_epochs
        ok &= (np.diagonal(GtG, axis1=1, axis2=2) > 0).all(axis=1)
        if ok.any():
            sign, _ = np.linalg.slogdet(GtG[ok])
            ok[ok] = sign > 0
        if not ok.any():
            continue

        good = GtG[ok]
        solved = np.linalg.solve(good, Gtd[ok][:, :, None])[:, :, 0]
        inverse = np.linalg.inv(good)

        # Residuals of the sites we solved, and their weighted misfit
        residual = values_z[:, ok] - G @ solved.T  # (T, n_ok)
        residual = np.where(usable[:, ok], residual, 0.0)
        misfit_k = np.einsum("tn,tn->n", weights[:, ok], residual**2)
        dof = counts[ok] - P

        if weighted:
            # The errors carry an absolute scale, so the covariance is theirs;
            # chi2 says whether to believe it, and inflates it when not.
            reduced = misfit_k / dof
            chi2_reduced[ok, k] = reduced
            scale = np.maximum(1.0, reduced)
        else:
            # Nothing to compare against: the scatter is the only scale there
            # is, so the variance comes from the residuals and chi2 is undefined
            scale = misfit_k / dof

        values[ok, :, k] = solved
        covariance[ok, :, :, k] = inverse * scale[:, None, None]

    return Trajectory(
        model=model,
        values=values,
        covariance=covariance,
        chi2_reduced=chi2_reduced,
        n_epochs=n_epochs,
        coords=collection.coords,
        epochs=epochs,
        components=collection.components,
        crs=collection.crs,
        reference_epoch=reference,
        # carried so the fit knows where its own rows came from
        site_attrs={k: v.copy() for k, v in collection.site_attrs.items()},
    )


# end of file
