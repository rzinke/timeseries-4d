# -*- coding: utf-8 -*-
"""Semivariograms: how much two points disagree, as a function of how far
apart they are.

The package's uncertainties assume that errors are independent. They are not:
neighbouring scatterers share an atmosphere, so a spread computed across
nearby sites is optimistic, and every error this package reports inherits
that. A semivariogram is the tool that measures the correlation instead of
assuming it away.

For one epoch, take many pairs of sites, and for each pair record half the
squared difference of their values against the distance between them. Bin by
distance and a shape appears:

- at short range the curve flattens onto the **nugget**, which is the variance
  of the part that each site has to itself -- its own noise;
- with distance it climbs as the shared, smoothly varying part (atmosphere,
  orbit, real deformation) decorrelates;
- where the field is stationary it levels off at the **sill**, the variance of
  the field; where the field is fractal, as the atmosphere is, it never
  levels off and a power law fits better.

`gamma(0+)` is the per-site noise variance and `gamma(inf)` the field
variance, both directly, which is why the half is there. The turbulence
literature, Hanssen (2001) among it, uses the structure function `D = 2 *
gamma`, which has no such reading but is defined for fractal fields with no
finite variance. Multiply by two to compare.

Needs scipy, for the three-parameter model fit.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np

from .protocols import ArrayLike, EpochLike

__all__ = [
    "MODELS",
    "Semivariogram",
    "exponential",
    "gaussian",
    "hole_effect",
    "power_law",
    "sample_pairs",
    "semivariogram",
    "spherical",
]


#: The saturating models are parameterised by the *partial* sill -- the
#: height climbed above the nugget -- rather than the sill itself. The two
#: differ only by the nugget, but fitting the partial sill with a floor of
#: zero makes a sill below the nugget impossible. Fitting the sill directly
#: does not: on a field of pure noise the curve is flat, only the difference
#: is identifiable, and the fit happily returns a sill of zero beneath a
#: nugget of four. `Semivariogram.sill` adds them back.
#:
#: Fraction of the sill reached at `rng`, for the models that have one.
#: The constants inside them exist to make `rng` this "practical range"
#: rather than an e-folding length, so one number is comparable across
#: models.
PRACTICAL_RANGE = 0.95


def exponential(h, psill, nugget, rng):
    """Climbs steadily and levels off; the usual first choice."""
    return psill * (1.0 - np.exp(-h / (rng / 3.0))) + nugget


def gaussian(h, psill, nugget, rng):
    """Flat at the origin then steep: a very smooth field."""
    return psill * (1.0 - np.exp(-(h**2) / (4 / 7 * rng) ** 2)) + nugget


def spherical(h, psill, nugget, rng):
    """Reaches the sill exactly at `rng` and stays there."""
    h = np.asarray(h, dtype=np.float64)
    out = np.full(h.shape, psill + nugget, dtype=np.float64)
    near = h <= rng
    out[near] = (
        psill * ((3.0 * h[near]) / (2.0 * rng) - h[near] ** 3 / (2.0 * rng**3)) + nugget
    )
    return out


def hole_effect(h, psill, nugget, rng):
    """Overshoots the sill and comes back: a field with periodicity."""
    u = h / (rng / 3.0)
    return psill * (1.0 - (1.0 - u) * np.exp(-u)) + nugget


def power_law(h, nugget, scale, exponent):
    """No sill: keeps climbing. The shape a turbulent atmosphere makes.

    `gamma = nugget + scale * h**exponent`. Hanssen (2001) reports structure
    functions for atmospheric delay following a power law, with the exponent
    changing across scale bands, so this is the model to reach for when the
    curve has not levelled off by the edge of the scene. It has no sill and
    no range, and its `nugget` means exactly what it does in the others.
    """
    return nugget + scale * np.asarray(h, dtype=np.float64) ** exponent


#: Models by name, with the parameters each takes after `h`.
MODELS: dict[str, tuple[Callable, tuple[str, ...]]] = {
    "exponential": (exponential, ("psill", "nugget", "rng")),
    "gaussian": (gaussian, ("psill", "nugget", "rng")),
    "spherical": (spherical, ("psill", "nugget", "rng")),
    "hole_effect": (hole_effect, ("psill", "nugget", "rng")),
    "power_law": (power_law, ("nugget", "scale", "exponent")),
}

DEFAULT_MODEL = "exponential"


def sample_pairs(
    x: ArrayLike,
    y: ArrayLike,
    *,
    n_pairs: int,
    min_distance: float = 0.0,
    max_distance: float | None = None,
    metres_per_x: float = 1.0,
    metres_per_y: float = 1.0,
    dense_short_range: bool = True,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random pairs of sites and the distances between them.

    Every pair is O(N^2) -- 4e11 of them for seven million sites -- so pairs
    are sampled rather than enumerated.

    Pairs drawn uniformly at random are almost all far apart: two sites
    scattered over a 100 km scene are rarely within a kilometre of each
    other, so a million random pairs can leave single figures in the
    shortest bins. That is precisely where the nugget is read. So by default
    the short range is enumerated exhaustively with a k-d tree, out to a
    radius chosen to yield about half the requested pairs, and the rest are
    drawn at random beyond it. The two sets are disjoint, and every pair
    within a bin is still a fair sample of the pairs at that separation.

    Set `dense_short_range=False` for plain uniform sampling, which needs no
    scipy but will not resolve a nugget.

    Returns `(i, j, distance)`. Self-pairs are dropped: their semivariance
    is zero by construction and would drag the nugget down.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError(
            f"x and y must be matching 1-D arrays, got {x.shape} and {y.shape}"
        )
    n = len(x)
    if n < 2:
        raise ValueError(f"need at least two sites to form a pair, got {n}")
    if n_pairs < 1:
        raise ValueError(f"n_pairs must be positive, got {n_pairs}")

    rng = np.random.default_rng(seed)
    metric = np.column_stack([x * metres_per_x, y * metres_per_y])

    split = 0.0
    tree_i = tree_j = np.empty(0, dtype=np.int64)
    if dense_short_range:
        split, tree_i, tree_j = _short_range_pairs_(
            metric, n_pairs // 2, max_distance, rng
        )

    # The rest at random, kept beyond the radius the tree already covered
    rest = max(n_pairs - len(tree_i), 0)
    if rest:
        i = rng.integers(0, n, rest)
        j = rng.integers(0, n, rest)
        far = i != j
        i, j = i[far], j[far]
        d = np.hypot(*(metric[i] - metric[j]).T)
        beyond = d > split
        i, j = i[beyond], j[beyond]
    else:
        i = j = np.empty(0, dtype=np.int64)

    i = np.concatenate([tree_i, i])
    j = np.concatenate([tree_j, j])
    distance = np.hypot(*(metric[i] - metric[j]).T)

    keep = distance >= min_distance
    if max_distance is not None:
        keep &= distance <= max_distance
    return i[keep], j[keep], distance[keep]


def _short_range_pairs_(metric, wanted, max_distance, rng):
    """Every pair within a radius, found with a k-d tree.

    The radius is chosen from the site density so that the count lands near
    `wanted`: for n sites at density rho, the pairs within r number about
    n * rho * pi * r^2 / 2.
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return 0.0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    n = len(metric)
    span = metric.max(axis=0) - metric.min(axis=0)
    area = float(max(span[0], 1.0) * max(span[1], 1.0))
    density = n / area
    radius = float(np.sqrt(2.0 * wanted / (n * density * np.pi)))
    radius = min(radius, 0.25 * float(np.hypot(*span)))
    if max_distance is not None:
        radius = min(radius, float(max_distance))
    if not np.isfinite(radius) or radius <= 0:
        return 0.0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    pairs = cKDTree(metric).query_pairs(radius, output_type="ndarray")
    if len(pairs) == 0:
        return 0.0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if len(pairs) > wanted:  # keep the count predictable on a dense scene
        pairs = pairs[rng.choice(len(pairs), wanted, replace=False)]
    return radius, pairs[:, 0], pairs[:, 1]


class Semivariogram(NamedTuple):
    """A binned semivariogram and the model fitted to it.

    Attributes
    ----------
    lag : (B,) float64
        Mean separation within each bin, in metres.
    gamma : (B,) float64
        Mean semivariance in the bin, in squared value units.
    counts : (B,) int64
        Pairs in the bin. The short-range bins are the sparse ones, and the
        nugget is read from them, so this is worth looking at before
        trusting the fit.
    sigma : (B,) float64
        Uncertainty on each `gamma`, as `gamma * sqrt(2 / count)`. The fit is
        weighted by it, because bin counts differ by orders of magnitude and
        an unweighted fit would let a bin of ten pairs outvote one of ten
        thousand.
    model : str
        Which of `MODELS` was fitted.
    names : tuple[str, ...]
        That model's parameter names, in order.
    values : (P,) float64
        The fitted parameters, NaN where the fit failed.
    errors : (P,) float64
        One-sigma errors on them, from the fit's covariance.
    chi2_reduced : float
        Weighted misfit per degree of freedom, as elsewhere in the package.
    """

    lag: np.ndarray
    gamma: np.ndarray
    counts: np.ndarray
    sigma: np.ndarray
    model: str
    names: tuple[str, ...]
    values: np.ndarray
    errors: np.ndarray
    chi2_reduced: float

    def get(self, name: str) -> float:
        """One fitted parameter by name, erroring if this model has no such
        parameter -- `sill` and `rng` do not exist for `power_law`."""
        if name not in self.names:
            raise ValueError(
                f"no parameter {name!r}; the {self.model} model has "
                f"{', '.join(self.names)}"
            )
        return float(self.values[self.names.index(name)])

    def get_error(self, name: str) -> float:
        if name not in self.names:
            raise ValueError(
                f"no parameter {name!r}; the {self.model} model has "
                f"{', '.join(self.names)}"
            )
        return float(self.errors[self.names.index(name)])

    @property
    def sill(self) -> float:
        """Total sill: the nugget plus the partial sill, which for a
        stationary field is its variance. Raises for `power_law`, which has
        no sill -- that is the point of it."""
        if "psill" not in self.names:
            raise ValueError(
                f"the {self.model} model has no sill; it does not level off"
            )
        return self.get("psill") + self.get("nugget")

    @property
    def noise(self) -> float:
        """Per-site noise as a one-sigma value, the square root of the
        nugget. This is the number that belongs in `errors`: the part of a
        site's value that its neighbours do not share.

        NaN where the fitted nugget came out negative, which means the curve
        gave no evidence of a noise floor rather than that there is none.

        Only as good as the model. The nugget is an extrapolation of the
        fitted shape back to zero separation, so a model too steep at the
        origin eats into it: on a smooth field, `exponential` returns about
        0.8 of the noise that `gaussian` recovers correctly. Compare
        `chi2_reduced` across models before trusting this number.
        """
        nugget = self.get("nugget")
        return float(np.sqrt(nugget)) if nugget > 0 else float("nan")

    def evaluate(self, lag: ArrayLike) -> np.ndarray:
        """The fitted model at any separation."""
        return MODELS[self.model][0](np.asarray(lag, dtype=np.float64), *self.values)

    @property
    def structure_function(self) -> np.ndarray:
        """`2 * gamma`, the convention of the turbulence literature."""
        return 2.0 * self.gamma

    def __repr__(self):
        pairs = ", ".join(f"{n}={v:.4g}" for n, v in zip(self.names, self.values))
        return (
            f"<Semivariogram {len(self.lag)} bins, {int(self.counts.sum()):,}"
            f" pairs, {self.model}: {pairs}, chi2r {self.chi2_reduced:.2f}>"
        )


def _bin_pairs_(distance, semivariance, n_bins, log_bins, floor_pairs=30):
    """Mean lag, mean semivariance and count per distance bin.

    Log-spaced by default: the nugget and the short-range shape are what a
    semivariogram is read for, and uniform bins put almost no resolution
    there. Fifteen uniform bins over a 100 km scene make the first bin
    0-6.7 km wide, which would swallow the whole of the regime Hanssen
    attributes to noise.
    """
    hi = float(distance.max())
    if log_bins:
        # Start where there are pairs to bin. The very shortest separations
        # hold a handful of pairs each, and bins spent down there are bins
        # not spent on the range that is actually resolved.
        floor = float(
            np.partition(distance, min(floor_pairs, len(distance) - 1))[
                min(floor_pairs, len(distance) - 1)
            ]
        )
        edges = np.geomspace(max(floor, 1e-9), hi, n_bins + 1)
    else:
        edges = np.linspace(0.0, hi, n_bins + 1)
    edges[-1] *= 1.0 + 1e-9  # close the last bin, as np.histogram does

    which = np.digitize(distance, edges) - 1
    keep = (which >= 0) & (which < n_bins)
    which, d, g = which[keep], distance[keep], semivariance[keep]

    counts = np.bincount(which, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        lag = np.bincount(which, weights=d, minlength=n_bins) / counts
        gamma = np.bincount(which, weights=g, minlength=n_bins) / counts
    return lag, gamma, counts.astype(np.int64)


def semivariogram(
    collection,
    *,
    component: str,
    epoch: EpochLike,
    n_pairs: int = 1_000_000,
    n_bins: int = 20,
    log_bins: bool = True,
    min_pairs: int = 30,
    min_distance: float = 0.0,
    max_distance: float | None = None,
    model: str = DEFAULT_MODEL,
    units=None,
    seed: int = 0,
) -> Semivariogram:
    """Semivariogram of one epoch's field.

    Parameters
    ----------
    collection : PointCollection
        The sites to sample. Only one epoch is used.
    component : str
        Which component's field, by name.
    epoch : str | np.datetime64 | datetime.date
        Which epoch, as a date. One epoch at a time: the semivariogram
        describes a spatial field, and averaging epochs would mix screens
        that have nothing to do with each other.
    n_pairs : int
        Pairs to sample before the distance bounds and NaNs cut them down.
    n_bins : int
        Distance bins.
    log_bins : bool
        Space the bins logarithmically. The default, because the nugget is
        read off the short-range end.
    min_pairs : int
        Bins with fewer pairs are dropped before fitting rather than being
        fitted through. Their semivariance is too noisy to carry weight and
        they sit where the nugget is read.
    min_distance, max_distance : float
        Restrict the separations used, in metres.
    model : str
        One of `MODELS`. `power_law` for a field that has not levelled off
        by the edge of the scene, which is the usual case for atmosphere.
    units : {'degrees', 'linear'} | None
        As elsewhere: how to read the coordinates. Inferred from the CRS
        when None.
    seed : int
        For the pair sampling, so a result can be reproduced.

    Returns
    -------
    Semivariogram
        Binned curve and the fitted model. `noise` is the per-site
        one-sigma, which is what this is usually computed for.

    Notes
    -----
    Sites whose value is NaN at this epoch are dropped before pairing.

    The fit is weighted by `gamma * sqrt(2 / count)`, the uncertainty of a
    mean of squares, and reports `chi2_reduced` on the same convention as
    the rest of the package.
    """
    try:
        from scipy.optimize import curve_fit
    except ImportError as e:  # pragma: no cover - scipy is a dependency
        raise ImportError(f"semivariogram needs scipy ({e})") from e

    if model not in MODELS:
        raise ValueError(f"no model {model!r}; use one of {', '.join(MODELS)}")
    function, names = MODELS[model]

    field = collection.get_field(component=component, epoch=epoch)
    finite = np.isfinite(field)
    if finite.sum() < 2:
        raise ValueError(
            f"epoch {epoch} has {int(finite.sum())} finite site(s); a "
            f"semivariogram needs at least two"
        )

    x, y = collection.x[finite], collection.y[finite]
    values = field[finite]
    if collection._coord_units_(units) == "degrees":
        per_x, per_y = collection._degree_scales_(float(np.median(y)))
    else:
        scale = collection._linear_units_()
        per_x = per_y = scale

    i, j, distance = sample_pairs(
        x,
        y,
        n_pairs=n_pairs,
        min_distance=min_distance,
        max_distance=max_distance,
        metres_per_x=per_x,
        metres_per_y=per_y,
        seed=seed,
    )
    if len(distance) < min_pairs:
        raise ValueError(
            f"only {len(distance)} usable pairs; raise n_pairs or widen the "
            f"distance bounds"
        )

    semivariance = 0.5 * (values[i] - values[j]) ** 2
    lag, gamma, counts = _bin_pairs_(distance, semivariance, n_bins, log_bins)

    # The uncertainty of a mean of squares, which is what weights the fit
    with np.errstate(invalid="ignore", divide="ignore"):
        sigma = gamma * np.sqrt(2.0 / counts)
    usable = (counts >= min_pairs) & np.isfinite(gamma) & (sigma > 0)
    if usable.sum() <= len(names):
        raise ValueError(
            f"{int(usable.sum())} usable bin(s) for a {len(names)}-parameter "
            f"model; lower min_pairs, lower n_bins or raise n_pairs"
        )

    start, lower, upper = _starting_point_(model, lag[usable], gamma[usable])
    values_out = np.full(len(names), np.nan)
    errors_out = np.full(len(names), np.nan)
    chi2 = float("nan")
    try:
        popt, pcov = curve_fit(
            function,
            lag[usable],
            gamma[usable],
            p0=start,
            sigma=sigma[usable],
            absolute_sigma=True,
            bounds=(lower, upper),
            maxfev=20_000,
        )
    except (RuntimeError, ValueError):
        pass  # reported as NaN, as a failed trajectory fit is
    else:
        values_out = np.asarray(popt, dtype=np.float64)
        errors_out = np.sqrt(np.diag(pcov))
        residual = (gamma[usable] - function(lag[usable], *popt)) / sigma[usable]
        dof = int(usable.sum()) - len(names)
        chi2 = float(np.sum(residual**2) / dof) if dof > 0 else float("nan")

    return Semivariogram(
        lag=lag,
        gamma=gamma,
        counts=counts,
        sigma=sigma,
        model=model,
        names=names,
        values=values_out,
        errors=errors_out,
        chi2_reduced=chi2,
    )


def _starting_point_(model, lag, gamma):
    """Data-based starting values and bounds, so the fit opens near the
    answer rather than at scipy's all-ones."""
    near = float(gamma[np.argmin(lag)])
    top = float(np.nanmax(gamma))
    span = float(np.nanmax(lag))
    if model == "power_law":
        # slope of a straight line through log-log, for the exponent
        ok = (lag > 0) & (gamma > 0)
        exponent = 1.0
        if ok.sum() >= 2:
            exponent = float(np.polyfit(np.log(lag[ok]), np.log(gamma[ok]), 1)[0])
        exponent = float(np.clip(exponent, 0.05, 3.0))
        scale = max(top / span**exponent, 1e-12)
        return (
            [max(near, 0.0), scale, exponent],
            [0.0, 0.0, 0.0],
            [np.inf, np.inf, 4.0],
        )
    return (
        [max(top - near, 0.0), max(near, 0.0), 0.5 * span],
        [0.0, 0.0, 1e-9],
        [np.inf, np.inf, np.inf],
    )


# end of file
