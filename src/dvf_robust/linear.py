"""Linear estimators: M-estimators by IRLS and high-breakdown fits."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from dvf_robust._types import BoolArray, FloatArray
from dvf_robust.errors import FitError
from dvf_robust.losses import (
    Absolute,
    Cauchy,
    Huber,
    LogCosh,
    Loss,
    Tukey,
    Welsch,
    mad_scale,
)

_MIN_SCALE = 1e-12
# Keeps the random search independent of the folds, which use the same seed.
_SEARCH_STREAM = 2


@dataclass(frozen=True, slots=True)
class LinearFit:
    """A fitted linear model y = X coef (X contains the constant column).

    Attributes:
        coef: One coefficient per column of the design matrix.
        scale: Robust scale of the training residuals.
        iterations: Number of IRLS passes (or concentration steps).
        converged: Whether the tolerance was reached before the last pass.
    """

    coef: FloatArray
    scale: float
    iterations: int
    converged: bool

    def predict(self, x: FloatArray) -> FloatArray:
        """Return the fitted values for the rows of x."""
        return x @ self.coef


class LinearEstimator(Protocol):
    """Anything that can fit a linear model."""

    def fit(self, x: FloatArray, y: FloatArray) -> LinearFit:
        """Fit the model on a design matrix and a target."""
        ...


def solve_weighted(x: FloatArray, y: FloatArray, weights: FloatArray) -> FloatArray:
    """Solve weighted least squares through scaled normal equations.

    Columns are rescaled first, so that units do not damage the conditioning.
    A rank-deficient system gets its minimum-norm solution.
    """
    weighted = x * weights[:, None]
    gram = x.T @ weighted
    norms = np.sqrt(np.diag(gram))
    norms = np.where(norms > 0.0, norms, 1.0)
    scaled = gram / np.outer(norms, norms)
    solution = np.linalg.lstsq(scaled, weighted.T @ y / norms, rcond=1e-12)[0]
    return np.asarray(solution / norms, dtype=np.float64)


def irls(  # noqa: PLR0913 - these are the settings of the algorithm itself
    x: FloatArray,
    y: FloatArray,
    loss: Loss,
    *,
    start: FloatArray,
    fixed_scale: float | None = None,
    tolerance: float = 1e-6,
    max_iterations: int = 200,
) -> LinearFit:
    """Run iteratively reweighted least squares (definition 7.14 of the guide).

    Args:
        x: Design matrix, constant column included.
        y: Target.
        loss: Loss applied to the standardised residuals.
        start: Initial coefficients. They matter when the loss is not convex.
        fixed_scale: Scale kept during the whole run. By default the MAD of the
            residuals is recomputed at each pass.
        tolerance: Largest change of a fitted value, in units of the scale,
            accepted as convergence.
        max_iterations: Maximum number of passes.

    Raises:
        FitError: If the scale collapses to zero or no weight is positive.
    """
    coef = start
    fitted = x @ coef
    scale = fixed_scale or mad_scale(y - fitted)
    for iteration in range(1, max_iterations + 1):
        if scale < _MIN_SCALE:
            raise FitError("residual scale is zero: more than half the fit is exact")
        weights = loss.weight((y - fitted) / scale)
        if not weights.any():
            raise FitError("every observation has weight zero: bad starting point")
        coef = solve_weighted(x, y, weights)
        previous, fitted = fitted, x @ coef
        change = float(np.max(np.abs(fitted - previous))) / scale
        scale = fixed_scale or mad_scale(y - fitted)
        if change < tolerance:
            return LinearFit(coef, scale, iteration, converged=True)
    return LinearFit(coef, scale, max_iterations, converged=False)


def least_squares(x: FloatArray, y: FloatArray) -> FloatArray:
    """Return the ordinary least-squares coefficients."""
    return solve_weighted(x, y, np.ones_like(y))


def leverages(x: FloatArray) -> FloatArray:
    """Return the diagonal of the hat matrix (definition 5.22 of the guide).

    >>> import numpy as np
    >>> x = np.column_stack([np.ones(5), np.arange(1.0, 6.0)])
    >>> leverages(x).round(3).tolist()
    [0.6, 0.3, 0.2, 0.3, 0.6]
    """
    orthonormal = np.linalg.qr(x)[0]
    return np.asarray(np.sum(orthonormal**2, axis=1), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class LeastSquares:
    """Ordinary least squares, the non-robust reference."""

    def fit(self, x: FloatArray, y: FloatArray) -> LinearFit:
        """Fit by the normal equations."""
        coef = least_squares(x, y)
        return LinearFit(coef, mad_scale(y - x @ coef), 1, converged=True)


@dataclass(frozen=True, slots=True)
class MEstimator:
    """M-estimator started from least squares, or from Huber if asked.

    The guide recommends the Huber start for losses that are not convex.
    """

    loss: Loss
    huber_start: bool = False
    tolerance: float = 1e-4

    def fit(self, x: FloatArray, y: FloatArray) -> LinearFit:
        """Fit by IRLS, the scale being re-estimated at each pass."""
        start = least_squares(x, y)
        if self.huber_start:
            start = irls(x, y, Huber(), start=start, tolerance=self.tolerance).coef
        return irls(x, y, self.loss, start=start, tolerance=self.tolerance)


@dataclass(frozen=True, slots=True)
class SearchSettings:
    """Random search shared by the high-breakdown estimators.

    Attributes:
        n_subsets: Number of random minimal subsets tried.
        n_kept: Number of best candidates refined on the whole sample.
        screening_size: Size of the subsample used to compare candidates.
        max_steps: Maximum number of refinement steps.
        seed: Seed of the generator.
    """

    n_subsets: int = 1000
    n_kept: int = 10
    screening_size: int = 5_000
    max_steps: int = 100
    seed: int = 0


def _candidate_fits(
    x: FloatArray, y: FloatArray, settings: SearchSettings
) -> tuple[FloatArray, FloatArray, list[FloatArray]]:
    """Return a screening subsample and one exact fit per random subset."""
    rng = np.random.default_rng([settings.seed, _SEARCH_STREAM])
    n_rows, n_columns = x.shape
    if n_rows < 2 * n_columns:
        raise FitError(f"{n_rows} rows are too few for {n_columns} coefficients")
    size = min(settings.screening_size, n_rows)
    screening = rng.choice(n_rows, size=size, replace=False)
    x_screen, y_screen = x[screening], y[screening]
    candidates = []
    for _ in range(settings.n_subsets):
        subset = rng.choice(size, size=n_columns, replace=False)
        candidates.append(least_squares(x_screen[subset], y_screen[subset]))
    return x_screen, y_screen, candidates


def _half_with_smallest_residuals(residuals: FloatArray, n_columns: int) -> BoolArray:
    """Select the h = (n + p + 1) // 2 observations closest to the fit."""
    size = (len(residuals) + n_columns + 1) // 2
    squared = residuals**2
    selected = np.zeros(len(residuals), dtype=np.bool_)
    selected[np.argpartition(squared, size - 1)[:size]] = True
    return selected


def _concentrate(
    x: FloatArray, y: FloatArray, coef: FloatArray, n_steps: int
) -> tuple[FloatArray, float, int, bool]:
    """Apply C-steps: refit on the half that is closest to the current fit."""
    objective = np.inf
    for step in range(1, n_steps + 1):
        half = _half_with_smallest_residuals(y - x @ coef, x.shape[1])
        coef = least_squares(x[half], y[half])
        residuals = y - x @ coef
        kept = _half_with_smallest_residuals(residuals, x.shape[1])
        previous, objective = objective, float(np.sum(residuals[kept] ** 2))
        if previous - objective <= 1e-9 * objective:
            return coef, objective, step, True
    return coef, objective, n_steps, False


@dataclass(frozen=True, slots=True)
class LeastTrimmedSquares:
    """Least trimmed squares: minimise the sum of the h smallest squares.

    The algorithm is FAST-LTS (Rousseeuw and Van Driessen): two C-steps on each
    random start, then full convergence for the best ones. With 17 columns and
    40 % of bad rows, a random subset is clean once in 6,000 draws, so the least
    absolute deviations fit is added to the starts, as DetLTS does with other
    robust pilots.
    """

    settings: SearchSettings = field(default_factory=SearchSettings)

    def fit(self, x: FloatArray, y: FloatArray) -> LinearFit:
        """Fit with a breakdown point close to 50 %."""
        x_screen, y_screen, candidates = _candidate_fits(x, y, self.settings)
        pilot = MEstimator(Absolute()).fit(x_screen, y_screen).coef
        candidates.append(pilot)
        screened = [_concentrate(x_screen, y_screen, c, 2)[:2] for c in candidates]
        screened.sort(key=lambda pair: pair[1])
        refined = [
            _concentrate(x, y, coef, self.settings.max_steps)
            for coef, _ in screened[: self.settings.n_kept]
        ]
        coef, _, steps, converged = min(refined, key=lambda result: result[1])
        return LinearFit(coef, mad_scale(y - x @ coef), steps, converged)


@dataclass(frozen=True, slots=True)
class Ransac:
    """RANSAC: keep the minimal-subset fit with most inliers, then refit.

    Attributes:
        settings: Random search settings.
        threshold: Inlier threshold in units of a preliminary robust scale,
            the MAD of the Huber residuals.
    """

    settings: SearchSettings = field(default_factory=SearchSettings)
    threshold: float = 2.5

    def fit(self, x: FloatArray, y: FloatArray) -> LinearFit:
        """Fit least squares on the largest consensus set found."""
        limit = self.threshold * MEstimator(Huber()).fit(x, y).scale
        x_screen, y_screen, candidates = _candidate_fits(x, y, self.settings)
        best = max(
            candidates,
            key=lambda coef: int(np.sum(np.abs(y_screen - x_screen @ coef) < limit)),
        )
        inliers = np.abs(y - x @ best) < limit
        coef = least_squares(x[inliers], y[inliers])
        return LinearFit(coef, mad_scale(y - x @ coef), 1, converged=True)


@dataclass(frozen=True, slots=True)
class MMEstimator:
    """High-breakdown start (LTS), then Tukey IRLS with the LTS scale fixed."""

    start: LeastTrimmedSquares = field(default_factory=LeastTrimmedSquares)
    loss: Loss = field(default_factory=Tukey)
    tolerance: float = 1e-4

    def fit(self, x: FloatArray, y: FloatArray) -> LinearFit:
        """Fit the two stages one after the other."""
        first = self.start.fit(x, y)
        return irls(
            x,
            y,
            self.loss,
            start=first.coef,
            fixed_scale=first.scale,
            tolerance=self.tolerance,
        )


def guide_estimators(seed: int) -> Mapping[str, LinearEstimator]:
    """Return every linear approach described in chapter 7 of the guide."""
    search = SearchSettings(seed=seed)
    return {
        "OLS": LeastSquares(),
        "Huber": MEstimator(Huber()),
        "L1": MEstimator(Absolute()),
        "log-cosh": MEstimator(LogCosh()),
        "Cauchy": MEstimator(Cauchy(), huber_start=True),
        "Welsch": MEstimator(Welsch(), huber_start=True),
        "Tukey": MEstimator(Tukey(), huber_start=True),
        "RANSAC": Ransac(search),
        "LTS": LeastTrimmedSquares(search),
        "MM": MMEstimator(LeastTrimmedSquares(search)),
    }


__all__ = [
    "LeastSquares",
    "LeastTrimmedSquares",
    "LinearEstimator",
    "LinearFit",
    "MEstimator",
    "MMEstimator",
    "Ransac",
    "SearchSettings",
    "guide_estimators",
    "irls",
    "least_squares",
    "leverages",
    "solve_weighted",
]
