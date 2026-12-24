"""Linear estimators: worked examples of the guide and breakdown."""

import numpy as np
import pytest

from dvf_robust._types import FloatArray
from dvf_robust.errors import FitError
from dvf_robust.linear import (
    LeastTrimmedSquares,
    MEstimator,
    MMEstimator,
    SearchSettings,
    guide_estimators,
    irls,
    least_squares,
)
from dvf_robust.losses import Huber, Tukey

FIVE_POINTS = np.column_stack([np.ones(5), np.arange(1.0, 6.0)])
TRUTH = np.array([1.0, 2.0, -1.0])


def _contaminated(share: float, *, leverage: bool) -> tuple[FloatArray, FloatArray]:
    rng = np.random.default_rng(3)
    x = np.column_stack([np.ones(1000), rng.normal(size=(1000, 2))])
    y = x @ TRUTH + rng.normal(0, 0.1, 1000)
    n_bad = int(share * 1000)
    y[:n_bad] = 50.0
    if leverage:
        x[:n_bad, 1] = 30.0
        y[:n_bad] = -50.0
    return x, y


def test_huber_irls_recovers_the_line_of_example_7_15() -> None:
    y = np.array([2.0, 3, 15, 4, 6])
    fit = irls(
        FIVE_POINTS,
        y,
        Huber(1.0),
        start=least_squares(FIVE_POINTS, y),
        fixed_scale=1.0,
        tolerance=1e-10,
    )
    assert fit.coef == pytest.approx([1.3, 0.9], abs=1e-6)


def test_huber_fails_on_the_leverage_point_of_example_7_17() -> None:
    y = np.array([2.0, 3, 5, 4, 16])
    fit = irls(
        FIVE_POINTS,
        y,
        Huber(1.0),
        start=least_squares(FIVE_POINTS, y),
        fixed_scale=1.0,
        tolerance=1e-10,
    )
    assert fit.coef == pytest.approx([-2 / 3, 2.0], abs=1e-3)


@pytest.mark.parametrize("name", list(guide_estimators(0)))
def test_every_estimator_recovers_clean_coefficients(name: str) -> None:
    x, y = _contaminated(0.0, leverage=False)
    fit = guide_estimators(0)[name].fit(x, y)
    assert fit.coef == pytest.approx(TRUTH, abs=0.03)


@pytest.mark.parametrize(
    "estimator", [LeastTrimmedSquares(), MMEstimator()], ids=["LTS", "MM"]
)
def test_high_breakdown_fits_resist_bad_leverage(
    estimator: LeastTrimmedSquares | MMEstimator,
) -> None:
    x, y = _contaminated(0.3, leverage=True)
    assert estimator.fit(x, y).coef == pytest.approx(TRUTH, abs=0.05)


def test_monotone_m_estimator_breaks_on_bad_leverage() -> None:
    x, y = _contaminated(0.3, leverage=True)
    assert abs(MEstimator(Huber()).fit(x, y).coef[1] - TRUTH[1]) > 1


def test_irls_objective_never_increases_with_a_fixed_scale() -> None:
    x, y = _contaminated(0.2, leverage=False)
    coef, loss, objective, scale = least_squares(x, y), Tukey(), np.inf, 5.0
    for _ in range(20):
        value = float(loss.rho((y - x @ coef) / scale).sum())
        assert value <= objective + 1e-9
        objective = value
        coef = irls(x, y, loss, start=coef, fixed_scale=scale, max_iterations=1).coef


def test_zero_scale_is_reported() -> None:
    x = np.ones((10, 1))
    with pytest.raises(FitError, match="scale is zero"):
        MEstimator(Huber()).fit(x, np.zeros(10))


def test_too_few_rows_is_reported() -> None:
    with pytest.raises(FitError, match="too few"):
        LeastTrimmedSquares(SearchSettings()).fit(FIVE_POINTS[:3], np.ones(3))
