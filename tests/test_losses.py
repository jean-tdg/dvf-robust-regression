"""Losses: known values of the guide and the theorem behind IRLS."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from dvf_robust.losses import (
    Absolute,
    Cauchy,
    Huber,
    LogCosh,
    Loss,
    Squared,
    Tukey,
    Welsch,
    mad_scale,
)

LOSSES = [Squared(), Huber(), Absolute(), LogCosh(), Cauchy(), Welsch(), Tukey()]
finite = st.floats(-50, 50)


def test_mad_scale_matches_worked_example_7_13() -> None:
    assert mad_scale(np.array([1.0, 2, 3, 4, 20])) == pytest.approx(1.4826)


def test_tukey_ignores_residuals_beyond_its_constant() -> None:
    assert Tukey().weight(np.array([4.7, -100.0])).tolist() == [0.0, 0.0]


def test_huber_weight_is_capped_influence() -> None:
    weights = Huber(2.0).weight(np.array([1.0, 17.0]))
    assert weights == pytest.approx([1.0, 2 / 17])


@pytest.mark.parametrize("loss", LOSSES, ids=lambda loss: type(loss).__name__)
def test_weight_is_derivative_of_rho_over_residual(loss: Loss) -> None:
    u, step = np.array([-3.1, -0.7, 0.4, 2.2, 6.0]), 1e-6
    slope = (loss.rho(u + step) - loss.rho(u - step)) / (2 * step)
    assert loss.weight(u) * u == pytest.approx(slope, abs=1e-6)


@pytest.mark.parametrize("loss", LOSSES, ids=lambda loss: type(loss).__name__)
@given(x=finite, y=finite)
def test_parabola_majorises_the_loss(loss: Loss, x: float, y: float) -> None:
    # Theorem 7.18: rho(x) <= rho(y) + omega(y) (x^2 - y^2) / 2.
    a, b = np.array([x]), np.array([y])
    bound = loss.rho(b) + 0.5 * loss.weight(b) * (a**2 - b**2)
    slack = 1e-9 * (1 + abs(bound[0]) + 0.5 * loss.weight(b)[0] * y**2)
    assert loss.rho(a)[0] <= bound[0] + slack
