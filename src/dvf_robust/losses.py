"""Robust losses of chapter 7 of the guide, with their IRLS weights.

Every loss is written for residuals already divided by a robust scale, so the
default constants are the ones giving 95 % efficiency under Gaussian noise.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from dvf_robust._types import FloatArray

MAD_TO_SIGMA = 1.4826
_L1_FLOOR = 1e-6


class Loss(Protocol):
    """A loss rho and its weight function omega(u) = rho'(u) / u."""

    def rho(self, u: FloatArray) -> FloatArray:
        """Return the loss of each standardised residual."""
        ...

    def weight(self, u: FloatArray) -> FloatArray:
        """Return the IRLS weight of each standardised residual."""
        ...


@dataclass(frozen=True, slots=True)
class Squared:
    """Least squares: every observation has weight one."""

    def rho(self, u: FloatArray) -> FloatArray:
        """Return u^2 / 2."""
        return 0.5 * u**2

    def weight(self, u: FloatArray) -> FloatArray:
        """Return one everywhere."""
        return np.ones_like(u)


@dataclass(frozen=True, slots=True)
class Huber:
    """Quadratic up to delta, then linear (convex)."""

    delta: float = 1.345

    def rho(self, u: FloatArray) -> FloatArray:
        """Return the Huber loss."""
        size = np.abs(u)
        linear = self.delta * size - 0.5 * self.delta**2
        return np.where(size <= self.delta, 0.5 * u**2, linear)

    def weight(self, u: FloatArray) -> FloatArray:
        """Return min(1, delta / |u|)."""
        return self.delta / np.maximum(np.abs(u), self.delta)


@dataclass(frozen=True, slots=True)
class Absolute:
    """Least absolute deviations, smoothed below a tiny floor (convex)."""

    floor: float = _L1_FLOOR

    def rho(self, u: FloatArray) -> FloatArray:
        """Return |u|, replaced by a parabola below the floor."""
        size = np.abs(u)
        parabola = 0.5 * u**2 / self.floor + 0.5 * self.floor
        return np.where(size <= self.floor, parabola, size)

    def weight(self, u: FloatArray) -> FloatArray:
        """Return 1 / max(|u|, floor)."""
        return 1.0 / np.maximum(np.abs(u), self.floor)


@dataclass(frozen=True, slots=True)
class LogCosh:
    """A smooth version of Huber (convex)."""

    def rho(self, u: FloatArray) -> FloatArray:
        """Return log cosh u, written so that it cannot overflow."""
        size = np.abs(u)
        return np.asarray(
            size + np.log1p(np.exp(-2.0 * size)) - np.log(2.0), dtype=np.float64
        )

    def weight(self, u: FloatArray) -> FloatArray:
        """Return tanh(u) / u, extended by one at zero."""
        size = np.maximum(np.abs(u), 1e-8)
        return np.tanh(size) / size


@dataclass(frozen=True, slots=True)
class Cauchy:
    """Logarithmic growth (redescending, not convex)."""

    c: float = 2.385

    def rho(self, u: FloatArray) -> FloatArray:
        """Return c^2/2 log(1 + u^2/c^2)."""
        return 0.5 * self.c**2 * np.log1p((u / self.c) ** 2)

    def weight(self, u: FloatArray) -> FloatArray:
        """Return 1 / (1 + u^2/c^2)."""
        return 1.0 / (1.0 + (u / self.c) ** 2)


@dataclass(frozen=True, slots=True)
class Welsch:
    """Bounded loss with exponentially vanishing weights (not convex)."""

    c: float = 2.985

    def rho(self, u: FloatArray) -> FloatArray:
        """Return c^2/2 (1 - exp(-u^2/c^2))."""
        return -0.5 * self.c**2 * np.expm1(-((u / self.c) ** 2))

    def weight(self, u: FloatArray) -> FloatArray:
        """Return exp(-u^2/c^2)."""
        return np.asarray(np.exp(-((u / self.c) ** 2)), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Tukey:
    """Tukey's biweight: weight exactly zero beyond c (not convex)."""

    c: float = 4.685

    def rho(self, u: FloatArray) -> FloatArray:
        """Return the biweight loss, constant beyond c."""
        inside = np.clip(1.0 - (u / self.c) ** 2, 0.0, None)
        return self.c**2 / 6.0 * (1.0 - inside**3)

    def weight(self, u: FloatArray) -> FloatArray:
        """Return (1 - u^2/c^2)^2 inside [-c, c] and zero outside."""
        return np.clip(1.0 - (u / self.c) ** 2, 0.0, None) ** 2


def mad_scale(residuals: FloatArray) -> float:
    """Return 1.4826 times the median absolute deviation of the residuals.

    >>> import numpy as np
    >>> mad_scale(np.array([1.0, 2.0, 3.0, 4.0, 20.0]))
    1.4826
    """
    centre = np.median(residuals)
    return float(MAD_TO_SIGMA * np.median(np.abs(residuals - centre)))
