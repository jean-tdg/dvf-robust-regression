"""Inject errors of known kind and share into a table of sales."""

from enum import StrEnum

import numpy as np
import pandas as pd

_SYMBOLIC_PRICE = 1.0
_SURFACE_FACTOR = 100.0


class Contamination(StrEnum):
    """Kind of error injected.

    VERTICAL: the price becomes one euro (outlier in y).
    SURFACE: the surface loses its decimal point and is multiplied by one
    hundred, while the price stays right (outlier in x).
    LEVERAGE: both errors at once, that is a bad leverage point.
    """

    VERTICAL = "vertical"
    SURFACE = "surface"
    LEVERAGE = "leverage"


def contaminate(
    sales: pd.DataFrame,
    kind: Contamination,
    share: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Return a copy of the sales where a random share of rows is wrong.

    Raises:
        ValueError: If the share is not in [0, 0.5).
    """
    if not 0.0 <= share < 0.5:  # noqa: PLR2004 - beyond half, no majority is left
        raise ValueError(f"share must be in [0, 0.5), got {share}")
    n_bad = round(share * len(sales))
    bad = np.zeros(len(sales), dtype=np.bool_)
    bad[rng.choice(len(sales), size=n_bad, replace=False)] = True
    corrupted = sales.copy()
    if kind is not Contamination.SURFACE:
        corrupted["price"] = sales["price"].mask(bad, _SYMBOLIC_PRICE)
    if kind is not Contamination.VERTICAL:
        corrupted["surface"] = sales["surface"].mask(
            bad, sales["surface"] * _SURFACE_FACTOR
        )
    return corrupted
