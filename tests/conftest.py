"""Shared fixtures: a raw DVF extract and a synthetic table of sales."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sales() -> pd.DataFrame:
    """Return 3,000 synthetic sales following a known log-linear rule."""
    rng = np.random.default_rng(7)
    size = 3000
    commune_number = rng.integers(1, 21, size)
    commune = pd.Series(commune_number).map("01{:03d}".format)
    surface = np.exp(rng.normal(4.3, 0.4, size)).round() + 9
    level = 7.5 + 0.05 * commune_number
    price = np.exp(level + np.log(surface) + rng.normal(0, 0.2, size))
    days = rng.integers(0, 300, size)
    return pd.DataFrame(
        {
            "date": pd.Timestamp("2025-01-01") + pd.to_timedelta(days, unit="D"),
            "price": price,
            "surface": surface,
            "rooms": np.clip((surface // 25).astype(float), 1, 8),
            "land": np.where(rng.random(size) < 0.5, 400.0, 0.0),
            "n_outbuildings": rng.integers(0, 3, size).astype(float),
            "n_lots": rng.integers(0, 2, size).astype(float),
            "is_house": rng.random(size) < 0.5,
            "department": "01",
            "commune": commune,
            "section": commune + "0000A",
        }
    )
