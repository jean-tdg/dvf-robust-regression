"""Error measures, on the log scale and in euros."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from dvf_robust._types import BoolArray, FloatArray

_CLOSE = 0.20


def regression_metrics(
    log_true: FloatArray, log_predicted: FloatArray
) -> dict[str, float]:
    """Return the metrics reported for every model.

    ``rmse_log`` and ``r2_log`` square the errors and are dominated by absurd
    prices; the others are medians, absolute errors or shares.
    """
    error = log_true - log_predicted
    price, predicted = np.exp(log_true), np.exp(log_predicted)
    euros = np.abs(price - predicted)
    relative = euros / price
    total = float(np.sum((log_true - log_true.mean()) ** 2))
    return {
        "mae_log": float(np.mean(np.abs(error))),
        "medae_log": float(np.median(np.abs(error))),
        "rmse_log": float(np.sqrt(np.mean(error**2))),
        "r2_log": 1.0 - float(np.sum(error**2)) / total,
        "bias_log": float(np.median(error)),
        "mae_eur": float(np.mean(euros)),
        "medae_eur": float(np.median(euros)),
        "mdape": float(np.median(relative)),
        "within_20pct": float(np.mean(relative <= _CLOSE)),
    }


def relative_errors(price: FloatArray, predicted: FloatArray) -> dict[str, float]:
    """Return the median relative error and the share of close predictions.

    Unlike the log errors, they accept a negative prediction.
    """
    relative = np.abs(predicted - price) / price
    return {
        "mdape": float(np.median(relative)),
        "within_20pct": float(np.mean(relative <= _CLOSE)),
    }


def plausible_sales(sales: pd.DataFrame, bounds: tuple[float, float]) -> BoolArray:
    """Flag the sales whose price per square metre lies within the bounds."""
    unit_price = (sales["price"] / sales["surface"]).to_numpy(dtype=np.float64)
    return (unit_price >= bounds[0]) & (unit_price <= bounds[1])


def cluster_bootstrap_difference(
    difference: FloatArray,
    clusters: Sequence[str] | pd.Series,
    *,
    n_draws: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Return a mean difference and its 95 % interval, resampling clusters.

    Sales of one commune share the same location error, so whole communes are
    drawn rather than individual sales.
    """
    grouped = pd.Series(difference).groupby(np.asarray(clusters))
    sums = grouped.sum().to_numpy(dtype=np.float64)
    sizes = grouped.size().to_numpy(dtype=np.float64)
    n_clusters = len(sums)
    weights = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), n_draws)
    draws = (weights @ sums) / (weights @ sizes)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(np.mean(difference)), float(low), float(high)
