"""XGBoost models trained on the same features as the linear ones."""

from collections.abc import Iterator
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import xgboost as xgb

from dvf_robust._types import FloatArray

OBJECTIVES = {
    "XGB squared": "reg:squarederror",
    "XGB pseudo-Huber": "reg:pseudohubererror",
    "XGB absolute": "reg:absoluteerror",
}


@dataclass(frozen=True, slots=True)
class TreeParams:
    """Hyper-parameters tuned by random search (recipe 12.51 of the guide)."""

    max_depth: int = 8
    min_child_weight: float = 20.0
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0


@dataclass(frozen=True, slots=True)
class BoostingSettings:
    """Settings that are fixed rather than tuned."""

    learning_rate: float = 0.05
    max_rounds: int = 2000
    patience: int = 50
    huber_slope: float = 0.4
    n_threads: int = 4
    seed: int = 0


@dataclass(frozen=True, slots=True)
class BoostedModel:
    """A trained booster and the number of trees it uses."""

    booster: xgb.Booster
    n_rounds: int

    def predict(self, features: pd.DataFrame) -> FloatArray:
        """Return the predicted log prices."""
        raw = self.booster.predict(
            xgb.DMatrix(features), iteration_range=(0, self.n_rounds)
        )
        return np.asarray(raw, dtype=np.float64)


def random_params(rng: np.random.Generator, n_draws: int) -> Iterator[TreeParams]:
    """Yield random hyper-parameters, penalties being drawn on a log scale."""
    for _ in range(n_draws):
        yield TreeParams(
            max_depth=int(rng.integers(4, 11)),
            min_child_weight=float(np.exp(rng.uniform(np.log(5), np.log(200)))),
            subsample=float(rng.uniform(0.5, 0.9)),
            colsample_bytree=float(rng.uniform(0.5, 0.9)),
            reg_lambda=float(np.exp(rng.uniform(np.log(0.1), np.log(30)))),
        )


def _native_params(
    objective: str, params: TreeParams, settings: BoostingSettings
) -> dict[str, object]:
    slope = {"huber_slope": settings.huber_slope} if "huber" in objective else {}
    return {
        "objective": objective,
        **slope,
        "eval_metric": "mae",
        "tree_method": "hist",
        "learning_rate": settings.learning_rate,
        "nthread": settings.n_threads,
        "seed": settings.seed,
        **asdict(params),
    }


def train_with_early_stopping(
    train: tuple[pd.DataFrame, FloatArray],
    validation: tuple[pd.DataFrame, FloatArray],
    objective: str,
    params: TreeParams,
    settings: BoostingSettings,
) -> BoostedModel:
    """Add trees until the validation MAE stops improving."""
    booster = xgb.train(
        _native_params(objective, params, settings),
        xgb.DMatrix(train[0], label=train[1]),
        num_boost_round=settings.max_rounds,
        evals=[(xgb.DMatrix(validation[0], label=validation[1]), "validation")],
        early_stopping_rounds=settings.patience,
        verbose_eval=False,
    )
    return BoostedModel(booster, booster.best_iteration + 1)


def train_fixed_rounds(
    train: tuple[pd.DataFrame, FloatArray],
    n_rounds: int,
    objective: str,
    params: TreeParams,
    settings: BoostingSettings,
) -> BoostedModel:
    """Train a chosen number of trees, without any validation data."""
    booster = xgb.train(
        _native_params(objective, params, settings),
        xgb.DMatrix(train[0], label=train[1]),
        num_boost_round=n_rounds,
    )
    return BoostedModel(booster, n_rounds)
