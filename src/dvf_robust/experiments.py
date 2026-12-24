"""The experiments: validation, construction steps, search, stress and final test."""

import logging
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from dvf_robust._types import FloatArray
from dvf_robust.boosting import (
    OBJECTIVES,
    BoostingSettings,
    TreeParams,
    random_params,
    train_fixed_rounds,
    train_with_early_stopping,
)
from dvf_robust.config import Fold, StudyConfig
from dvf_robust.contamination import Contamination, contaminate
from dvf_robust.features import (
    LINEAR_COLUMNS,
    EncodingSettings,
    build_features,
    linear_design,
    log_price,
)
from dvf_robust.linear import (
    LeastSquares,
    LinearEstimator,
    MEstimator,
    MMEstimator,
    guide_estimators,
    least_squares,
    leverages,
)
from dvf_robust.losses import Huber, Tukey
from dvf_robust.metrics import plausible_sales, regression_metrics, relative_errors

logger = logging.getLogger(__name__)

_STRESS_ROUNDS = 300
_STRESS_STREAM = 1
_LOCATION = ["enc_department", "enc_commune", "enc_section"]
_NO_LOCATION = [*_LOCATION, "commune_size"]


@dataclass(frozen=True, slots=True)
class Split:
    """Features and targets of one chronological split."""

    train_features: pd.DataFrame
    train_target: FloatArray
    later_features: pd.DataFrame
    later_target: FloatArray
    later_sales: pd.DataFrame


def make_split(sales: pd.DataFrame, fold: Fold, seed: int) -> Split:
    """Cut the sales at the fold dates and build the features."""
    train = sales[sales["date"] < pd.Timestamp(fold.start)]
    later = sales[
        sales["date"].between(
            pd.Timestamp(fold.start), pd.Timestamp(fold.end), inclusive="left"
        )
    ]
    return split_from_tables(train, later, seed)


def split_from_tables(train: pd.DataFrame, later: pd.DataFrame, seed: int) -> Split:
    """Build the features of a training table and of a later table."""
    train_features, later_features = build_features(
        train, later, EncodingSettings(seed=seed)
    )
    return Split(
        train_features, log_price(train), later_features, log_price(later), later
    )


def _fit_linear(split: Split, estimator: LinearEstimator) -> dict[str, object]:
    began = time.perf_counter()
    fit = estimator.fit(linear_design(split.train_features), split.train_target)
    return {
        "prediction": fit.predict(linear_design(split.later_features)),
        "seconds": time.perf_counter() - began,
        "iterations": fit.iterations,
        "converged": fit.converged,
        "scale": fit.scale,
        "coef": fit.coef,
    }


def _sensitivity_estimators() -> dict[str, LinearEstimator]:
    """Return variants of the tuning constants around the guide's values."""
    return {
        "Huber d=1.0": MEstimator(Huber(1.0)),
        "Huber d=2.0": MEstimator(Huber(2.0)),
        "Tukey c=3.0": MEstimator(Tukey(3.0), huber_start=True),
        "Tukey c=6.0": MEstimator(Tukey(6.0), huber_start=True),
    }


def cross_validate_linear(sales: pd.DataFrame, config: StudyConfig) -> pd.DataFrame:
    """Evaluate every linear approach on the forward-chaining folds."""
    estimators = {**guide_estimators(config.seed), **_sensitivity_estimators()}
    rows = []
    for number, fold in enumerate(config.folds, start=1):
        split = make_split(sales, fold, config.seed)
        for name, estimator in estimators.items():
            result = _fit_linear(split, estimator)
            metrics = regression_metrics(split.later_target, _array(result))
            logger.info("fold %d %s mae=%.4f", number, name, metrics["mae_log"])
            details = {k: result[k] for k in ("seconds", "iterations", "converged")}
            rows.append({"fold": number, "model": name, **metrics, **details})
    return pd.DataFrame(rows)


def _plain_design(features: pd.DataFrame, left_out: list[str]) -> FloatArray:
    kept = features.drop(columns=left_out).to_numpy(dtype=np.float64)
    return np.column_stack([np.ones(len(features)), kept])


def _raw_design(sales: pd.DataFrame) -> FloatArray:
    columns = ["surface", "rooms", "is_house", "land", "n_outbuildings", "n_lots"]
    table = sales[columns].to_numpy(dtype=np.float64)
    month = sales["date"].dt.month.to_numpy(dtype=np.float64)
    return np.column_stack([np.ones(len(sales)), table, month])


def construction_steps(sales: pd.DataFrame, config: StudyConfig) -> pd.DataFrame:
    """Build the linear regression one step at a time on the validation folds.

    The first step predicts the price in euros and can give a negative price, so
    the steps are compared with relative errors in euros and not with log errors.
    """
    rows = []
    for number, fold in enumerate(config.folds, start=1):
        split = make_split(sales, fold, config.seed)
        earlier = sales[sales["date"] < pd.Timestamp(fold.start)]
        train, later = split.train_features, split.later_features
        price = split.later_sales["price"].to_numpy(dtype=np.float64)
        raw = least_squares(
            _raw_design(earlier), earlier["price"].to_numpy(dtype=np.float64)
        )
        predictions = {"price in euros": _raw_design(split.later_sales) @ raw}
        for name, left_out in (
            ("log price", _NO_LOCATION),
            ("department and commune", ["enc_section"]),
            ("cadastral section", []),
        ):
            coef = least_squares(_plain_design(train, left_out), split.train_target)
            predictions[name] = np.exp(_plain_design(later, left_out) @ coef)
        for name, estimator in (
            ("curvature and interactions", LeastSquares()),
            ("MM-estimator", MMEstimator()),
        ):
            predictions[name] = np.exp(_array(_fit_linear(split, estimator)))
        for name, predicted in predictions.items():
            errors = relative_errors(price, predicted)
            rows.append({"fold": number, "step": name, **errors})
    return pd.DataFrame(rows)


def _array(result: dict[str, object]) -> FloatArray:
    return np.asarray(result["prediction"], dtype=np.float64)


def _boosting_settings(
    config: StudyConfig, learning_rate: float = 0.05
) -> BoostingSettings:
    return BoostingSettings(
        n_threads=config.n_threads, seed=config.seed, learning_rate=learning_rate
    )


def search_boosting(sales: pd.DataFrame, config: StudyConfig) -> pd.DataFrame:
    """Random search of the tree parameters on subsampled training folds.

    The loss is fixed to the absolute error during the search, since the search
    is scored with the MAE; the three losses are compared afterwards.
    """
    rng = np.random.default_rng(config.seed)
    settings = _boosting_settings(config, learning_rate=0.15)
    draws = [TreeParams(), *random_params(rng, config.search_draws - 1)]
    rows = []
    for number, fold in enumerate(config.folds, start=1):
        split = make_split(sales, fold, config.seed)
        size = min(config.search_sample, len(split.train_features))
        sample = rng.choice(len(split.train_features), size=size, replace=False)
        train = (split.train_features.iloc[sample], split.train_target[sample])
        for draw, params in enumerate(draws):
            model = train_with_early_stopping(
                train,
                (split.later_features, split.later_target),
                "reg:absoluteerror",
                params,
                settings,
            )
            error = split.later_target - model.predict(split.later_features)
            mae = float(np.mean(np.abs(error)))
            logger.info("fold %d draw %d mae=%.4f", number, draw, mae)
            row = {"draw": draw, "fold": number, "mae_log": mae}
            rows.append({**row, "n_rounds": model.n_rounds, **asdict(params)})
    return pd.DataFrame(rows)


def best_tree_params(search: pd.DataFrame) -> TreeParams:
    """Return the draw with the lowest mean validation error."""
    best = search.groupby("draw")["mae_log"].mean().idxmin()
    row = search[search["draw"] == best].iloc[0]
    return TreeParams(
        max_depth=int(row["max_depth"]),
        min_child_weight=float(row["min_child_weight"]),
        subsample=float(row["subsample"]),
        colsample_bytree=float(row["colsample_bytree"]),
        reg_lambda=float(row["reg_lambda"]),
    )


def cross_validate_boosting(
    sales: pd.DataFrame, config: StudyConfig, params: TreeParams
) -> pd.DataFrame:
    """Compare the XGBoost losses on the folds and record the tree counts."""
    rows = []
    for number, fold in enumerate(config.folds, start=1):
        split = make_split(sales, fold, config.seed)
        for name, objective in OBJECTIVES.items():
            began = time.perf_counter()
            model = train_with_early_stopping(
                (split.train_features, split.train_target),
                (split.later_features, split.later_target),
                objective,
                params,
                _boosting_settings(config),
            )
            seconds = time.perf_counter() - began
            prediction = model.predict(split.later_features)
            metrics = regression_metrics(split.later_target, prediction)
            logger.info("fold %d %s mae=%.4f", number, name, metrics["mae_log"])
            details = {"seconds": seconds, "n_rounds": model.n_rounds}
            rows.append({"fold": number, "model": name, **metrics, **details})
    return pd.DataFrame(rows)


def boosting_without_location(
    sales: pd.DataFrame, config: StudyConfig, params: TreeParams
) -> pd.DataFrame:
    """Train XGBoost (absolute loss) on the variables of the dwelling only."""
    rows = []
    for number, fold in enumerate(config.folds, start=1):
        split = make_split(sales, fold, config.seed)
        later = split.later_features.drop(columns=_NO_LOCATION)
        model = train_with_early_stopping(
            (split.train_features.drop(columns=_NO_LOCATION), split.train_target),
            (later, split.later_target),
            OBJECTIVES["XGB absolute"],
            params,
            _boosting_settings(config),
        )
        errors = relative_errors(
            np.exp(split.later_target), np.exp(model.predict(later))
        )
        rows.append({"fold": number, **errors, "n_rounds": model.n_rounds})
    return pd.DataFrame(rows)


@dataclass(frozen=True, slots=True)
class _StressCase:
    kind: Contamination
    share: float
    repeat: int


def stress_generator(seed: int, repeat: int) -> np.random.Generator:
    """Return the generator that picks the corrupted rows.

    The last entry separates this stream from the others: numpy gives the same
    stream to ``[seed, 0]`` and ``seed``, so without it the rows screened by LTS
    would be exactly the corrupted ones.
    """
    return np.random.default_rng([seed, repeat, _STRESS_STREAM])


def _run_stress_case(
    train: pd.DataFrame, later: pd.DataFrame, case: _StressCase, seed: int
) -> list[dict[str, object]]:
    rng = stress_generator(seed, case.repeat)
    corrupted = contaminate(train, case.kind, case.share, rng)
    split = split_from_tables(corrupted, later, seed)
    predictions = {
        name: _array(_fit_linear(split, estimator))
        for name, estimator in guide_estimators(seed + case.repeat).items()
    }
    for name, objective in OBJECTIVES.items():
        model = train_fixed_rounds(
            (split.train_features, split.train_target),
            _STRESS_ROUNDS,
            objective,
            TreeParams(),
            BoostingSettings(n_threads=1, seed=seed),
        )
        predictions[name] = model.predict(split.later_features)
    return [
        {
            "kind": case.kind.value,
            "share": case.share,
            "repeat": case.repeat,
            "model": name,
            **regression_metrics(split.later_target, prediction),
        }
        for name, prediction in predictions.items()
    ]


def stress_test(sales: pd.DataFrame, config: StudyConfig) -> pd.DataFrame:
    """Corrupt the training rows and measure the error on untouched rows.

    The evaluation rows come from the last validation fold and are restricted to
    plausible prices; the final test period plays no role here.
    """
    fold = config.folds[-1]
    train = sales[sales["date"] < pd.Timestamp(fold.start)]
    train = train[plausible_sales(train, config.plausible_bounds)]
    train = train.sample(config.contamination_sample, random_state=config.seed)
    later = sales[
        sales["date"].between(
            pd.Timestamp(fold.start), pd.Timestamp(fold.end), inclusive="left"
        )
    ]
    later = later[plausible_sales(later, config.plausible_bounds)]
    cases = [
        _StressCase(kind, share, repeat)
        for kind in Contamination
        for share in config.contamination_shares
        for repeat in range(config.contamination_repeats)
    ]
    results = Parallel(n_jobs=config.n_threads, verbose=5)(
        delayed(_run_stress_case)(train, later, case, config.seed) for case in cases
    )
    return pd.DataFrame([row for rows in results for row in rows])


def training_diagnostics(sales: pd.DataFrame, config: StudyConfig) -> dict[str, float]:
    """Describe the training rows rejected by the MM fit and the leverages.

    A row is rejected when its Tukey weight is exactly zero.
    """
    split = make_split(sales, config.test, config.seed)
    x, y = linear_design(split.train_features), split.train_target
    fit = MMEstimator().fit(x, y)
    standardised = (y - fit.predict(x)) / fit.scale
    rejected = Tukey().weight(standardised) == 0
    squares = (y - x @ least_squares(x, y)) ** 2
    leverage = leverages(x)
    high = leverage > 3 * x.shape[1] / len(x)
    return {
        "n_train": float(len(x)),
        "scale": fit.scale,
        "share_rejected": float(rejected.mean()),
        "share_rejected_below": float((rejected & (standardised < 0)).mean()),
        "ols_rss_share_of_rejected": float(squares[rejected].sum() / squares.sum()),
        "max_leverage": float(leverage.max()),
        "share_high_leverage": float(high.mean()),
        "share_rejected_among_high_leverage": float(rejected[high].mean()),
    }


@dataclass(frozen=True, slots=True)
class FinalTest:
    """Predictions and coefficients of the final evaluation."""

    predictions: pd.DataFrame
    coefficients: pd.DataFrame
    seconds: dict[str, float]


def final_test(
    sales: pd.DataFrame,
    config: StudyConfig,
    params: TreeParams,
    n_rounds: dict[str, int],
) -> FinalTest:
    """Refit every model on all earlier sales and predict the test period."""
    split = make_split(sales, config.test, config.seed)
    columns: dict[str, object] = {
        name: split.later_sales[name].to_numpy()
        for name in ("price", "surface", "is_house", "department", "commune")
    }
    coefficients, seconds = {}, {}
    for name, estimator in guide_estimators(config.seed).items():
        result = _fit_linear(split, estimator)
        columns[name] = result["prediction"]
        coefficients[name] = result["coef"]
        seconds[name] = float(str(result["seconds"]))
    for name, objective in OBJECTIVES.items():
        began = time.perf_counter()
        model = train_fixed_rounds(
            (split.train_features, split.train_target),
            n_rounds[name],
            objective,
            params,
            _boosting_settings(config),
        )
        columns[name] = model.predict(split.later_features)
        seconds[name] = time.perf_counter() - began
        logger.info("%s trained in %.0f s", name, seconds[name])
    return FinalTest(
        pd.DataFrame(columns),
        pd.DataFrame(coefficients, index=pd.Index(LINEAR_COLUMNS, name="feature")),
        seconds,
    )
