"""Metrics, contamination, configuration and the end-to-end experiments."""

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dvf_robust.boosting import OBJECTIVES, TreeParams
from dvf_robust.config import Fold, StudyConfig, load_config
from dvf_robust.contamination import Contamination, contaminate
from dvf_robust.errors import ConfigError
from dvf_robust.experiments import (
    boosting_without_location,
    construction_steps,
    cross_validate_linear,
    final_test,
    stress_generator,
    stress_test,
)
from dvf_robust.metrics import cluster_bootstrap_difference, regression_metrics

ROOT = Path(__file__).parents[1]


@pytest.fixture
def config(tmp_path: Path) -> StudyConfig:
    """Return the real configuration reduced to a tiny problem."""
    return replace(
        load_config(ROOT / "params.toml"),
        results_dir=tmp_path,
        folds=(Fold(date(2025, 7, 1), date(2025, 9, 1)),),
        test=Fold(date(2025, 9, 1), date(2025, 11, 1)),
        contamination_sample=1000,
        contamination_shares=(0.0, 0.3),
        contamination_repeats=1,
        n_threads=1,
    )


def test_metrics_of_a_hand_computed_case() -> None:
    metrics = regression_metrics(np.log([100.0, 200.0]), np.log([110.0, 100.0]))
    assert metrics["mae_eur"] == pytest.approx(55)
    assert metrics["mdape"] == pytest.approx(0.3)
    assert metrics["within_20pct"] == 0.5


def test_bootstrap_interval_contains_the_mean() -> None:
    rng = np.random.default_rng(0)
    values, clusters = rng.normal(1, 1, 500), pd.Series(np.arange(500) % 50).astype(str)
    mean, low, high = cluster_bootstrap_difference(
        values, clusters, n_draws=500, rng=rng
    )
    assert low < mean < high
    assert low > 0


@pytest.mark.parametrize("kind", list(Contamination))
def test_contamination_changes_the_requested_share(
    sales: pd.DataFrame, kind: Contamination
) -> None:
    corrupted = contaminate(sales, kind, 0.1, np.random.default_rng(0))
    columns = ["price", "surface"]
    changed = (corrupted[columns] != sales[columns]).any(axis=1)
    assert changed.sum() == 300


def test_contamination_of_half_the_rows_is_refused(sales: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="share must be"):
        contaminate(sales, Contamination.VERTICAL, 0.5, np.random.default_rng(0))


def test_fold_overlapping_the_test_is_refused(tmp_path: Path) -> None:
    text = (ROOT / "params.toml").read_text()
    path = tmp_path / "params.toml"
    path.write_text(text.replace("end = 2025-11-01", "end = 2025-12-01"))
    with pytest.raises(ConfigError, match="overlaps"):
        load_config(path)


def test_cross_validation_covers_every_estimator(
    sales: pd.DataFrame, config: StudyConfig
) -> None:
    table = cross_validate_linear(sales, config)
    assert table["model"].nunique() == 14
    assert table["mae_log"].max() < 0.4


def test_location_improves_the_linear_regression(
    sales: pd.DataFrame, config: StudyConfig
) -> None:
    error = construction_steps(sales, config).set_index("step")["mdape"]
    assert error["department and commune"] < error["log price"]


def test_boosting_without_location_covers_every_fold(
    sales: pd.DataFrame, config: StudyConfig
) -> None:
    table = boosting_without_location(sales, config, TreeParams(max_depth=3))
    assert len(table) == len(config.folds)
    assert table["mdape"].between(0, 1).all()


def test_robust_fit_beats_least_squares_under_contamination(
    sales: pd.DataFrame, config: StudyConfig
) -> None:
    table = stress_test(sales, config).set_index(["kind", "share", "model"])
    error = table["mae_log"]
    assert error["vertical", 0.3, "MM"] < 0.5 * error["vertical", 0.3, "OLS"]


def test_corrupted_rows_are_independent_of_other_draws_with_the_same_seed() -> None:
    corrupted = stress_generator(5, 0).choice(10_000, 1000, replace=False)
    other = np.random.default_rng(5).choice(10_000, 1000, replace=False)
    assert len(np.intersect1d(corrupted, other)) < 200


def test_final_test_is_reproducible(sales: pd.DataFrame, config: StudyConfig) -> None:
    rounds = dict.fromkeys(OBJECTIVES, 20)
    first = final_test(sales, config, TreeParams(max_depth=3), rounds)
    again = final_test(sales, config, TreeParams(max_depth=3), rounds)
    pd.testing.assert_frame_equal(first.predictions, again.predictions)
