"""Command line: ``dvf-robust <step>``, the only place that writes files."""

import argparse
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from dvf_robust.boosting import OBJECTIVES
from dvf_robust.config import StudyConfig, load_config
from dvf_robust.data import load_dwellings
from dvf_robust.errors import DvfError
from dvf_robust.experiments import (
    best_tree_params,
    boosting_without_location,
    construction_steps,
    cross_validate_boosting,
    cross_validate_linear,
    final_test,
    search_boosting,
    stress_test,
    training_diagnostics,
)
from dvf_robust.report import summarise_test, write_figures

logger = logging.getLogger(__name__)


def _prepare(config: StudyConfig) -> None:
    sales = load_dwellings(config.raw_path, config.cache_path)
    logger.info("%d dwellings ready", len(sales))


def _sales(config: StudyConfig) -> pd.DataFrame:
    return load_dwellings(config.raw_path, config.cache_path)


def _cv_linear(config: StudyConfig) -> None:
    table = cross_validate_linear(_sales(config), config)
    table.to_csv(config.results_dir / "cv_linear.csv", index=False)


def _steps(config: StudyConfig) -> None:
    table = construction_steps(_sales(config), config)
    table.to_csv(config.results_dir / "construction_steps.csv", index=False)


def _cv_boosting(config: StudyConfig) -> None:
    sales = _sales(config)
    search = search_boosting(sales, config)
    search.to_csv(config.results_dir / "xgb_search.csv", index=False)
    params = best_tree_params(search)
    table = cross_validate_boosting(sales, config, params)
    table.to_csv(config.results_dir / "cv_boosting.csv", index=False)
    table = boosting_without_location(sales, config, params)
    table.to_csv(config.results_dir / "boosting_without_location.csv", index=False)


def _stress(config: StudyConfig) -> None:
    table = stress_test(_sales(config), config)
    table.to_csv(config.results_dir / "stress_test.csv", index=False)


def _test(config: StudyConfig) -> None:
    results = config.results_dir
    params = best_tree_params(pd.read_csv(results / "xgb_search.csv"))
    folds = pd.read_csv(results / "cv_boosting.csv")
    last = folds[folds["fold"] == folds["fold"].max()].set_index("model")
    n_rounds = {name: int(last.loc[name, "n_rounds"]) for name in OBJECTIVES}
    outcome = final_test(_sales(config), config, params, n_rounds)
    outcome.predictions.to_parquet(results / "test_predictions.parquet")
    outcome.coefficients.to_csv(results / "coefficients.csv")
    (results / "test_seconds.json").write_text(json.dumps(outcome.seconds, indent=2))


def _diagnostics(config: StudyConfig) -> None:
    values = training_diagnostics(_sales(config), config)
    (config.results_dir / "diagnostics.json").write_text(json.dumps(values, indent=2))


def _report(config: StudyConfig) -> None:
    rng = np.random.default_rng(config.seed)
    summarise_test(config, rng)
    write_figures(config.results_dir)


STEPS: dict[str, Callable[[StudyConfig], None]] = {
    "prepare": _prepare,
    "cv-linear": _cv_linear,
    "steps": _steps,
    "cv-boosting": _cv_boosting,
    "stress": _stress,
    "test": _test,
    "diagnostics": _diagnostics,
    "report": _report,
}


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="dvf-robust", description=__doc__)
    parser.add_argument("step", choices=[*STEPS, "all"], help="step to run")
    parser.add_argument("--config", type=Path, default=Path("params.toml"))
    return parser.parse_args()


def run() -> int:
    """Run the requested step and return the exit code."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    arguments = _parse_arguments()
    steps = STEPS.values() if arguments.step == "all" else [STEPS[arguments.step]]
    try:
        config = load_config(arguments.config)
        config.results_dir.mkdir(parents=True, exist_ok=True)
        for step in steps:
            step(config)
    except (DvfError, OSError) as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(run())
