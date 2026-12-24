"""Parameters of the study, read once from a TOML file."""

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from dvf_robust.errors import ConfigError


@dataclass(frozen=True, slots=True)
class Fold:
    """Training on sales before ``start``, evaluation on [start, end)."""

    start: date
    end: date

    def __post_init__(self) -> None:
        """Check the order of the dates."""
        if self.start >= self.end:
            raise ConfigError(f"fold starts at {self.start} after its end {self.end}")


@dataclass(frozen=True, slots=True)
class StudyConfig:
    """Everything needed to reproduce the results.

    Attributes:
        raw_path: DVF text file, compressed or not.
        cache_path: Parquet table built from the raw file.
        results_dir: Folder receiving tables and figures.
        seed: Seed of every random draw.
        folds: Forward-chaining folds used to choose models.
        test: Final period, used once.
        plausible_bounds: Price per square metre bounds of the filtered test.
        n_threads: Number of threads of XGBoost.
        search_draws: Number of hyper-parameter draws.
        search_sample: Number of training rows used by the search.
        contamination_sample: Number of training rows of the stress test.
        contamination_shares: Shares of corrupted rows.
        contamination_repeats: Number of random repetitions.
        bootstrap_draws: Number of bootstrap draws.
    """

    raw_path: Path
    cache_path: Path
    results_dir: Path
    seed: int
    folds: tuple[Fold, ...]
    test: Fold
    plausible_bounds: tuple[float, float]
    n_threads: int
    search_draws: int
    search_sample: int
    contamination_sample: int
    contamination_shares: tuple[float, ...]
    contamination_repeats: int
    bootstrap_draws: int


def load_config(path: Path) -> StudyConfig:
    """Read and validate the parameter file.

    Raises:
        ConfigError: If a parameter is missing, unknown or malformed.
    """
    with path.open("rb") as file:
        values = tomllib.load(file)
    try:
        return _parse(values)
    except (KeyError, TypeError, ValueError) as error:
        raise ConfigError(f"{path}: invalid parameters ({error!r})") from error


def _parse(values: Mapping[str, object]) -> StudyConfig:
    parsed = dict(values)
    folds = tuple(Fold(**fold) for fold in _tables(parsed.pop("folds")))
    (test,) = _tables([parsed.pop("test")])
    for name in ("raw_path", "cache_path", "results_dir"):
        parsed[name] = Path(str(parsed[name]))
    for name in ("plausible_bounds", "contamination_shares"):
        parsed[name] = _floats(parsed[name])
    config = StudyConfig(folds=folds, test=Fold(**test), **parsed)  # type: ignore[arg-type]
    if any(fold.end > config.test.start for fold in folds):
        raise ConfigError("a validation fold overlaps the test period")
    return config


def _floats(value: object) -> tuple[float, ...]:
    if not isinstance(value, list):
        raise TypeError(f"expected a list, got {value!r}")
    return tuple(float(item) for item in value)


def _tables(value: object) -> list[dict[str, date]]:
    if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
        raise TypeError(f"expected tables, got {value!r}")
    return value
