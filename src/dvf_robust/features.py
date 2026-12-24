"""Features shared by the linear models and XGBoost.

Location enters through a hierarchical target encoding of the price per square
metre: department, commune, then cadastral section, each level being shrunk
towards the previous one. The encoding of a training row never uses its own
price (out-of-fold), and later rows are encoded with the training period only.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from dvf_robust._types import FloatArray
from dvf_robust.errors import FitError
from dvf_robust.losses import mad_scale

_LEVELS = ["department", "commune", "section"]
_MAX_ROOMS_GROUP = 6
FEATURES = [
    "log_surface",
    "log_rooms",
    "is_house",
    "log_land",
    "has_land",
    "log_outbuildings",
    "log_lots",
    "month",
    "commune_size",
    "enc_department",
    "enc_commune",
    "enc_section",
]


@dataclass(frozen=True, slots=True)
class EncodingSettings:
    """Settings of the location encoding.

    Attributes:
        smoothing: Weight of the parent level, in number of sales.
        clip: Winsorising bound for log prices, in robust standard deviations.
        n_folds: Number of folds of the out-of-fold encoding.
        seed: Seed of the fold assignment.
    """

    smoothing: float = 10.0
    clip: float = 3.0
    n_folds: int = 5
    seed: int = 0


@dataclass(frozen=True, slots=True)
class _Encoder:
    level_means: dict[str, pd.Series]
    commune_counts: pd.Series

    def transform(self, sales: pd.DataFrame) -> pd.DataFrame:
        """Encode the location; an unknown place gets its parent's value."""
        encoded: dict[str, pd.Series] = {}
        parent = pd.Series(0.0, index=sales.index)
        for level in _LEVELS:
            parent = sales[level].map(self.level_means[level]).fillna(parent)
            encoded[f"enc_{level}"] = parent.astype(np.float64)
        counts = sales["commune"].map(self.commune_counts).fillna(0.0)
        encoded["commune_size"] = counts.astype(np.float64).map(np.log1p)
        return pd.DataFrame(encoded, index=sales.index)


def _dwelling_group(sales: pd.DataFrame) -> pd.Series:
    rooms = sales["rooms"].clip(upper=_MAX_ROOMS_GROUP).astype(int).astype(str)
    return sales["is_house"].astype(int).astype(str) + "_" + rooms


def _fit_encoder(sales: pd.DataFrame, settings: EncodingSettings) -> _Encoder:
    log_unit_price = np.log(sales["price"] / sales["surface"])
    group = _dwelling_group(sales)
    medians = log_unit_price.groupby(group).median()
    residual = log_unit_price - group.map(medians).astype(np.float64)
    level_means: dict[str, pd.Series] = {}
    parent = pd.Series(0.0, index=sales.index)
    for level in _LEVELS:
        # The guide's "poor man's Huber": winsorise around the parent level.
        gap = residual - parent
        centre = float(gap.median())
        bound = settings.clip * mad_scale(gap.to_numpy(dtype=np.float64))
        gap = gap.clip(centre - bound, centre + bound)
        by_place = gap.groupby(sales[level])
        shrunk = by_place.sum() / (by_place.size() + settings.smoothing)
        parent_of_place = parent.groupby(sales[level]).first()
        level_means[level] = parent_of_place + shrunk
        parent = sales[level].map(level_means[level]).astype(np.float64)
    return _Encoder(
        level_means=level_means,
        commune_counts=sales["commune"].value_counts(),
    )


def _intrinsic_features(sales: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "log_surface": np.log(sales["surface"]),
            "log_rooms": np.log1p(sales["rooms"]),
            "is_house": sales["is_house"].astype(np.float64),
            "log_land": np.log1p(sales["land"]),
            "has_land": sales["land"].gt(0).astype(np.float64),
            "log_outbuildings": np.log1p(sales["n_outbuildings"]),
            "log_lots": np.log1p(sales["n_lots"]),
            "month": sales["date"].dt.month.astype(np.float64),
        },
        index=sales.index,
    )


def build_features(
    train: pd.DataFrame, later: pd.DataFrame, settings: EncodingSettings
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the feature tables of the training rows and of later rows.

    Raises:
        FitError: If there are fewer training rows than folds.
    """
    if len(train) < settings.n_folds:
        raise FitError(f"{len(train)} rows cannot fill {settings.n_folds} folds")
    rng = np.random.default_rng(settings.seed)
    folds = rng.permutation(len(train)) % settings.n_folds
    encoded = pd.concat(
        [
            _fit_encoder(train[folds != fold], settings).transform(train[folds == fold])
            for fold in range(settings.n_folds)
        ]
    ).loc[train.index]
    encoder = _fit_encoder(train, settings)
    train_table = pd.concat([_intrinsic_features(train), encoded], axis=1)
    later_table = pd.concat(
        [_intrinsic_features(later), encoder.transform(later)], axis=1
    )
    return train_table[FEATURES], later_table[FEATURES]


def linear_design(features: pd.DataFrame) -> FloatArray:
    """Add a constant, a curvature term and house interactions."""
    base = features.to_numpy(dtype=np.float64)
    surface = features["log_surface"].to_numpy(dtype=np.float64)
    house = features["is_house"].to_numpy(dtype=np.float64)
    commune = features["enc_commune"].to_numpy(dtype=np.float64)
    extra = [surface**2, house * surface, house * surface**2, house * commune]
    return np.column_stack([np.ones(len(features)), base, *extra])


LINEAR_COLUMNS = [
    "constant",
    *FEATURES,
    "log_surface^2",
    "house x log_surface",
    "house x log_surface^2",
    "house x enc_commune",
]


def log_price(sales: pd.DataFrame) -> FloatArray:
    """Return the target of every model, the natural logarithm of the price."""
    return np.log(sales["price"].to_numpy(dtype=np.float64))
