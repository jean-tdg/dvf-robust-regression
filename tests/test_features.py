"""Features: no leakage of a row's own price or of the future."""

import numpy as np
import pandas as pd

from dvf_robust.features import (
    FEATURES,
    LINEAR_COLUMNS,
    EncodingSettings,
    build_features,
    linear_design,
)

SETTINGS = EncodingSettings(seed=1)
ENCODED = ["enc_department", "enc_commune", "enc_section"]


def test_encoding_of_a_row_ignores_its_own_price(sales: pd.DataFrame) -> None:
    changed = sales.copy()
    changed["price"] = sales["price"].where(sales.index != 10, 1.5 * sales["price"])
    before, _ = build_features(sales, sales.head(5), SETTINGS)
    after, _ = build_features(changed, sales.head(5), SETTINGS)
    pd.testing.assert_frame_equal(before.loc[[10]], after.loc[[10]])


def test_later_prices_never_enter_the_features(sales: pd.DataFrame) -> None:
    train, later = sales.iloc[:2000], sales.iloc[2000:]
    before = build_features(train, later, SETTINGS)
    after = build_features(train, later.assign(price=1.0), SETTINGS)
    pd.testing.assert_frame_equal(before[0], after[0])
    pd.testing.assert_frame_equal(before[1], after[1])


def test_unknown_commune_gets_the_department_value(sales: pd.DataFrame) -> None:
    stranger = sales.head(1).assign(commune="01999", section="01999000Z")
    _, features = build_features(sales, stranger, SETTINGS)
    row = features.iloc[0]
    assert row["enc_section"] == row["enc_commune"] == row["enc_department"]
    assert row["commune_size"] == 0


def test_design_has_named_finite_columns(sales: pd.DataFrame) -> None:
    train, _ = build_features(sales, sales.head(5), SETTINGS)
    design = linear_design(train)
    assert list(train.columns) == FEATURES
    assert design.shape == (len(sales), len(LINEAR_COLUMNS))
    assert np.isfinite(design).all()
    assert (design[:, 0] == 1).all()
