"""Read the raw DVF file and turn it into one row per dwelling sold."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from dvf_robust.errors import DataError

logger = logging.getLogger(__name__)

HOUSE, FLAT, OUTBUILDING, BUSINESS = "1", "2", "3", "4"

_RENAMING = {
    "No disposition": "disposition",
    "Date mutation": "date",
    "Nature mutation": "nature",
    "Valeur fonciere": "price",
    "No voie": "street_number",
    "Code departement": "department",
    "Code commune": "commune",
    "Prefixe de section": "section_prefix",
    "Section": "section",
    "No plan": "plot",
    "1er lot": "first_lot",
    "Nombre de lots": "n_lots",
    "Code type local": "building_type",
    "Surface reelle bati": "surface",
    "Nombre pieces principales": "rooms",
    "Nature culture": "land_use",
    "Nature culture speciale": "special_land_use",
    "Surface terrain": "land",
}
_NUMBERS = ["n_lots", "surface", "rooms", "land"]
# DVF has no sale identifier: these columns are the usual substitute.
_SALE = ["date", "price", "department", "commune", "disposition"]
_PLOT = ["section_prefix", "section", "plot"]
_BUILDING = [*_PLOT, "first_lot", "building_type", "surface", "rooms", "street_number"]
_LAND = [*_PLOT, "land_use", "special_land_use", "land"]


def read_raw(path: Path) -> pd.DataFrame:
    """Read the useful columns of a DVF text file, compressed or not.

    Raises:
        DataError: If a column is missing.
    """
    header = pd.read_csv(path, sep="|", nrows=0).columns
    missing = sorted(set(_RENAMING) - set(header))
    if missing:
        raise DataError(f"{path}: missing columns {missing}")
    raw = pd.read_csv(path, sep="|", dtype=str, usecols=list(_RENAMING))
    raw = raw.rename(columns=_RENAMING)
    raw["date"] = pd.to_datetime(raw["date"], format="%d/%m/%Y")
    raw["price"] = pd.to_numeric(raw["price"].str.replace(",", ".", regex=False))
    for column in _NUMBERS:
        raw[column] = pd.to_numeric(raw[column])
    return raw


def build_dwellings(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep ordinary sales of exactly one dwelling, one row per sale.

    DVF repeats the total price on every line of a sale, so a price can be
    attributed to a dwelling only when the sale contains one dwelling and no
    business premises. No filter is applied to the price itself: symbolic and
    absurd prices stay in the data, because robustness to them is the question.
    """
    sales = raw[(raw["nature"] == "Vente") & raw["price"].gt(0)]
    buildings = sales[sales["building_type"].notna()].drop_duplicates(_SALE + _BUILDING)
    dwelling = buildings["building_type"].isin([HOUSE, FLAT])
    counts = (
        buildings.assign(
            n_dwellings=dwelling,
            n_outbuildings=buildings["building_type"].eq(OUTBUILDING),
            n_business=buildings["building_type"].eq(BUSINESS),
        )
        .groupby(_SALE)[["n_dwellings", "n_outbuildings", "n_business"]]
        .sum()
    )
    single = counts[counts["n_dwellings"].eq(1) & counts["n_business"].eq(0)]
    land = (
        sales.drop_duplicates(_SALE + _LAND)
        .groupby(_SALE)["land"]
        .sum()
        .rename("total_land")
    )
    table = (
        buildings[dwelling]
        .merge(single[["n_outbuildings"]], on=_SALE, validate="many_to_one")
        .merge(land, on=_SALE, validate="one_to_one")
    )
    logger.info("%d sales, %d with a single dwelling", len(counts), len(table))
    usable = table["surface"].gt(0) & table["rooms"].notna()
    return _select_columns(table[usable])


def _select_columns(table: pd.DataFrame) -> pd.DataFrame:
    commune = table["department"] + table["commune"].str.zfill(3)
    section = commune + table["section_prefix"].fillna("000") + table["section"]
    return (
        pd.DataFrame(
            {
                "date": table["date"],
                "price": table["price"].astype(np.float64),
                "surface": table["surface"].astype(np.float64),
                "rooms": table["rooms"].astype(np.float64),
                "land": table["total_land"].astype(np.float64),
                "n_outbuildings": table["n_outbuildings"].astype(np.float64),
                "n_lots": table["n_lots"].astype(np.float64),
                "is_house": table["building_type"].eq(HOUSE),
                "department": table["department"],
                "commune": commune,
                "section": section.fillna(commune),
            }
        )
        .sort_values(["date", "section", "price", "surface"], kind="stable")
        .reset_index(drop=True)
    )


def load_dwellings(raw_path: Path, cache_path: Path) -> pd.DataFrame:
    """Return the dwellings table, built once then read from the cache."""
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        build_dwellings(read_raw(raw_path)).to_parquet(cache_path)
    return pd.read_parquet(cache_path)
