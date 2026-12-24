"""Reading and cleaning of the raw file."""

from pathlib import Path

import pandas as pd
import pytest

from dvf_robust.data import _RENAMING, build_dwellings, read_raw
from dvf_robust.errors import DataError

BASE = {
    "No disposition": "000001",
    "Date mutation": "07/01/2025",
    "Nature mutation": "Vente",
    "Valeur fonciere": "468000,00",
    "No voie": "454",
    "Code departement": "01",
    "Code commune": "158",
    "Section": "B",
    "No plan": "910",
    "Nombre de lots": "0",
    "Surface reelle bati": "0",
    "Nombre pieces principales": "0",
    "Nature culture": "S",
    "Surface terrain": "133",
}
HOUSE = {
    "Code type local": "1",
    "Surface reelle bati": "111",
    "Nombre pieces principales": "5",
}


def _dwellings(tmp_path: Path, *lines: dict[str, str]) -> pd.DataFrame:
    path = tmp_path / "dvf.txt"
    table = pd.DataFrame([BASE | line for line in lines], columns=list(_RENAMING))
    table.to_csv(path, sep="|", index=False)
    return build_dwellings(read_raw(path))


def test_sale_on_several_lines_becomes_one_row(tmp_path: Path) -> None:
    bare_plot = {"No plan": "815", "Nature culture": "J", "Surface terrain": "78"}
    garden = {**HOUSE, "Nature culture": "J", "Surface terrain": "50"}
    shed = {"Code type local": "3"}
    (row,) = _dwellings(tmp_path, bare_plot, shed, HOUSE, garden).to_dict("records")
    assert row["price"] == 468000.0
    assert row["surface"] == 111.0
    assert row["land"] == 133 + 78 + 50
    assert row["n_outbuildings"] == 1
    assert row["section"] == "01158000B"


@pytest.mark.parametrize(
    "other",
    [
        {**HOUSE, "No plan": "911"},
        {"Code type local": "4", "Surface reelle bati": "80"},
    ],
    ids=["two houses", "house and shop"],
)
def test_sale_whose_price_cannot_be_attributed_is_dropped(
    tmp_path: Path, other: dict[str, str]
) -> None:
    assert _dwellings(tmp_path, HOUSE, other).empty


def test_other_transfers_are_dropped(tmp_path: Path) -> None:
    assert _dwellings(tmp_path, {**HOUSE, "Nature mutation": "Echange"}).empty


def test_symbolic_price_is_kept(tmp_path: Path) -> None:
    assert len(_dwellings(tmp_path, {**HOUSE, "Valeur fonciere": "1,00"})) == 1


def test_missing_column_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "bad.txt"
    path.write_text("a|b\n1|2\n")
    with pytest.raises(DataError, match="missing columns"):
        read_raw(path)
