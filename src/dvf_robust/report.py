"""Tables and figures written from the saved results."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter

from dvf_robust.boosting import OBJECTIVES
from dvf_robust.config import StudyConfig
from dvf_robust.linear import guide_estimators
from dvf_robust.metrics import (
    cluster_bootstrap_difference,
    plausible_sales,
    regression_metrics,
)

_INK, _MUTED, _GRID = "#191919", "#666666", "#e5e5e5"
_LINEAR_COLOR, _TREE_COLOR = "#257de0", "#f47230"
_STRESS_STYLE = {
    "OLS": ("#257de0", "o"),
    "Huber": ("#f47230", "s"),
    "Tukey": ("#00b894", "^"),
    "MM": ("#f2a600", "D"),
    "XGB absolute": ("#ee7fac", "v"),
}
_KIND_TITLES = {
    "vertical": "Prix remplacé par 1 €",
    "surface": "Surface multipliée par 100",
    "leverage": "Les deux erreurs à la fois",
}


def summarise_test(config: StudyConfig, rng: np.random.Generator) -> None:
    """Write the test metrics and the paired differences with intervals."""
    table = pd.read_parquet(config.results_dir / "test_predictions.parquet")
    models = [*guide_estimators(config.seed), *OBJECTIVES]
    log_true = np.log(table["price"].to_numpy(dtype=np.float64))
    subsets = {
        "all": np.ones(len(table), dtype=np.bool_),
        "plausible": plausible_sales(table, config.plausible_bounds),
        "houses": table["is_house"].to_numpy(dtype=np.bool_),
        "flats": ~table["is_house"].to_numpy(dtype=np.bool_),
    }
    rows = [
        {
            "subset": subset,
            "model": model,
            "n": int(rows.sum()),
            **regression_metrics(
                log_true[rows], table[model].to_numpy(dtype=np.float64)[rows]
            ),
        }
        for subset, rows in subsets.items()
        for model in models
    ]
    pd.DataFrame(rows).to_csv(config.results_dir / "test_metrics.csv", index=False)

    errors = {m: np.abs(log_true - table[m].to_numpy(np.float64)) for m in models}
    pairs = [(m, "OLS") for m in models if m != "OLS"]
    pairs += [("XGB absolute", "MM"), ("Tukey", "Huber"), ("MM", "Tukey")]
    differences = []
    for model, reference in pairs:
        mean, low, high = cluster_bootstrap_difference(
            errors[model] - errors[reference],
            table["commune"],
            n_draws=config.bootstrap_draws,
            rng=rng,
        )
        differences.append(
            {
                "model": model,
                "reference": reference,
                "mae_log_difference": mean,
                "low_95": low,
                "high_95": high,
            }
        )
    pd.DataFrame(differences).to_csv(
        config.results_dir / "test_differences.csv", index=False
    )


def write_figures(results: Path) -> None:
    """Draw the two figures of the study."""
    mpl.use("Agg")
    mpl.rcParams.update({"font.size": 10, "text.color": _INK, "axes.edgecolor": _GRID})
    _draw_test_errors(results)
    _draw_stress_test(results)


def _clean(axes: Axes) -> None:
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.tick_params(length=0, colors=_MUTED)
    axes.set_axisbelow(True)


def _french(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _draw_test_errors(results: Path) -> None:
    metrics = pd.read_csv(results / "test_metrics.csv")
    chosen = metrics[metrics["subset"] == "all"].sort_values("mae_log")
    figure, axes = plt.subplots(figsize=(7, 4.6), layout="constrained")
    for position, (_, row) in enumerate(chosen.iterrows()):
        is_tree = str(row["model"]).startswith("XGB")
        axes.barh(
            position,
            row["mae_log"],
            height=0.62,
            color=_TREE_COLOR if is_tree else _LINEAR_COLOR,
            label={True: "XGBoost", False: "Modèle linéaire"}[is_tree],
        )
        axes.text(
            row["mae_log"] + 0.004, position, _french(row["mae_log"], 3), va="center"
        )
    axes.set_yticks(range(len(chosen)), chosen["model"], color=_INK)
    axes.invert_yaxis()
    axes.set_xlabel("Erreur absolue moyenne sur le log du prix", color=_MUTED)
    handles, labels = axes.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))
    figure.legend(
        unique.values(),
        unique.keys(),
        frameon=False,
        loc="outside lower center",
        ncols=2,
    )
    axes.set_title("Erreur sur le test, novembre et décembre 2025", loc="left")
    axes.set_xticks([0, 0.1, 0.2, 0.3])
    axes.set_xlim(0, 0.36)
    axes.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _french(v, 1)))
    _clean(axes)
    figure.savefig(results / "test_errors.png", dpi=200)
    plt.close(figure)


def _draw_stress_test(results: Path) -> None:
    table = pd.read_csv(results / "stress_test.csv")
    means = table.groupby(["kind", "model", "share"])["mae_log"].mean()
    figure, panels = plt.subplots(
        1, 3, figsize=(11, 4.2), sharey=True, layout="constrained"
    )
    for axes, (kind, title) in zip(panels, _KIND_TITLES.items(), strict=True):
        for model, (color, marker) in _STRESS_STYLE.items():
            curve = means.loc[kind, model]
            axes.plot(
                curve.index * 100,
                curve.to_numpy(),
                color=color,
                marker=marker,
                markersize=6,
                linewidth=2,
                label=model,
            )
        axes.set_yscale("log")
        axes.set_yticks([0.3, 0.5, 1, 2, 5], ["0,3", "0,5", "1", "2", "5"])
        axes.minorticks_off()
        axes.grid(axis="y", color=_GRID, linewidth=0.8)
        axes.set_title(title, loc="left")
        axes.set_xlabel("Part de lignes d'entraînement corrompues (%)", color=_MUTED)
        _clean(axes)
    panels[0].set_ylabel("Erreur absolue moyenne (log du prix)", color=_MUTED)
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, frameon=False, loc="outside lower center", ncols=len(labels)
    )
    figure.savefig(results / "stress_test.png", dpi=200)
    plt.close(figure)
