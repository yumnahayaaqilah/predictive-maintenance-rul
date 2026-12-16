"""Draw the two README figures from the results saved by notebooks 04 and 05.

Run from the repository root: python docs/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))  # so we can import src

from src.config import INTERVAL_COVERAGE, INTERVAL_EDGES, N_SPLITS, RUL_CAP
from src.conformal import cross_fit_intervals
from src.split import make_unit_folds

PROCESSED = ROOT / "data/processed"
IMAGES = ROOT / "docs/images"
BLUE, ORANGE, GREY = "#1F4E79", "#B35C00", "#555555"


def draw_engine_life() -> None:
    """Show one engine's predictions, made by models that never saw that engine."""
    oof = pd.read_csv(PROCESSED / "oof_lstm_ensemble.csv")
    oof["lower"], oof["upper"] = cross_fit_intervals(
        oof["rul_capped"].to_numpy(dtype=float),
        oof["prediction"].to_numpy(),
        make_unit_folds(oof, N_SPLITS),
        INTERVAL_EDGES,
        INTERVAL_COVERAGE,
        RUL_CAP,
    )

    squared_error = (oof["prediction"] - oof["rul_capped"]) ** 2
    rmse = np.sqrt(squared_error.groupby(oof["unit"]).mean()).sort_values()
    unit = rmse.index[len(rmse) // 2]  # a typical engine: the middle one by error
    life = oof[oof["unit"] == unit]

    fig, ax = plt.subplots(figsize=(7.2, 3.4), layout="constrained")
    ax.fill_between(
        life["cycle"], life["lower"], life["upper"], color=BLUE, alpha=0.18, lw=0,
        label="90% interval",
    )
    ax.plot(life["cycle"], life["rul_capped"], "--", color=GREY, label="True RUL (capped at 125)")
    ax.plot(life["cycle"], life["prediction"], color=BLUE, label="Predicted RUL")
    ax.set_xlabel("Flights completed")
    ax.set_ylabel("Remaining useful life (flights)")
    ax.set_title(f"Engine {unit}: the estimate sharpens as failure gets closer", loc="left")
    ax.set_ylim(0, 140)
    ax.legend(frameon=False, loc="lower left")
    save(fig, "engine_life.png")


def draw_sensitivity() -> None:
    """Show how the savings change with each cost assumption."""
    panels = [
        ("sensitivity_failure_cost.csv", "failure_ratio", "Failure cost (x maintenance)",
         "Failure cost barely changes the saving"),
        ("sensitivity_unused_life.csv", "wasted_cycle_cost", "Cost of one unused cycle",
         "Cost of unused life changes it a lot"),
    ]
    styles = {"OR-Tools plan": (BLUE, "o", "-"), "RUL threshold": (ORANGE, "s", "--")}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True, layout="constrained")
    for ax, (file, column, xlabel, title) in zip(axes, panels):
        results = pd.read_csv(PROCESSED / file)
        cost = results.groupby([column, "policy"])["cost"].mean().unstack("policy")
        saving = 100 * (1 - cost.div(cost["fixed interval"], axis=0))
        for policy, (color, marker, line) in styles.items():
            ax.plot(range(len(saving)), saving[policy], line, color=color, marker=marker,
                    label=policy)
        ax.set_xticks(range(len(saving)), [f"{value:g}" for value in saving.index])
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontsize=10)
        ax.margins(x=0.08)
    axes[0].set_ylim(0, 50)
    axes[0].set_ylabel("Saving vs fixed interval (%)")
    axes[0].legend(frameon=False, loc="lower left")
    save(fig, "cost_sensitivity.png")


def save(fig: plt.Figure, name: str) -> None:
    """Remove the top and right borders and write the image."""
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / name, dpi=200)
    print(f"saved docs/images/{name}")


if __name__ == "__main__":
    draw_engine_life()
    draw_sensitivity()
