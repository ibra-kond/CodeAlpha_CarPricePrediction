"""Metrics, bootstrap intervals and report figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .config import TARGET, UNIT

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
SEGMENT_STYLE = {"car": (BLUE, "o", "Cars"), "two_wheeler": (ORANGE, "s", "Two-wheelers")}

STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": AXIS,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "legend.frameon": False,
    "font.size": 10,
}


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE (main), RMSE, R2 and the median relative error, robust to very low prices."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    error = y_pred - y_true
    total = float(((y_true - y_true.mean()) ** 2).sum())
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "r2": float(1 - (error**2).sum() / total) if total > 0 else float("nan"),
        "median_ape": float(np.median(np.abs(error) / y_true)),
    }


def bootstrap_ci(y_true, y_pred, n: int, seed: int, level: float = 0.95) -> dict[str, list[float]]:
    """Percentile bootstrap of the test metrics (rows resampled with replacement)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        draws.append(regression_metrics(y_true[idx], y_pred[idx]))
    tail = (1 - level) / 2
    table = pd.DataFrame(draws)
    return {c: [float(q) for q in table[c].quantile([tail, 1 - tail])] for c in table}


def _axes(title: str, xlabel: str, ylabel: str, size=(7, 4.4)):
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=size, layout="constrained")
        ax = fig.subplots()
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.set_title(title)
        ax.tick_params(length=0)
    return fig, ax


def _scatter_segments(ax, frame: pd.DataFrame, x, y) -> None:
    segments = frame["Vehicle_Type"].to_numpy()
    for name, (colour, marker, label) in SEGMENT_STYLE.items():
        mask = segments == name
        if mask.any():
            ax.scatter(
                np.asarray(x)[mask],
                np.asarray(y)[mask],
                s=42,
                c=colour,
                marker=marker,
                edgecolors="white",
                linewidths=0.8,
                label=label,
            )
    with matplotlib.rc_context(STYLE):
        ax.legend(loc="upper left")


def fig_target(frame: pd.DataFrame) -> Figure:
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(9, 3.8), layout="constrained")
        axes = fig.subplots(1, 2)
        axes[0].hist(frame[TARGET], bins=30, color=BLUE, edgecolor="white")
        axes[0].set(xlabel=f"Selling price ({UNIT})", ylabel="Vehicles", title="Raw price")
        axes[1].hist(np.log(frame[TARGET]), bins=30, color=BLUE, edgecolor="white")
        axes[1].set(xlabel="log(selling price)", title="Log price")
    return fig


def fig_price_vs_new(frame: pd.DataFrame) -> Figure:
    fig, ax = _axes(
        "Selling price against price when new",
        f"Price when new ({UNIT}, log)",
        f"Selling price ({UNIT}, log)",
    )
    ax.set(xscale="log", yscale="log")
    lims = [0.08, 110]
    ax.plot(lims, lims, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.annotate("equal prices", (40, 48), color=MUTED, ha="right")
    _scatter_segments(ax, frame, frame["Present_Price"], frame[TARGET])
    return fig


def fig_retention(frame: pd.DataFrame, reference_year: int) -> Figure:
    fig, ax = _axes(
        "Share of the new price kept, by age",
        f"Age in {reference_year} (years)",
        "Selling price / price when new",
    )
    _scatter_segments(
        ax, frame, reference_year - frame["Year"], frame[TARGET] / frame["Present_Price"]
    )
    ax.get_legend().remove()
    with matplotlib.rc_context(STYLE):
        ax.legend(loc="upper right")
    return fig


def fig_kms(frame: pd.DataFrame) -> Figure:
    fig, ax = _axes(
        "Share of the new price kept, by distance",
        "Kilometres driven (log)",
        "Selling price / price when new",
    )
    ax.set_xscale("log")
    _scatter_segments(ax, frame, frame["Driven_kms"], frame[TARGET] / frame["Present_Price"])
    ax.get_legend().remove()
    with matplotlib.rc_context(STYLE):
        ax.legend(loc="lower left")
    return fig


def fig_categories(frame: pd.DataFrame) -> Figure:
    """Median share of new price kept per category, cars only (two-wheelers are nearly uniform)."""
    cars = frame[frame["Vehicle_Type"] == "car"]
    kept = cars[TARGET] / cars["Present_Price"]
    rows = []
    for column in ("Fuel_Type", "Selling_type", "Transmission", "Owner"):
        for value, group in kept.groupby(cars[column]):
            rows.append((f"{column}: {value} (n={len(group)})", group.median()))
    fig, ax = _axes(
        "Median share of new price kept, cars only", "Selling price / price when new", ""
    )
    labels, values = zip(*rows[::-1], strict=True)
    bars = ax.barh(labels, values, height=0.55, color=BLUE)
    ax.bar_label(bars, fmt="%.2f", padding=4, color=INK)
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    return fig


def fig_names(frame: pd.DataFrame) -> Figure:
    counts = frame["Car_Name"].value_counts()
    table = counts.value_counts().sort_index()
    fig, ax = _axes(
        "Most model names appear only once or twice", "Rows per model name", "Number of model names"
    )
    bars = ax.bar(table.index.astype(str), table.to_numpy(), width=0.6, color=BLUE)
    ax.bar_label(bars, padding=3, color=INK)
    ax.grid(axis="x", visible=False)
    return fig


def fig_model_comparison(cv: dict, selected: str) -> Figure:
    names = list(cv)[::-1]
    mean = [cv[n]["mae_mean"] for n in names]
    std = [cv[n]["mae_std"] for n in names]
    fig, ax = _axes("Cross-validated error by model (mean, bar = 1 std)", f"MAE ({UNIT})", "")
    ax.errorbar(mean, names, xerr=std, fmt="none", ecolor=AXIS, elinewidth=2)
    colours = [ORANGE if n == selected else BLUE for n in names]
    ax.scatter(mean, names, s=70, c=colours, edgecolors="white", zorder=3)
    for x, name in zip(mean, names, strict=True):
        suffix = "  selected" if name == selected else ""
        ax.annotate(
            f"{x:.2f}{suffix}",
            (x, name),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            color=INK,
        )
    ax.set_xlim(left=0)
    ax.margins(y=0.1)
    return fig


def fig_predictions(frame: pd.DataFrame, y_true, pred, low, high) -> Figure:
    fig, ax = _axes(
        "Test set: predicted against actual price",
        f"Actual price ({UNIT}, log)",
        f"Predicted price ({UNIT}, log)",
    )
    ax.set(xscale="log", yscale="log")
    y_true, pred = np.asarray(y_true), np.asarray(pred)
    ax.vlines(y_true, low, high, color=AXIS, lw=1.5)
    lims = [min(y_true.min(), np.min(low)) * 0.9, max(y_true.max(), np.max(high)) * 1.1]
    ax.plot(lims, lims, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    _scatter_segments(ax, frame, y_true, pred)
    return fig


def fig_importance(importance: dict[str, dict[str, float]]) -> Figure:
    items = sorted(importance.items(), key=lambda kv: kv[1]["mean"])
    fig, ax = _axes("Permutation importance on held-out folds", f"MAE increase ({UNIT})", "")
    bars = ax.barh([k for k, _ in items], [v["mean"] for _, v in items], height=0.55, color=BLUE)
    ax.bar_label(bars, fmt="%.2f", padding=4, color=INK)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.12)
    return fig


def save_figure(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, metadata={"Software": None})
