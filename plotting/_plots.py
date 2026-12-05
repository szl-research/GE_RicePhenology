from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STAGES = ("flowering", "maturity")
STAGE_COLORS = ("#7bae95", "#e99131")
MODELS = ("ricegrow", "ge_r", "residual_corrected")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def read_csv(path, columns):
    table = pd.read_csv(path, encoding="utf-8-sig")
    missing = set(columns) - set(table.columns)
    if missing or table.empty:
        raise ValueError(f"{path}: empty table or missing columns: {sorted(missing)}")
    return table


def save(figure, directory, filename):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / filename, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def phenology_rows(path, prediction_columns):
    keys = ["sample_id", "environment", "stage"]
    values = ["observed", *prediction_columns]
    table = read_csv(path, [*keys, *values])
    if table[keys].isna().any().any() or table.duplicated(keys).any():
        raise ValueError("Expected one row per accession, environment, and stage.")
    if set(table.stage) != set(STAGES):
        raise ValueError("Stage must contain flowering and maturity.")
    table[values] = table[values].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(table[values].to_numpy()).all():
        raise ValueError("Observed and predicted days must be finite.")
    return table


def metrics(observed, predicted):
    observed = np.asarray(observed, dtype=float)
    squared_error = np.square(np.asarray(predicted, dtype=float) - observed)
    mean = observed.mean()
    total = np.square(observed - mean).sum()
    if mean <= 0:
        raise ValueError("Mean observed days must be positive.")
    rmse = np.sqrt(squared_error.mean())
    r2 = 1 - squared_error.sum() / total if total > 0 else np.nan
    return rmse, 100 * rmse / mean, r2


def axes_limits(*series, pad=0.05):
    values = np.concatenate([np.asarray(s, dtype=float) for s in series])
    low, high = values.min(), values.max()
    margin = max(1.0, pad * (high - low))
    return low - margin, high + margin


def scatter_1to1(ax, observed, predicted, limits, color, band=None):
    x = np.asarray(limits)
    if band is not None:
        ax.fill_between(x, x - band, x + band, color="#efefef", zorder=0)
    ax.plot(x, x, "--", color="#b44341", linewidth=1.1, zorder=2)
    ax.scatter(observed, predicted, s=14, c=color, alpha=0.8, edgecolors="none", zorder=3)
    ax.set(xlim=limits, ylim=limits, aspect="equal")
    ax.spines[["top", "right"]].set_visible(True)


def waterfall(ax, accuracy, stage, color):
    labels = ("RiceGrow", "GE-R", "Residual\ncorrection", "Final")
    changes = np.diff(accuracy)
    start = [0.0, accuracy[0], accuracy[1], 0.0]
    end = [*accuracy, accuracy[-1]]
    colors = ("#e5f1e9" if stage == "flowering" else "#faedda",
              *["#60aa9a" if delta >= 0 else "#d99375" for delta in changes], color)
    bottom = np.minimum(start, end)
    bars = ax.bar(range(4), np.abs(np.subtract(end, start)), width=0.77,
                  bottom=bottom, color=colors, edgecolor="#515151")
    for i, level in enumerate(accuracy):
        ax.plot([i + 0.385, i + 0.615], [level, level], "--", color="#666666", lw=0.8)
    values = (f"{accuracy[0]:.3f}", f"{changes[0]:+.3f}",
              f"{changes[1]:+.3f}", f"{accuracy[2]:.3f}")
    for i, (bar, label) in enumerate(zip(bars, values)):
        direction = -1 if i in (1, 2) and changes[i - 1] < 0 else 1
        y = bar.get_y() if direction < 0 else bar.get_y() + bar.get_height()
        ax.annotate(label, (i, y), xytext=(0, 4 * direction), textcoords="offset points",
                    ha="center", va="bottom" if direction > 0 else "top")
    pad = max(0.004, np.ptp(accuracy) * 0.28)
    ax.set(xticks=range(4), xticklabels=labels, ylim=(min(accuracy) - pad, max(accuracy) + pad),
           title=f"{stage.capitalize()} prediction")
