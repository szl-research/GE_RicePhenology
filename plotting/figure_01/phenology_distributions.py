import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from plotting._plots import STAGES, read_csv, save

ENVIRONMENTS = ("Sanya 2025", "Wuhan 2024", "Wuhan 2025",
                "Rugao 2022", "Rugao 2023", "Rugao 2024")
COLORS = ("#1f77b4", "#ff7f0e", "#17becf", "#2ca02c", "#d62728", "#9467bd")


def raincloud(table, stage):
    figure, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    rng = np.random.default_rng(42)
    for i, (environment, color) in enumerate(zip(ENVIRONMENTS, COLORS)):
        values = table.loc[(table.environment == environment) & (table.stage == stage), "doy"]
        if values.empty:
            raise ValueError(f"Missing {stage} observations for {environment}.")
        span = np.ptp(values)
        if span > 0:
            grid = np.linspace(values.min() - 0.05 * span, values.max() + 0.05 * span, 200)
            density = gaussian_kde(values)(grid)
            ax.fill_betweenx(grid, i, i + 0.4 * density / density.max(), color=color, alpha=0.32)
        ax.scatter(i - 0.24 + rng.uniform(-0.08, 0.08, len(values)), values, s=7,
                   color=color, alpha=0.7, linewidths=0.2, edgecolors="white")
        ax.boxplot(values, positions=[i], widths=0.16, showfliers=False,
                   medianprops={"color": "black"})
    labels = [name.replace(" ", "\n") for name in ENVIRONMENTS]
    ax.set(xticks=range(len(labels)), xticklabels=labels, ylabel="Day of year",
           title=f"{stage.capitalize()} period", ylim=(0, None))
    ax.grid(axis="y", alpha=0.18)
    return figure


def main():
    parser = argparse.ArgumentParser(description="Draw Figure 1b and 1c.")
    parser.add_argument("phenology")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    table = read_csv(args.phenology, ["environment", "stage", "sowing_date", "days_after_sowing"])
    days = pd.to_numeric(table.days_after_sowing)
    if not np.isfinite(days).all() or (days < 0).any() or (days != days.round()).any():
        raise ValueError("Days after sowing must be nonnegative integers.")
    dates = pd.to_datetime(table.sowing_date, format="%Y-%m-%d")
    if dates.isna().any():
        raise ValueError("Sowing dates are required.")
    if set(table.environment) != set(ENVIRONMENTS) or set(table.stage) != set(STAGES):
        raise ValueError("Use the six site-years and two stages listed in the README.")
    table["doy"] = (dates + pd.to_timedelta(days, unit="D")).dt.dayofyear
    for panel, stage in zip(("b", "c"), STAGES):
        save(raincloud(table, stage), args.output_dir, f"Figure1{panel}.pdf")


if __name__ == "__main__":
    main()
