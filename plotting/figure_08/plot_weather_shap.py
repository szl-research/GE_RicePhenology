import argparse

import matplotlib.pyplot as plt
import numpy as np

from plotting._plots import STAGES, read_csv, save

FEATURES = {"Tmin_7d", "Tmax_7d", "HDD_7d", "GDD_7d", "CDD_7d", "SRAD_7d"}


def main():
    parser = argparse.ArgumentParser(description="Draw the two weather SHAP panels in Figure 8a.")
    parser.add_argument("shap_summary")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    table = read_csv(args.shap_summary, ["stage", "feature", "mean_abs_shap"])
    table["feature"] = table.feature.str.replace(r"_7days$", "_7d", regex=True)
    if set(table.stage) != set(STAGES) or table.duplicated(["stage", "feature"]).any():
        raise ValueError("Provide one row per stage and weather feature.")
    if not np.isfinite(table.mean_abs_shap).all() or (table.mean_abs_shap < 0).any():
        raise ValueError("Mean absolute SHAP values must be finite and nonnegative.")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    colors = plt.get_cmap("viridis")(np.linspace(.18, .9, len(FEATURES)))
    for ax, stage in zip(axes, STAGES):
        group = table.loc[table.stage == stage].sort_values("mean_abs_shap", ascending=False)
        if set(group.feature) != FEATURES or group.mean_abs_shap.sum() <= 0:
            raise ValueError(f"{stage}: provide all six weather features with a positive total.")
        percentage = 100 * group.mean_abs_shap / group.mean_abs_shap.sum()
        bars = ax.bar(group.feature, percentage, color=colors, edgecolor="#404040", linewidth=.45)
        ax.bar_label(bars, labels=[f"{value:.1f}%" for value in percentage], padding=3)
        ax.set(title=stage.capitalize(), ylabel="Importance (%)", xlabel="Weather feature")
        ax.margins(y=.16)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    save(figure, args.output_dir, "Figure8a.pdf")


if __name__ == "__main__":
    main()
