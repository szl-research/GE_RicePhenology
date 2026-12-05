import argparse

import matplotlib.pyplot as plt
import numpy as np

from plotting._plots import MODELS, STAGES, metrics, phenology_rows, save, waterfall

COLORS = ("#3fa16c", "#e28c3a")


def main():
    parser = argparse.ArgumentParser(description="Draw Figure 8b from paired Population 2 predictions.")
    parser.add_argument("predictions")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    table = phenology_rows(args.predictions, MODELS)
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.4), width_ratios=(1.1, 1, 1),
                                layout="constrained")
    improvements = []
    for ax, stage, color in zip(axes[1:], STAGES, COLORS):
        rows = table.loc[table.stage == stage]
        rmse, nrmse, _ = np.array([metrics(rows.observed, rows[model]) for model in MODELS]).T
        if rmse[1] == 0:
            raise ValueError(f"{stage}: relative improvement requires nonzero GE-R RMSE.")
        improvements.append(100 * (rmse[1] - rmse[2]) / rmse[1])
        waterfall(ax, 1 - nrmse / 100, stage, color)
    axes[1].set_ylabel("Model accuracy (1 − NRMSE)")
    low = min(ax.get_ylim()[0] for ax in axes[1:])
    high = max(ax.get_ylim()[1] for ax in axes[1:])
    for ax in axes[1:]:
        ax.set_ylim(low, high)
    bars = axes[0].bar([s.capitalize() for s in STAGES], improvements,
                      color=COLORS, edgecolor="#404040", width=.6)
    axes[0].bar_label(bars, labels=[f"{value:.1f}%" for value in improvements], padding=4)
    axes[0].set_ylabel("RMSE improvement (%)")
    axes[0].margins(y=.16)
    save(figure, args.output_dir, "Figure8b.pdf")


if __name__ == "__main__":
    main()
