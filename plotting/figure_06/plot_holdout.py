import argparse

import matplotlib.pyplot as plt
import numpy as np

from plotting._plots import STAGE_COLORS, STAGES, axes_limits, metrics, phenology_rows, save, scatter_1to1

MODELS = ("ge_r", "residual_corrected")
TITLES = ("GE-RiceGrow", "Residual-corrected model")


def holdout_panels(table, output):
    scores = {}
    for panel, model, title in zip(("a", "b"), MODELS, TITLES):
        figure, axes = plt.subplots(1, 2, figsize=(9.5, 4.5), layout="constrained")
        for ax, stage, color in zip(axes, STAGES, STAGE_COLORS):
            rows = table.loc[table.stage == stage]
            limits = axes_limits(rows.observed, rows.ge_r, rows.residual_corrected)
            scatter_1to1(ax, rows.observed, rows[model], limits, color)
            rmse, nrmse, r2 = metrics(rows.observed, rows[model])
            scores[stage, model] = (rmse, r2)
            ax.text(.05, .94, f"RMSE = {rmse:.2f} days\nNRMSE = {nrmse:.2f}%\n$R^2$ = {r2:.2f}",
                    va="top", transform=ax.transAxes, color="#882821", weight="bold")
            ax.set(xlabel="Observed days", ylabel="Predicted days", title=stage.capitalize())
            ax.grid(alpha=.18)
        figure.suptitle(title)
        save(figure, output, f"Figure6{panel}.pdf")
    return scores


def plot_improvements(scores, output):
    positions = np.arange(len(STAGES))
    figure, ax = plt.subplots(figsize=(5.5, 4.3), layout="constrained")
    baseline = np.array([scores[stage, "ge_r"] for stage in STAGES])
    corrected = np.array([scores[stage, "residual_corrected"] for stage in STAGES])
    if np.any(baseline <= 0) or not np.isfinite(corrected).all():
        raise ValueError("Figure 6c requires positive baseline RMSE and predictive R-squared.")
    changes = 100 * (corrected - baseline) / baseline
    rmse = ax.bar(positions - .19, -changes[:, 0], width=.34, color="#D95F02",
                  label="RMSE decrease", edgecolor="black", linewidth=.5)
    r2 = ax.bar(positions + .19, changes[:, 1], width=.34, color="#1B9E77",
                label=r"$R^2$ increase", edgecolor="black", linewidth=.5)
    for bars in (rmse, r2):
        ax.bar_label(bars, labels=[f"{bar.get_height():.1f}%" for bar in bars], padding=4)
    ax.set(xticks=positions, xticklabels=[s.capitalize() for s in STAGES],
           ylabel="Improvement (%)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2)
    ax.margins(y=.20)
    save(figure, output, "Figure6c.pdf")


def main():
    parser = argparse.ArgumentParser(description="Draw Figure 6a–c from held-out predictions.")
    parser.add_argument("holdout")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    table = phenology_rows(args.holdout, MODELS)
    plot_improvements(holdout_panels(table, args.output_dir), args.output_dir)


if __name__ == "__main__":
    main()
