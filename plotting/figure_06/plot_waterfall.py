import argparse

import matplotlib.pyplot as plt
import numpy as np

from plotting._plots import MODELS, STAGE_COLORS, STAGES, read_csv, save, waterfall


def main():
    parser = argparse.ArgumentParser(description="Draw Figure 6d from full-population metrics.")
    parser.add_argument("summary")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    columns = ["stage", "model", "rmse_days", "mean_observed_days"]
    table = read_csv(args.summary, columns)
    if (set(table.stage) != set(STAGES) or set(table.model) != set(MODELS)
            or table.duplicated(["stage", "model"]).any() or len(table) != 6):
        raise ValueError("Provide one row per stage and model.")
    if (not np.isfinite(table[columns[2:]].to_numpy(dtype=float)).all()
            or (table.rmse_days < 0).any() or (table.mean_observed_days <= 0).any()):
        raise ValueError("Supply nonnegative RMSE and positive observed means.")
    if (table.groupby("stage").mean_observed_days.nunique() != 1).any():
        raise ValueError("Use the same observed records and mean for all models within a stage.")
    table["accuracy"] = 1 - table.rmse_days / table.mean_observed_days
    figure, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    limits = []
    for ax, stage, color in zip(axes, STAGES, STAGE_COLORS):
        values = table.loc[table.stage == stage].set_index("model").loc[list(MODELS), "accuracy"]
        waterfall(ax, values.to_numpy(), stage, color)
        limits.append(ax.get_ylim())
    axes[0].set(ylim=(min(low for low, high in limits), max(high for low, high in limits)),
                ylabel="Model accuracy (1 − NRMSE)")
    save(figure, args.output_dir, "Figure6d.pdf")


if __name__ == "__main__":
    main()
