import argparse

import matplotlib.pyplot as plt
import numpy as np

from plotting._plots import (
    STAGE_COLORS, STAGES, axes_limits, metrics, phenology_rows, read_csv, save, scatter_1to1,
)

MODELS = ("ge_r", "residual_corrected")
MODEL_TITLES = ("(a) GE-RiceGrow", "(b) Residual-corrected model")


def rmse_interval(observed, predicted, sample):
    squared_errors = np.square((observed - predicted).to_numpy())
    estimates = np.sqrt(squared_errors[sample].mean(axis=1))
    return np.quantile(estimates, [.025, .975])


def main():
    parser = argparse.ArgumentParser(description="Draw the independent Wuhan 2025 evaluation.")
    parser.add_argument("predictions")
    parser.add_argument("reference_holdout")
    parser.add_argument("output_dir")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--ci-summary", help="Optional archived RMSE confidence limits.")
    args = parser.parse_args()
    evaluation = phenology_rows(args.predictions, MODELS)
    reference = phenology_rows(args.reference_holdout, MODELS)
    if evaluation.duplicated(["sample_id", "stage"]).any() or evaluation.environment.nunique() != 1:
        raise ValueError("The independent evaluation requires one record per accession and stage.")
    archived = None
    if args.ci_summary:
        archived = read_csv(args.ci_summary, ["stage", "model", "ci_low", "ci_high"])
        if archived.duplicated(["stage", "model"]).any():
            raise ValueError("Provide one confidence interval per stage and model.")
        archived = archived.set_index(["stage", "model"])

    figure, axes = plt.subplots(2, 2, figsize=(9, 9), layout="constrained")
    rng = np.random.default_rng(args.seed)
    for col, (stage, color) in enumerate(zip(STAGES, STAGE_COLORS)):
        rows = evaluation.loc[evaluation.stage == stage]
        holdout = reference.loc[reference.stage == stage]
        limits = axes_limits(rows.observed, rows.ge_r, rows.residual_corrected)
        sample = rng.integers(len(rows), size=(5000, len(rows))) if archived is None else None
        for row, (model, title) in enumerate(zip(MODELS, MODEL_TITLES)):
            ax = axes[row, col]
            band = np.quantile((holdout.observed - holdout[model]).abs(), .95)
            scatter_1to1(ax, rows.observed, rows[model], limits, color, band=band)
            rmse, nrmse, _ = metrics(rows.observed, rows[model])
            if archived is None:
                low, high = rmse_interval(rows.observed, rows[model], sample)
            else:
                low, high = archived.loc[(stage, model), ["ci_low", "ci_high"]]
                if not np.isfinite([low, high]).all() or not 0 <= low <= high:
                    raise ValueError(f"Invalid RMSE interval for {stage}, {model}.")
            ax.text(.035, .97, f"RMSE = {rmse:.2f} days\nNRMSE = {nrmse:.2f}%\n95% CI {low:.2f}–{high:.2f}",
                    va="top", transform=ax.transAxes)
            ax.text(.96, .05, stage.capitalize(), ha="right", transform=ax.transAxes, weight="bold")
            if col == 0:
                ax.set_title(title, loc="left", weight="bold")
    figure.supxlabel("Observed days after sowing")
    figure.supylabel("Predicted days after sowing")
    save(figure, args.output_dir, "Figure9.pdf")


if __name__ == "__main__":
    main()
