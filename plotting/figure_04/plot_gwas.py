import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta

from plotting._plots import read_csv, save


def manhattan_and_qq(data, threshold, trait):
    sort_columns = ["chromosome", "position"]
    data[sort_columns] = data[sort_columns].apply(pd.to_numeric, errors="raise")
    data = data.sort_values(sort_columns)
    p_value = pd.to_numeric(data.p_value, errors="raise")
    lod = pd.to_numeric(data.lod_score, errors="raise")
    if not data.chromosome.isin(range(1, 13)).all() or (data.position <= 0).any():
        raise ValueError("Use rice chromosomes 1–12 and positive base-pair positions.")
    if not np.isfinite(data.position).all() or not p_value.between(0, 1, inclusive="right").all():
        raise ValueError("Position must be finite and p_value must be within (0, 1].")
    if not np.isfinite(lod.dropna()).all():
        raise ValueError("LOD scores must be finite where supplied.")
    data["score"] = -np.log10(p_value)
    data["lod_score"] = lod
    figure, (manhattan, qq) = plt.subplots(1, 2, figsize=(12, 3.6),
                                           width_ratios=(4, 1), layout="constrained")
    lod_axis = manhattan.twinx()
    lod_axis.spines.right.set_visible(True)
    ticks, labels = [], []
    offset = 0
    for chromosome, group in data.groupby("chromosome", sort=True):
        positions = offset + group.position
        color = "#97cc88" if chromosome % 2 else "#84c8e8"
        manhattan.scatter(positions, group.score, c=color, s=6, edgecolors="none", rasterized=True)
        selected = group.lod_score.notna()
        lod_axis.vlines(positions[selected], 0, group.lod_score[selected], color="#af4c98",
                        alpha=.6, lw=.65, linestyles="dotted")
        lod_axis.scatter(positions[selected], group.lod_score[selected], c="#af4c98", s=9)
        ticks.append((positions.min() + positions.max()) / 2)
        labels.append(int(chromosome))
        offset = positions.max()
    manhattan.axhline(-np.log10(threshold), color="grey", ls="--", lw=.8)
    manhattan.set(xticks=ticks, xticklabels=labels, xlabel="Chromosome",
                  ylabel=r"$-\log_{10}(P)$", title=f"{trait} Manhattan plot", ylim=(0, None))
    lod_axis.set(ylabel="LOD score", ylim=(0, None))
    lod_axis.tick_params(axis="y", colors="#af4c98")
    lod_axis.yaxis.label.set_color("#af4c98")

    n = len(p_value)
    ranks = np.arange(1, n + 1)
    expected = -np.log10((ranks - .5) / n)
    observed = -np.log10(np.sort(p_value))
    band_ranks = np.unique(np.geomspace(1, n, min(n, 300)).round().astype(int))
    low, high = beta.ppf(np.array([[.025], [.975]]), band_ranks, n + 1 - band_ranks)
    qq.fill_between(expected[band_ranks - 1], -np.log10(high), -np.log10(low),
                    color="#c7dded", linewidth=0)
    qq.plot([0, expected.max()], [0, expected.max()], color="#8dbce0", lw=.8)
    qq.scatter(expected, observed, s=5, c="#4093d0", edgecolors="none", rasterized=True)
    qq.set(xlabel=r"Expected $-\log_{10}(P)$", ylabel=r"Observed $-\log_{10}(P)$",
           title="Q–Q plot")
    return figure


def main():
    parser = argparse.ArgumentParser(description="Draw Figure 4c and 4d from 3VmrMLM outputs.")
    parser.add_argument("ps_results")
    parser.add_argument("ts_results")
    parser.add_argument("output_dir")
    parser.add_argument("--ps-threshold", type=float, required=True)
    parser.add_argument("--ts-threshold", type=float, required=True)
    args = parser.parse_args()
    inputs = (("c", "PS", args.ps_results, args.ps_threshold),
              ("d", "TS", args.ts_results, args.ts_threshold))
    for panel, trait, path, threshold in inputs:
        if not 0 < threshold < 1:
            parser.error("P-value thresholds must fall between 0 and 1.")
        data = read_csv(path, ["chromosome", "position", "p_value", "lod_score"])
        save(manhattan_and_qq(data, threshold, trait), args.output_dir, f"Figure4{panel}.pdf")


if __name__ == "__main__":
    main()
