#!/usr/bin/env python3
"""Figures of the study from ``results/runs_long.csv``.

    python scripts/make_figures.py [--results results]

Writes ``figures/fig_degradation.pdf`` (degradation against gap length, three networks) and ``figures/fig_aug.pdf``
(effect of training-time outages on Beijing and Shanghai) and the plotted values to ``figures/figure_values.csv``.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
NETWORKS = ["beijing_multisite", "shanghai_confirmation", "kdd2018_london"]
LABEL = dict(zip(NETWORKS, ["Beijing", "Shanghai", "London"]))
FORECASTERS = ["DLinear", "PatchTST", "iTransformer"]
NAIVE = ("persistence", "seasonal")


def build(results, out):
    runs = pd.read_csv(results / "runs_long.csv")
    h24 = runs[runs.horizon == 24]
    values = []

    def value(dataset, key, scenario, column="smae", aug=1):
        q = h24[(h24.dataset == dataset) & (h24.scenario == scenario)]
        if key in NAIVE:
            q = q[q.model == key]
        elif key == "grud":
            q = q[(q.model == "GRUD") & (q.config_id == "grud") & (q.aug == aug)]
        else:
            q = q[(q.config_id == key) & (q.aug == aug) & q.model.isin(FORECASTERS)]
        v = float(q[column].mean()) if len(q) else np.nan
        values.append(dict(dataset=dataset, strategy=key, scenario=scenario, metric=column, augmentation=aug, value=v))
        return v

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 7.5, "pdf.fonttype": 42,
                         "axes.edgecolor": "#52514e", "axes.linewidth": 0.7, "xtick.color": "#0b0b0b",
                         "ytick.color": "#0b0b0b", "text.color": "#0b0b0b", "axes.labelcolor": "#0b0b0b"})
    one_decimal = FuncFormatter(lambda x, _: f"{x:.1f}")
    out.mkdir(parents=True, exist_ok=True)

    style = {"mean": ("Mean imputation", "#d98a00", "D"), "linear": ("Linear interpolation", "#179e6e", "^"),
             "locf": ("LOCF", "#e05a2b", "s"), "decay": ("Decay layer", "#8c56b8", "v"),
             "grud": ("GRU-D", "#1a7a1a", "P"), "saits": ("SAITS", "#1f6feb", "o")}
    fig, axes = plt.subplots(1, 3, figsize=(5.1, 2.15), sharex=True, sharey=True)
    for ax, dataset in zip(axes, NETWORKS):
        ax.set_facecolor("#fcfcfb")
        for key in ["mean", "linear", "locf", "decay", "grud", "saits"]:
            label, color, marker = style[key]
            width = 1.4 if key == "saits" else (1.3 if key == "linear" else 1.0)
            for kind, linestyle, gaps in (("tail", "-", (6, 24, 48, 96)), ("mid", "--", (6, 24, 48))):
                ys = [value(dataset, key, f"{kind}{g}", "degradation") for g in gaps]
                ax.plot(gaps, ys, linestyle, color=color, marker=marker, markersize=3.4, linewidth=width,
                        markeredgecolor="#fcfcfb", markeredgewidth=0.45, label=label if kind == "tail" else None)
        ax.set_xticks([6, 24, 48, 96])
        ax.set_ylim(0.94, 1.88)
        ax.yaxis.set_major_formatter(one_decimal)
        ax.grid(True, color="#e6e5e1", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.text(0.04, 0.96, LABEL[dataset], transform=ax.transAxes, ha="left", va="top", fontsize=8,
                fontweight="bold")
    axes[0].set_ylabel("sMAE / natural sMAE")
    axes[1].set_xlabel("Gap length (hours)")
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, handlelength=1.8, columnspacing=1.2,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.21, 1, 1), w_pad=0.6)
    fig.savefig(out / "fig_degradation.pdf")
    plt.close(fig)

    strategies = [("locf", "LOCF"), ("linear", "Linear"), ("saits", "SAITS"), ("mask", "Mask\nMLP"),
                  ("grud", "GRU-D")]
    fig, axes = plt.subplots(2, 2, figsize=(5.1, 2.65), sharex=True, sharey="row")
    x, w = np.arange(len(strategies)), 0.36
    for r, (scenario, title) in enumerate([("tail24", "Tail 24 h"), ("tail96", "Tail 96 h")]):
        for c, dataset in enumerate(NETWORKS[:2]):
            ax = axes[r, c]
            ax.set_facecolor("#fcfcfb")
            without = [value(dataset, k, scenario, "smae", aug=0) for k, _ in strategies]
            with_aug = [value(dataset, k, scenario, "smae", aug=1) for k, _ in strategies]
            ax.bar(x - w / 2, without, width=w, color="#e07a3f", edgecolor="#333333", linewidth=0.5, hatch="///",
                   label="Without augmentation")
            ax.bar(x + w / 2, with_aug, width=w, color="#1f6feb", edgecolor="#333333", linewidth=0.5,
                   label="With augmentation")
            ax.set_xticks(x)
            ax.set_xticklabels([label for _, label in strategies], fontsize=7.5)
            ax.set_ylim(0, 0.9 if r == 0 else 1.0)
            ax.yaxis.set_major_formatter(one_decimal)
            ax.grid(True, axis="y", color="#e6e5e1", linewidth=0.5)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.text(0.03, 0.95, f"{LABEL[dataset]} : {title}", transform=ax.transAxes, ha="left", va="top",
                    fontsize=7.8, fontweight="bold")
        axes[r, 0].set_ylabel("sMAE")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, handlelength=1.8, columnspacing=1.5,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=0.6, w_pad=0.6)
    fig.savefig(out / "fig_aug.pdf")
    plt.close(fig)
    pd.DataFrame(values).drop_duplicates().to_csv(out / "figure_values.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, default=ROOT / "figures")
    a = p.parse_args()
    build(a.results, a.out)


if __name__ == "__main__":
    main()
