"""Regenerate tuning figures and tables from the full-Dev metrics export."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluater.reviewer2_experiments import METRICS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = json.loads(args.summary.read_text())
    grid = summary["full_dev_grid"]
    alphas = np.asarray([row["alpha"] for row in grid])
    values = np.asarray([[row[metric] for metric in METRICS] for row in grid])
    means = values.mean(axis=1)
    maximum = int(means.argmax())
    with (args.output / "tuning_table.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("alpha", *METRICS, "Mean"))
        writer.writerows(zip(alphas, *values.T, means))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.1), layout="constrained", sharex=True)
    for column, (ax, metric) in enumerate(zip(axes.flat, METRICS)):
        ax.plot(alphas, values[:, column], color="#173e68", marker=".", linewidth=1.4)
        ax.axvline(alphas[maximum], color="#555555", linewidth=0.9, linestyle="--")
        ax.set_ylabel(metric)
        ax.set_xlabel("Semantic fusion weight α")
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(args.output / "dev_metrics_by_alpha.png", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.0, 3.1), layout="constrained")
    ax.plot(alphas, means, color="#173e68", marker=".", linewidth=1.4)
    ax.scatter(alphas[maximum], means[maximum], color="#a53138", zorder=4,
               label=f"α = {alphas[maximum]:.2f}")
    ax.set(xlabel="Semantic fusion weight α", ylabel="Mean of four Dev metrics")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(args.output / "dev_average_by_alpha.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
