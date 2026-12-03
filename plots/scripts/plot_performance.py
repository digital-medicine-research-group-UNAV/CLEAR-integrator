#!/usr/bin/env python
"""Generate the runtime and memory figure from results/performance/raw.csv.

The benchmark measures all methods on one dataset (see the runtime and memory section of docs/RUN_EXPERIMENTS.md). Panels A-C
compare CLEAR with the other methods. Panel D pairs CLEAR with the same cVAE trained without the conformal
loss (same data, batch size, seed and number of epochs) and shows the ratio CLEAR / cVAE.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _plotting_common import (
    METHOD_COLORS_COVGAP,
    METHOD_LABELS,
    METHOD_ORDER,
    OUTDIR,
    RESULTS_DIR,
    configure_matplotlib,
    save_all,
)
from plot_covgap import clean_axis, panel_label


BASENAME = "figure_performance"
RAW_PATH = RESULTS_DIR / "performance" / "raw.csv"
# CLEAR and the same cVAE without the conformal loss.
ARMS = ["cvae_fixed_epochs", "conftr"]
RATIOS = [("total_time_ratio", "Total\ntraining time"), ("epoch_time_ratio", "Time per\nepoch"),
          ("gpu_memory_ratio", "Peak GPU\nmemory")]


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    """Median and range over repetitions, per dataset and method."""
    values = ["wall_seconds", "cpu_seconds", "peak_pss_mib", "baseline_pss_mib", "peak_gpu_allocated_mib",
              "peak_gpu_reserved_mib", "epochs", "batch_size", "median_epoch_seconds_conformal"]
    values = [column for column in values if column in raw.columns]
    summary = raw.groupby(["task", "n_cells", "method"])[values].agg(["median", "min", "max"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary["n_runs"] = raw.groupby(["task", "n_cells", "method"]).size()
    return summary.reset_index()


def conformal_overhead(raw: pd.DataFrame) -> pd.DataFrame:
    """CLEAR against the cVAE without conformal loss, paired by dataset and seed."""
    arms = raw[raw["method"].isin(ARMS)]
    pivot = arms.pivot_table(
        index=["task", "n_cells", "seed"], columns="method",
        values=["wall_seconds", "median_epoch_seconds_conformal", "peak_gpu_allocated_mib", "epochs"],
    ).dropna()
    paired = pd.DataFrame({
        "epochs_cvae": pivot["epochs"][ARMS[0]],
        "epochs_clear": pivot["epochs"][ARMS[1]],
        "wall_seconds_cvae": pivot["wall_seconds"][ARMS[0]],
        "wall_seconds_clear": pivot["wall_seconds"][ARMS[1]],
        "epoch_seconds_cvae": pivot["median_epoch_seconds_conformal"][ARMS[0]],
        "epoch_seconds_clear": pivot["median_epoch_seconds_conformal"][ARMS[1]],
        "gpu_mib_cvae": pivot["peak_gpu_allocated_mib"][ARMS[0]],
        "gpu_mib_clear": pivot["peak_gpu_allocated_mib"][ARMS[1]],
    })
    paired["total_time_ratio"] = paired["wall_seconds_clear"] / paired["wall_seconds_cvae"]
    paired["epoch_time_ratio"] = paired["epoch_seconds_clear"] / paired["epoch_seconds_cvae"]
    paired["gpu_memory_ratio"] = paired["gpu_mib_clear"] / paired["gpu_mib_cvae"]
    return paired.reset_index()


def plot_methods(ax, summary: pd.DataFrame, column: str, xlabel: str, title: str, panel: str,
                 scale: float = 1.0, zero_label: str | None = None) -> None:
    """Horizontal bars per method: median, with the range over repetitions."""
    methods = [method for method in METHOD_ORDER if method in set(summary["method"])]
    rows = summary.set_index("method").loc[methods]
    median = rows[f"{column}_median"].to_numpy() * scale
    error = [median - rows[f"{column}_min"].to_numpy() * scale, rows[f"{column}_max"].to_numpy() * scale - median]
    y = np.arange(len(methods))
    digits = 2 if median.max() < 1 else 1
    ax.barh(y, median, xerr=error, color=[METHOD_COLORS_COVGAP[m] for m in methods], edgecolor="#222222",
            linewidth=0.45, capsize=2.5, error_kw={"linewidth": 0.9}, zorder=3)
    for yi, value, low_high in zip(y, median, error[1]):
        if value > 0:
            ax.text(value + low_high + median.max() * 0.02, yi, f"{value:.{digits}f}", va="center", fontsize=8.5)
        elif zero_label:
            ax.text(median.max() * 0.02, yi, zero_label, va="center", fontsize=8.5, color="#555555")
    ax.set_yticks(y)
    ax.set_yticklabels([METHOD_LABELS[m] for m in methods])
    ax.invert_yaxis()
    ax.set_xlim(0, median.max() * 1.25)
    ax.set_xlabel(xlabel, fontweight="bold")
    ax.set_title(title, loc="left", pad=8, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#E7E7E7", linewidth=0.6, zorder=0)
    panel_label(ax, panel)


def plot_overhead(ax, overhead: pd.DataFrame) -> None:
    """Ratio CLEAR / cVAE without conformal loss: median bar and one dot per seed."""
    x = np.arange(len(RATIOS))
    for xi, (column, _) in zip(x, RATIOS):
        values = overhead[column].to_numpy()
        median = float(np.median(values))
        ax.bar(xi, median, 0.55, color=METHOD_COLORS_COVGAP["conftr"], edgecolor="#222222", linewidth=0.45,
               zorder=3)
        ax.scatter(np.full(len(values), xi), values, s=14, color="#222222", zorder=4)
        ax.text(xi, max(values.max(), median) * 1.03, f"×{median:.2f}", ha="center", va="bottom", fontsize=10,
                fontweight="bold")
    ax.axhline(1.0, color="#555555", linestyle="--", linewidth=0.9, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in RATIOS])
    top = max(overhead[[column for column, _ in RATIOS]].to_numpy().max(), 1.0)
    ax.set_ylim(0, top * 1.2)
    ax.set_ylabel("CLEAR / cVAE without conformal loss", fontweight="bold")
    epochs = int(overhead["epochs_clear"].median())
    ax.set_title(f"Cost of the conformal loss ({epochs} epochs each)", loc="left", pad=8, fontweight="bold")
    panel_label(ax, "C")
    clean_axis(ax)


def make_figure(summary: pd.DataFrame, overhead: pd.DataFrame) -> list:
    configure_matplotlib("covgap")
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), constrained_layout=True)
    wall = summary["wall_seconds_max"].max()
    unit, scale = ("min", 1 / 60) if wall >= 120 else ("s", 1.0)
    plot_methods(axes[0], summary, "wall_seconds", f"Wall time ({unit})", "Runtime", "A", scale=scale)
    plot_methods(axes[1], summary, "peak_pss_mib", "Peak RAM (GiB)", "Peak RAM", "B", scale=1 / 1024)
    if overhead.empty:
        axes[2].set_axis_off()
    else:
        plot_overhead(axes[2], overhead)
    return save_all(fig, BASENAME)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_PATH, help="raw.csv written by paper/run_performance.py.")
    args = parser.parse_args()
    if not args.raw.exists():
        raise FileNotFoundError(f"{args.raw} not found. Run paper/run_performance.py first.")
    raw = pd.read_csv(args.raw)
    if "started_on_quiet_gpu" in raw.columns:
        noisy = raw[~raw["started_on_quiet_gpu"].astype(bool)]
        if len(noisy):
            print(f"Warning: {len(noisy)}/{len(raw)} measurements started on a busy GPU. Their wall times are unreliable.")
    summary = summarize(raw[raw["method"].isin(METHOD_ORDER)])
    overhead = conformal_overhead(raw) if set(ARMS) <= set(raw["method"]) else pd.DataFrame()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTDIR / f"{BASENAME}_summary.csv", index=False)
    overhead.to_csv(OUTDIR / f"{BASENAME}_conformal_overhead.csv", index=False)
    paths = make_figure(summary, overhead)
    plt.close("all")
    print("Generated files:")
    for path in paths:
        print(f"- {path}")


if __name__ == "__main__":
    main()
