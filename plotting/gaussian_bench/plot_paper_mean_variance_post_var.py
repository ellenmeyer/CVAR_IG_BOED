"""Create paper figures for the 1,000-trial Gaussian benchmark.

Run from any directory with::

    python plotting/gaussian_bench/plot_paper_mean_variance.py

Two combined and four separate figures are saved as PDF and PNG in
plots/gaussian_bench.
"""

import os
import sys

import matplotlib
import numpy as np
from matplotlib.ticker import ScalarFormatter

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DATA_DIR = os.path.join(BASE_DIR, "data", "gaussian_bench")
SAVE_DIR = os.path.join(BASE_DIR, "plots", "gaussian_bench")
sys.path.append(BASE_DIR)

from src.analyticals import analytical_post_var

NOISE_VALUES = (0.5, 0.0001)
N_VALUES = (1000, 5000)
ALPHAS = (0.0, 0.25, 0.5, 0.75)
TRIALS = 1000

# Color and line/marker style both identify N, including in grayscale prints.
LINE_STYLES = {
    5000: dict(color="#0072B2", linestyle="-", marker="o"),
    1000: dict(color="#D55E00", linestyle="--", marker="s"),
    10000: dict(color="#009E73", linestyle=":", marker="^"),
}


def load_results(noise, N,M):
    fname = f"post_var_N={N}_M={M}_noise={noise}_trials={TRIALS}.npz"
    path = os.path.join(DATA_DIR, fname)
    with np.load(path) as data:
        results = {key: data[key] for key in ("means", "variances", "counts", "d_values", "alphas")}
        if int(data["N"]) != N or float(data["noise"]) != noise:
            raise ValueError(f"Metadata does not match filename: {path}")

    shape = (len(results["d_values"]), len(results["alphas"]))
    print(shape)
    print(results["d_values"][100])
    print(results["means"][100])
    if results["means"].shape != shape or results["variances"].shape != shape:
        raise ValueError(f"Unexpected data shape: {path}")
    if not np.all(results["counts"] == TRIALS):
        raise ValueError(f"Expected {TRIALS} trials at every point: {path}")
    for alpha in ALPHAS:
        if not np.any(np.isclose(results["alphas"], alpha, rtol=0, atol=1e-12)):
            raise ValueError(f"Missing alpha={alpha}: {path}")
    return results


def plot_panel(ax, results, noise, alpha, statistic):
    if statistic == "means":
        x = results[N_VALUES[0]]["d_values"]
        ax.plot(x, np.sqrt(analytical_post_var(x, 2, noise)), color="black",
                linewidth=2.6, label="Analytical", zorder=1)

    for N in N_VALUES:
        result = results[N]
        alpha_idx = np.flatnonzero(np.isclose(result["alphas"], alpha, rtol=0, atol=1e-12))[0]
        x = result["d_values"]
        y = result[statistic][:, alpha_idx]
        ax.plot(
            x, y, label=rf"$N={N:,}$", linewidth=1.7,
            markersize=4, markevery=10, markerfacecolor="white",
            markeredgewidth=0.9, **LINE_STYLES[N]
        )

    ax.text(
        0.04 if statistic == "means" else 0.96, 0.94,
        rf"$\alpha={alpha:g}$", transform=ax.transAxes,
        ha="left" if statistic == "means" else "right", va="top",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5),
    )
    ax.set_xlim(results[N_VALUES[0]]["d_values"][[0, -1]])
    ax.grid(True, color="0.88", linewidth=0.6)
    ax.tick_params(direction="in", top=True, right=True)
    if statistic == "variances":
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((-2, 2))
        ax.yaxis.set_major_formatter(formatter)


def add_legend(fig, ax, top):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, top), handlelength=3.0, columnspacing=2.0)


def save_figure(fig, stem):
    for extension in ("pdf", "png"):
        path = os.path.join(SAVE_DIR, f"{stem}.{extension}")
        fig.savefig(path, dpi=400, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def plot_figure(results, noise, statistic):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True, sharey=True)
    axes = axes.ravel()

    for ax, alpha in zip(axes, ALPHAS):
        plot_panel(ax, results, noise, alpha, statistic)

    for ax in axes[2:]:
        ax.set_xlabel(r"$\xi$")
    ylabel = (
        r"Estimated mean of $\widehat{U}_{\alpha}$" if statistic == "means"
        else r"Estimated variance of $\widehat{U}_{\alpha}$"
    )
    for ax in axes[::2]:
        ax.set_ylabel(ylabel)

    add_legend(fig, axes[0], 0.96)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.10, top=0.86,
                        wspace=0.35, hspace=0.28)
    save_figure(fig, f"post_var_paper_{statistic}_noise={noise}")


def plot_combined(results, noise):
    # Four alpha cases run side by side; means are above variances.
    fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.6), sharex=True, sharey="row")
    for column, alpha in enumerate(ALPHAS):
        plot_panel(axes[0, column], results, noise, alpha, "means")
        plot_panel(axes[1, column], results, noise, alpha, "variances")

    axes[0, 0].set_ylabel(r"Estimated mean of $\widehat{U}_{\alpha}$")
    axes[1, 0].set_ylabel(r"Estimated variance of $\widehat{U}_{\alpha}$")
    for ax in axes[-1]:
        ax.set_xlabel(r"$\xi$")
    add_legend(fig, axes[0, 0], 0.985)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.11, top=0.87,
                        wspace=0.34, hspace=0.30)
    save_figure(fig, f"post_var_paper_combined_noise={noise}")


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
    })
    os.makedirs(SAVE_DIR, exist_ok=True)

    for noise in NOISE_VALUES:
        results = {N: load_results(noise, N, N) for N in N_VALUES}
        first = results[N_VALUES[0]]
        for N in N_VALUES[1:]:
            if not np.array_equal(results[N]["d_values"], first["d_values"]):
                raise ValueError(f"Design grids differ for noise={noise}")
        for statistic in ("means", "variances"):
            plot_figure(results, noise, statistic)
        plot_combined(results, noise)


if __name__ == "__main__":
    main()
