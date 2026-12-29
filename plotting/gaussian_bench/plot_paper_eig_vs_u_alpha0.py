"""Compare the alpha=0 utility estimator with the EIG estimator.

Run once for each noise value::

    python plotting/gaussian_bench/plot_paper_eig_vs_u_alpha0.py --noise 0.0001
    python plotting/gaussian_bench/plot_paper_eig_vs_u_alpha0.py --noise 0.5

Each run saves one 2x3 paper figure as PDF and PNG in plots/gaussian_bench.
"""

import argparse
import os
import sys

import matplotlib
import numpy as np
from matplotlib.ticker import ScalarFormatter

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
SQ_DIR = os.path.join(BASE_DIR, "data", "gaussian_bench")
EIG_DIRS = (os.path.join(BASE_DIR, "data", "eig_study"), SQ_DIR)
SAVE_DIR = os.path.join(BASE_DIR, "plots", "gaussian_bench")
sys.path.append(BASE_DIR)

from src.analyticals import analyticalEIG


N_VALUES = (500, 500)
TRIALS = 1000
ESTIMATOR_STYLES = {
    "sq": dict(color="#7B3294", linestyle="--", marker="o"),
    "eig": dict(color="#008C95", linestyle=":", marker="s"),
}


def load_results(noise, N):
    sq_path = os.path.join(
        SQ_DIR, f"reuse_only_vs_d_N={N}_noise={noise}_trials={TRIALS}.npz"
    )
    eig_name = f"eig_vs_d_v128_N={N}_noise={noise}_trials={TRIALS}.npz"
    eig_path = next(
        (os.path.join(directory, eig_name) for directory in EIG_DIRS
         if os.path.exists(os.path.join(directory, eig_name))), None
    )
    if eig_path is None:
        raise FileNotFoundError(f"Missing EIG results for N={N}, noise={noise}: {eig_name}")

    with np.load(sq_path) as data:
        alpha_indices = np.flatnonzero(np.isclose(data["alphas"], 0, rtol=0, atol=1e-12))
        if len(alpha_indices) != 1:
            raise ValueError(f"Expected one alpha=0 column in {sq_path}")
        idx = alpha_indices[0]
        sq = {
            "means": data["means"][:, idx],
            "variances": data["variances"][:, idx],
            "counts": data["counts"][:, idx],
            "d_values": data["d_values"],
        }
        if int(data["N"]) != N or float(data["noise"]) != noise:
            raise ValueError(f"Metadata does not match {sq_path}")

    with np.load(eig_path) as data:
        eig = {key: data[key] for key in ("means", "variances", "counts", "d_values")}
        if int(data["N"]) != N or float(data["noise"]) != noise:
            raise ValueError(f"Metadata does not match {eig_path}")

    if not np.array_equal(sq["d_values"], eig["d_values"]):
        print(sq["d_values"])
        print(eig["d_values"])
        raise ValueError(f"Design grids differ for N={N}, noise={noise}")
    for path, result in ((sq_path, sq), (eig_path, eig)):
        if result["means"].shape != result["d_values"].shape:
            raise ValueError(f"Unexpected mean shape in {path}")
        if result["variances"].shape != result["d_values"].shape:
            raise ValueError(f"Unexpected variance shape in {path}")
        if not np.all(result["counts"] == TRIALS):
            raise ValueError(f"Expected {TRIALS} trials at every point in {path}")
    return sq, eig


def plot_estimator(ax, x, y, estimator, label):
    ax.plot(
        x, y, label=label, linewidth=1.8, markersize=4,
        markevery=10, markerfacecolor="white", markeredgewidth=0.9,
        **ESTIMATOR_STYLES[estimator]
    )


def plot_comparison(noise):
    results = {N: load_results(noise, N) for N in N_VALUES}
    x = results[N_VALUES[0]][0]["d_values"]
    for N in N_VALUES[1:]:
        if not np.array_equal(x, results[N][0]["d_values"]):
            raise ValueError(f"Design grids differ across N for noise={noise}")

    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.8), sharex=True, sharey="row")
    for column, N in enumerate(N_VALUES):
        sq, eig = results[N]
        mean_ax, variance_ax = axes[:, column]

        mean_ax.plot(x, analyticalEIG(x, 2, noise), color="black",
                     linewidth=2.6, label="Analytical", zorder=1)
        plot_estimator(mean_ax, x, sq["means"], "sq", r"$\widehat{U}_{0}$")
        plot_estimator(mean_ax, x, eig["means"], "eig", r"$\widehat{\mathrm{EIG}}$")
        plot_estimator(variance_ax, x, sq["variances"], "sq", r"$\widehat{U}_{0}$")
        plot_estimator(variance_ax, x, eig["variances"], "eig", r"$\widehat{\mathrm{EIG}}$")

        mean_ax.text(
            0.05, 0.94, rf"$N={N:,}$", transform=mean_ax.transAxes,
            ha="left", va="top",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5),
        )
        for ax in (mean_ax, variance_ax):
            ax.set_xlim(x[[0, -1]])
            ax.grid(True, color="0.88", linewidth=0.6)
            ax.tick_params(direction="in", top=True, right=True)
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((-2, 2))
        variance_ax.yaxis.set_major_formatter(formatter)
        variance_ax.set_xlabel(r"$\xi$")

    axes[0, 0].set_ylabel("Estimated mean")
    axes[1, 0].set_ylabel("Estimated variance")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.97), handlelength=3.0, columnspacing=2.0)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.10, top=0.85,
                        wspace=0.32, hspace=0.30)

    os.makedirs(SAVE_DIR, exist_ok=True)
    stem = f"paper_eig_vs_u_alpha0_noise={noise}"
    for extension in ("pdf", "png"):
        path = os.path.join(SAVE_DIR, f"{stem}.{extension}")
        fig.savefig(path, dpi=400, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise", type=float, required=True, choices=(0.0001, 0.5))
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
    })
    plot_comparison(args.noise)


if __name__ == "__main__":
    main()
