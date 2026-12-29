"""Compare 1D EIG and alpha=0 utility estimates across sample counts."""

import argparse
import os

import matplotlib
import numpy as np
from matplotlib.ticker import ScalarFormatter

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DATA_DIR = os.path.join(BASE_DIR, "data", "1d")
SAVE_DIR = os.path.join(BASE_DIR, "plots", "1d")
ESTIMATOR_STYLES = {
    "sq": dict(color="#7B3294", linestyle="--", marker="o"),
    "eig": dict(color="#008C95", linestyle=":", marker="s"),
}


def load_results(noise, N, trials):
    sq_path = os.path.join(
        DATA_DIR, f"reuse_only_vs_d_1d_N={N}_noise={noise}_trials={trials}.npz"
    )
    eig_path = os.path.join(
        DATA_DIR, f"eig_vs_d_1d_N={N}_noise={noise}_trials={trials}.npz"
    )
    with np.load(sq_path) as data:
        alpha_indices = np.flatnonzero(
            np.isclose(data["alphas"], 0, rtol=0, atol=1e-12)
        )
        if len(alpha_indices) != 1:
            raise ValueError(f"Expected one alpha=0 column in {sq_path}")
        idx = alpha_indices[0]
        sq = {"means": data["means"][:, idx],
              "variances": data["variances"][:, idx],
              "counts": data["counts"][:, idx],
              "d_values": data["d_values"]}
        if int(data["N"]) != N or float(data["noise"]) != noise:
            raise ValueError(f"Metadata does not match {sq_path}")
    with np.load(eig_path) as data:
        eig = {key: data[key] for key in
               ("means", "variances", "counts", "d_values")}
        if int(data["N"]) != N or float(data["noise"]) != noise:
            raise ValueError(f"Metadata does not match {eig_path}")
    if not np.array_equal(sq["d_values"], eig["d_values"]):
        raise ValueError(f"Design grids differ for N={N}")
    for path, result in ((sq_path, sq), (eig_path, eig)):
        if result["means"].shape != result["d_values"].shape:
            raise ValueError(f"Unexpected mean shape in {path}")
        if result["variances"].shape != result["d_values"].shape:
            raise ValueError(f"Unexpected variance shape in {path}")
        if not np.all(result["counts"] == trials):
            raise ValueError(f"Expected {trials} trials at every point in {path}")
    return sq, eig


def plot_estimator(ax, x, y, estimator, label):
    ax.plot(x, y, label=label, linewidth=1.8, markersize=4,
            markevery=10, markerfacecolor="white", markeredgewidth=0.9,
            **ESTIMATOR_STYLES[estimator])


def plot_comparison(noise, n_values, trials):
    results = {N: load_results(noise, N, trials) for N in n_values}
    x = results[n_values[0]][0]["d_values"]
    for N in n_values[1:]:
        if not np.array_equal(x, results[N][0]["d_values"]):
            raise ValueError(f"Design grids differ across N={n_values}")

    fig, axes = plt.subplots(2, len(n_values),
                             figsize=(3.1 * len(n_values), 5.8),
                             sharex=True, sharey="row", squeeze=False)
    for column, N in enumerate(n_values):
        sq, eig = results[N]
        mean_ax, variance_ax = axes[:, column]
        plot_estimator(mean_ax, x, sq["means"], "sq", r"$\widehat{U}_{0}$")
        plot_estimator(mean_ax, x, eig["means"], "eig",
                       r"$\widehat{\mathrm{EIG}}$")
        plot_estimator(variance_ax, x, sq["variances"], "sq",
                       r"$\widehat{U}_{0}$")
        plot_estimator(variance_ax, x, eig["variances"], "eig",
                       r"$\widehat{\mathrm{EIG}}$")
        mean_ax.text(0.05, 0.94, rf"$N={N:,}$", transform=mean_ax.transAxes,
                     ha="left", va="top",
                     bbox=dict(facecolor="white", edgecolor="none",
                               alpha=0.8, pad=1.5))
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
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.97), handlelength=3.0, columnspacing=2.0)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.10, top=0.85,
                        wspace=0.32, hspace=0.30)

    os.makedirs(SAVE_DIR, exist_ok=True)
    stem = f"paper_eig_vs_u_alpha0_1d_noise={noise}"
    for extension in ("pdf", "png"):
        path = os.path.join(SAVE_DIR, f"{stem}.{extension}")
        fig.savefig(path, dpi=400, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise", type=float, default=0.0001)
    parser.add_argument("--N", type=int, nargs="+", default=[500, 1000, 5000])
    parser.add_argument("--trials", type=int, default=1000)
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 10, "legend.fontsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42,
    })
    plot_comparison(args.noise, args.N, args.trials)


if __name__ == "__main__":
    main()
