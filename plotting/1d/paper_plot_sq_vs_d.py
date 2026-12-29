"""Paper plot of the nonlinear 1D superquantile estimates.

Run from any directory with::

    python plotting/1d/paper_plot_sq_vs_d.py

The default input is SQ_noise_0.0001_samples_10000_seed_2457.npz.
"""

import argparse
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DATA_DIR = os.path.join(BASE_DIR, "data", "1d")
SAVE_DIR = os.path.join(BASE_DIR, "plots", "1d")

LINE_STYLES = (
    dict(color="#B2182B", linestyle="-", marker="o"),
    dict(color="#D55E00", linestyle="--", marker="s"),
    dict(color="#009E73", linestyle=":", marker="^"),
    dict(color="#0072B2", linestyle="-.", marker="D"),
    dict(color="#7B3294", linestyle=(0, (5, 2, 1, 2, 1, 2)), marker="v"),
)


def load_sq(noise, samples, seed):
    fname = f"SQ_noise_{noise}_samples_{samples}_seed_{seed}.npz"
    path = os.path.join(DATA_DIR, fname)
    with np.load(path) as data:
        sq = data["sq"]
        d_values = data["d"]
        alphas = data["alphas"]
        if float(data["noise"]) != noise or int(data["num_samples"]) != samples:
            raise ValueError(f"Metadata does not match filename: {path}")

    if sq.shape != (len(alphas), len(d_values)):
        raise ValueError(f"Unexpected SQ shape in {path}: {sq.shape}")
    if not np.isfinite(sq).all():
        raise ValueError(f"Nonfinite SQ values in {path}")
    return {"sq": sq, "d_values": d_values, "alphas": alphas}


def plot_sq_vs_d(sq_results, noise, samples):
    d_values = sq_results["d_values"]
    alphas = sq_results["alphas"]
    if len(alphas) > len(LINE_STYLES):
        raise ValueError("Add line styles for the additional alpha values")

    fig, ax = plt.subplots(figsize=(4.8, 5.0))
    for j, alpha in enumerate(alphas):
        ax.plot(
            d_values, sq_results["sq"][j, :],
            label=rf"$\alpha={alpha:g}$", linewidth=1.8,
            markersize=4, markevery=10, markerfacecolor="white",
            markeredgewidth=0.9, **LINE_STYLES[j]
        )

    ax.set_xlim(d_values[[0, -1]])
    ax.set_xlabel(r"$\xi$")
    ax.set_ylabel(r"$\widehat{U}_{\alpha}(\xi)$")
    ax.grid(True, color="0.88", linewidth=0.6)
    ax.tick_params(direction="in", top=True, right=True)

    handles, labels = ax.get_legend_handles_labels()
    legend_order = (0, 3, 1, 4, 2)
    fig.legend([handles[i] for i in legend_order],
               [labels[i] for i in legend_order],
               loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.98), handlelength=2.4, columnspacing=1.2)
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.12, top=0.83)

    os.makedirs(SAVE_DIR, exist_ok=True)
    stem = f"paper_sq_vs_d_noise={noise}_samples={samples}"
    for extension in ("pdf", "png"):
        path = os.path.join(SAVE_DIR, f"{stem}.{extension}")
        fig.savefig(path, dpi=400, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise", type=float, default=0.0001)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2457)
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
    sq_results = load_sq(args.noise, args.samples, args.seed)
    plot_sq_vs_d(sq_results, args.noise, args.samples)


if __name__ == "__main__":
    main()
