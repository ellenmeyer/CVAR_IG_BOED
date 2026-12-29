"""Paper-style versions of the 1D histogram stacks in histostack.py."""

import argparse
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DATA_DIR = os.path.join(BASE_DIR, "data", "1d")
SAVE_DIR = os.path.join(BASE_DIR, "plots", "1d")

sys.path.append(os.path.join(BASE_DIR, "plotting"))
sys.path.append(BASE_DIR)

from histo_plotter import histo_plotter
from src.oed2 import opt_for_alpha


def load_sq(noise, N):
    seed = 2457
    fname = f"SQ_noise_{noise}_samples_{N}_seed_{seed}.npz"
    path = os.path.join(DATA_DIR, fname)
    with np.load(path) as data:
        return {
            "sq": data["sq"],
            "d_values": data["d"],
            "util": data["utils"],
            "alphas": data["alphas"],
        }


def histograms(alpha, loc_ind, sq_results, noise, samples):
    util = sq_results["util"]
    d_vals = sq_results["d_values"][loc_ind]
    num = len(loc_ind)

    fig, ax = plt.subplots(num, sharex=True, figsize=(4.8, 5.0))
    for i in np.arange(num):
        sq = opt_for_alpha(util[:, loc_ind[i]], alpha)
        lines, _ = histo_plotter(
            ax[i], util[:, loc_ind[i]], alpha, np.array([d_vals[i]]),
            sq, 2, 6, 11, 0.05, stack=True
        )
        ax[i].tick_params(direction="in", top=True, right=True, labelsize=7,
                          length=2.5, width=0.7)
        ax[i].spines["top"].set_linewidth(0.7)
        ax[i].spines["right"].set_linewidth(0.7)
        ax[i].spines["bottom"].set_linewidth(0.7)
        ax[i].spines["left"].set_linewidth(0.7)

    fig.supylabel("Density", fontsize=9, x=0.02)
    fig.supxlabel(r"$\hat{u}_{\mathrm{post}}$", fontsize=9, y=0.035)
    blue = Patch(facecolor="#2F65A7",
                 label=rf"Left $(1-{alpha:g})$ tail of the distribution")
    orange = Patch(facecolor="#D86018",
                   label="Remaining portion of the distribution")
    fig.legend(handles=[blue, lines[1], orange, lines[2]],
               loc="upper center", bbox_to_anchor=(0.5, 0.98),
               ncol=2, frameon=False, fontsize=7, handlelength=2.2,
               columnspacing=0.8)
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.11, top=0.84,
                        hspace=0.06)

    os.makedirs(SAVE_DIR, exist_ok=True)
    stem = f"paper_histostack_alpha={alpha:g}_noise={noise}_samples={samples}"
    for extension in ("pdf", "png"):
        save_path = os.path.join(SAVE_DIR, f"{stem}.{extension}")
        fig.savefig(save_path, dpi=400, bbox_inches="tight")
        print(f"Saved {save_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise", type=float, default=0.0001)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--dind", type=int, nargs="+",
                        default=[0, 20, 40, 60, 80, 100])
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

    sq_results = load_sq(args.noise, args.samples)
    for alpha in (0.25, 0.75):
        histograms(alpha, args.dind, sq_results, args.noise, args.samples)


if __name__ == "__main__":
    main()
