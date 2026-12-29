"""Mean and variance comparison using the saved trial values."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter

from load_trials import ROOT, OUT, load
import sys
sys.path.insert(0, str(ROOT))
from src.analyticals import analyticalEIG


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--noise", type=float, required=True)
    args = p.parse_args()
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 9, "axes.labelsize": 10,
                         "pdf.fonttype": 42, "savefig.dpi": 400})
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.6), sharex=True,
                             sharey="row", constrained_layout=True)
    for col, N in enumerate((500, 1000)):
        sq, d_sq, alphas = load("sq", N, args.noise)
        eig, d_eig, _ = load("eig", N, args.noise)
        if not np.array_equal(d_sq, d_eig):
            raise ValueError("Design grids differ")
        idx = np.flatnonzero(np.isclose(alphas, 0))
        if len(idx) != 1:
            raise ValueError("Missing SQ alpha=0")
        sq = sq[:, :, idx[0]]
        axes[0, col].plot(d_sq, analyticalEIG(d_sq, 2, args.noise),
                          color="black", linewidth=2, label="Analytical")
        for values, color, label, style in (
            (sq, "#7B3294", r"$\widehat{U}_{0}$", "--"),
            (eig, "#008C95", r"$\widehat{\mathrm{EIG}}$", ":")):
            axes[0, col].plot(d_sq, values.mean(axis=0), color=color,
                              linestyle=style, linewidth=1.9, label=label)
            axes[1, col].plot(d_sq, values.var(axis=0), color=color,
                              linestyle=style, linewidth=1.9)
        axes[0, col].set_title(rf"$N={N:,}$")
        axes[1, col].set_xlabel(r"Design $d$")
        axes[1, col].yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    axes[0, 0].set_ylabel("Mean estimate (nats)")
    axes[1, 0].set_ylabel("Trial variance (nats$^2$)")
    for ax in axes.flat:
        ax.grid(color="0.88", linewidth=0.6)
        ax.tick_params(direction="in", top=True, right=True)
        ax.set_xlim(0, 3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 1.055))
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        path = OUT / f"paper_eig_vs_u_alpha0_noise={args.noise}.{suffix}"
        if path.exists():
            raise FileExistsError(path)
        fig.savefig(path, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
