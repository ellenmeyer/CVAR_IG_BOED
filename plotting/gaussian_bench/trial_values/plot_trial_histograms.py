"""Layer the SQ and EIG estimator distributions over 1000 trials."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from load_trials import OUT, load


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--d", type=float, default=3.0,
                   help="Saved grid design to show (default: 3)")
    args = p.parse_args()
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 9, "axes.labelsize": 10,
                         "pdf.fonttype": 42, "savefig.dpi": 400})
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 6.2),
                             constrained_layout=True)
    for row, noise in enumerate((0.5, 0.0001)):
        for col, N in enumerate((500, 1000)):
            ax = axes[row, col]
            sq, d_values, alphas = load("sq", N, noise)
            eig, d_eig, _ = load("eig", N, noise)
            if not np.array_equal(d_values, d_eig):
                raise ValueError("Design grids differ")
            d_idx = int(np.argmin(abs(d_values - args.d)))
            a_idx = int(np.flatnonzero(np.isclose(alphas, 0))[0])
            sq = sq[:, d_idx, a_idx]
            eig = eig[:, d_idx]
            lo, hi = np.min(np.r_[sq, eig]), np.max(np.r_[sq, eig])
            bins = np.linspace(lo, hi, 43)
            for values, color, label, line_style, line_zorder in (
                (sq, "#7B3294", r"$\widehat{U}_{0}$", "--", 8),
                (eig, "#008C95", r"$\widehat{U}_{\mathrm{NMC}}$", "-", 7)):
                ax.hist(values, bins=bins, density=True, color=color,
                        alpha=0.47, edgecolor="none", label=label)
                ax.axvline(values.mean(), color=color,
                           linestyle=line_style, linewidth=1.8,
                           zorder=line_zorder, label="Mean " + label)
            ax.set_title(rf"$N={N:,}$, $\sigma^2={noise:g}$")
            ax.set_ylabel("Density")
            ax.grid(axis="y", color="0.88", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(direction="in", top=True, right=True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4,
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.04))
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        path = OUT / f"sq0_eig_trial_histograms_d={d_values[d_idx]:g}.{suffix}"
        fig.savefig(path, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
