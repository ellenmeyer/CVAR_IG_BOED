"""Paper-ready paired histograms for Gaussian per-observation quantities."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "gaussian_bench" / "utility_histograms"
OUT = ROOT / "plots" / "gaussian_bench" / "utility_histograms"


def plot_histograms(full_range):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), constrained_layout=True)
    colors = ("#7B3294", "#008C95")
    for ax, noise in zip(axes, (0.5, 0.0001)):
        with np.load(DATA / f"paired_utilities_N=10000_d=2_noise={noise}.npz") as z:
            sq, eig = z["sq_utilities"], z["eig_utilities"]
        combined = np.r_[sq, eig]
        if full_range:
            low, high = np.min(combined), np.max(combined)
        else:
            low, high = np.quantile(combined, (0.001, 0.999))
        bins = np.linspace(low, high, 65)
        for values, color, label, line_style, line_zorder in (
            (sq, colors[0], r"$u_{\mathrm{post}}$", "--", 8),
            (eig, colors[1], r"$u_{\mathrm{score}}$", "-", 7)):
            ax.hist(values, bins=bins, density=True, alpha=0.48,
                    color=color, edgecolor="none", label=label)
            ax.axvline(np.mean(values), color=color, linestyle=line_style,
                       linewidth=1.8, zorder=line_zorder,
                       label="Mean " + label)
        ax.set_title(rf"Noise variance $\sigma^2={noise:g}$")
        ax.set_ylabel("Density")
        ax.grid(axis="y", color="0.88", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(direction="in", top=True, right=True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 1.09))
    OUT.mkdir(parents=True, exist_ok=True)
    stem = "sq0_eig_overlay_fullrange_N=10000_d=2" if full_range else "sq0_eig_overlay_N=10000_d=2"
    for suffix in ("pdf", "png"):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 10, "axes.labelsize": 11,
                         "pdf.fonttype": 42, "savefig.dpi": 400})
    plot_histograms(full_range=False)
    plot_histograms(full_range=True)


if __name__ == "__main__":
    main()
