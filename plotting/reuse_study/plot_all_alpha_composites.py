"""Paper figures combining the v2 mean, variance, and bias plots across alpha."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

from bias_variance_vs_alpha import load_results
from src.analyticals import analyticalSQ


ROOT = Path(__file__).resolve().parents[2]
SAVE_DIR = ROOT / "plots" / "reuse_study" / "composites"
SAMPLE_SIZES = (5000, 10000, 50000, 100000)
COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c")


def format_sample_size(value, _position):
    return f"{int(value / 1000)}k"


def style_axis(ax, sample_sizes, alpha, kind):
    ax.set_xscale("log")
    if kind == "variance":
        ax.set_yscale("log")
    elif kind == "no_reuse_bias":
        ax.set_yscale("symlog", linthresh=1e-5)
    ax.xaxis.set_major_locator(FixedLocator(sample_sizes))
    ax.xaxis.set_major_formatter(FuncFormatter(format_sample_size))
    ax.set_xlim(sample_sizes[0] / 1.18, sample_sizes[-1] * 1.18)
    ax.set_title(rf"$\alpha={alpha:g}$", fontsize=12)
    ax.grid(True, which="major", alpha=0.24, linewidth=0.8)
    ax.tick_params(labelsize=9)


def make_figure(means, variances, sample_sizes, alphas, d, noise, kind):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.7), layout="constrained")
    plt.rcParams["pdf.fonttype"] = 42
    labels = ("Full Reuse", "No Reuse", "Some Reuse")

    for index, alpha in enumerate(alphas):
        ax = axes.flat[index]
        if kind in ("mean", "bias", "no_reuse_bias"):
            baseline = analyticalSQ(float(alpha), d, 2, noise)
            ax.axhline(0 if kind in ("bias", "no_reuse_bias") else baseline, color="black",
                       linestyle="--", linewidth=1.6,
                       label="Zero bias" if kind in ("bias", "no_reuse_bias")
                       else "Analytical baseline")
        for case, (label, color) in enumerate(zip(labels, COLORS)):
            if kind == "no_reuse_bias" and case != 1:
                continue
            values = (means if kind in ("mean", "bias", "no_reuse_bias")
                      else variances)[:, index, case]
            if kind in ("bias", "no_reuse_bias"):
                values = values - baseline
            if kind == "mean":
                spread = 2 * np.sqrt(np.maximum(variances[:, index, case], 0))
                ax.fill_between(sample_sizes, values - spread, values + spread,
                                color=color, alpha=0.18, linewidth=0)
            ax.plot(sample_sizes, values, marker="o", color=color,
                    linewidth=1.9, markersize=5.2, label=label, zorder=3)
        if kind == "no_reuse_bias":
            ratio = sample_sizes[0] / np.asarray(sample_sizes)
            reference = 2 * (means[0, index, 1] - baseline) * ratio
            ax.plot(sample_sizes, reference, color="black", linestyle=":",
                    linewidth=1.8, label=r"$1/N$ reference", zorder=2)
        if kind == "variance":
            ratio = sample_sizes[0] / np.asarray(sample_sizes)
            reference = 2 * variances[0, index, 0] * ratio
            ax.plot(sample_sizes, reference, color="black", linestyle=":",
                    linewidth=1.8, label=r"$1/N$ reference", zorder=2)
        style_axis(ax, sample_sizes, alpha, kind)
        if index < 3:
            ax.tick_params(labelbottom=False)

    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    handles = []
    if kind in ("mean", "bias", "no_reuse_bias"):
        handles.append(Line2D([], [], color="black", linestyle="--",
                              linewidth=1.6,
                              label="Zero bias" if kind in ("bias", "no_reuse_bias")
                              else "Analytical baseline"))
        if kind == "no_reuse_bias":
            handles.append(Line2D([], [], color="black", linestyle=":",
                                  linewidth=1.8, label=r"$1/N$ reference"))
    elif kind == "variance":
        handles.append(Line2D([], [], color="black", linestyle=":",
                              linewidth=1.8, label=r"$1/N$ reference"))
    handles.extend(Line2D([], [], color=color, marker="o", linewidth=1.9,
                          label=label) for case, (color, label) in
                   enumerate(zip(COLORS, labels))
                   if kind != "no_reuse_bias" or case == 1)
    legend_ax.legend(handles=handles, loc="center", frameon=False, fontsize=12)

    if kind == "mean":
        fig.suptitle(r"Mean estimate with $\pm2$ standard deviations"
                     f"  |  d={d:g}, noise variance={noise:g}", fontsize=16)
        fig.supylabel("Mean estimate", fontsize=12)
    elif kind == "bias":
        fig.suptitle(f"Estimator bias  |  d={d:g}, noise variance={noise:g}",
                     fontsize=16)
        fig.supylabel("Mean estimate − analytical SQ", fontsize=12)
    elif kind == "no_reuse_bias":
        fig.suptitle(f"No Reuse estimator bias  |  d={d:g}, noise variance={noise:g}",
                     fontsize=16)
        fig.supylabel("Mean estimate − analytical SQ (symmetric log scale)",
                     fontsize=12)
    else:
        fig.suptitle(f"Estimate variance  |  d={d:g}, noise variance={noise:g}",
                     fontsize=16)
        fig.supylabel("Variance", fontsize=12)
    fig.supxlabel("Sample size N", fontsize=12)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d", type=float, default=3.0)
    parser.add_argument("--noise", type=float, default=0.5)
    parser.add_argument("--samples", type=int, nargs=4, default=SAMPLE_SIZES)
    args = parser.parse_args()
    sample_sizes = tuple(args.samples)
    if tuple(sorted(set(sample_sizes))) != sample_sizes:
        parser.error("Provide four distinct sample sizes in increasing order")
    results = load_results(args.d, args.noise, 1000)
    alphas = results[sample_sizes[0]][0]
    means = np.stack([results[n][1] for n in sample_sizes])
    variances = np.stack([results[n][2] for n in sample_sizes])
    loaded_sizes = np.asarray(sample_sizes)
    if (means.shape != (4, 5, 3) or variances.shape != means.shape or
            len(alphas) != 5 or not np.array_equal(loaded_sizes, sample_sizes)):
        raise ValueError("Unexpected dimensions or sample sizes in the saved study")
    if not np.isfinite(means).all() or not np.isfinite(variances).all():
        raise ValueError("Saved study contains non-finite results")
    if np.any(variances <= 0):
        raise ValueError("Variance must be positive for the log-scale plot")

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    n_label = "-".join(map(str, sample_sizes))
    for kind, prefix in (("mean", "meanv2_2std"),
                         ("variance", "variancev2"),
                         ("bias", "biasv2"),
                         ("no_reuse_bias", "biasv2_no_reuse_symlog")):
        fig = make_figure(means, variances, loaded_sizes, alphas,
                          args.d, args.noise, kind)
        stem = (f"{prefix}_all_alpha_N={n_label}"
                f"_d={args.d}_noise={args.noise}")
        for suffix in ("pdf", "png"):
            path = SAVE_DIR / f"{stem}.{suffix}"
            fig.savefig(path, dpi=300)
            print(f"Saved {path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
