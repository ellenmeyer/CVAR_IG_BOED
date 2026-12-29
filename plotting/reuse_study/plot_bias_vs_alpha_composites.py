"""Compare estimator bias across alpha for the saved v2 sample sizes."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from bias_variance_vs_alpha import load_results
from plot_all_alpha_composites import COLORS, SAMPLE_SIZES, SAVE_DIR
from src.analyticals import analyticalSQ


LABELS = ("Full Reuse", "No Reuse", "Some Reuse")


def make_figure(results, sample_sizes, d, noise, no_reuse_only=False):
    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True,
                             layout="constrained")
    cases = (1,) if no_reuse_only else range(3)

    for ax, n in zip(axes.flat, sample_sizes):
        alphas, means, _ = results[n]
        baseline = np.array([analyticalSQ(float(alpha), d, 2, noise)
                             for alpha in alphas])
        ax.axhline(0, color="black", linestyle="--", linewidth=1.6,
                   label="Zero bias")
        for case in cases:
            ax.plot(alphas, means[:, case] - baseline, marker="o",
                    color=COLORS[case], linewidth=1.9, markersize=5.2,
                    label=LABELS[case], zorder=3)
        if no_reuse_only:
            ax.set_yscale("symlog", linthresh=1e-5)
        ax.set_title(f"N = {n:,}", fontsize=12)
        ax.set_xticks(alphas)
        ax.grid(True, which="major", alpha=0.24, linewidth=0.8)
        ax.tick_params(labelsize=9)

    handles = [Line2D([], [], color="black", linestyle="--",
                      linewidth=1.6, label="Zero bias")]
    handles.extend(Line2D([], [], color=COLORS[case], marker="o",
                          linewidth=1.9, label=LABELS[case]) for case in cases)
    fig.legend(handles=handles, loc="outside lower center",
               ncol=len(handles), frameon=False, fontsize=11)
    title = "No Reuse estimator bias vs alpha" if no_reuse_only else "Estimator bias vs alpha"
    fig.suptitle(f"{title}  |  d={d:g}, noise variance={noise:g}", fontsize=16)
    ylabel = "Mean estimate − analytical SQ"
    if no_reuse_only:
        ylabel += " (symmetric log scale)"
    fig.supylabel(ylabel, fontsize=12)
    fig.supxlabel(r"$\alpha$", fontsize=12)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d", type=float, default=3.0)
    parser.add_argument("--noise", type=float, default=0.5)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--samples", type=int, nargs=4, default=SAMPLE_SIZES)
    args = parser.parse_args()
    sample_sizes = tuple(args.samples)
    if tuple(sorted(set(sample_sizes))) != sample_sizes:
        parser.error("Provide four distinct sample sizes in increasing order")

    results = load_results(args.d, args.noise, args.trials)
    for n in sample_sizes:
        if n not in results:
            raise FileNotFoundError(f"No saved study for N={n}")
        alphas, means, _ = results[n]
        if means.shape != (5, 3) or len(alphas) != 5 or not np.isfinite(means).all():
            raise ValueError(f"Unexpected saved study values for N={n}")

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    n_label = "-".join(map(str, sample_sizes))
    for no_reuse_only, prefix in ((False, "biasv2_vs_alpha"),
                                  (True, "biasv2_no_reuse_symlog_vs_alpha")):
        fig = make_figure(results, sample_sizes, args.d, args.noise,
                          no_reuse_only=no_reuse_only)
        stem = f"{prefix}_all_N={n_label}_d={args.d}_noise={args.noise}"
        paths = [SAVE_DIR / f"{stem}.{suffix}" for suffix in ("pdf", "png")]
        if any(path.exists() for path in paths):
            raise FileExistsError(f"Output already exists: {stem}")
        for path in paths:
            fig.savefig(path, dpi=300)
            print(f"Saved {path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
