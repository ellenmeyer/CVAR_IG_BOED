"""Combine the corrected semi-analytical N plots across alpha."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analyticals import analyticalSQ


DATA_PATH = (ROOT / "data" / "bias_variance_study" /
             "semi_analytical_rerun_2026-09-29" /
             "semi_analytical_d=3.0_noise=0.5_trials=1000.npz")
SAVE_DIR = (ROOT / "plots" / "bias_variance_study" /
            "semi_analytical_rerun_2026-09-29_corrected" / "composites")
COLOR = "#1f77b4"


def format_sample_size(value, _position):
    return f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"


def make_figure(kind, means, variances, sample_sizes, alphas, baseline, d, noise):
    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.7), layout="constrained")

    for index, alpha in enumerate(alphas):
        ax = axes.flat[index]
        estimate = means[:, index, 0]
        if kind == "mean":
            spread = 2 * np.sqrt(variances[:, index, 0])
            ax.fill_between(sample_sizes, estimate - spread, estimate + spread,
                            color=COLOR, alpha=0.20, linewidth=0)
            ax.axhline(baseline[index], color="black", linestyle="--",
                       linewidth=1.6)
            values = estimate
        elif kind == "bias":
            ax.axhline(0, color="black", linestyle="--", linewidth=1.6)
            values = estimate - baseline[index]
        else:
            values = variances[:, index, 0]
            ax.set_yscale("log")
        ax.plot(sample_sizes, values, marker="o", color=COLOR,
                linewidth=1.9, markersize=5.2, zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(sample_sizes))
        ax.xaxis.set_major_formatter(FuncFormatter(format_sample_size))
        ax.set_xlim(sample_sizes[0] / 1.18, sample_sizes[-1] * 1.18)
        ax.set_title(rf"$\alpha={alpha:g}$", fontsize=12)
        ax.grid(True, which="major", alpha=0.24, linewidth=0.8)
        ax.tick_params(labelsize=9)
        if index < 3:
            ax.tick_params(labelbottom=False)

    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    handles = [Line2D([], [], color=COLOR, marker="o", linewidth=1.9,
                      label="Estimate")]
    if kind == "mean":
        handles.extend((Patch(facecolor=COLOR, alpha=0.20,
                              label=r"$\pm2$ standard deviations"),
                        Line2D([], [], color="black", linestyle="--",
                               linewidth=1.6, label="Analytical baseline")))
        title, ylabel = r"Mean estimate with $\pm2$ standard deviations", "Mean estimate"
    elif kind == "bias":
        handles.append(Line2D([], [], color="black", linestyle="--",
                              linewidth=1.6, label="Zero bias"))
        title, ylabel = "Estimator bias", "Mean estimate − analytical SQ"
    else:
        title, ylabel = "Estimate variance", "Variance"
    legend_ax.legend(handles=handles, loc="center", frameon=False, fontsize=12)
    fig.suptitle(f"{title}  |  d={d:g}, noise variance={noise:g}", fontsize=16)
    fig.supylabel(ylabel, fontsize=12)
    fig.supxlabel("Sample size N", fontsize=12)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=SAVE_DIR)
    args = parser.parse_args()

    with np.load(args.data) as data:
        means = data["means"].copy()
        variances = data["variances"].copy()
        sample_sizes = data["sample_sizes"].copy()
        alphas = data["alphas"].copy()
        d = float(data["d"])
        noise = float(data["noise"])
    if means.shape != (len(sample_sizes), len(alphas), 1) or len(alphas) != 5:
        raise ValueError(f"Unexpected mean shape: {means.shape}")
    if (variances.shape != means.shape or not np.isfinite(means).all() or
            not np.isfinite(variances).all() or np.any(variances <= 0)):
        raise ValueError("Invalid means or variances in saved rerun")
    if np.any(np.diff(sample_sizes) <= 0) or sample_sizes[0] <= 0:
        raise ValueError("Sample sizes must be positive and increasing")
    baseline = np.array([analyticalSQ(float(alpha), d, 2, noise)
                         for alpha in alphas])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stems = {kind: f"{kind}_all_alpha_vs_N_d={d}_noise={noise}"
             for kind in ("mean_2std", "bias", "variance")}
    paths = [args.output_dir / f"{stem}.{suffix}"
             for stem in stems.values() for suffix in ("pdf", "png")]
    if any(path.exists() for path in paths):
        raise FileExistsError("A composite output already exists")

    for kind, prefix in (("mean", "mean_2std"),
                         ("bias", "bias"), ("variance", "variance")):
        fig = make_figure(kind, means, variances, sample_sizes, alphas,
                          baseline, d, noise)
        for suffix in ("pdf", "png"):
            path = args.output_dir / f"{stems[prefix]}.{suffix}"
            fig.savefig(path, dpi=300)
            print(f"Saved {path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
