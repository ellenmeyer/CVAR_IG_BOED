"""Plot no-reuse estimator mean, bias, and variance across N, M, and L."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "reuse_study" / "no_reuse_nml"
SAVE_DIR = ROOT / "plots" / "reuse_study" / "no_reuse_nml"
VALUES = (1000, 5000, 10000, 50000)
COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c")
SWEEPS = ("N", "M", "L")


def format_sample_size(value, _position):
    return f"{int(value / 1000)}k"


def load_results(args):
    results = {}
    reference_alphas = None
    reference_true_sq = None
    for sweep in SWEEPS:
        for value in args.values:
            config = {"N": args.fixed, "M": args.fixed, "L": args.fixed}
            config[sweep] = value
            path = args.data_dir / (
                f"no_reuse_ratio_vary={sweep}_N={config['N']}"
                f"_M={config['M']}_L={config['L']}_d={args.d}"
                f"_noise={args.noise}_trials={args.trials}_seed={args.seed}.npz")
            with np.load(path) as data:
                means = data["means"].copy()
                variances = data["variances"].copy()
                alphas = data["alphas"].copy()
                true_sq = data["true_sq"].copy()
                estimates = data["estimates"].copy()
            if (means.shape != alphas.shape or variances.shape != alphas.shape or
                    estimates.shape != (args.trials, len(alphas)) or
                    not np.isfinite(estimates).all() or np.any(variances < 0)):
                raise ValueError(f"Invalid result data in {path}")
            if reference_alphas is None:
                reference_alphas, reference_true_sq = alphas, true_sq
            elif (not np.array_equal(alphas, reference_alphas) or
                  not np.allclose(true_sq, reference_true_sq)):
                raise ValueError(f"Alpha grid or analytical baseline differs in {path}")
            results[(sweep, value)] = (means, variances)
    return results, reference_alphas, reference_true_sq


def make_figure(kind, results, alphas, true_sq, values, fixed, d, noise):
    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.7), layout="constrained")
    values = np.asarray(values)
    for alpha_index, alpha in enumerate(alphas):
        ax = axes.flat[alpha_index]
        if kind in ("mean_2std", "mean"):
            ax.axhline(true_sq[alpha_index], color="black", linestyle="--",
                       linewidth=1.6, zorder=2)
        elif kind == "bias":
            ax.axhline(0, color="black", linestyle="--", linewidth=1.6,
                       zorder=2)
        elif kind == "variance":
            ax.set_yscale("log")
        for sweep, color in zip(SWEEPS, COLORS):
            means = np.array([results[(sweep, value)][0][alpha_index]
                              for value in values])
            variances = np.array([results[(sweep, value)][1][alpha_index]
                                  for value in values])
            if kind == "mean_2std":
                spread = 2 * np.sqrt(variances)
                ax.fill_between(values, means - spread, means + spread,
                                color=color, alpha=0.15, linewidth=0)
            y = (means - true_sq[alpha_index] if kind == "bias" else
                 variances if kind == "variance" else means)
            ax.plot(values, y, marker="o", color=color, linewidth=1.9,
                    markersize=5.2, zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(values))
        ax.xaxis.set_major_formatter(FuncFormatter(format_sample_size))
        ax.set_xlim(values[0] / 1.18, values[-1] * 1.18)
        ax.set_title(rf"$\alpha={alpha:g}$", fontsize=12)
        ax.grid(True, which="major", alpha=0.24, linewidth=0.8)
        ax.tick_params(labelsize=9)
        if alpha_index < 3:
            ax.tick_params(labelbottom=False)

    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    handles = [Line2D([], [], color=color, marker="o", linewidth=1.9,
                      label=f"Vary {sweep}")
               for sweep, color in zip(SWEEPS, COLORS)]
    if kind == "mean_2std":
        handles.extend((Patch(facecolor="0.5", alpha=0.15,
                              label=r"$\pm2$ standard deviations"),
                        Line2D([], [], color="black", linestyle="--",
                               linewidth=1.6, label="Analytical baseline")))
        title, ylabel = (r"No Reuse mean with $\pm2$ standard deviations",
                         "Mean estimate")
    elif kind == "mean":
        handles.append(Line2D([], [], color="black", linestyle="--",
                              linewidth=1.6, label="Analytical baseline"))
        title, ylabel = "No Reuse mean estimate", "Mean estimate"
    elif kind == "bias":
        handles.append(Line2D([], [], color="black", linestyle="--",
                              linewidth=1.6, label="Zero bias"))
        title, ylabel = "No Reuse estimator bias", "Mean estimate − analytical SQ"
    else:
        title, ylabel = "No Reuse estimate variance", "Variance"
    legend_ax.legend(handles=handles, loc="center", frameon=False, fontsize=11)
    fig.suptitle(f"{title}  |  d={d:g}, noise variance={noise:g}", fontsize=16)
    fig.supylabel(ylabel, fontsize=12)
    fig.supxlabel(f"Varied sample count (other two fixed at {fixed:,})", fontsize=12)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=SAVE_DIR)
    parser.add_argument("--values", type=int, nargs="+", default=VALUES)
    parser.add_argument("--fixed", type=int, default=10000)
    parser.add_argument("--d", type=float, default=3.0)
    parser.add_argument("--noise", type=float, default=0.5)
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    if tuple(sorted(set(args.values))) != tuple(args.values):
        parser.error("values must be distinct and increasing")
    results, alphas, true_sq = load_results(args)
    if len(alphas) != 5:
        parser.error("This composite layout requires five alpha values")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    label = "-".join(map(str, args.values))
    kinds = ("mean_2std", "mean", "bias", "variance")
    for kind in kinds:
        paths = [args.output_dir / (f"no_reuse_{kind}_vs_NML_values={label}"
                                    f"_fixed={args.fixed}_d={args.d}"
                                    f"_noise={args.noise}_trials={args.trials}.{suffix}")
                 for suffix in ("pdf", "png")]
        paths = [path for path in paths if not path.exists()]
        if not paths:
            continue
        fig = make_figure(kind, results, alphas, true_sq, args.values, args.fixed,
                          args.d, args.noise)
        for path in paths:
            fig.savefig(path, dpi=300)
            print(f"Saved {path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
