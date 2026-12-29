"""Plot no-reuse absolute bias and variance side by side for each NML sweep."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_no_reuse_nml import DATA_DIR, ROOT, SWEEPS, VALUES, load_results


SAVE_DIR = ROOT / "plots" / "reuse_study" / "no_reuse_nml" / "loglog" / "composites"


def plot_panel(ax, kind, sweep, results, alphas, true_sq, values):
    x = np.asarray(values, dtype=float)
    first_values = []
    for alpha_index, alpha in enumerate(alphas):
        if alpha == 0:
            continue
        y = np.asarray([
            results[(sweep, value)][0 if kind == "bias" else 1][alpha_index]
            for value in values
        ])
        if kind == "bias":
            y = np.abs(y - true_sq[alpha_index])
        if np.any(y <= 0):
            raise ValueError(f"Log scale requires positive {kind} for {sweep}, alpha={alpha}")
        ax.loglog(x, y, marker="o", linewidth=1.8, markersize=5,
                  label=rf"$\alpha={alpha:g}$")
        first_values.append(y[0])

    reference = np.median(first_values) * x[0] / x
    ax.loglog(x, reference, color="black", linestyle="--", linewidth=1.6,
              label=rf"$1/{sweep}$ reference (slope $-1$)")
    ax.set_xticks(x, [f"{int(value / 1000)}k" for value in values])
    ax.set_xlabel(f"Varied {sweep}")
    ax.set_ylabel("Absolute bias |mean estimate − analytical SQ|" if kind == "bias"
                  else "Estimate variance")
    ax.set_title("Absolute bias" if kind == "bias" else "Variance")
    ax.grid(True, which="both", alpha=0.25)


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
    results, alphas, true_sq = load_results(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["pdf.fonttype"] = 42

    for sweep in SWEEPS:
        stem = (f"no_reuse_bias_variance_loglog_vary={sweep}_fixed={args.fixed}"
                f"_d={args.d}_noise={args.noise}_trials={args.trials}")
        paths = [args.output_dir / f"{stem}.{suffix}"
                 for suffix in ("pdf", "png")]
        paths = [path for path in paths if not path.exists()]
        if not paths:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.3), layout="constrained")
        for ax, kind in zip(axes, ("bias", "variance")):
            plot_panel(ax, kind, sweep, results, alphas, true_sq, args.values)
        axes[1].legend(frameon=False, fontsize=10)
        fig.suptitle(f"No reuse estimator, varying {sweep} "
                     f"(other counts fixed at {args.fixed:,})", fontsize=15)
        for path in paths:
            fig.savefig(path, dpi=300)
            print(f"Saved {path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
