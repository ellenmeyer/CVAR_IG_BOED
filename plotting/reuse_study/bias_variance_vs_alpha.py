"""Plot mean estimates and variance against alpha for each complete v2 study."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sys

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from src.analyticals import analyticalSQ


DATA_DIR = BASE_DIR / "data" / "reuse_study"
SAVE_DIR = BASE_DIR / "plots" / "reuse_study"
EXPECTED_ALPHAS = np.array([0, 0.25, 0.5, 0.75, 0.9])
METHOD_NAMES = ("reuse", "no_reuse", "some_reuse")


def load_results(d, noise, trials):
    pattern = f"reuse_fast_memoryv2_d={d}_noise={noise}_trials={trials}_samples=*.npz"
    results = {}

    for path in DATA_DIR.glob(pattern):
        with np.load(path) as data:
            alphas = data["alphas"]
            # Short exploratory runs in this directory have only alpha=0.5.
            if alphas.shape != EXPECTED_ALPHAS.shape or not np.allclose(
                alphas, EXPECTED_ALPHAS
            ):
                continue

            sample_sizes = data["sample_sizes"]
            means = data["means"]
            variances = data["variances"]

        if sample_sizes.shape != (1,) or means.shape != (1, 5, 3) or variances.shape != means.shape:
            raise ValueError(f"Unexpected data shape in {path}")

        n = int(sample_sizes[0])
        if n in results:
            raise ValueError(f"Duplicate results for N={n}: {path}")
        results[n] = (alphas, means[0], variances[0])

    if not results:
        raise FileNotFoundError(f"No complete v2 study files match {pattern} in {DATA_DIR}")
    return dict(sorted(results.items()))


def plot_result(n, alphas, means, variances, d, noise, cases):
    baseline = np.array([analyticalSQ(alpha, d, 2, noise) for alpha in alphas])
    mean_fig, mean_ax = plt.subplots(figsize=(8, 6))
    variance_fig, variance_ax = plt.subplots(figsize=(8, 6))

    mean_ax.plot(alphas, baseline, color="black", linestyle="--", label="Analytical Baseline")

    for case in cases:
        y = means[:, case]
        std = np.sqrt(variances[:, case])
        line, = mean_ax.plot(
            alphas, y, marker="o", linewidth=2,
            label=METHOD_NAMES[case],
        )
        mean_ax.fill_between(
            alphas, y - 2 * std, y + 2 * std,
            color=line.get_color(), alpha=0.20,
        )
        variance_ax.plot(
            alphas, variances[:, case], marker="o", linewidth=2,
            label=METHOD_NAMES[case],
        )

    mean_ax.set_ylabel("Mean Estimate")
    mean_ax.set_title(f"Mean +/- 2 Std | N={n}, d={d}, noise={noise}")
    variance_ax.set_ylabel("Variance")
    variance_ax.set_title(f"Variance vs alpha | N={n}, d={d}, noise={noise}")
    variance_ax.set_yscale("log")

    for ax in (mean_ax, variance_ax):
        ax.set_xlabel("Alpha")
        ax.set_xticks(alphas)
        ax.grid(True, alpha=0.3)
        ax.legend()

    mean_fig.tight_layout()
    variance_fig.tight_layout()
    mean_output = SAVE_DIR / f"meanv2_2std_vs_alpha_N={n}_d={d}_noise={noise}.png"
    variance_output = SAVE_DIR / f"variancev2_vs_alpha_N={n}_d={d}_noise={noise}.png"
    mean_fig.savefig(mean_output, dpi=300)
    variance_fig.savefig(variance_output, dpi=300)
    return mean_output, variance_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d", type=float, default=3.0)
    parser.add_argument("--noise", type=float, default=0.5)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--cases", type=int, nargs="+", choices=range(3), default=[0, 1, 2])
    args = parser.parse_args()

    results = load_results(args.d, args.noise, args.trials)
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    for n, (alphas, means, variances) in results.items():
        for output in plot_result(n, alphas, means, variances, args.d, args.noise, args.cases):
            print(output)
    plt.show()


if __name__ == "__main__":
    main()
