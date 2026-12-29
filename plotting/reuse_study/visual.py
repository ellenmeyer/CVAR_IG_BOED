import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# Path setup
#
# Put this script in:
# project/plotting/reuse_study/
#
# Project structure:
# project/
#   plotting/
#       reuse_study/
#           plot_results.py
#   data/
#       reuse_study/
# ---------------------------------------------------------

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_DIR = os.path.join(BASE_DIR, "data", "reuse_study")
SAVE_DIR = os.path.join(BASE_DIR, "plots", "reuse_study")

os.makedirs(SAVE_DIR, exist_ok=True)

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.analyticals import analyticalSQ


# ---------------------------------------------------------
# Load saved study results
# ---------------------------------------------------------
def load_results(d, noise):

    fname = f"reuse_fast_d={d}_noise={noise}_trials=1000.npz"
    path = os.path.join(DATA_DIR, fname)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file:\n{path}")

    data = np.load(path)

    means = data["means"]
    variances = data["variances"]
    sample_sizes = data["sample_sizes"]
    alphas = data["alphas"]

    return means, variances, sample_sizes, alphas


# ---------------------------------------------------------
# Plot means with ±2 std shading, and also analytical baseline
# ---------------------------------------------------------
def plot_means(means, variances, sample_sizes, alphas, d, noise):

    method_names = ["reuse", "no_reuse", "some_reuse"]

    for a_idx, alpha in enumerate(alphas):

        plt.figure(figsize=(8,6))
        sq = analyticalSQ(alpha, d,2, noise)
        plt.axhline(sq, color = "black", linestyle="--", label = "Analytical Baseline")

        for m in range(3):
            if m != 1:
                y = means[:, a_idx, m]
                std = np.sqrt(variances[:, a_idx, m])

                upper = y + 2 * std
                lower = y - 2 * std

                plt.plot(
                    sample_sizes,
                    y,
                    marker="o",
                    linewidth=2,
                    label=method_names[m]
                )

                plt.fill_between(
                    sample_sizes,
                    lower,
                    upper,
                    alpha=0.20
            )

        plt.xscale("log")
        plt.xlabel("Sample Size N")
        plt.ylabel("Mean Estimate")
        plt.title(f"Mean ± 2 Std | alpha={alpha}, d={d}, noise={noise}")
        plt.legend()
        plt.grid(True, alpha=0.3)

        fname = f"mean_2std_alpha={alpha}_d={d}_noise={noise}.png"

        plt.tight_layout()
        plt.savefig(os.path.join(SAVE_DIR, fname), dpi=300)
        


# ---------------------------------------------------------
# Plot variances
# ---------------------------------------------------------
def plot_variances(variances, sample_sizes, alphas, d, noise):

    method_names = ["reuse", "no_reuse", "some_reuse"]

    for a_idx, alpha in enumerate(alphas):

        plt.figure(figsize=(8,6))

        for m in range(3):
            if m != 1: 
                plt.plot(
                    sample_sizes,
                    variances[:, a_idx, m],
                    marker="o",
                    linewidth=2,
                    label=method_names[m]
                )

        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Sample Size N")
        plt.ylabel("Variance")
        plt.title(f"Variance vs N | alpha={alpha}, d={d}, noise={noise}")
        plt.legend()
        plt.grid(True, alpha=0.3)

        fname = f"variance_alpha={alpha}_d={d}_noise={noise}.png"
        plt.tight_layout()
        plt.savefig(os.path.join(SAVE_DIR, fname), dpi=300)
        


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=float, required=True)
    parser.add_argument("--noise", type=float, required=True)
    #parser.add_argument("--noise", type=float, required=True)

    args = parser.parse_args()

    means, variances, sample_sizes, alphas = load_results(
        args.d,
        args.noise
    )

    print("Loaded study successfully.")
    print("Sample sizes:", sample_sizes)
    print("Alphas:", alphas)

    plot_means(means, variances, sample_sizes, alphas, args.d, args.noise)
    plot_variances(variances, sample_sizes, alphas, args.d, args.noise)
    plt.show()


if __name__ == "__main__":
    main()