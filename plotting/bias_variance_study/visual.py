import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt


BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_DIR = os.path.join(BASE_DIR, "data", "bias_variance_study")
SAVE_DIR = os.path.join(BASE_DIR, "plots", "bias_variance_study")

os.makedirs(SAVE_DIR, exist_ok=True)

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.analyticals import analyticalSQ


# ---------------------------------------------------------
# Load saved study results
# ---------------------------------------------------------
def load_results(d, noise):

    fname = f"semi_analytical_d={d}_noise={noise}_trials=1000.npz"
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


    for a_idx, alpha in enumerate(alphas):

        plt.figure(figsize=(8,6))
        sq = analyticalSQ(alpha, d,2, noise)
        plt.axhline(sq, color = "black", linestyle="--", label = "Analytical Baseline")

        y = means[:, a_idx, 0]
        std = np.sqrt(variances[:, a_idx, 0])

        upper = y + 2 * std
        lower = y - 2 * std

        plt.plot(
            sample_sizes,
            y,
            marker="o",
            linewidth=2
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
# Plot bias
# ---------------------------------------------------------
def plot_bias(means, variances, sample_sizes, alphas, d, noise):


    for a_idx, alpha in enumerate(alphas):

        plt.figure(figsize=(8,6))
        sq = analyticalSQ(alpha, d,2, noise)

        y = means[:, a_idx, 0] - sq

        plt.plot(
            sample_sizes,
            y,
            marker="o",
            linewidth=2
            )

        plt.xscale("log")
        plt.xlabel("Sample Size N")
        plt.ylabel("Bias Estimate")
        plt.title(f"Bias| alpha={alpha}, d={d}, noise={noise}")
        plt.legend()
        plt.grid(True, alpha=0.3)

        fname = f"bias_alpha={alpha}_d={d}_noise={noise}.png"

        plt.tight_layout()
        plt.savefig(os.path.join(SAVE_DIR, fname), dpi=300)

# ---------------------------------------------------------
# Plot variances
# ---------------------------------------------------------
def plot_variances(variances, sample_sizes, alphas, d, noise):

    for a_idx, alpha in enumerate(alphas):

        plt.figure(figsize=(8,6))


        plt.plot(
        sample_sizes,
        variances[:, a_idx, 0],
        marker="o",
        linewidth=2,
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
        
    for a_idx, s in enumerate(sample_sizes):
        
        plt.figure(figsize=(8,6))
        
    
        plt.plot(
            alphas,
            variances[:, a_idx, 0],
            marker="o",
            linewidth=2,
            )
        
        plt.yscale("log")
        plt.xlabel("Alpha")
        plt.ylabel("Variance")
        plt.title(f"Variance vs Alpha | N={s}, d={d}, noise={noise}")
        plt.legend()            
        plt.grid(True, alpha=0.3)
        
        fname = f"variance_N={s}_d={d}_noise={noise}.png"
        plt.tight_layout()
        plt.savefig(os.path.join(SAVE_DIR, fname), dpi=300)
        


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=float, required=True)
    parser.add_argument("--noise", type=float, required=True)

    args = parser.parse_args()

    means, variances, sample_sizes, alphas = load_results(
        args.d,
        args.noise
    )

    print("Loaded study successfully.")
    print("Sample sizes:", sample_sizes)
    print("Alphas:", alphas)

    plot_means(means, variances, sample_sizes, alphas, args.d, args.noise)
    plot_bias(means, variances, sample_sizes, alphas, args.d, args.noise)
    plot_variances(variances, sample_sizes, alphas, args.d, args.noise)
    plt.show()


if __name__ == "__main__":
    main()