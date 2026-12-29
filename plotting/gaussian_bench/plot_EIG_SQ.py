import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

EIG_DIR = os.path.join(
    BASE_DIR,
    "data",
    "eig_study"
)

SQ_DIR = os.path.join(
    BASE_DIR,
    "data",
    "gaussian_bench"
)

SAVE_DIR = os.path.join(
    BASE_DIR,
    "plots",
    "gaussian_bench"
)

os.makedirs(SAVE_DIR, exist_ok=True)

sys.path.append(BASE_DIR)

from src.analyticals import analyticalSQ


# ---------------------------------------------------------
# Load EIG results
# ---------------------------------------------------------
def load_eig(noise, N):

    fname = (
        f"eig_vs_d"
        f"_N={N}"
        f"_noise={noise}"
        f"_trials=1000.npz"
    )

    path = os.path.join(EIG_DIR, fname)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing EIG file:\n{path}"
        )

    data = np.load(path)

    return {
        "means": data["means"],
        "variances": data["variances"],
        "d_values": data["d_values"],
    }


# ---------------------------------------------------------
# Load SQ(alpha=0) results
# ---------------------------------------------------------
def load_sq(noise, N):

    fname = (
        f"reuse_only_vs_d"
        f"_N={N}"
        f"_noise={noise}"
        f"_trials=1000.npz"
    )

    path = os.path.join(SQ_DIR, fname)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing SQ file:\n{path}"
        )

    data = np.load(path)

    alphas = data["alphas"]

    alpha_idx = np.argmin(
        np.abs(alphas - 0.0)
    )

    return {
        "means": data["means"][:, alpha_idx],
        "variances": data["variances"][:, alpha_idx],
        "d_values": data["d_values"],
    }


# ---------------------------------------------------------
# Plot everything together
# ---------------------------------------------------------
def plot_comparison(
    eig_results,
    sq_results,
    noise
):

    d_values = eig_results[500]["d_values"]

    analytical = np.array([
        analyticalSQ(
            0.0,
            d,
            2,
            noise
        )
        for d in d_values
    ])

    plt.figure(figsize=(12, 7))

    # -----------------------------------------------------
    # Analytical baseline
    # -----------------------------------------------------

    plt.plot(
        d_values,
        analytical,
        "k--",
        linewidth=3,
        label="Analytical SQ (α=0)"
    )

    # -----------------------------------------------------
    # EIG curves
    # -----------------------------------------------------

    for N in [500, 1000]:
    #for N in [500, 1000, 10000]:

        means = eig_results[N]["means"]

        std = np.sqrt(
            np.maximum(
                eig_results[N]["variances"],
                0.0
            )
        )

        plt.plot(
            d_values,
            means,
            linewidth=2,
            label=f"EIG, N={N}"
        )

        plt.fill_between(
            d_values,
            means - 2.0 * std,
            means + 2.0 * std,
            alpha=0.10
        )

    # -----------------------------------------------------
    # SQ(alpha=0) curves
    # -----------------------------------------------------

    for N in [500, 1000]:
    #for N in [500, 1000, 10000]:

        means = sq_results[N]["means"]

        std = np.sqrt(
            np.maximum(
                sq_results[N]["variances"],
                0.0
            )
        )

        plt.plot(
            d_values,
            means,
            linestyle=":",
            linewidth=2,
            label=f"SQ α=0, N={N}"
        )

        plt.fill_between(
            d_values,
            means - 2.0 * std,
            means + 2.0 * std,
            alpha=0.10
        )

    plt.xlabel("Design parameter d")
    plt.ylabel("Utility")

    plt.title(
        f"EIG vs SQ(α=0)\n"
        f"noise={noise}"
    )

    plt.grid(True, alpha=0.3)

    plt.legend(
        ncol=2,
        fontsize=10
    )

    plt.tight_layout()

    save_path = os.path.join(
        SAVE_DIR,
        f"eig_vs_sq_alpha0_noise={noise}.png"
    )

    plt.savefig(
        save_path,
        dpi=300
    )

    print(f"Saved:\n{save_path}")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--noise",
        type=float,
        required=True
    )

    args = parser.parse_args()

    N_values = [500, 1000]
    #N_values = [500, 1000, 10000]

    eig_results = {}
    sq_results = {}

    for N in N_values:

        print(f"Loading N={N}")

        eig_results[N] = load_eig(
            args.noise,
            N
        )

        sq_results[N] = load_sq(
            args.noise,
            N
        )

    plot_comparison(
        eig_results,
        sq_results,
        args.noise
    )

    plt.show()


if __name__ == "__main__":
    main()