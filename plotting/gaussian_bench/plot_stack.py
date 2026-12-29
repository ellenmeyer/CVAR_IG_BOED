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

DATA_DIR = os.path.join(BASE_DIR, "data", "gaussian_bench")
SAVE_DIR = os.path.join(BASE_DIR, "plots", "gaussian_bench")

os.makedirs(SAVE_DIR, exist_ok=True)

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../..")
    )
)

from src.analyticals import analyticalSQ


# ---------------------------------------------------------
# Load one file
# ---------------------------------------------------------
def load_results(noise, N):

    fname = (
        f"reuse_only_vs_d"
        f"_N={N}"
        f"_noise={noise}"
        f"_trials=1000.npz"
    )

    path = os.path.join(DATA_DIR, fname)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing file:\n{path}"
        )

    data = np.load(path)

    return {
        "N": N,
        "means": data["means"],
        "variances": data["variances"],
        "d_values": data["d_values"],
        "alphas": data["alphas"]
    }


# ---------------------------------------------------------
# Plot means with analytical solution
# ---------------------------------------------------------
def plot_means(results, noise):

    d_values = results[0]["d_values"]
    alphas = results[0]["alphas"]

    analytical_curves = {}

    for alpha in alphas:

        analytical_curves[alpha] = np.array([
            analyticalSQ(alpha, d, 2, noise)
            for d in d_values
        ])

    for a_idx, alpha in enumerate(alphas):

        plt.figure(figsize=(9, 6))

        # ---------------------------------------------
        # analytical baseline
        # ---------------------------------------------
        plt.plot(
            d_values,
            analytical_curves[alpha],
            "k--",
            linewidth=3,
            label="Analytical"
        )

        # ---------------------------------------------
        # Monte Carlo curves
        # ---------------------------------------------
        for result in results:

            N = result["N"]

            y = result["means"][:, a_idx]

            std = np.sqrt(
                np.maximum(
                    result["variances"][:, a_idx],
                    0.0
                )
            )

            upper = y + 2.0 * std
            lower = y - 2.0 * std

            plt.plot(
                d_values,
                y,
                linewidth=2,
                label=f"N={N}"
            )

            plt.fill_between(
                d_values,
                lower,
                upper,
                alpha=0.15
            )

        plt.xlabel("Design parameter d")
        plt.ylabel("Estimated Superquantile")

        plt.title(
            rf"Reuse Estimator: Mean $\pm 2\sigma$"
            f"\nalpha={alpha}, noise={noise}"
        )

        plt.grid(True, alpha=0.3)
        plt.legend()

        plt.tight_layout()

        fname = (
            f"reuse_only_mean"
            f"_alpha={alpha}"
            f"_noise={noise}.png"
        )

        plt.savefig(
            os.path.join(SAVE_DIR, fname),
            dpi=300
        )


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

    N_values = [
        500,
        1000,
        10000
    ]

    results = [
        load_results(args.noise, N)
        for N in N_values
    ]

    print("Loaded:")

    for r in results:
        print(
            f"N={r['N']}",
            r["means"].shape
        )

    plot_means(
        results,
        args.noise
    )

    plt.show()


if __name__ == "__main__":
    main()