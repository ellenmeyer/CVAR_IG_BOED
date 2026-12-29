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

DATA_DIR = os.path.join(BASE_DIR, "data", "reuse_study")
SAVE_DIR = os.path.join(BASE_DIR, "plots", "reuse_study")

os.makedirs(SAVE_DIR, exist_ok=True)

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../..")
    )
)

from src.analyticals import analyticalSQ


# ---------------------------------------------------------
# Load results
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

    means = data["means"]
    variances = data["variances"]
    d_values = data["d_values"]
    alphas = data["alphas"]

    return means, variances, d_values, alphas


# ---------------------------------------------------------
# Mean curves
# ---------------------------------------------------------
def plot_means(
    means,
    variances,
    d_values,
    alphas,
    noise,
    N
):

    method_names = [
        "reuse",
    ]

    for a_idx, alpha in enumerate(alphas):

        plt.figure(figsize=(8, 6))

        # analytical curve
        analytical = np.array([
            analyticalSQ(alpha, d, 2, noise)
            for d in d_values
        ])

        plt.plot(
            d_values,
            analytical,
            color="black",
            linestyle="--",
            linewidth=2,
            label="Analytical Baseline"
        )

        for m in range(3):

            if m != 1:   # matching your previous script

                y = means[:, a_idx]
                std = np.sqrt(
                    np.maximum(
                        variances[:, a_idx],
                        0.0
                    )
                )

                upper = y + 2 * std
                lower = y - 2 * std

                plt.plot(
                    d_values,
                    y,
                    linewidth=2,
                    label="reuse"
                )

                plt.fill_between(
                    d_values,
                    lower,
                    upper,
                    alpha=0.20
                )

        plt.xlabel("Design parameter d")
        plt.ylabel("Mean Estimate")

        plt.title(
            f"Mean ± 2 Std | "
            f"alpha={alpha}, "
            f"N={N}, "
            f"noise={noise}"
        )

        plt.legend()
        plt.grid(True, alpha=0.3)

        fname = (
            f"mean_2std"
            f"_alpha={alpha}"
            f"_N={N}"
            f"_noise={noise}.png"
        )

        plt.tight_layout()
        plt.savefig(
            os.path.join(SAVE_DIR, fname),
            dpi=300
        )


# ---------------------------------------------------------
# Variance curves
# ---------------------------------------------------------
def plot_variances(
    variances,
    d_values,
    alphas,
    noise,
    N
):

    method_names = [
        "reuse",
    ]

    for a_idx, alpha in enumerate(alphas):

        plt.figure(figsize=(8, 6))

        for m in range(3):

            if m != 1:   # matching previous script

                plt.plot(
                    d_values,
                    variances[:, a_idx],
                    linewidth=2,
                    label="reuse"
                )

        plt.xlabel("Design parameter d")
        plt.ylabel("Variance")

        plt.title(
            f"Variance vs d | "
            f"alpha={alpha}, "
            f"N={N}, "
            f"noise={noise}"
        )

        plt.legend()
        plt.grid(True, alpha=0.3)

        fname = (
            f"variance"
            f"_alpha={alpha}"
            f"_N={N}"
            f"_noise={noise}.png"
        )

        plt.tight_layout()
        plt.savefig(
            os.path.join(SAVE_DIR, fname),
            dpi=300
        )


# ---------------------------------------------------------
# Optional: variance ratio plot
# ---------------------------------------------------------
def plot_variance_ratio(
    variances,
    d_values,
    alphas,
    noise,
    N
):

    reuse_idx = 0
    some_idx = 2

    for a_idx, alpha in enumerate(alphas):

        plt.figure(figsize=(8, 6))

        ratio = (
            variances[:, a_idx, reuse_idx]
            /
            variances[:, a_idx, some_idx]
        )

        plt.plot(
            d_values,
            ratio,
            linewidth=2
        )

        plt.axhline(
            1.0,
            linestyle="--",
            color="black"
        )

        plt.xlabel("Design parameter d")
        plt.ylabel(
            "Variance(reuse) / Variance(some_reuse)"
        )

        plt.title(
            f"Variance Ratio | "
            f"alpha={alpha}, "
            f"N={N}, "
            f"noise={noise}"
        )

        plt.grid(True, alpha=0.3)

        fname = (
            f"variance_ratio"
            f"_alpha={alpha}"
            f"_N={N}"
            f"_noise={noise}.png"
        )

        plt.tight_layout()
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

    parser.add_argument(
        "--N",
        type=int,
        default=10000
    )

    args = parser.parse_args()

    means, variances, d_values, alphas = load_results(
        args.noise,
        args.N
    )

    print("Loaded study successfully.")
    print("N =", args.N)
    print("Alphas:", alphas)
    print(
        "d range:",
        d_values[0],
        d_values[-1]
    )

    plot_means(
        means,
        variances,
        d_values,
        alphas,
        args.noise,
        args.N
    )

    plot_variances(
        variances,
        d_values,
        alphas,
        args.noise,
        args.N
    )



    plt.show()


if __name__ == "__main__":
    main()