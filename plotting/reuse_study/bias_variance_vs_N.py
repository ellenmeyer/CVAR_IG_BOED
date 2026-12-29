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
#
# project/
#   plotting/
#       reuse_study/
#           bias_variance_vs_N.py
#   data/
#       reuse_study/
# ---------------------------------------------------------

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "data",
    "reuse_study"
)

SAVE_DIR = os.path.join(
    BASE_DIR,
    "plots",
    "reuse_study"
)

os.makedirs(
    SAVE_DIR,
    exist_ok=True
)

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "../.."
        )
    )
)

from src.analyticals import analyticalSQ


# ---------------------------------------------------------
# Load saved study results
# ---------------------------------------------------------

def load_results(d, noise, sample_sizes):

    means_list = []
    variances_list = []
    alphas = None

    for N in sample_sizes:

        fname = (
            f"reuse_fast_memoryv2"
            f"_d={d}"
            f"_noise={noise}"
            f"_trials=1000"
            f"_alphas=[0.0, 0.05, 0.1, 0.15, 0.2]"
            f"_samples=[{N}]"
            f".npz"
        )

        path = os.path.join(
            DATA_DIR,
            fname
        )

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing file:\n{path}"
            )

        data = np.load(path)

        means = data["means"]
        variances = data["variances"]

        # -------------------------------------------------
        # Each individual file has shape:
        #
        #     means      = (1, 5, 3)
        #     variances  = (1, 5, 3)
        #
        # Remove the singleton dimension.
        #
        # After this:
        #
        #     means      = (5, 3)
        #     variances  = (5, 3)
        # -------------------------------------------------

        if means.ndim == 3 and means.shape[0] == 1:
            means = means[0]

        if variances.ndim == 3 and variances.shape[0] == 1:
            variances = variances[0]

        # The alpha values should be the same in
        # every file, so only save them once.
        if alphas is None:

            alphas = data["alphas"]
            print(N)
            print(alphas)
            print(data["alphas"])

        else:

            if not np.array_equal(
                alphas,
                data["alphas"]
            ):

                raise ValueError(
                    f"Alphas do not match in file:\n{path}"
                )

        means_list.append(means)
        variances_list.append(variances)

    # -----------------------------------------------------
    # Convert lists into arrays.
    #
    # First dimension is sample size.
    #
    # Final shape:
    #
    #     means      = (n_samples, n_alphas, n_cases)
    #     variances  = (n_samples, n_alphas, n_cases)
    # -----------------------------------------------------

    means = np.stack(
        means_list,
        axis=0
    )

    variances = np.stack(
        variances_list,
        axis=0
    )

    sample_sizes = np.asarray(
        sample_sizes
    )

    return (
        means,
        variances,
        sample_sizes,
        alphas
    )


# ---------------------------------------------------------
# Plot means with +/-2 std shading,
# and also analytical baseline
# ---------------------------------------------------------

def plot_means(
    means,
    variances,
    sample_sizes,
    alphas,
    d,
    noise,
    cases
):

    case_names = [
        "case 0",
        "case 1",
        "case 2"
    ]

    for a_idx, alpha in enumerate(alphas):

        plt.figure(
            figsize=(8, 6)
        )

        sq = analyticalSQ(
            alpha,
            d,
            2,
            noise
        )

        plt.axhline(
            sq,
            color="black",
            linestyle="--",
            label="Analytical Baseline"
        )

        for m in cases:

            y = means[
                :,
                a_idx,
                m
            ]

            std = np.sqrt(
                variances[
                    :,
                    a_idx,
                    m
                ]
            )

            upper = y + 2 * std
            lower = y - 2 * std

            plt.plot(
                sample_sizes,
                y,
                marker="o",
                linewidth=2,
                label=case_names[m]
            )

            plt.fill_between(
                sample_sizes,
                lower,
                upper,
                alpha=0.20
            )

        plt.xscale("log")

        plt.xlabel(
            "Sample Size N"
        )

        plt.ylabel(
            "Mean Estimate"
        )

        plt.title(
            f"Mean +/- 2 Std | "
            f"alpha={alpha}, "
            f"d={d}, "
            f"noise={noise}"
        )

        plt.legend()

        plt.grid(
            True,
            alpha=0.3
        )

        fname = (
            f"meanv2_2std_alpha={alpha}"
            f"_d={d}"
            f"_noise={noise}.png"
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                SAVE_DIR,
                fname
            ),
            dpi=300
        )


# ---------------------------------------------------------
# Plot variances
# ---------------------------------------------------------

def plot_variances(
    variances,
    sample_sizes,
    alphas,
    d,
    noise,
    cases
):

    case_names = [
        "case 0",
        "case 1",
        "case 2"
    ]

    for a_idx, alpha in enumerate(alphas):

        plt.figure(
            figsize=(8, 6)
        )

        for m in cases:

            plt.plot(
                sample_sizes,
                variances[
                    :,
                    a_idx,
                    m
                ],
                marker="o",
                linewidth=2,
                label=case_names[m]
            )

        plt.xscale("log")

        plt.yscale("log")

        plt.xlabel(
            "Sample Size N"
        )

        plt.ylabel(
            "Variance"
        )

        plt.title(
            f"Variance vs N | "
            f"alpha={alpha}, "
            f"d={d}, "
            f"noise={noise}"
        )

        plt.legend()

        plt.grid(
            True,
            alpha=0.3
        )

        fname = (
            f"variancev2_alpha={alpha}"
            f"_d={d}"
            f"_noise={noise}.png"
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                SAVE_DIR,
                fname
            ),
            dpi=300
        )


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--d",
        type=float,
        required=True
    )

    parser.add_argument(
        "--noise",
        type=float,
        required=True
    )

    parser.add_argument(
        "--samples",
        type=int,
        nargs="+",
        required=True
    )

    # -----------------------------------------------------
    # Specify which cases to plot.
    #
    # Examples:
    #
    #     --cases 0
    #     --cases 0 2
    #     --cases 1 2
    #     --cases 0 1 2
    # -----------------------------------------------------

    parser.add_argument(
        "--cases",
        type=int,
        nargs="+",
        choices=[0, 1, 2],
        default=[0, 1, 2]
    )

    args = parser.parse_args()

    means, variances, sample_sizes, alphas = load_results(
        args.d,
        args.noise,
        args.samples
    )

    print(
        "Loaded study successfully."
    )

    print(
        "Sample sizes:",
        sample_sizes
    )

    print(
        "Alphas:",
        alphas
    )

    print(
        "Cases:",
        args.cases
    )

    print(
        "Means shape:",
        means.shape
    )

    print(
        "Variances shape:",
        variances.shape
    )
    
    print("Means:", means)

    plot_means(
        means,
        variances,
        sample_sizes,
        alphas,
        args.d,
        args.noise,
        args.cases
    )

    plot_variances(
        variances,
        sample_sizes,
        alphas,
        args.d,
        args.noise,
        args.cases
    )

    plt.show()


if __name__ == "__main__":
    main()



