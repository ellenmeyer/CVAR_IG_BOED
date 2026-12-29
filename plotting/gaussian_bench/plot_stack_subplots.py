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

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })

    d_values = results[0]["d_values"]
    alphas = results[0]["alphas"]

    desired_alphas = [0.0, 0.25, 0.5, 0.75]

    alpha_indices = [
        np.argmin(np.abs(alphas - a))
        for a in desired_alphas
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.0, 5.8),
        sharex=True,
        sharey=True
    )

    axes = axes.ravel()

    for i, (ax, alpha, a_idx) in enumerate(
        zip(axes, desired_alphas, alpha_indices)
    ):

        # ---------------------------------------------
        # Analytical curve
        # ---------------------------------------------
        analytical = np.array([
            analyticalSQ(alpha, d, 2, noise)
            for d in d_values
        ])

        ax.plot(
            d_values,
            analytical,
            "k--",
            linewidth=2.2,
            label="Analytical"
        )

        # ---------------------------------------------
        # Monte Carlo curves
        # ---------------------------------------------
        for result in results:

            N = result["N"]

            mean = result["means"][:, a_idx]

            std = np.sqrt(
                np.maximum(
                    result["variances"][:, a_idx],
                    0.0
                )
            )

            ax.plot(
                d_values,
                mean,
                linewidth=1.8,
                label=rf"$N={N}$"
            )

            ax.fill_between(
                d_values,
                mean - 2 * std,
                mean + 2 * std,
                alpha=0.15
            )

        ax.set_title(rf"$\alpha={alpha}$")

        ax.grid(True, alpha=0.25)

        # Only label bottom row
        if i >= 2:
            ax.set_xlabel(r"Design parameter $d$")

        # Only label left column
        if i % 2 == 0:
            ax.set_ylabel("Estimated Superquantile")

    # ---------------------------------------------------------
    # One legend for the whole figure
    # ---------------------------------------------------------
    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=4,
        frameon=False,
        handlelength=2.5,
        columnspacing=1.6
    )

    # Compact spacing for publication-quality figure
    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        bottom=0.10,
        top=0.86,
        wspace=0.15,
        hspace=0.18
    )

    png_path = os.path.join(
        SAVE_DIR,
        f"reuse_only_panel_noise={noise}.png"
    )

    pdf_path = os.path.join(
        SAVE_DIR,
        f"reuse_only_panel_noise={noise}.pdf"
    )

    plt.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight"
    )

    plt.savefig(
        pdf_path,
        bbox_inches="tight"
    )

    print(f"Saved:\n{png_path}")
    print(f"Saved:\n{pdf_path}")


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
            f"N={r['N']}: {r['means'].shape}"
        )

    plot_means(
        results,
        args.noise
    )

    plt.show()


if __name__ == "__main__":
    main()