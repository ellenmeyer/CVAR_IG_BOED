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

DATA_DIR = os.path.join(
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
        "alphas": data["alphas"],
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
        figsize=(9.0, 5.8),
        sharex=True,
        sharey=True
    )

    axes = axes.ravel()

    # -----------------------------------------------------
    # Zoom region
    # -----------------------------------------------------

    x_zoom_min = 2.75
    x_zoom_max = 3.01

    zoom_mask = (
        (d_values >= x_zoom_min)
        & (d_values <= x_zoom_max)
    )

    for i, (ax, alpha, a_idx) in enumerate(
        zip(axes, desired_alphas, alpha_indices)
    ):

        # -------------------------------------------------
        # Analytical curve
        # -------------------------------------------------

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

        # -------------------------------------------------
        # Store y-values in the zoom region
        #
        # We use these to automatically determine
        # appropriate y-limits for the inset.
        # -------------------------------------------------

        zoom_y_values = [
            analytical[zoom_mask]
        ]

        # -------------------------------------------------
        # Monte Carlo curves
        # -------------------------------------------------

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
                linewidth=1,
                label=rf"$N={N}$"
            )

            ax.fill_between(
                d_values,
                mean - 2 * std,
                mean + 2 * std,
                alpha=0.3
            )

            # Add uncertainty band to the values used
            # to determine the inset y-range.
            zoom_y_values.append(
                (mean - 2 * std)[zoom_mask]
            )

            zoom_y_values.append(
                (mean + 2 * std)[zoom_mask]
            )

        # -------------------------------------------------
        # Main subplot formatting
        # -------------------------------------------------

        ax.set_title(rf"$\alpha={alpha}$")

        ax.grid(
            True,
            alpha=0.25
        )

        # Only label bottom row
        if i >= 2:
            ax.set_xlabel(
                r"$\xi$"
            )

        # Only label left column
        if i % 2 == 0:
            ax.set_ylabel(
                r"$U_\alpha(\xi)$"
            )

        # =================================================
        # CREATE ZOOMED INSET
        # =================================================

        # Position:
        #
        # [left, bottom, width, height]
        #
        # These coordinates are relative to the main axes.
        inset_ax = ax.inset_axes(
            [0.53, 0.08, 0.42, 0.42]
        )

        # -------------------------------------------------
        # Plot analytical curve again in inset
        # -------------------------------------------------

        inset_ax.plot(
            d_values,
            analytical,
            "k--",
            linewidth=1.5
        )

        # -------------------------------------------------
        # Plot Monte Carlo curves again in inset
        # -------------------------------------------------

        for result in results:

            mean = result["means"][:, a_idx]

            std = np.sqrt(
                np.maximum(
                    result["variances"][:, a_idx],
                    0.0
                )
            )

            inset_ax.plot(
                d_values,
                mean,
                linewidth=0.9
            )

            inset_ax.fill_between(
                d_values,
                mean - 2 * std,
                mean + 2 * std,
                alpha=0.3
            )

        # -------------------------------------------------
        # Set inset limits
        # -------------------------------------------------

        inset_ax.set_xlim(
            x_zoom_min,
            x_zoom_max
        )

        # Automatically determine y-range
        zoom_y_values = np.concatenate(
            zoom_y_values
        )

        y_min = np.min(zoom_y_values)
        y_max = np.max(zoom_y_values)

        # Add a small amount of padding so curves do not
        # touch the edge of the inset.
        y_padding = 0.05 * (y_max - y_min)

        # Handle the unlikely case where all values are equal.
        if y_padding == 0:
            y_padding = 0.05

        inset_ax.set_ylim(
            y_min - y_padding,
            y_max + y_padding
        )

        # -------------------------------------------------
        # Inset formatting
        # -------------------------------------------------

        inset_ax.grid(
            True,
            alpha=0.2
        )

        inset_ax.tick_params(
            axis="both",
            which="major",
            labelsize=6
        )

        # =================================================
        # DRAW BOX AROUND ZOOMED REGION AND CONNECT IT
        # TO THE INSET
        # =================================================

        ax.indicate_inset_zoom(
            inset_ax,
            edgecolor="black",
            alpha=0.8,
            linewidth=1.0
        )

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

    # ---------------------------------------------------------
    # Compact spacing for publication-quality figure
    # ---------------------------------------------------------

    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        bottom=0.10,
        top=0.86,
        wspace=0.15,
        hspace=0.18
    )

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------

    png_path = os.path.join(
        SAVE_DIR,
        f"reuse_only_panel2_noise={noise}.png"
    )

    pdf_path = os.path.join(
        SAVE_DIR,
        f"reuse_only_panel2_noise={noise}.pdf"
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