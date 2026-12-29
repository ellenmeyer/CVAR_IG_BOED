import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "data",
    "1d"
)

SAVE_DIR = os.path.join(
    BASE_DIR,
    "plots",
    "1d"
)

os.makedirs(SAVE_DIR, exist_ok=True)

sys.path.append(BASE_DIR)


# ---------------------------------------------------------
# Load SQ results
# ---------------------------------------------------------

def load_sq(noise, N):

    seed = 2457

    fname = (
        f"SQ"
        f"_noise_{noise}"
        f"_samples_{N}"
        f"_seed_{seed}.npz"
    )

    path = os.path.join(DATA_DIR, fname)

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Missing SQ file:\n{path}"
        )

    data = np.load(path)

    return {
        "sq": data["sq"],
        "d_values": data["d"],
        "util": data["utils"],
        "alphas": data["alphas"],
    }


# ---------------------------------------------------------
# Load Bayesian Optimization results
# ---------------------------------------------------------
def load_bo(alpha, noise, N):

    seed = 2457

    fname = (
        f"SQ_BO"
        f"_alpha_{alpha}"
        f"_noise_{noise}"
        f"_samples_{N}"
        f"_seed_{seed}.npz"
    )

    path = os.path.join(DATA_DIR, fname)

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Missing BO file:\n{path}"
        )

    data = np.load(path, allow_pickle=True)

    # Dictionary was saved as a single object
    results = data["arr_0"].item()

    return {
        "best_d": results["best_d"],
        "best_sq": results["best_sq"],
        "all_d": results["all_d"],
        "all_sq": results["all_sq"],
    }

# ---------------------------------------------------------
# Plot SQ with Bayesian Optimization points
# ---------------------------------------------------------

def plot_sq_bo(
    sq_results,
    bo_results,
    noise,
    samples,
    alpha
):

    d_values = sq_results["d_values"]
    alphas = sq_results["alphas"]
    sq = sq_results["sq"]

    # -----------------------------------------------------
    # Find requested alpha
    # -----------------------------------------------------

    alpha_idx = np.argmin(np.abs(alphas - alpha))

    if not np.isclose(alphas[alpha_idx], alpha):

        raise ValueError(
            f"Requested alpha={alpha} was not found.\n"
            f"Available alphas: {alphas}"
        )

    actual_alpha = alphas[alpha_idx]

    # -----------------------------------------------------
    # BO data
    # -----------------------------------------------------

    all_d = np.asarray(bo_results["all_d"], dtype=float).flatten()
    all_sq = np.asarray(bo_results["all_sq"], dtype=float).flatten()

    best_d = np.asarray(bo_results["best_d"]).item()
    best_sq = np.asarray(bo_results["best_sq"]).item()

    # -----------------------------------------------------
    # Determine number of initial BO points
    #
    # Change this value if your BO implementation uses
    # a different number of initial evaluations.
    # -----------------------------------------------------

    n_initial = 5

    if len(all_d) < n_initial:
        n_initial = len(all_d)

    # -----------------------------------------------------
    # Create figure
    # -----------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 7))

    # -----------------------------------------------------
    # Plot known SQ function
    # -----------------------------------------------------

    ax.plot(
        d_values,
        sq[alpha_idx, :],
        linewidth=2.5,
        label=rf"SQ, $\alpha={actual_alpha:g}$"
    )

    # -----------------------------------------------------
    # Color map for BO trajectory
    # -----------------------------------------------------

    n_bo = len(all_d)

    if n_bo > 1:
        norm = Normalize(
            vmin=0,
            vmax=n_bo - 1
        )
    else:
        norm = Normalize(
            vmin=0,
            vmax=1
        )

    cmap = plt.cm.viridis

    # -----------------------------------------------------
    # Plot trajectory connecting BO evaluations
    # -----------------------------------------------------

    ax.plot(
        all_d,
        all_sq,
        linestyle="--",
        linewidth=1.5,
        color="gray",
        alpha=0.7,
        label="BO trajectory"
    )

    # -----------------------------------------------------
    # Plot subsequent BO points
    # -----------------------------------------------------

    if n_bo > n_initial:

        subsequent_idx = np.arange(
            n_initial,
            n_bo
        )

        ax.scatter(
            all_d[subsequent_idx],
            all_sq[subsequent_idx],
            c=subsequent_idx,
            cmap=cmap,
            norm=norm,
            s=55,
            edgecolor="black",
            linewidth=0.6,
            zorder=4,
            label="BO evaluations"
        )

    # -----------------------------------------------------
    # Plot initial BO points separately
    # -----------------------------------------------------

    if n_initial > 0:

        initial_idx = np.arange(
            n_initial
        )

        ax.scatter(
            all_d[initial_idx],
            all_sq[initial_idx],
            marker="s",
            s=75,
            facecolor="white",
            edgecolor="black",
            linewidth=1.5,
            zorder=5,
            label=f"Initial BO points ({n_initial})"
        )

    # -----------------------------------------------------
    # Plot best BO point
    # -----------------------------------------------------

    ax.scatter(
        best_d,
        best_sq,
        marker="*",
        s=220,
        color="red",
        edgecolor="black",
        linewidth=0.8,
        zorder=6,
        label="Best BO point"
    )

    # -----------------------------------------------------
    # Add evaluation number labels
    #
    # This makes the direction of the trajectory explicit.
    # -----------------------------------------------------

    for i, (d, value) in enumerate(zip(all_d, all_sq)):

        ax.annotate(
            str(i + 1),
            (d, value),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            alpha=0.8
        )

    # -----------------------------------------------------
    # Add colorbar showing BO evaluation order
    # -----------------------------------------------------

    sm = ScalarMappable(
        norm=norm,
        cmap=cmap
    )

    sm.set_array([])

    cbar = fig.colorbar(
        sm,
        ax=ax,
        pad=0.02
    )

    cbar.set_label(
        "BO evaluation number"
    )

    if n_bo > 1:

        cbar.set_ticks(
            np.linspace(
                0,
                n_bo - 1,
                min(n_bo, 6)
            )
        )

        cbar.set_ticklabels(
            [
                str(int(x + 1))
                for x in np.linspace(
                    0,
                    n_bo - 1,
                    min(n_bo, 6)
                )
            ]
        )

    # -----------------------------------------------------
    # Labels and formatting
    # -----------------------------------------------------

    ax.set_title(
        rf"Bayesian Optimization on SQ, $\alpha={actual_alpha:g}$"
    )

    ax.set_xlabel(
        r"$\xi$"
    )

    ax.set_ylabel(
        r"$U_{\alpha}(\xi)$"
    )

    ax.legend()

    ax.grid(
        alpha=0.25
    )

    fig.tight_layout()

    # -----------------------------------------------------
    # Save figure
    # -----------------------------------------------------

    save_path = os.path.join(
        SAVE_DIR,
        f"sq_bo_vs_d"
        f"_alpha={actual_alpha}"
        f"_noise={noise}"
        f"_samples={samples}.png"
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Saved:\n{save_path}")

    plt.show()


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
        "--samples",
        type=int,
        required=True
    )

    parser.add_argument(
        "--alpha",
        type=float,
        required=True
    )

    args = parser.parse_args()

    sq_results = load_sq(
        args.noise,
        args.samples
    )

    bo_results = load_bo(
        args.alpha,
        args.noise,
        args.samples
    )

    plot_sq_bo(
        sq_results,
        bo_results,
        args.noise,
        args.samples,
        args.alpha
    )


if __name__ == "__main__":

    main()
