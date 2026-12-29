"""Reproduce semi-analytical plots with variance-versus-alpha indexing fixed."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import visual


ROOT = Path(__file__).resolve().parents[2]
RUN_NAME = "semi_analytical_rerun_2026-09-29"
DATA_PATH = (ROOT / "data" / "bias_variance_study" / RUN_NAME /
             "semi_analytical_d=3.0_noise=0.5_trials=1000.npz")
SAVE_DIR = (ROOT / "plots" / "bias_variance_study" /
            "semi_analytical_rerun_2026-09-29_corrected")


def plot_variances(variances, sample_sizes, alphas, d, noise):
    for alpha_index, alpha in enumerate(alphas):
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(sample_sizes, variances[:, alpha_index, 0],
                marker="o", linewidth=2)
        ax.set(xlabel="Sample Size N", ylabel="Variance",
               title=f"Variance vs N | alpha={alpha}, d={d}, noise={noise}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(SAVE_DIR / f"variance_alpha={alpha}_d={d}_noise={noise}.png",
                    dpi=300)
        plt.close(fig)

    for size_index, sample_size in enumerate(sample_sizes):
        fig, ax = plt.subplots(figsize=(8, 6))
        # Axis 0 is sample size; axis 1 is alpha. Hold N fixed here.
        ax.plot(alphas, variances[size_index, :, 0],
                marker="o", linewidth=2)
        ax.set(xlabel="Alpha", ylabel="Variance",
               title=f"Variance vs Alpha | N={sample_size}, d={d}, noise={noise}")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(SAVE_DIR / f"variance_N={sample_size}_d={d}_noise={noise}.png",
                    dpi=300)
        plt.close(fig)


def main():
    with np.load(DATA_PATH) as data:
        means = data["means"].copy()
        variances = data["variances"].copy()
        sample_sizes = data["sample_sizes"].copy()
        alphas = data["alphas"].copy()
        d = float(data["d"])
        noise = float(data["noise"])
    if means.shape != (len(sample_sizes), len(alphas), 1):
        raise ValueError(f"Unexpected means shape: {means.shape}")
    if variances.shape != means.shape or np.any(variances <= 0):
        raise ValueError("Invalid variances for log-scale plots")

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    visual.SAVE_DIR = str(SAVE_DIR)
    visual.plot_means(means, variances, sample_sizes, alphas, d, noise)
    visual.plot_bias(means, variances, sample_sizes, alphas, d, noise)
    plt.close("all")
    plot_variances(variances, sample_sizes, alphas, d, noise)
    print(f"Saved corrected plots in {SAVE_DIR}")


if __name__ == "__main__":
    main()
