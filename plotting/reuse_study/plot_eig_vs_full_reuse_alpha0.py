"""Compare EIG estimates with full reuse at alpha=0 across sample sizes.

Run after the MPI EIG study:
    python plotting/reuse_study/plot_eig_vs_full_reuse_alpha0.py
"""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.analyticals import analyticalEIG

DATA_DIR = ROOT / "data" / "reuse_study"
SAVE_DIR = ROOT / "plots" / "reuse_study"
SAMPLE_SIZES = (5000, 10000, 50000, 100000)


def load_results(d, noise, trials, sample_sizes):
    eig_means, eig_variances = [], []
    reuse_means, reuse_variances = [], []
    prior_variances = []

    for N in sample_sizes:
        eig_path = DATA_DIR / (f"eig_vs_n_fast_memory_d={d}_noise={noise}"
                               f"_trials={trials}_samples={[N]}.npz")
        reuse_path = DATA_DIR / (f"reuse_fast_memoryv2_d={d}_noise={noise}"
                                 f"_trials={trials}_samples={[N]}.npz")
        with np.load(eig_path) as data:
            if (data["sample_sizes"].shape != (1,) or
                    int(data["sample_sizes"][0]) != N or
                    data["means"].shape != (1,) or
                    data["variances"].shape != (1,) or
                    int(data["counts"][0]) != trials):
                raise ValueError(f"Unexpected EIG results in {eig_path}")
            eig_means.append(float(data["means"][0]))
            eig_variances.append(float(data["variances"][0]))
            prior_variances.append(float(data["var_prior"]))

        with np.load(reuse_path) as data:
            alphas = data["alphas"]
            if (data["sample_sizes"].shape != (1,) or
                    int(data["sample_sizes"][0]) != N or
                    data["means"].shape != (1, len(alphas), 3) or
                    data["variances"].shape != data["means"].shape):
                raise ValueError(f"Unexpected full reuse results in {reuse_path}")
            alpha_indices = np.flatnonzero(np.isclose(alphas, 0.0))
            if len(alpha_indices) != 1:
                raise ValueError(f"Expected one alpha=0 entry in {reuse_path}")
            alpha_idx = int(alpha_indices[0])
            reuse_means.append(float(data["means"][0, alpha_idx, 0]))
            reuse_variances.append(float(data["variances"][0, alpha_idx, 0]))

    values = tuple(np.asarray(x) for x in
                   (eig_means, eig_variances, reuse_means, reuse_variances))
    if any(not np.isfinite(x).all() for x in values):
        raise ValueError("Saved results contain non-finite values")
    if np.any(values[1] <= 0) or np.any(values[3] <= 0):
        raise ValueError("Variances must be positive for the log-scale plot")
    if (not np.isfinite(prior_variances).all() or
            np.any(np.asarray(prior_variances) <= 0) or
            not np.allclose(prior_variances, prior_variances[0])):
        raise ValueError("EIG results must have one positive prior variance")
    return (*values, prior_variances[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d", type=float, default=3.0)
    parser.add_argument("--noise", type=float, default=0.5)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--samples", type=int, nargs="+", default=SAMPLE_SIZES)
    args = parser.parse_args()
    sample_sizes = np.asarray(args.samples)
    if (len(sample_sizes) == 0 or np.any(sample_sizes <= 0) or
            len(np.unique(sample_sizes)) != len(sample_sizes)):
        parser.error("Provide distinct positive sample sizes")

    eig_mean, eig_var, reuse_mean, reuse_var, var_prior = load_results(
        args.d, args.noise, args.trials, args.samples)
    analytical_mean = analyticalEIG(args.d, var_prior, args.noise)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, eig, reuse, ylabel in zip(
            axes, (eig_mean, eig_var), (reuse_mean, reuse_var),
            ("Mean estimate", "Variance")):
        ax.plot(sample_sizes, eig, marker="o", linewidth=2, label="EIG")
        ax.plot(sample_sizes, reuse, marker="o", linewidth=2,
                label=r"Full reuse, $\alpha=0$")
        if ax is axes[0]:
            ax.axhline(analytical_mean, color="black", linestyle="--",
                       linewidth=1.6, label="Analytical mean")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(sample_sizes))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda x, _: f"{x / 1000:g}k"))
        ax.set_xlabel("Sample size N")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[1].set_yscale("log")
    fig.suptitle(f"EIG and full reuse at alpha=0 | d={args.d:g}, "
                 f"noise variance={args.noise:g}, trials={args.trials}")

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    n_label = "-".join(map(str, args.samples))
    stem = (f"eig_vs_full_reuse_alpha=0_N={n_label}"
            f"_d={args.d}_noise={args.noise}_trials={args.trials}")
    for suffix in ("png", "pdf"):
        path = SAVE_DIR / f"{stem}.{suffix}"
        fig.savefig(path, dpi=300)
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
