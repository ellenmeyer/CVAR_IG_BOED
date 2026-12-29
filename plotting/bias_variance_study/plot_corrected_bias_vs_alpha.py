"""Plot corrected semi-analytical bias across alpha at one sample size."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_corrected_composites import COLOR, DATA_PATH, SAVE_DIR, analyticalSQ


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=SAVE_DIR)
    args = parser.parse_args()

    with np.load(args.data) as data:
        means = data["means"].copy()
        sample_sizes = data["sample_sizes"].copy()
        alphas = data["alphas"].copy()
        d = float(data["d"])
        noise = float(data["noise"])
    matches = np.flatnonzero(sample_sizes == args.n)
    if len(matches) != 1:
        raise ValueError(f"N={args.n} is absent from {args.data}")
    if means.shape != (len(sample_sizes), len(alphas), 1):
        raise ValueError(f"Unexpected mean shape: {means.shape}")

    baseline = np.array([analyticalSQ(float(alpha), d, 2, noise)
                         for alpha in alphas])
    bias = means[matches[0], :, 0] - baseline

    plt.rcParams["pdf.fonttype"] = 42
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axhline(0, color="black", linestyle="--", linewidth=1.6,
               label="Zero bias")
    ax.plot(alphas, bias, marker="o", color=COLOR, linewidth=2,
            label="Bias estimate")
    ax.set(xlabel=r"$\alpha$", ylabel="Mean estimate − analytical SQ",
           title=f"Bias vs alpha | N={args.n:,}, d={d:g}, noise variance={noise:g}")
    ax.set_xticks(alphas)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"bias_vs_alpha_N={args.n}_d={d}_noise={noise}"
    paths = [args.output_dir / f"{stem}.{suffix}" for suffix in ("pdf", "png")]
    if any(path.exists() for path in paths):
        raise FileExistsError(f"Output already exists: {stem}")
    for path in paths:
        fig.savefig(path, dpi=300)
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
