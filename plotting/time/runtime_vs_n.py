"""Plot median SQ runtime versus N with the interquartile range."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "time"
PLOT_DIR = BASE_DIR / "plots" / "time"
LABELS = {
    "no_reuse_ratio": "No reuse (RATIO)",
    "some_reuse": "Some reuse",
    "all_reuse": "All reuse",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=DATA_DIR / "runtime_vs_n_d=3.0_noise=0.5_alpha=0.5_trials=100-100-10-3.npz")
    args = parser.parse_args()

    with np.load(args.data) as data:
        sample_sizes = data["sample_sizes"]
        methods = data["methods"]
        seconds = data["seconds"]
        alpha, d, noise = (data[key].item() for key in ("alpha", "d", "noise"))

    fig, ax = plt.subplots(figsize=(8, 6))
    for idx, method in enumerate(methods):
        counts = np.isfinite(seconds[:, :, idx]).sum(axis=1)
        valid = counts > 0
        sizes = sample_sizes[valid]
        if not len(sizes):
            continue
        values = [seconds[i, np.isfinite(seconds[i, :, idx]), idx] for i in np.flatnonzero(valid)]
        median = np.array([np.median(v) for v in values])
        q25 = np.array([np.percentile(v, 25) for v in values])
        q75 = np.array([np.percentile(v, 75) for v in values])
        line, = ax.plot(sizes, median, marker="o", linewidth=2, label=LABELS.get(method, method))
        if any(len(v) > 1 for v in values):
            ax.fill_between(sizes, q25, q75, color=line.get_color(), alpha=0.2)
        for x, y, count in zip(sizes, median, counts[valid]):
            ax.annotate(f"{count}", (x, y), xytext=(3, 4), textcoords="offset points", fontsize=8)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sample_sizes, labels=[f"{n:,}" for n in sample_sizes])
    ax.set_xlabel("Sample size N (N = M = L)")
    ax.set_ylabel("Runtime per trial (seconds)")
    ax.set_title(f"SQ runtime vs N | alpha={alpha}, d={d}, noise={noise}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(title="Numbers mark completed trials")
    fig.tight_layout()

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    output = PLOT_DIR / f"{args.data.stem}.png"
    fig.savefig(output, dpi=300)
    print(output)
    plt.show()


if __name__ == "__main__":
    main()
