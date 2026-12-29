"""Plot raw utility samples from the four oed3 reuse methods."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "new_bias_variance" / "reuse_utility_comparison"
OUT = ROOT / "plots" / "new_bias_variance" / "reuse_utility_comparison" / "raw"
METHODS = ("utils", "utils_some_reuse", "utils_no_reuse_RATIO",
           "utils_analytical")
LABELS = ("Full reuse", "Some reuse", "No reuse ratio", "Analytical KL")
COLORS = ("#0072B2", "#009E73", "#D55E00", "#CC79A7")


def load_data():
    records = {}
    for path in sorted(DATA.glob("reuse_utilities_raw_*.npz")):
        with np.load(path) as z:
            N, noise = int(z["N"]), float(z["var_noise"])
            if (N, noise) in records:
                raise ValueError(f"Duplicate data for N={N}, noise={noise}")
            if tuple(z["methods"].tolist()) != METHODS:
                raise ValueError(f"Unexpected method order in {path}")
            records[N, noise] = {
                "values": {name: z[name].reshape(-1).copy() for name in METHODS},
                "means": z["means"].copy(),
                "variances": z["variances"].copy(),
                "trials": int(z["trials"]),
                "d": float(z["d"]),
            }
    if not records:
        raise FileNotFoundError(f"No raw utility data in {DATA}")
    return records


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, dpi=400, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def plot_histograms(records):
    sizes = sorted({N for N, _ in records})
    noises = sorted({noise for _, noise in records}, reverse=True)
    fig, axes = plt.subplots(len(sizes), len(noises), squeeze=False,
                             figsize=(11.8, 2.55 * len(sizes) + 1.0))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.92, bottom=0.12,
                        wspace=0.18, hspace=0.39)
    for row, N in enumerate(sizes):
        for col, noise in enumerate(noises):
            ax = axes[row, col]
            values = records[N, noise]["values"]
            reference = np.concatenate([values[name] for name in
                                        ("utils", "utils_some_reuse", "utils_analytical")])
            low, high = np.quantile(reference, (0.001, 0.999))
            bins = np.linspace(low, high, 51)
            width = bins[1] - bins[0]
            for name, label, color in zip(METHODS, LABELS, COLORS):
                sample = values[name]
                finite = sample[np.isfinite(sample)]
                weights = np.full(finite.size, 1 / (sample.size * width))
                ax.hist(finite, bins=bins, weights=weights, alpha=0.43,
                        color=color, edgecolor="none", label=label)
            ax.set_xlim(low, high)
            ax.set_title(rf"$N={N:,}$, $\sigma^2={noise:g}$")
            ax.grid(axis="y", color="0.86", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(direction="in", top=True, right=True, labelsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=4, frameon=False, fontsize=10)
    fig.supxlabel("Utility (nats)", y=0.065)
    fig.supylabel("Density", x=0.015)
    fig.suptitle("Raw utility distributions: central range", y=0.985, fontsize=13)
    save(fig, "raw_utility_histograms_central")


def plot_moments(records, kind):
    sizes = sorted({N for N, _ in records})
    noises = sorted({noise for _, noise in records}, reverse=True)
    fig, axes = plt.subplots(1, len(noises), squeeze=False, figsize=(10.5, 4.2))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.84, bottom=0.25, wspace=0.22)
    for col, noise in enumerate(noises):
        ax = axes[0, col]
        for i, (label, color) in enumerate(zip(LABELS, COLORS)):
            values = np.array([records[N, noise][kind][i] for N in sizes])
            ax.plot(sizes, values, color=color, marker="o", markersize=5,
                    linewidth=1.8, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(sizes, [f"{N:,}" for N in sizes])
        ax.set_title(rf"Noise variance $\sigma^2={noise:g}$")
        ax.grid(True, color="0.86", linewidth=0.6)
        ax.tick_params(direction="in", top=True, right=True, labelsize=8)
        if any(not np.isfinite(records[N, noise][kind][2]) for N in sizes):
            ax.text(0.04, 0.05, "No reuse ratio undefined\n(raw overflow)",
                    transform=ax.transAxes, fontsize=8, color=COLORS[2])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncol=4, frameon=False, fontsize=9)
    fig.supxlabel("Sample size $N$", y=0.12)
    fig.supylabel("Mean utility (nats)" if kind == "means"
                 else "Utility variance (nats$^2$)", x=0.015)
    fig.suptitle(f"Raw utility {kind} across sample sizes", y=0.97, fontsize=13)
    save(fig, f"raw_utility_{kind}_vs_N")


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 10, "axes.labelsize": 11,
                         "pdf.fonttype": 42})
    records = load_data()
    plot_histograms(records)
    plot_moments(records, "means")
    plot_moments(records, "variances")


if __name__ == "__main__":
    main()
