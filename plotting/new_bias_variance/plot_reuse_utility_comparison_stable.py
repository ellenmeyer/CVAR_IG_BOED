"""Plot stable Gaussian utility samples and their moments versus N."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "new_bias_variance" / "reuse_utility_comparison"
OUT = ROOT / "plots" / "new_bias_variance" / "reuse_utility_comparison" / "stable"
METHODS = ("utils", "utils_some_reuse", "utils_no_reuse_RATIO",
           "utils_analytical")
LABELS = ("Full reuse", "Some reuse", "No reuse ratio", "Analytical KL")
COLORS = ("#0072B2", "#009E73", "#D55E00", "#CC79A7")
NOISE_COLORS = ("#0072B2", "#D55E00")
LN10 = np.log(10)


def load_data():
    records = {}
    for path in sorted(DATA.glob("reuse_utilities_stable_*.npz")):
        with np.load(path) as z:
            N, noise = int(z["N"]), float(z["var_noise"])
            if (N, noise) in records:
                raise ValueError(f"Duplicate data for N={N}, noise={noise:g}")
            if tuple(z["methods"].tolist()) != METHODS:
                raise ValueError(f"Unexpected method order in {path}")
            records[N, noise] = {
                "values": {name: z[name].reshape(-1).copy() for name in METHODS},
                "sign": z["utils_no_reuse_RATIO_sign"].reshape(-1).copy(),
                "logabs": z["utils_no_reuse_RATIO_logabs"].reshape(-1).copy(),
                "mean_signs": z["mean_signs"].copy(),
                "mean_logabs": z["mean_logabs"].copy(),
                "variance_log": z["variance_log"].copy(),
                "overflow_count": len(z["overflow_indices"]),
            }
    if not records:
        raise FileNotFoundError(f"No stable utility data in {DATA}")
    return records


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, dpi=400, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def histogram_axes(records):
    sizes = sorted({N for N, _ in records})
    noises = sorted({noise for _, noise in records}, reverse=True)
    fig, axes = plt.subplots(len(sizes), len(noises), squeeze=False,
                             figsize=(11.8, 2.55 * len(sizes) + 1.0))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.92, bottom=0.12,
                        wspace=0.18, hspace=0.39)
    return fig, axes, sizes, noises


def finish_histogram(fig, axes, title, xlabel, ylabel, stem):
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=4, frameon=False, fontsize=10)
    fig.supxlabel(xlabel, y=0.065)
    fig.supylabel(ylabel, x=0.015)
    fig.suptitle(title, y=0.985, fontsize=13)
    save(fig, stem)


def plot_central(records):
    fig, axes, sizes, noises = histogram_axes(records)
    for row, N in enumerate(sizes):
        for col, noise in enumerate(noises):
            ax = axes[row, col]
            record = records[N, noise]
            values = record["values"]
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
    finish_histogram(fig, axes, "Stable utility distributions: central range",
                     "Utility (nats)", "Density", "stable_utility_histograms_central")


def transform(record, name):
    if name == "utils_no_reuse_RATIO":
        return record["sign"] * np.logaddexp(0, record["logabs"]) / LN10
    values = record["values"][name]
    return np.sign(values) * np.log1p(np.abs(values)) / LN10


def plot_full_range(records):
    fig, axes, sizes, noises = histogram_axes(records)
    for row, N in enumerate(sizes):
        for col, noise in enumerate(noises):
            ax = axes[row, col]
            record = records[N, noise]
            transformed = {name: transform(record, name) for name in METHODS}
            maximum = max(float(np.max(values)) for values in transformed.values())
            minimum = min(float(np.min(values)) for values in transformed.values())
            if maximum > 2:
                bins = np.r_[np.linspace(min(-0.2, minimum - 0.05), 2, 55),
                             np.geomspace(2.05, maximum * 1.02, 45)]
            else:
                bins = np.linspace(min(-0.2, minimum - 0.05), maximum * 1.02, 90)
            for name, label, color in zip(METHODS, LABELS, COLORS):
                values = transformed[name]
                weights = np.full(values.size, 1 / values.size)
                ax.hist(values, bins=bins, weights=weights, alpha=0.43,
                        color=color, edgecolor="none", label=label)
            ax.set_xscale("symlog", linthresh=2)
            ax.set_yscale("log")
            ax.set_title(rf"$N={N:,}$, $\sigma^2={noise:g}$")
            ax.grid(axis="y", color="0.86", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(direction="in", top=True, right=True, labelsize=8)
    finish_histogram(fig, axes, "Stable utility distributions: all values",
                     r"$\operatorname{sign}(u)\log_{10}(1+|u|)$; symlog axis",
                     "Fraction per bin", "stable_utility_histograms_full_range")


def plot_moments(records, kind):
    sizes = sorted({N for N, _ in records})
    noises = sorted({noise for _, noise in records}, reverse=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.8))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.90, bottom=0.14,
                        hspace=0.34, wspace=0.20)
    for i, ax in enumerate(axes.flat):
        for color, noise in zip(NOISE_COLORS, noises):
            if kind == "means":
                signs = np.array([records[N, noise]["mean_signs"][i] for N in sizes])
                if not np.all(signs > 0):
                    raise ValueError("Mean must be positive for log10 plot")
                values = np.array([records[N, noise]["mean_logabs"][i] for N in sizes]) / LN10
            else:
                values = np.array([records[N, noise]["variance_log"][i] for N in sizes]) / LN10
            ax.plot(sizes, values, color=color, marker="o", markersize=5,
                    linewidth=1.8, label=rf"$\sigma^2={noise:g}$")
        ax.set_title(LABELS[i])
        ax.set_xscale("log")
        ax.set_xticks(sizes, [f"{N:,}" for N in sizes])
        ax.grid(True, color="0.86", linewidth=0.6)
        ax.tick_params(direction="in", top=True, right=True, labelsize=8)
        if i == 2 and len(noises) == 2:
            inset = ax.inset_axes((0.49, 0.51, 0.46, 0.42))
            reference_noise = noises[0]
            field = "mean_logabs" if kind == "means" else "variance_log"
            inset_values = np.array([records[N, reference_noise][field][i]
                                     for N in sizes]) / LN10
            inset.plot(sizes, inset_values, color=NOISE_COLORS[0], marker="o",
                       markersize=3, linewidth=1.3)
            inset.set_xscale("log")
            inset.set_xticks((sizes[0], sizes[-1]),
                             (f"{sizes[0]:,}", f"{sizes[-1]:,}"))
            inset.set_title(rf"$\sigma^2={reference_noise:g}$", fontsize=8)
            inset.tick_params(direction="in", labelsize=7)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.012),
               ncol=2, frameon=False, fontsize=10)
    fig.supxlabel("Sample size $N$", y=0.075)
    fig.supylabel(r"$\log_{10}(\mathrm{mean\ utility})$" if kind == "means"
                 else r"$\log_{10}(\mathrm{utility\ variance})$", x=0.015)
    fig.suptitle(f"Stable utility {kind} across sample sizes", y=0.97, fontsize=13)
    save(fig, f"stable_utility_{kind}_vs_N")


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 10, "axes.labelsize": 11,
                         "pdf.fonttype": 42})
    records = load_data()
    plot_central(records)
    plot_full_range(records)
    plot_moments(records, "means")
    plot_moments(records, "variances")


if __name__ == "__main__":
    main()
