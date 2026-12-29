"""Plot utility mean ±2 trial standard deviations and variance against fixed y.

Reads the saved util_b_v_d*.npz studies and places each inner sample size in
one panel. The analytical KL curve assumes the Gaussian prior used by the
source runs (mean 0, variance 2); command-line options can change it.
"""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analyticals import analyticalKL


DATA = ROOT / "data" / "new_bias_variance"
OUT = ROOT / "plots" / "new_bias_variance" / "util_vs_y"
METHODS = ("some_reuse", "no_reuse")
LABELS = ("Some reuse", "No reuse")
COLORS = ("#0072B2", "#D55E00")


def load_groups():
    groups = defaultdict(dict)
    paths = sorted(DATA.glob("util_b_v_d*.npz"))
    if not paths:
        raise FileNotFoundError(f"No util_b_v_d data in {DATA}")
    for path in paths:
        with np.load(path, allow_pickle=True) as z:
            y = np.asarray(z["Y"], dtype=float).reshape(-1)
            sizes = np.asarray(z["sample_sizes"], dtype=int)
            means = np.asarray(z["means"], dtype=float)
            variances = np.asarray(z["variances"], dtype=float)
            counts = np.asarray(z["counts"], dtype=int)
            methods = tuple(str(method) for method in z["methods"])
            d, noise, trials = float(z["d"]), float(z["noise"]), int(z["trials"])
            if methods != METHODS:
                raise ValueError(f"Unexpected method order in {path}")
            shape = (len(sizes), len(y), len(METHODS))
            if means.shape != shape or variances.shape != shape or counts.shape != shape:
                raise ValueError(f"Unexpected array shape in {path}")
            if not np.isfinite(y).all() or not np.isfinite(means[:, :, 0]).all():
                raise ValueError(f"Non-finite Y or some-reuse means in {path}")
            if not np.isfinite(variances[:, :, 0]).all() or np.any(variances < -1e-12):
                raise ValueError(f"Invalid variances outside no reuse in {path}")
            if np.any(counts < 1) or np.any(counts > trials):
                raise ValueError(f"Invalid trial counts in {path}")
            order = np.argsort(y)
            key = d, noise, trials
            for row, N in enumerate(sizes):
                N = int(N)
                if N in groups[key]:
                    raise ValueError(f"Duplicate N={N} for {key}")
                plot_means = np.where(np.isfinite(means[row]), means[row], np.nan)
                plot_variances = np.where(np.isfinite(variances[row]),
                                          np.maximum(variances[row], 0), np.nan)
                groups[key][N] = (y[order].copy(), plot_means[order].copy(),
                                  plot_variances[order].copy(),
                                  counts[row, order].copy())
    for key, results in groups.items():
        reference = next(iter(results.values()))[0]
        if any(not np.array_equal(reference, item[0]) for item in results.values()):
            raise ValueError(f"Y grids differ across sample sizes for {key}")
    return groups


def plot_group(key, results, kind, full_range, m_prior, var_prior):
    d, noise, trials = key
    sizes = [N for N in sorted(results) if N != 500]
    if not sizes:
        raise ValueError(f"No sample sizes remain to plot for {key}")
    ncols = 2
    nrows = (len(sizes) + ncols - 1) // ncols
    has_legend_panel = len(sizes) % ncols != 0
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, sharex=True,
                             sharey=(kind == "mean"),
                             figsize=(11.4, 3.75 * nrows + 0.5))
    fig.subplots_adjust(left=0.09, right=0.98,
                        top=0.92 if has_legend_panel else 0.89,
                        bottom=0.09 if has_legend_panel else 0.19,
                        hspace=0.28, wspace=0.19)
    y = results[sizes[0]][0]
    exact = np.asarray(analyticalKL(y, d, m_prior, var_prior, noise)).reshape(-1)
    if not np.isfinite(exact).all():
        raise ValueError(f"Non-finite analytical KL for {key}")
    focus_low = min(0, float(np.min(exact)) - 0.5)
    focus_high = max(9, float(np.max(exact)) + 1.5)

    for ax, N in zip(axes.flat, sizes):
        _, means, variances, _counts = results[N]
        if kind == "mean":
            ax.plot(y, exact, color="black", linestyle=":", linewidth=2.0,
                    label=r"Analytical $u_{\mathrm{post}}$", zorder=5)
            for i, (label, color) in enumerate(zip(LABELS, COLORS)):
                mean = means[:, i]
                two_std = 2 * np.sqrt(variances[:, i])
                lower, upper = mean - two_std, mean + two_std
                ax.fill_between(y, lower, upper,
                                color=color, alpha=0.18, linewidth=0,
                                label=label + r" $\pm 2$ std", zorder=2)
                ax.plot(y, mean, color=color, linewidth=1.7,
                        label=label, zorder=3)
            if full_range:
                ax.set_yscale("symlog", linthresh=10)
            else:
                ax.set_ylim(focus_low, focus_high)
        else:
            ax.axhline(0, color="black", linestyle=":", linewidth=1.8,
                       label=r"Analytical $u_{\mathrm{post}}$", zorder=4)
            for i, (label, color) in enumerate(zip(LABELS, COLORS)):
                ax.plot(y, variances[:, i], color=color, linewidth=1.7,
                        label=label, zorder=3)
            if full_range:
                ax.set_yscale("symlog", linthresh=1)
                finite_variances = variances[np.isfinite(variances)]
                upper = float(np.max(finite_variances))
                ax.set_ylim(0, upper * 1.05)
                top_power = max(0, int(np.floor(np.log10(upper))))
                step = max(1, int(np.ceil(top_power / 6)))
                exponents = list(range(0, top_power + 1, step))
                if exponents[-1] != top_power:
                    exponents.append(top_power)
                ticks = [0.0] + [10.0**power for power in exponents]
                ax.yaxis.set_major_locator(FixedLocator(ticks))
                ax.yaxis.set_minor_locator(NullLocator())
            else:
                upper = max(float(np.nanquantile(variances[:, 1], 0.95)),
                            float(np.max(variances[:, 0])))
                ax.set_ylim(0, upper * 1.15)

        ax.set_title(f"$M,L={N:,}$")
        ax.set_xlim(float(y[0]), float(y[-1]))
        ax.grid(True, which="major", color="0.86", linewidth=0.6)
        ax.tick_params(direction="in", top=True, right=True, labelsize=8)

    empty_axes = list(axes.flat[len(sizes):])
    for ax in empty_axes:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if has_legend_panel:
        empty_axes[0].legend(handles, labels, loc="center", frameon=False,
                             fontsize=10)
    else:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.013),
                   ncol=3, frameon=False, fontsize=9)
    fig.supxlabel("Observation $y$", y=0.035 if has_legend_panel else 0.12)
    fig.supylabel((r"Estimated Mean of $\hat{u}_{\mathrm{post}}(Y,3)$"
                  if kind == "mean" else
                  r"Estimated Variance of $\hat{u}_{\mathrm{post}}(Y,3)$"),
                 x=0.018)
    view = "full range, symlog y" if full_range else "focused range"
    title = r"Mean utility and $\pm 2$ std" if kind == "mean" else "Utility variance"
    fig.suptitle(f"{title} vs. $y$ ({view})  |  $d={d:g}$, "
                 rf"$\sigma^2={noise:g}$, {trials:,} trials",
                 y=0.975, fontsize=13)

    OUT.mkdir(parents=True, exist_ok=True)
    stem = (f"utility_{kind}_vs_y_{'full' if full_range else 'focused'}_"
            f"d={d:g}_noise={noise:g}_trials={trials}")
    for suffix in ("pdf", "png"):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, dpi=400, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m-prior", type=float, default=0.0)
    parser.add_argument("--var-prior", type=float, default=2.0)
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 10, "axes.labelsize": 11,
                         "pdf.fonttype": 42})
    for key, results in load_groups().items():
        for kind in ("mean", "variance"):
            for full_range in (False, True):
                plot_group(key, results, kind, full_range,
                           args.m_prior, args.var_prior)


if __name__ == "__main__":
    main()
