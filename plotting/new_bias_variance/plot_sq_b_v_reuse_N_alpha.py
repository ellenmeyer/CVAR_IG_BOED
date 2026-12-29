"""Plot SQ mean, variance, and relative bias against every saved alpha.

Each figure has one panel per saved sample size N. The analytical mean uses
src.analyticals.analyticalSQ and the study's Gaussian prior variance of 2.
"""

from collections import defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analyticals import analyticalSQ
from plotting.new_bias_variance.plot_sq_b_v_reuse_alpha_N import (
    COLORS, DATA_DIR, LABELS, MARKERS, METHODS, PLOT_DIR, PLOT_ORDER,
)


def load_groups():
    groups = defaultdict(dict)
    paths = sorted(DATA_DIR.glob("b_v_data_reuses*.npz"))
    if not paths:
        raise FileNotFoundError(f"No study files in {DATA_DIR}")
    for path in paths:
        with np.load(path, allow_pickle=True) as data:
            d = float(data["d"])
            noise = float(data["noise"])
            trials = int(data["trials"])
            alphas = np.asarray(data["alphas"], dtype=float)
            sizes = np.asarray(data["sample_sizes"], dtype=int)
            methods = tuple(str(method) for method in data["methods"])
            means = np.asarray(data["means"], dtype=float)
            variances = np.asarray(data["variances"], dtype=float)
            counts = np.asarray(data["counts"])

            if methods != METHODS:
                raise ValueError(f"Unexpected method order in {path}")
            shape = (len(sizes), len(alphas), len(METHODS))
            if means.shape != shape or variances.shape != shape or counts.shape != shape:
                raise ValueError(f"Unexpected result shape in {path}")
            if not np.all(counts == trials):
                raise ValueError(f"Incomplete trials in {path}")
            if not np.all(np.isfinite(means[:, :, (0, 2, 3)])) or not np.all(np.isfinite(variances[:, :, (0, 2, 3)])):
                raise ValueError(f"Non-finite result outside no reuse in {path}")
            if np.any(np.isfinite(means[:, :, 1]) != np.isfinite(variances[:, :, 1])):
                raise ValueError(f"No-reuse mean and variance validity differ in {path}")
            if not np.all(np.isfinite(alphas)) or not np.all(np.diff(alphas) > 0):
                raise ValueError(f"Alpha values are not strictly increasing in {path}")

            key = d, noise, trials
            for row, N in enumerate(sizes):
                N = int(N)
                if N in groups[key]:
                    raise ValueError(f"Duplicate N={N} for {key}")
                groups[key][N] = (alphas.copy(), means[row].copy(),
                                  variances[row].copy())

    for key, results in groups.items():
        reference = next(iter(results.values()))[0]
        if any(not np.array_equal(reference, item[0]) for item in results.values()):
            raise ValueError(f"Alpha values differ across sample sizes for {key}")
    return groups


def make_figure(kind, key, results):
    d, noise, trials = key
    sizes = sorted(results)
    alphas = results[sizes[0]][0]
    exact = np.array([analyticalSQ(alpha, d, 2.0, noise) for alpha in alphas])
    if not np.all(np.isfinite(exact)):
        raise ValueError("Non-finite analytical SQ value")
    if kind == "relative_bias" and np.any(exact == 0):
        raise ValueError("Cannot calculate relative bias with zero analytical SQ")
    if kind == "variance" and any(np.any(item[2] <= 0) for item in results.values()):
        raise ValueError("Variance must be positive for the log scale")

    nrows = (len(sizes) + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(11.5, 4.0 * nrows + 0.1),
                             squeeze=False, sharex=True,
                             sharey=(kind in ("variance", "relative_bias")))
    has_legend_panel = len(sizes) % 2 == 1
    fig.subplots_adjust(left=0.09, right=0.98,
                        bottom=0.10 if has_legend_panel else 0.18,
                        top=0.92 if has_legend_panel else 0.90,
                        hspace=0.27, wspace=0.17)
    for ax, N in zip(axes.flat, sizes):
        _, means, variances = results[N]
        for method_index in PLOT_ORDER:
            if kind == "mean":
                values = means[:, method_index]
            elif kind == "variance":
                values = variances[:, method_index]
            else:
                values = (exact - means[:, method_index]) / exact
            ax.plot(alphas, values, color=COLORS[method_index],
                    marker=MARKERS[method_index], markersize=4.0,
                    linewidth=1.6, label=LABELS[method_index], zorder=3)

        if kind == "mean":
            ax.plot(alphas, exact, color="black", linestyle=":", linewidth=1.8,
                    label="Exact SQ", zorder=4)
        elif kind == "variance":
            ax.set_yscale("log")
        else:
            ax.axhline(0, color="black", linestyle=":", linewidth=1.4,
                       label="Zero bias", zorder=2)

        ax.set_title(f"$N={N:,}$")
        ax.set_xlim(-0.025, max(0.975, float(alphas[-1]) + 0.025))
        ax.set_xticks(alphas, [f"{alpha:g}" for alpha in alphas])
        ax.grid(True, which="major", color="0.85", linewidth=0.6)
        ax.tick_params(direction="in", top=True, right=True, labelsize=8)
        ax.tick_params(axis="x", labelrotation=45)

    empty_axes = list(axes.flat[len(sizes):])
    for ax in empty_axes:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    no_reuse_undefined = any(not np.isfinite(item[1][:, 1]).all()
                             for item in results.values())
    if has_legend_panel:
        legend_ax = empty_axes[0]
        legend_ax.legend(handles, labels, loc="center", frameon=False, fontsize=10)
        if no_reuse_undefined:
            legend_ax.text(0.5, 0.10, "No reuse undefined at this noise level",
                           ha="center", va="center", fontsize=9,
                           color=COLORS[1], transform=legend_ax.transAxes)
    else:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015),
                   ncol=5, frameon=False, fontsize=10)
        if no_reuse_undefined:
            fig.text(0.5, 0.145, "No reuse undefined at this noise level",
                     ha="center", va="center", fontsize=9, color=COLORS[1])
    fig.supxlabel(r"$\alpha$", y=0.035 if has_legend_panel else 0.115)
    fig.supylabel({"mean": "Mean estimate (nats)",
                  "variance": "Trial variance (nats$^2$)",
                  "relative_bias": r"$(\mathrm{Exact\ SQ}-\mathrm{mean})/\mathrm{Exact\ SQ}$"}[kind],
                 x=0.02)
    title = {"mean": "mean", "variance": "variance",
             "relative_bias": "relative bias"}[kind]
    fig.suptitle(f"SQ {title} across $\\alpha$  |  $d={d:g}$, "
                 rf"$\sigma^2={noise:g}$, {trials:,} trials", y=0.97, fontsize=13)
    return fig


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 10, "axes.labelsize": 11,
                         "pdf.fonttype": 42})
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for key, results in load_groups().items():
        d, noise, trials = key
        for kind in ("mean", "variance", "relative_bias"):
            fig = make_figure(kind, key, results)
            stem = f"sq_{kind}_vs_alpha_by_N_d={d:g}_noise={noise:g}_trials={trials}"
            for suffix in ("pdf", "png"):
                path = PLOT_DIR / f"{stem}.{suffix}"
                fig.savefig(path, dpi=400, bbox_inches="tight")
                print(f"Saved {path}")
            plt.close(fig)


if __name__ == "__main__":
    main()
