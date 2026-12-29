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


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.analyticals import analyticalSQ
from plotting.scripts.new_bias_variance.plot_sq_b_v_reuse_alpha_N import (
    COLORS, DATA_DIR, LABELS, MARKERS, METHODS, MIN_N, PLOT_DIR, PLOT_ORDER,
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

            if len(set(methods)) != len(methods) or set(methods) - set(METHODS):
                raise ValueError(f"Unexpected methods in {path}: {methods}")
            shape = (len(sizes), len(alphas), len(methods))
            if means.shape != shape or variances.shape != shape or counts.shape != shape:
                raise ValueError(f"Unexpected result shape in {path}")
            if not np.all((counts == trials) | (counts == 0)):
                raise ValueError(f"Incomplete trials in {path}")
            if not np.all(np.isfinite(alphas)) or not np.all(np.diff(alphas) > 0):
                raise ValueError(f"Alpha values are not strictly increasing in {path}")

            expanded_means = np.full((*means.shape[:2], len(METHODS)), np.nan)
            expanded_variances = np.full_like(expanded_means, np.nan)
            for source_index, method in enumerate(methods):
                target_index = METHODS.index(method)
                available = counts[:, :, source_index] == trials
                expanded_means[:, :, target_index] = np.where(
                    available, means[:, :, source_index], np.nan)
                expanded_variances[:, :, target_index] = np.where(
                    available, variances[:, :, source_index], np.nan)
            for method in METHODS:
                if method not in methods or method == "no_reuse":
                    continue
                index = METHODS.index(method)
                if not np.isfinite(expanded_means[:, :, index]).all() or not np.isfinite(expanded_variances[:, :, index]).all():
                    raise ValueError(f"Non-finite {method} result in {path}")

            key = d, noise, trials
            for row, N in enumerate(sizes):
                N = int(N)
                if N < MIN_N:
                    continue
                candidate = (alphas.copy(), expanded_means[row].copy(),
                             expanded_variances[row].copy(), len(methods), len(alphas))
                previous = groups[key].get(N)
                if previous is None or candidate[3:] > previous[3:]:
                    groups[key][N] = candidate

    for key, results in groups.items():
        reference = max(results.values(), key=lambda item: len(item[0]))[0]
        for N, item in list(results.items()):
            alphas, means, variances = item[:3]
            if np.array_equal(alphas, reference):
                results[N] = item[:3]
                continue
            positions = np.searchsorted(reference, alphas)
            if np.any(positions >= len(reference)) or not np.array_equal(reference[positions], alphas):
                raise ValueError(f"Alpha values differ across sample sizes for {key}")
            aligned_means = np.full((len(reference), len(METHODS)), np.nan)
            aligned_variances = np.full_like(aligned_means, np.nan)
            aligned_means[positions] = means
            aligned_variances[positions] = variances
            results[N] = (reference.copy(), aligned_means, aligned_variances)
    return groups


def make_figure(kind, key, results, full_no_reuse=False):
    d, noise, trials = key
    sizes = sorted(results)
    alphas = results[sizes[0]][0]
    exact = np.array([analyticalSQ(alpha, d, 2.0, noise) for alpha in alphas])
    if not np.all(np.isfinite(exact)):
        raise ValueError("Non-finite analytical SQ value")
    if kind == "relative_bias" and np.any(exact == 0):
        raise ValueError("Cannot calculate relative bias with zero analytical SQ")
    if kind == "variance" and any(np.any(np.isfinite(item[2]) & (item[2] <= 0)) for item in results.values()):
        raise ValueError("Variance must be positive for the log scale")
    regular_methods = [i for i, method in enumerate(METHODS) if method != "no_reuse"]
    if kind == "variance":
        regular = np.stack([results[N][2][:, regular_methods] for N in sizes])
        positive = regular[np.isfinite(regular) & (regular > 0)]
        shared_limits = (positive.min() / 2, positive.max() * 10)
    elif kind == "relative_bias":
        regular = np.stack([results[N][1][:, regular_methods] for N in sizes])
        bias = (exact[None, :, None] - regular) / exact[None, :, None]
        spread = max(float(np.nanmax(bias) - np.nanmin(bias)), 0.01)
        shared_limits = (min(0, float(np.nanmin(bias))) - 0.1 * spread,
                         max(0, float(np.nanmax(bias))) + 0.1 * spread)

    nrows = (len(sizes) + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(11.5, 4.0 * nrows + 0.1),
                             squeeze=False, sharex=True,
                             sharey=(not full_no_reuse and kind in ("variance", "relative_bias")))
    has_legend_panel = len(sizes) % 2 == 1
    fig.subplots_adjust(left=0.09, right=0.98,
                        bottom=0.10 if has_legend_panel else 0.18,
                        top=0.92 if has_legend_panel else 0.90,
                        hspace=0.27, wspace=0.17)
    clipped_no_reuse = False
    for ax, N in zip(axes.flat, sizes):
        _, means, variances = results[N]
        if kind == "mean":
            core = means[:, regular_methods]
            lower = min(float(np.nanmin(core)), float(np.min(exact)))
            upper = max(float(np.nanmax(core)), float(np.max(exact)))
            padding = 0.1 * max(upper - lower, 0.01)
            limits = (lower - padding, upper + padding)
        else:
            limits = shared_limits
        if full_no_reuse:
            if kind == "mean":
                no_reuse_values = means[alphas > 0, METHODS.index("no_reuse")]
                core_values = means[:, regular_methods]
            elif kind == "variance":
                no_reuse_values = variances[alphas > 0, METHODS.index("no_reuse")]
                core_values = variances[:, regular_methods]
            else:
                no_reuse_values = ((exact - means[:, METHODS.index("no_reuse")]) / exact)[alphas > 0]
                core_values = (exact[:, None] - means[:, regular_methods]) / exact[:, None]
            combined = np.concatenate((core_values.ravel(), no_reuse_values.ravel()))
            combined = combined[np.isfinite(combined)]
            if kind == "variance":
                positive = combined[combined > 0]
                limits = (positive.min() / 2, positive.max() * 1.5)
            else:
                combined = np.append(combined, exact if kind == "mean" else 0)
                spread = max(float(np.max(combined) - np.min(combined)), 0.01)
                limits = (float(np.min(combined) - 0.08 * spread),
                          float(np.max(combined) + 0.08 * spread))
        for method_index in PLOT_ORDER:
            if kind == "mean":
                values = means[:, method_index]
            elif kind == "variance":
                values = variances[:, method_index]
            else:
                values = (exact - means[:, method_index]) / exact
            if method_index in (METHODS.index("reuse"), METHODS.index("no_reuse")):
                values = np.where(alphas == 0, np.nan, values)
            if method_index == METHODS.index("no_reuse") and not full_no_reuse:
                outside = np.isfinite(values) & ((values < limits[0]) | (values > limits[1]))
                clipped_no_reuse |= bool(np.any(outside))
                shown = np.where(outside, np.nan, values)
                if np.any(outside):
                    high_y = limits[1] / 1.3 if kind == "variance" else limits[1] - 0.04 * (limits[1] - limits[0])
                    low_y = limits[0] * 1.3 if kind == "variance" else limits[0] + 0.04 * (limits[1] - limits[0])
                    ax.scatter(alphas[outside & (values > limits[1])],
                               np.full(np.sum(outside & (values > limits[1])), high_y),
                               color=COLORS[method_index], marker="^", s=42, zorder=5)
                    ax.scatter(alphas[outside & (values < limits[0])],
                               np.full(np.sum(outside & (values < limits[0])), low_y),
                               color=COLORS[method_index], marker="v", s=42, zorder=5)
            else:
                shown = values
            if np.any(np.isfinite(shown)):
                ax.plot(alphas, shown, color=COLORS[method_index],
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
        if full_no_reuse and kind != "variance" and max(abs(limits[0]), abs(limits[1])) > 100:
            ax.set_yscale("symlog", linthresh=1 if kind == "mean" else 0.01)
        ax.set_ylim(*limits)

        ax.set_title(f"$N={N:,}$")
        ax.set_xlim(-0.025, max(0.975, float(alphas[-1]) + 0.025))
        ax.set_xticks(alphas, [f"{alpha:g}" for alpha in alphas])
        ax.grid(True, which="major", color="0.85", linewidth=0.6)
        ax.tick_params(direction="in", top=True, right=True, labelsize=8)
        ax.tick_params(axis="x", labelrotation=45)

    empty_axes = list(axes.flat[len(sizes):])
    for ax in empty_axes:
        ax.axis("off")
    handles, labels = [], []
    for method_index in PLOT_ORDER:
        if any(np.isfinite(item[1 if kind != "variance" else 2][:, method_index]).any()
               for item in results.values()):
            handles.append(plt.Line2D([], [], color=COLORS[method_index],
                                      marker=MARKERS[method_index], linewidth=1.6,
                                      label=LABELS[method_index]))
            labels.append(LABELS[method_index])
    if kind in ("mean", "relative_bias"):
        label = "Exact SQ" if kind == "mean" else "Zero bias"
        handles.append(plt.Line2D([], [], color="black", linestyle=":", label=label))
        labels.append(label)
    if has_legend_panel:
        legend_ax = empty_axes[0]
        legend_ax.legend(handles, labels, loc="center", frameon=False, fontsize=10)
        if clipped_no_reuse:
            legend_ax.text(0.5, 0.06, "Triangles: no reuse beyond axis range",
                           ha="center", va="center", fontsize=8,
                           color=COLORS[METHODS.index("no_reuse")], transform=legend_ax.transAxes)
    else:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015),
                   ncol=5, frameon=False, fontsize=10)
        if clipped_no_reuse:
            fig.text(0.5, 0.075, "Triangles: no reuse beyond axis range",
                     ha="center", va="center", fontsize=8,
                     color=COLORS[METHODS.index("no_reuse")])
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
            for full_no_reuse in (False, True):
                fig = make_figure(kind, key, results, full_no_reuse=full_no_reuse)
                stem = f"sq_{kind}_vs_alpha_by_N_d={d:g}_noise={noise:g}_trials={trials}"
                output_dir = PLOT_DIR / "full_no_reuse" if full_no_reuse else PLOT_DIR
                output_dir.mkdir(parents=True, exist_ok=True)
                for suffix in ("pdf", "png"):
                    path = output_dir / f"{stem}.{suffix}"
                    fig.savefig(path, dpi=400, bbox_inches="tight")
                    print(f"Saved {path}")
                plt.close(fig)


if __name__ == "__main__":
    main()
