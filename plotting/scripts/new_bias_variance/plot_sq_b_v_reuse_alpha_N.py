"""Plot saved Gaussian SQ means and variances against sample size N.

The black dotted mean reference uses src.analyticals.analyticalSQ and the
Gaussian prior variance of 2 used by the source study's default settings.
"""

from collections import defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.analyticals import analyticalSQ


DATA_DIR = ROOT / "data" / "new_bias_variance"
PLOT_DIR = ROOT / "plots" / "new_bias" / "variance" / "sq_b_v_paper"
MIN_N = 5000
ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9)
METHODS = ("reuse", "reuse2", "some_reuse", "no_reuse", "analytical_kl")
LABELS = ("Full reuse", "Reuse 2", "Some reuse", "No reuse", "Analytical KL estimator")
COLORS = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7")
MARKERS = ("o", "P", "^", "s", "D")
PLOT_ORDER = range(len(METHODS))


def load_groups():
    groups = defaultdict(dict)
    paths = sorted(DATA_DIR.glob("b_v_data_reuses*.npz"))
    if not paths:
        raise FileNotFoundError(f"No study files in {DATA_DIR}")
    for path in paths:
        with np.load(path, allow_pickle=True) as data:
            d, noise, trials = (float(data["d"]), float(data["noise"]),
                                int(data["trials"]))
            saved_alphas = data["alphas"]
            methods = tuple(str(m) for m in data["methods"])
            sizes = data["sample_sizes"]
            means, variances, counts = (data[key] for key in
                                        ("means", "variances", "counts"))
            if len(set(methods)) != len(methods) or set(methods) - set(METHODS):
                raise ValueError(f"Unexpected methods in {path}: {methods}")
            if means.shape != (len(sizes), len(saved_alphas), len(methods)):
                raise ValueError(f"Unexpected result shape in {path}")
            if variances.shape != means.shape or counts.shape != means.shape:
                raise ValueError(f"Mean, variance, and count shapes differ in {path}")
            if not np.all((counts == trials) | (counts == 0)):
                raise ValueError(f"Incomplete trials in {path}")
            selected = []
            for alpha in ALPHAS:
                match = np.flatnonzero(np.isclose(saved_alphas, alpha, atol=1e-12))
                if len(match) != 1:
                    raise ValueError(f"Missing alpha={alpha:g} in {path}")
                selected.append(int(match[0]))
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
                candidate = (expanded_means[row, selected], expanded_variances[row, selected],
                             len(methods), len(saved_alphas))
                previous = groups[key].get(N)
                if previous is None or candidate[2:] > previous[2:]:
                    groups[key][N] = candidate
    return {key: {N: row[:2] for N, row in rows.items()}
            for key, rows in groups.items()}


def format_N(value, _position):
    return f"{int(value):,}"


def make_figure(kind, key, results, full_no_reuse=False):
    d, noise, trials = key
    sizes = np.array(sorted(results), dtype=int)
    means = np.stack([results[N][0] for N in sizes])
    variances = np.stack([results[N][1] for N in sizes])
    if kind == "variance" and np.any(np.isfinite(variances) & (variances <= 0)):
        raise ValueError("Variance must be positive for the log scale")
    regular_methods = [i for i, method in enumerate(METHODS) if method != "no_reuse"]
    regular = variances[:, :, regular_methods] if kind == "variance" else means[:, :, regular_methods]
    if kind == "variance":
        positive = regular[np.isfinite(regular) & (regular > 0)]
        shared_limits = (positive.min() / 2, positive.max() * 10)
    elif kind == "relative_bias":
        exact = np.array([analyticalSQ(alpha, d, 2.0, noise) for alpha in ALPHAS])
        bias = (exact[None, :, None] - regular) / exact[None, :, None]
        spread = max(float(np.nanmax(bias) - np.nanmin(bias)), 0.01)
        shared_limits = (min(0, float(np.nanmin(bias))) - 0.1 * spread,
                         max(0, float(np.nanmax(bias))) + 0.1 * spread)

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8),
                             sharey=(not full_no_reuse and kind in ("variance", "relative_bias")),
                             layout="constrained")
    clipped_no_reuse = False
    for alpha_index, alpha in enumerate(ALPHAS):
        ax = axes.flat[alpha_index]
        baseline = None
        if kind in ("mean", "relative_bias"):
            baseline = analyticalSQ(alpha, d, 2.0, noise)
            if not np.isfinite(baseline) or (kind == "relative_bias" and baseline == 0):
                raise ValueError(f"Invalid analytical SQ for alpha={alpha:g}")
        if kind == "mean":
            ax.axhline(baseline, color="black", linestyle=":",
                       linewidth=2.0, zorder=4)
            core = means[:, alpha_index, regular_methods]
            lower = min(float(np.nanmin(core)), baseline)
            upper = max(float(np.nanmax(core)), baseline)
            padding = 0.1 * max(upper - lower, 0.01)
            limits = (lower - padding, upper + padding)
        elif kind == "relative_bias":
            ax.axhline(0, color="black", linestyle=":",
                       linewidth=1.5, zorder=2)
        if kind != "mean":
            limits = shared_limits
        if full_no_reuse:
            if kind == "mean":
                no_reuse_values = means[:, alpha_index, METHODS.index("no_reuse")]
                core_values = means[:, alpha_index, regular_methods]
            elif kind == "variance":
                no_reuse_values = variances[:, alpha_index, METHODS.index("no_reuse")]
                core_values = variances[:, alpha_index, regular_methods]
            else:
                no_reuse_values = (baseline - means[:, alpha_index, METHODS.index("no_reuse")]) / baseline
                core_values = (baseline - means[:, alpha_index, regular_methods]) / baseline
            if alpha == 0:
                no_reuse_values = np.full_like(no_reuse_values, np.nan)
            combined = np.concatenate((core_values.ravel(), no_reuse_values.ravel()))
            combined = combined[np.isfinite(combined)]
            if kind == "variance":
                positive = combined[combined > 0]
                limits = (positive.min() / 2, positive.max() * 1.5)
            else:
                if kind == "mean":
                    combined = np.append(combined, baseline)
                else:
                    combined = np.append(combined, 0)
                spread = max(float(np.max(combined) - np.min(combined)), 0.01)
                limits = (float(np.min(combined) - 0.08 * spread),
                          float(np.max(combined) + 0.08 * spread))
        for method_index in PLOT_ORDER:
            if alpha == 0 and method_index in (METHODS.index("reuse"), METHODS.index("no_reuse")):
                continue
            color, marker = COLORS[method_index], MARKERS[method_index]
            if kind == "mean":
                values = means[:, alpha_index, method_index]
            elif kind == "variance":
                values = variances[:, alpha_index, method_index]
            else:
                values = (baseline - means[:, alpha_index, method_index]) / baseline
            if method_index == METHODS.index("no_reuse") and not full_no_reuse:
                outside = np.isfinite(values) & ((values < limits[0]) | (values > limits[1]))
                clipped_no_reuse |= bool(np.any(outside))
                shown = np.where(outside, np.nan, values)
                if np.any(outside):
                    high_y = limits[1] / 1.3 if kind == "variance" else limits[1] - 0.04 * (limits[1] - limits[0])
                    low_y = limits[0] * 1.3 if kind == "variance" else limits[0] + 0.04 * (limits[1] - limits[0])
                    ax.scatter(sizes[outside & (values > limits[1])],
                               np.full(np.sum(outside & (values > limits[1])), high_y),
                               color=color, marker="^", s=42, zorder=5)
                    ax.scatter(sizes[outside & (values < limits[0])],
                               np.full(np.sum(outside & (values < limits[0])), low_y),
                               color=color, marker="v", s=42, zorder=5)
            else:
                shown = values
            if np.any(np.isfinite(shown)):
                ax.plot(sizes, shown, color=color, marker=marker,
                        markersize=5, linewidth=1.8, zorder=3)
        ax.set_title(rf"$\alpha={alpha:g}$")
        ax.set_xscale("log")
        if kind == "variance":
            ax.set_yscale("log")
        elif full_no_reuse and max(abs(limits[0]), abs(limits[1])) > 100:
            ax.set_yscale("symlog", linthresh=1 if kind == "mean" else 0.01)
        ax.set_ylim(*limits)
        ax.xaxis.set_major_locator(FixedLocator(sizes))
        ax.xaxis.set_major_formatter(FuncFormatter(format_N))
        ax.set_xlim(sizes[0] / 1.17, sizes[-1] * 1.17)
        ax.grid(True, which="major", color="0.85", linewidth=0.6)
        ax.tick_params(direction="in", top=True, right=True, labelsize=8)
        if alpha_index < 3:
            ax.tick_params(labelbottom=False)

    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    available = np.isfinite(means if kind != "variance" else variances).any(axis=(0, 1))
    handles = [Line2D([], [], color=COLORS[i], marker=MARKERS[i], linewidth=1.8,
                      markersize=5, label=LABELS[i]) for i in PLOT_ORDER if available[i]]
    if kind == "mean":
        handles.append(Line2D([], [], color="black", linestyle=":",
                              linewidth=2, label="Exact SQ"))
    elif kind == "relative_bias":
        handles.append(Line2D([], [], color="black", linestyle=":",
                              linewidth=1.5, label="Zero bias"))
    legend_ax.legend(handles=handles, loc="center", frameon=False, fontsize=10)
    if clipped_no_reuse:
        legend_ax.text(0.5, 0.06, "Triangles: no reuse beyond axis range",
                       ha="center", va="center", fontsize=8,
                       color=COLORS[METHODS.index("no_reuse")], transform=legend_ax.transAxes)
    fig.supxlabel("Sample size $N$")
    fig.supylabel({"mean": "Mean estimate (nats)",
                  "variance": "Trial variance (nats$^2$)",
                  "relative_bias": r"$(\mathrm{Exact\ SQ}-\mathrm{mean})/\mathrm{Exact\ SQ}$"}[kind])
    title = {"mean": "mean", "variance": "variance", "relative_bias": "relative bias"}[kind]
    fig.suptitle(f"SQ {title} across sample sizes  |  $d={d:g}$, "
                 rf"$\sigma^2={noise:g}$, {trials:,} trials", fontsize=13)
    return fig


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 9, "axes.labelsize": 10,
                         "pdf.fonttype": 42})
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for key, results in load_groups().items():
        d, noise, trials = key
        for kind in ("mean", "variance", "relative_bias"):
            for full_no_reuse in (False, True):
                fig = make_figure(kind, key, results, full_no_reuse=full_no_reuse)
                stem = f"sq_{kind}_vs_N_d={d:g}_noise={noise:g}_trials={trials}"
                output_dir = PLOT_DIR / "full_no_reuse" if full_no_reuse else PLOT_DIR
                output_dir.mkdir(parents=True, exist_ok=True)
                for suffix in ("pdf", "png"):
                    path = output_dir / f"{stem}.{suffix}"
                    fig.savefig(path, dpi=400, bbox_inches="tight")
                    print(f"Saved {path}")
                plt.close(fig)


if __name__ == "__main__":
    main()
