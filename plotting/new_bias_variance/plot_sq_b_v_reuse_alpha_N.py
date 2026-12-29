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


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analyticals import analyticalSQ


DATA_DIR = ROOT / "data" / "new_bias_variance"
PLOT_DIR = ROOT / "plots" / "new_bias_variance"
ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9)
METHODS = ("reuse", "no_reuse", "some_reuse", "analytical_kl")
LABELS = ("Full reuse", "No reuse", "Some reuse", "Analytical KL estimator")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
MARKERS = ("o", "s", "^", "D")
PLOT_ORDER = (0, 2, 1, 3)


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
            if methods != METHODS:
                raise ValueError(f"Unexpected method order in {path}")
            if means.shape != (len(sizes), len(saved_alphas), len(METHODS)):
                raise ValueError(f"Unexpected result shape in {path}")
            if variances.shape != means.shape or counts.shape != means.shape:
                raise ValueError(f"Mean, variance, and count shapes differ in {path}")
            if not np.all(counts == trials):
                raise ValueError(f"Incomplete trials in {path}")
            selected = []
            for alpha in ALPHAS:
                match = np.flatnonzero(np.isclose(saved_alphas, alpha, atol=1e-12))
                if len(match) != 1:
                    raise ValueError(f"Missing alpha={alpha:g} in {path}")
                selected.append(int(match[0]))
            if not np.isfinite(means[:, :, (0, 2, 3)]).all() or not np.isfinite(variances[:, :, (0, 2, 3)]).all():
                raise ValueError(f"Non-finite result outside no reuse in {path}")
            if np.any(np.isfinite(means[:, :, 1]) != np.isfinite(variances[:, :, 1])):
                raise ValueError(f"No-reuse mean and variance validity differ in {path}")
            key = d, noise, trials
            for row, N in enumerate(sizes):
                N = int(N)
                if N in groups[key]:
                    raise ValueError(f"Duplicate N={N} for d={d}, noise={noise}, trials={trials}")
                groups[key][N] = (means[row, selected], variances[row, selected])
    return groups


def format_N(value, _position):
    return f"{int(value):,}"


def make_figure(kind, key, results):
    d, noise, trials = key
    sizes = np.array(sorted(results), dtype=int)
    means = np.stack([results[N][0] for N in sizes])
    variances = np.stack([results[N][1] for N in sizes])
    if kind == "variance" and np.any(variances <= 0):
        raise ValueError("Variance must be positive for the log scale")

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8),
                             sharey=(kind in ("variance", "relative_bias")),
                             layout="constrained")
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
        elif kind == "relative_bias":
            ax.axhline(0, color="black", linestyle=":",
                       linewidth=1.5, zorder=2)
        for method_index in PLOT_ORDER:
            color, marker = COLORS[method_index], MARKERS[method_index]
            if kind == "mean":
                values = means[:, alpha_index, method_index]
            elif kind == "variance":
                values = variances[:, alpha_index, method_index]
            else:
                values = (baseline - means[:, alpha_index, method_index]) / baseline
            ax.plot(sizes, values, color=color, marker=marker,
                    markersize=5, linewidth=1.8, zorder=3)
        ax.set_title(rf"$\alpha={alpha:g}$")
        ax.set_xscale("log")
        if kind == "variance":
            ax.set_yscale("log")
        ax.xaxis.set_major_locator(FixedLocator(sizes))
        ax.xaxis.set_major_formatter(FuncFormatter(format_N))
        ax.set_xlim(sizes[0] / 1.17, sizes[-1] * 1.17)
        ax.grid(True, which="major", color="0.85", linewidth=0.6)
        ax.tick_params(direction="in", top=True, right=True, labelsize=8)
        if alpha_index < 3:
            ax.tick_params(labelbottom=False)

    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    handles = [Line2D([], [], color=COLORS[i], marker=MARKERS[i], linewidth=1.8,
                      markersize=5, label=LABELS[i]) for i in PLOT_ORDER]
    if kind == "mean":
        handles.append(Line2D([], [], color="black", linestyle=":",
                              linewidth=2, label="Exact SQ"))
    elif kind == "relative_bias":
        handles.append(Line2D([], [], color="black", linestyle=":",
                              linewidth=1.5, label="Zero bias"))
    legend_ax.legend(handles=handles, loc="center", frameon=False, fontsize=10)
    if not np.isfinite(means[:, :, 1]).all():
        legend_ax.text(0.5, 0.10, "No reuse undefined at this noise level",
                       ha="center", va="center", fontsize=9,
                       color=COLORS[1], transform=legend_ax.transAxes)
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
            fig = make_figure(kind, key, results)
            stem = f"sq_{kind}_vs_N_d={d:g}_noise={noise:g}_trials={trials}"
            for suffix in ("pdf", "png"):
                path = PLOT_DIR / f"{stem}.{suffix}"
                fig.savefig(path, dpi=400, bbox_inches="tight")
                print(f"Saved {path}")
            plt.close(fig)


if __name__ == "__main__":
    main()
