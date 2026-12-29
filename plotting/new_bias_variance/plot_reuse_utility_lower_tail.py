"""Plot moments of the lowest ceil(N(1-alpha)) saved utility samples.

The stable no-reuse data use sign/log-magnitude moments, so samples beyond
float64 remain included. Natural-scale and full-range figures are saved.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.bias_variance.reuse_utility_comparison_stable import log_moments


DATA = ROOT / "data" / "new_bias_variance" / "reuse_utility_comparison"
OUT = ROOT / "plots" / "new_bias_variance" / "reuse_utility_comparison" / "lower_tail"
METHODS = ("utils", "utils_some_reuse", "utils_no_reuse_RATIO",
           "utils_analytical")
LABELS = ("Full reuse", "Some reuse", "No reuse ratio", "Analytical KL")
COLORS = ("#0072B2", "#009E73", "#D55E00", "#CC79A7")
MARKERS = ("o", "^", "s", "D")
ALPHA_INDEX = np.arange(100, dtype=int)
ALPHAS = ALPHA_INDEX / 100
LN10 = np.log(10)
LOG_MAX_FLOAT = np.log(np.finfo(float).max)


def load_data():
    records = {}
    for path in sorted(DATA.glob("reuse_utilities_stable_*.npz")):
        with np.load(path) as z:
            N, noise = int(z["N"]), float(z["var_noise"])
            if (N, noise) in records:
                raise ValueError(f"Duplicate N={N}, noise={noise:g}")
            if int(z["trials"]) != 1:
                raise ValueError("This plot expects one utility set per case")
            if tuple(z["methods"].tolist()) != METHODS:
                raise ValueError(f"Unexpected method order in {path}")
            records[N, noise] = {
                "values": [np.asarray(z[name]).reshape(-1).copy() for name in METHODS],
                "sign": z["utils_no_reuse_RATIO_sign"].reshape(-1).copy(),
                "logabs": z["utils_no_reuse_RATIO_logabs"].reshape(-1).copy(),
                "d": float(z["d"]),
            }
    if not records:
        raise FileNotFoundError(f"No stable utility data in {DATA}")
    return records


def float_from_log(sign, logabs):
    if sign == 0:
        return 0.0
    if not np.isfinite(logabs) or logabs > LOG_MAX_FLOAT:
        return np.nan
    return sign * np.exp(logabs)


def summarize(records):
    sizes = np.array(sorted({N for N, _ in records}), dtype=int)
    noises = np.array(sorted({noise for _, noise in records}, reverse=True))
    shape = (len(noises), len(sizes), len(ALPHAS), len(METHODS))
    A = np.empty((len(sizes), len(ALPHAS)), dtype=int)
    means = np.full(shape, np.nan)
    variances = np.full(shape, np.nan)
    mean_signs = np.zeros(shape, dtype=np.int8)
    mean_logabs = np.full(shape, -np.inf)
    variance_log = np.full(shape, -np.inf)
    d_values = set()

    for ni, noise in enumerate(noises):
        for si, N in enumerate(sizes):
            record = records[N, noise]
            d_values.add(record["d"])
            counts = (N * (100 - ALPHA_INDEX) + 99) // 100
            A[si] = counts

            for mi, values in enumerate(record["values"]):
                if mi == 2:
                    signs = record["sign"]
                    logs = record["logabs"]
                    if signs.size != N or logs.size != N:
                        raise ValueError(f"Unexpected no-reuse length for N={N}")
                    secondary = np.where(signs < 0, -logs, logs)
                    order = np.lexsort((secondary, signs))
                    sorted_signs, sorted_logs = signs[order], logs[order]
                    for ai, count in enumerate(counts):
                        sign, logmean, logvar = log_moments(
                            sorted_signs[:count], sorted_logs[:count])
                        mean_signs[ni, si, ai, mi] = sign
                        mean_logabs[ni, si, ai, mi] = logmean
                        variance_log[ni, si, ai, mi] = logvar
                        means[ni, si, ai, mi] = float_from_log(sign, logmean)
                        variances[ni, si, ai, mi] = float_from_log(1, logvar)
                else:
                    if values.size != N or not np.isfinite(values).all():
                        raise ValueError(f"Unexpected {METHODS[mi]} values for N={N}")
                    sorted_values = np.sort(values)
                    for ai, count in enumerate(counts):
                        sample = sorted_values[:count]
                        mean = sample.mean()
                        variance = sample.var(ddof=0)
                        means[ni, si, ai, mi] = mean
                        variances[ni, si, ai, mi] = variance
                        mean_signs[ni, si, ai, mi] = np.sign(mean)
                        with np.errstate(divide="ignore"):
                            mean_logabs[ni, si, ai, mi] = np.log(abs(mean))
                            variance_log[ni, si, ai, mi] = np.log(variance)

    if len(d_values) != 1:
        raise ValueError("Design values differ among saved utility files")
    return {"sizes": sizes, "noises": noises, "d": d_values.pop(), "A": A,
            "means": means, "variances": variances,
            "mean_signs": mean_signs, "mean_logabs": mean_logabs,
            "variance_log": variance_log}


def plot_values(summary, stat, full_range):
    sizes, noises = summary["sizes"], summary["noises"]
    fig, axes = plt.subplots(len(sizes), len(noises), squeeze=False,
                             sharex=True, figsize=(11.8, 3.0 * len(sizes) + 1.0))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.92, bottom=0.11,
                        wspace=0.20, hspace=0.34)
    for si, N in enumerate(sizes):
        for ni, noise in enumerate(noises):
            ax = axes[si, ni]
            for mi, (label, color, marker) in enumerate(zip(LABELS, COLORS, MARKERS)):
                if full_range:
                    if stat == "mean":
                        signs = summary["mean_signs"][ni, si, :, mi]
                        logs = summary["mean_logabs"][ni, si, :, mi]
                        values = signs * np.logaddexp(0, logs) / LN10
                    else:
                        logs = summary["variance_log"][ni, si, :, mi]
                        if stat == "variance_scaled":
                            logs = logs - np.log1p(-ALPHAS)
                        values = logs / LN10
                else:
                    if stat == "mean":
                        values = summary["means"][ni, si, :, mi]
                    else:
                        values = summary["variances"][ni, si, :, mi]
                        if stat == "variance_scaled":
                            values = values / (1 - ALPHAS)
                ax.plot(ALPHAS, values, color=color, marker=marker,
                        markevery=10, markersize=3.6, linewidth=1.6,
                        label=label, zorder=3)

            if full_range:
                ax.set_yscale("symlog", linthresh=1)
                ax.yaxis.set_major_formatter(
                    FuncFormatter(lambda value, _position: f"{value:g}"))
            else:
                reference = (summary["means"] if stat == "mean"
                             else summary["variances"])[ni, si, :, (0, 1, 3)]
                if stat == "variance_scaled":
                    reference = reference / (1 - ALPHAS)
                low, high = np.nanmin(reference), np.nanmax(reference)
                if stat == "mean":
                    pad = 0.12 * max(high - low, 0.1)
                    ax.set_ylim(low - pad, high + pad)
                else:
                    ax.set_yscale("log")
                    ax.set_ylim(low / 1.5, high * 1.5)
            ax.set_title(rf"$N={N:,}$, $\sigma^2={noise:g}$")
            ax.set_xlim(0, 0.99)
            ax.grid(True, which="major", color="0.86", linewidth=0.6)
            ax.tick_params(direction="in", top=True, right=True, labelsize=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.008),
               ncol=4, frameon=False, fontsize=10)
    fig.supxlabel(r"$\alpha$", y=0.065)
    if stat == "mean":
        ylabel = (r"$\operatorname{sign}(\bar u_A)\log_{10}(1+|\bar u_A|)$"
                  if full_range else "Mean of lowest $A$ utilities (nats)")
        name = "mean"
    elif stat == "variance":
        ylabel = (r"$\log_{10}(\operatorname{Var}(u_{1:A}))$"
                  if full_range else "Variance of lowest $A$ utilities (nats$^2$)")
        name = "variance"
    else:
        ylabel = (r"$\log_{10}(\operatorname{Var}(u_{1:A})/(1-\alpha))$"
                  if full_range else r"Variance of lowest $A$ utilities / $(1-\alpha)$")
        name = r"variance / $(1-\alpha)$"
    fig.supylabel(ylabel, x=0.012)
    scale = "full range" if full_range else "central scale"
    fig.suptitle(rf"Lowest-$A$ utility {name} vs. $\alpha$ ({scale}), "
                 rf"$A=\lceil N(1-\alpha)\rceil$", y=0.985, fontsize=13)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"lower_tail_{stat}_{'full' if full_range else 'central'}_d={summary['d']:g}"
    for suffix in ("pdf", "png"):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, dpi=400, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 10, "axes.labelsize": 11,
                         "pdf.fonttype": 42})
    summary = summarize(load_data())
    output = DATA / "lower_tail"
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"lower_tail_summary_d={summary['d']:g}.npz"
    np.savez_compressed(path, alphas=ALPHAS, methods=np.array(METHODS),
                        sample_sizes=summary["sizes"], noises=summary["noises"],
                        d=summary["d"], A=summary["A"],
                        means=summary["means"], variances=summary["variances"],
                        mean_signs=summary["mean_signs"],
                        mean_logabs=summary["mean_logabs"],
                        variance_log=summary["variance_log"])
    print(f"Saved {path}")
    for stat in ("mean", "variance", "variance_scaled"):
        for full_range in (False, True):
            plot_values(summary, stat, full_range)


if __name__ == "__main__":
    main()
