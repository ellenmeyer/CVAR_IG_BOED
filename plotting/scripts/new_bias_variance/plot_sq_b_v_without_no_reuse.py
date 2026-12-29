"""Replot the paper SQ study without the no-reuse estimator.

The output folder is named ``no_reuse`` as requested. The figures include
full reuse, some reuse, and analytical KL, plus the exact SQ or
zero-bias reference where applicable.
"""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from plotting.scripts.new_bias_variance import plot_sq_b_v_reuse_alpha_N as versus_N
from plotting.scripts.new_bias_variance import plot_sq_b_v_reuse_N_alpha as versus_alpha


OUT = ROOT / "plots" / "new_bias" / "variance" / "no_reuse"
KINDS = ("mean", "variance", "relative_bias")
ANALYTICAL_LABEL = r"Analytical $u^{\mathrm{post}}$ samples"
Y_LABELS = {
    "mean": r"Mean of $\hat{U}_\alpha$ (nats)",
    "variance": r"Variance of $\hat{U}_\alpha$ (nats$^2$)",
    "relative_bias": r"$\mathbb{E}[(\hat{U}_\alpha-U_\alpha)/U_\alpha]$",
}


def full_reuse_values(kind, means, variances, alphas, key):
    d, noise, _ = key
    index = versus_N.METHODS.index("reuse")
    if kind == "mean":
        return means[..., index]
    if kind == "variance":
        return variances[..., index]
    exact = np.array([versus_N.analyticalSQ(alpha, d, 2.0, noise)
                      for alpha in alphas])
    return (exact - means[..., index]) / exact


def show_full_reuse_at_zero(fig, module, kind, key, results):
    """Restore the alpha-zero reuse values hidden by the paper plotters."""
    index = module.METHODS.index("reuse")
    if module is versus_N:
        sizes = np.array(sorted(results))
        means = np.stack([results[N][0] for N in sizes])[:, 0, :]
        variances = np.stack([results[N][1] for N in sizes])[:, 0, :]
        values = full_reuse_values(kind, means, variances,
                                   (module.ALPHAS[0],), key)
        fig.axes[0].plot(sizes, values, color=module.COLORS[index],
                         marker=module.MARKERS[index], markersize=5,
                         linewidth=1.8, zorder=3)
        return

    for ax, N in zip(fig.axes, sorted(results)):
        alphas, means, variances = results[N]
        values = full_reuse_values(kind, means, variances, alphas, key)
        line = next((line for line in ax.lines
                     if line.get_label() == module.LABELS[index]), None)
        if line is None:
            raise ValueError(f"Missing full-reuse line at N={N}")
        line.set_ydata(values)


def share_panel_limits(fig, kind):
    """Match x ranges; give mean panels equal y spans with local centers."""
    panels = fig.axes[:5]
    if len(panels) != 5:
        raise ValueError(f"Expected five data panels, found {len(panels)}")
    x_min = min(ax.get_xlim()[0] for ax in panels)
    x_max = max(ax.get_xlim()[1] for ax in panels)
    if kind == "mean":
        original_limits = [ax.get_ylim() for ax in panels]
        span = max(high - low for low, high in original_limits)
        ticks = MaxNLocator(nbins=5).tick_values(0, span)
        tick_step = float(ticks[1] - ticks[0])
        for ax, (low, high) in zip(panels, original_limits):
            center = (low + high) / 2
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(center - span / 2, center + span / 2)
            ax.yaxis.set_major_locator(MultipleLocator(tick_step))
        return
    y_min = min(ax.get_ylim()[0] for ax in panels)
    y_max = max(ax.get_ylim()[1] for ax in panels)
    for ax in panels:
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)


def reverse_relative_bias(fig):
    """Convert the paper plotters' exact-minus-mean sign convention."""
    for ax in fig.axes[:5]:
        low, high = ax.get_ylim()
        for line in ax.lines:
            if line.get_color() == "black":
                line.set_zorder(10)
            else:
                line.set_ydata(-np.asarray(line.get_ydata(), dtype=float))
        ax.set_ylim(-high, -low)


def remove_titles_and_label_panels(fig, module, kind, results):
    """Identify each panel without figure or axes titles."""
    for artist in fig.texts:
        if artist.get_text().startswith("SQ "):
            artist.set_visible(False)
            artist.set_in_layout(False)
    labels = (tuple(rf"$\alpha={alpha:g}$" for alpha in module.ALPHAS)
              if module is versus_N else
              tuple(rf"$N={N:,}$" for N in sorted(results)))
    for ax, label in zip(fig.axes[:5], labels):
        ax.set_title("")
        if module is versus_N:
            x, y, vertical = 0.97, (0.96 if kind == "variance" else 0.04), (
                "top" if kind == "variance" else "bottom")
        else:
            x, y, vertical = (0.03, 0.04, "bottom") if kind == "relative_bias" else (0.97, 0.96, "top")
        ax.text(x, y, label, transform=ax.transAxes, ha="right" if x > 0.5 else "left",
                va=vertical, fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none",
                      "alpha": 0.85, "pad": 2}, zorder=20)
    if module is versus_N:
        fig.supxlabel(r"Number of samples $N=M$")
    else:
        fig.subplots_adjust(top=0.96, hspace=0.17)


def save(fig, stem):
    for extension in ("pdf", "png"):
        path = OUT / f"{stem}.{extension}"
        fig.savefig(path, dpi=400, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", nargs="+", choices=KINDS, default=KINDS)
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 9, "axes.labelsize": 10,
                         "pdf.fonttype": 42})
    OUT.mkdir(parents=True, exist_ok=True)
    for module in (versus_N, versus_alpha):
        analytical_index = module.METHODS.index("analytical_kl")
        module.LABELS = (module.LABELS[:analytical_index]
                         + (ANALYTICAL_LABEL,)
                         + module.LABELS[analytical_index + 1:])
        module.PLOT_ORDER = tuple(
            index for index, method in enumerate(module.METHODS)
            if method not in ("no_reuse", "reuse2"))
        for key, results in module.load_groups().items():
            d, noise, trials = key
            for kind in args.kind:
                fig = module.make_figure(kind, key, results)
                show_full_reuse_at_zero(fig, module, kind, key, results)
                if kind == "relative_bias":
                    reverse_relative_bias(fig)
                share_panel_limits(fig, kind)
                fig.supylabel(Y_LABELS[kind],
                              x=-0.02 if module is versus_N else 0.02)
                remove_titles_and_label_panels(fig, module, kind, results)
                axis_name = "N" if module is versus_N else "alpha_by_N"
                save(fig, f"sq_{kind}_vs_{axis_name}_d={d:g}"
                          f"_noise={noise:g}_trials={trials}")


if __name__ == "__main__":
    main()
