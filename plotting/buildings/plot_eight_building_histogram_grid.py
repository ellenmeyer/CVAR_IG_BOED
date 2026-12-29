"""Combine eight building histogram stacks and utility grids in one figure."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from plot_utility_histostacks import (COLORS, LABELS, MARKERS, ROOT,
                                      draw_grid, histo_plotter, read_data)


BUILDINGS = (2, 3, 8, 10, 12, 13, 15, 23)
SAVE_DIR = ROOT / "plots" / "buildings" / "composites"
SHORT_LABELS = ("best 0", "best 0.5", "best 0.9", "worst 0")


def draw_figure(buildings=BUILDINGS, noise=1e-4, samples=10000,
                grid=101, seed=6):
    if len(buildings) != 8 or len(set(buildings)) != 8:
        raise ValueError("Provide eight distinct buildings")
    plt.rcParams["pdf.fonttype"] = 42
    fig = plt.figure(figsize=(24, 37), layout="constrained")
    outer = GridSpec(8, 5, figure=fig, width_ratios=(1.6, 1.6, 1, 1, 1),
                     hspace=0.12, wspace=0.08)
    histogram_legend = None

    for building_row, building in enumerate(buildings):
        sq, alphas, utility, locations, rectangles = read_data(
            building, noise, samples, grid, seed)
        pooled = utility.ravel()
        binsize = (pooled.max() - pooled.min()) / 60
        xleft, xright = pooled.min() - 2 * binsize, pooled.max() + 2 * binsize
        edges = np.arange(xleft, xright + binsize, binsize)
        ytop = 1.85 * max(np.histogram(values, bins=edges, density=True)[0].max()
                          for values in utility)

        for column, alpha in enumerate((0.5, 0.9)):
            mini = outer[building_row, column].subgridspec(4, 1, hspace=0.015)
            shared = None
            for location_row in range(4):
                ax = fig.add_subplot(mini[location_row, 0], sharex=shared)
                if shared is None:
                    shared = ax
                ordered = np.sort(utility[location_row])
                count = max(1, min(samples, round((1 - alpha) * samples)))
                sq_value = ordered[:count].mean()
                lines, _ = histo_plotter(
                    ax, utility[location_row], alpha, locations[location_row],
                    sq_value, xleft, xright, ytop, binsize, stack=True,
                )
                if histogram_legend is None:
                    histogram_legend = lines
                # histo_plotter draws the distribution. Replace its fixed
                # location text with a compact colored row key.
                ax.texts[-1].remove()
                ax.scatter(0.73, 0.55, marker=MARKERS[location_row], s=40,
                           facecolor=COLORS[location_row], edgecolor="black",
                           linewidth=0.6, transform=ax.transAxes, zorder=10)
                ax.text(0.78, 0.55, SHORT_LABELS[location_row],
                        transform=ax.transAxes, va="center", fontsize=7)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=2))
                ax.tick_params(labelsize=6, length=2, pad=1)
                if location_row == 0 and building_row == 0:
                    ax.set_title(rf"Histogram $\alpha={alpha:g}$", fontsize=11, pad=8)
                if location_row == 0 and column == 0:
                    ax.text(0.01, 1.16, f"Building {building}",
                            transform=ax.transAxes, fontsize=10,
                            fontweight="bold", va="bottom")
                if location_row == 3:
                    ax.set_xlabel(r"$u(y,\xi)$", fontsize=8)
                else:
                    ax.tick_params(labelbottom=False)

        for offset, alpha in enumerate((0.0, 0.5, 0.9)):
            match = np.flatnonzero(np.isclose(alphas, alpha))
            if len(match) != 1:
                raise ValueError(f"Missing alpha={alpha} for building {building}")
            ax = fig.add_subplot(outer[building_row, offset + 2])
            contour = draw_grid(ax, sq[:, :, match[0]], rectangles,
                                locations, alpha)
            if building_row == 0:
                ax.set_title(rf"Utility grid $\alpha={alpha:g}$", fontsize=11, pad=8)
            else:
                ax.set_title("")
            if building_row != 7:
                ax.set_xlabel("")
                ax.tick_params(labelbottom=False)
            if offset != 0:
                ax.set_ylabel("")
                ax.tick_params(labelleft=False)
            ax.tick_params(labelsize=6, length=2, pad=1)
            colorbar = fig.colorbar(contour, ax=ax, fraction=0.042,
                                    pad=0.018, format="%.2f")
            colorbar.locator = MaxNLocator(nbins=3)
            colorbar.update_ticks()
            colorbar.ax.tick_params(labelsize=5.5, length=2, pad=1)

    handles = list(histogram_legend)
    handles += [Line2D([], [], marker=marker, linestyle="None", markersize=6,
                       markerfacecolor=color, markeredgecolor="black",
                       label=label)
                for marker, color, label in zip(MARKERS, COLORS, LABELS)]
    fig.suptitle("Utility distributions and grid comparisons for eight buildings",
                 fontsize=17)
    fig.legend(handles=handles, loc="outside lower center", ncol=7,
               frameon=False, fontsize=8)
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    stem = "eight_buildings_histograms_and_grids_" + "-".join(map(str, buildings))
    paths = []
    for suffix in ("pdf", "png"):
        path = SAVE_DIR / f"{stem}.{suffix}"
        fig.savefig(path, dpi=170)
        paths.append(path)
    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buildings", nargs=8, type=int, default=BUILDINGS)
    parser.add_argument("--noise", type=float, default=1e-4)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--grid", type=int, default=101)
    parser.add_argument("--seed", type=int, default=6)
    args = parser.parse_args()
    for path in draw_figure(args.buildings, args.noise, args.samples,
                            args.grid, args.seed):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
