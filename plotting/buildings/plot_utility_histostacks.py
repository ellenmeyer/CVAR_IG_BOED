"""Paper figures: two utility histogram stacks above three SQ utility grids."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "plotting"))
from histo_plotter import histo_plotter

BUILDINGS = (0, 2, 3, 8, 10, 12, 13, 15, 23)
LABELS = (r"Best $\alpha=0$", r"Best $\alpha=0.5$",
          r"Best $\alpha=0.9$", r"Worst $\alpha=0$")
COLORS = ("#d62728", "#ffb000", "#00a6c8", "#cc79a7")
MARKERS = ("o", "D", "^", "s")


def read_data(building, noise, samples, grid, seed):
    surface_path = (ROOT / "data" / "buildings" /
                    f"building={building}sym=False,False,False_noise={noise}"
                    f"_samples={samples}_grid_num={grid}.npz")
    utility_path = (ROOT / "data" / "buildings" / "utils" /
                    f"selected_utils_building={building}_noise={noise}"
                    f"_samples={samples}_grid_num={grid}_seed={seed}.npz")
    with np.load(surface_path) as data:
        sq, alphas = data["sq"].copy(), data["alphas"].copy()
    with np.load(utility_path) as data:
        utility = data["util"].copy()
        locations = data["locations"].copy()
        indices = data["indices"].copy()
    if sq.shape[:2] != (grid, grid) or utility.shape != (4, samples):
        raise ValueError(f"Unexpected data dimensions for building {building}")
    for row, (i, j) in enumerate(indices):
        expected = np.array((j, i)) / (grid - 1)
        if not np.allclose(locations[row], expected):
            raise ValueError(f"Utility locations do not match the grid for building {building}")
    if not np.isfinite(utility).all():
        raise ValueError(f"Non-finite utility for building {building}")
    rect_path = ROOT / "buildings(1)" / f"buildings_{building} (1).txt"
    with rect_path.open() as handle:
        rectangles = np.array([list(map(float, line.split()))
                               for line in handle.readlines()[1:]]).reshape(-1, 4)
    return sq, alphas, utility, locations, rectangles


def draw_grid(ax, field, rectangles, locations, alpha):
    grid = field.shape[0]
    coords = np.linspace(0, 1, grid)
    x, y = np.meshgrid(coords, coords)
    blocked = np.zeros(field.shape, dtype=bool)
    for x1, y1, x2, y2 in rectangles:
        blocked |= (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
    valid = field[~blocked]
    levels = np.linspace(valid.min(), valid.max(), 35)
    # Draw the complete surface, then cover buildings with one white patch.
    # Masked contours leave a second white edge beside the patch outline.
    contour = ax.contourf(x, y, np.clip(field, levels[0], levels[-1]),
                          levels=levels, cmap="viridis", corner_mask=False)
    for x1, y1, x2, y2 in rectangles:
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1,
                               facecolor="white", edgecolor="black", linewidth=0.7,
                               zorder=5))
    for (px, py), color, marker in zip(locations, COLORS, MARKERS):
        ax.scatter(px, py, marker=marker, s=95, facecolor=color,
                   edgecolor="black", linewidth=0.9, zorder=9)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="x", ylabel="y",
           title=rf"Utility grid, $\alpha={alpha:g}$")
    ax.set_aspect("equal")
    ax.tick_params(labelsize=9)
    return contour


def plot_building(building, noise=1e-4, samples=10000, grid=101, seed=6):
    sq, alphas, utility, locations, rectangles = read_data(
        building, noise, samples, grid, seed)
    alpha_indices = []
    for alpha in (0.0, 0.5, 0.9):
        matching = np.flatnonzero(np.isclose(alphas, alpha))
        if len(matching) != 1:
            raise ValueError(f"Missing alpha {alpha} for building {building}")
        alpha_indices.append(int(matching[0]))

    plt.rcParams["pdf.fonttype"] = 42
    fig = plt.figure(figsize=(16, 14), layout="constrained")
    outer = GridSpec(3, 1, figure=fig, height_ratios=(0.20, 2.0, 1.12), hspace=0.08)
    header = fig.add_subplot(outer[0])
    header.set_axis_off()
    top = outer[1].subgridspec(4, 2, hspace=0.025, wspace=0.08)
    bottom = outer[2].subgridspec(1, 3, wspace=0.10)

    pooled = utility.ravel()
    binsize = (pooled.max() - pooled.min()) / 72
    # histo_plotter anchors its bins at the tail cutoff and can shift its
    # first/last edge by one bin. Leave two full bins beyond both extrema.
    xleft = pooled.min() - 2 * binsize
    xright = pooled.max() + 2 * binsize
    edges = np.arange(xleft, xright + binsize, binsize)
    max_density = max(np.histogram(row, bins=edges, density=True)[0].max()
                      for row in utility)
    legend_handles = None
    for column, alpha in enumerate((0.5, 0.9)):
        shared = None
        for row in range(4):
            ax = fig.add_subplot(top[row, column], sharex=shared)
            if shared is None:
                shared = ax
            ordered = np.sort(utility[row])
            count = max(1, min(len(ordered), round((1 - alpha) * len(ordered))))
            sq_value = ordered[:count].mean()
            lines, _ = histo_plotter(ax, utility[row], alpha, locations[row],
                                     sq_value, xleft, xright,
                                     max_density * 1.85, binsize, stack=True)
            blue_bars, orange_bars = ax.containers[-2:]
            histogram_bars = [*blue_bars.patches, *orange_bars.patches]
            first_edge = min(bar.get_x() for bar in histogram_bars)
            last_edge = max(bar.get_x() + bar.get_width()
                            for bar in histogram_bars)
            if (utility[row].min() < first_edge - 1e-10 or
                    utility[row].max() > last_edge + 1e-10):
                raise ValueError(f"Histogram omits utility data for building {building}")
            blue_end = max((bar.get_x() + bar.get_width()
                            for bar in blue_bars.patches if bar.get_height() > 0),
                           default=-np.inf)
            orange_start = min((bar.get_x() for bar in orange_bars.patches
                                if bar.get_height() > 0), default=np.inf)
            if blue_end > orange_start + 1e-10:
                raise ValueError(f"Histogram colors overlap for building {building}")
            # Keep the histogram drawing in histo_plotter; replace its fixed
            # x=4.3 row label with the matching location marker and label.
            ax.texts[-1].remove()
            ax.scatter(0.72, 0.56, marker=MARKERS[row], s=78,
                       facecolor=COLORS[row], edgecolor="black", linewidth=0.8,
                       transform=ax.transAxes, zorder=10)
            ax.text(0.76, 0.56, LABELS[row] +
                    f"  ({locations[row, 0]:.2f}, {locations[row, 1]:.2f})",
                    transform=ax.transAxes, va="center", fontsize=9.5)
            if legend_handles is None:
                legend_handles = lines
            if row == 0:
                ax.set_title(rf"$\alpha={alpha:g}$", fontsize=14)
            if row == 3:
                ax.set_xlabel(r"$u(y,\xi)$")
            else:
                ax.tick_params(labelbottom=False)
    fig.supylabel("Density", y=0.64, fontsize=12)
    header.text(0.5, 0.92, f"Building {building}: utility distributions and grid optima",
                ha="center", va="top", fontsize=17)
    header.legend(handles=legend_handles, loc="lower center", ncol=3,
                  frameon=True, fontsize=11, bbox_to_anchor=(0.5, 0.0))

    fields = [sq[:, :, index] for index in alpha_indices]
    axes = [fig.add_subplot(bottom[0, i]) for i in range(3)]
    for ax, field, alpha in zip(axes, fields, (0.0, 0.5, 0.9)):
        contour = draw_grid(ax, field, rectangles, locations, alpha)
        colorbar = fig.colorbar(contour, ax=ax, location="right", fraction=0.046,
                                pad=0.025)
        colorbar.ax.tick_params(labelsize=8)

    save_dir = ROOT / "plots" / "buildings" / "histostacks"
    save_dir.mkdir(parents=True, exist_ok=True)
    stem = (f"building_{building}_utility_histostacks_noise_{noise}"
            f"_samples_{samples}_seed_{seed}")
    paths = []
    for extension in ("pdf", "png"):
        path = save_dir / f"{stem}.{extension}"
        fig.savefig(path, dpi=300)
        paths.append(path)
    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buildings", type=int, nargs="+", default=BUILDINGS)
    parser.add_argument("--noise", type=float, default=1e-4)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--grid", type=int, default=101)
    parser.add_argument("--seed", type=int, default=6)
    args = parser.parse_args()
    for building in args.buildings:
        for path in plot_building(building, args.noise, args.samples,
                                  args.grid, args.seed):
            print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
