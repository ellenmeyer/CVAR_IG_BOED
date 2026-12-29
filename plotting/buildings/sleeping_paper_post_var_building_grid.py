"""Paper-style posterior variance grid figures for all saved buildings."""

import argparse
from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from plotting.buildings.plotBObuildings import load_rectangles
from plotting.buildings.sleeping_plot_bo import flags_for_building


ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9)
DATA_DIR = ROOT / "data" / "buildings"
PLOT_DIR = ROOT / "plots" / "building" / "sleeping_bo" / "paper_plots"
NOISE = 0.0001
SAMPLES = 10000
GRID = 101


def saved_buildings():
    return tuple(building for building in range(30) if building not in (6, 7)
                 if data_path(building).exists())


def data_path(building):
    flags = flags_for_building(building)
    return DATA_DIR / (
        f"post_var_building={building}sym={flags[0]},{flags[1]},{flags[2]}"
        f"_noise={NOISE}_samples={SAMPLES}_grid_num={GRID}.npz"
    )


def load_grid(building):
    with np.load(data_path(building)) as data:
        sq = data["sq"].copy()
        saved_alphas = data["alphas"].copy()
        if int(data["samples"]) != SAMPLES or float(data["noise"]) != NOISE:
            raise ValueError(f"Unexpected sample count or noise for building {building}")
    if sq.shape != (GRID, GRID, len(saved_alphas)):
        raise ValueError(f"Unexpected grid shape for building {building}: {sq.shape}")
    coords = np.linspace(0, 1, GRID)
    x, y = np.meshgrid(coords, coords)
    allowed = np.ones((GRID, GRID), dtype=bool)
    for x_min, y_min, x_max, y_max in load_rectangles(building):
        allowed &= ~((x >= x_min) & (x <= x_max) &
                     (y >= y_min) & (y <= y_max))
    return sq, saved_alphas, x, y, allowed


def panel_data(sq, saved_alphas, x, y, allowed, alpha):
    matches = np.flatnonzero(np.isclose(saved_alphas, alpha))
    if len(matches) != 1:
        raise ValueError(f"Missing alpha={alpha:g} in saved grid")
    field = sq[:, :, matches[0]]
    valid = allowed & np.isfinite(field)
    if not np.any(valid):
        raise ValueError(f"No valid grid points for alpha={alpha:g}")
    masked = np.where(valid, field, np.nan)
    lower, upper = float(np.nanmin(masked)), float(np.nanmax(masked))
    if lower == upper:
        lower -= 1e-12
        upper += 1e-12
    grid_y, grid_x = np.unravel_index(
        np.argmax(np.where(valid, field, -np.inf)), field.shape
    )
    point = (float(x[grid_y, grid_x]), float(y[grid_y, grid_x]))
    return masked, lower, upper, point, float(field[grid_y, grid_x])


def plot_building(building):
    sq, saved_alphas, x, y, allowed = load_grid(building)
    fig = plt.figure(figsize=(9.8, 5.3))
    grid = fig.add_gridspec(2, 6,
                            width_ratios=(1, 0.07, 1, 0.07, 1, 0.07),
                            left=0.07, right=0.98, bottom=0.12, top=0.94,
                            wspace=0.48, hspace=0.23)
    panels = [fig.add_subplot(grid[row, col])
              for row, col in ((0, 0), (0, 2), (0, 4), (1, 0), (1, 2))]
    color_axes = [fig.add_subplot(grid[row, col])
                  for row, col in ((0, 1), (0, 3), (0, 5), (1, 1), (1, 3))]
    for panel_index, (ax, cax, alpha) in enumerate(
            zip(panels, color_axes, ALPHAS)):
        field, lower, upper, point, value = panel_data(
            sq, saved_alphas, x, y, allowed, alpha
        )
        contour = ax.contourf(x, y, field,
                              levels=np.linspace(lower, upper, 41),
                              cmap="viridis", corner_mask=False)
        colorbar = fig.colorbar(contour, cax=cax,
                                ticks=np.linspace(lower, upper, 3), format="%.2f")
        colorbar.set_label(r"$\widehat{U}^{\mathrm{PV}}_{\alpha}(\xi)$",
                           rotation=90, fontsize=8, labelpad=2)
        colorbar.ax.tick_params(labelsize=6)
        ax.scatter(*point, marker="x", s=75, color="#D55E00",
                   linewidths=1.9, zorder=5, clip_on=False)
        ax.set_title(rf"$\alpha={alpha:g}$", fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xticks((0, 0.5, 1))
        ax.set_yticks((0, 0.5, 1))
        ax.tick_params(direction="in", top=True, right=True, labelsize=7,
                       labelleft=panel_index in (0, 3))
        print(f"building={building} alpha={alpha:g} max={value:.6f} at {point}")
    legend_ax = fig.add_subplot(grid[1, 4:])
    legend_ax.axis("off")
    legend_ax.legend(
        handles=[Line2D([], [], color="#D55E00", marker="x", markersize=8,
                        markeredgewidth=1.9, linestyle="None",
                        label="Maximum grid placement")],
        loc="upper center", frameon=False, fontsize=8
    )
    fig.supxlabel(r"$\xi_1$", y=0.035)
    fig.supylabel(r"$\xi_2$", x=0.025)
    fig.canvas.draw()
    for ax, cax in zip(panels, color_axes):
        bounds = ax.get_position()
        cax.set_position((bounds.x1 + 0.008, bounds.y0,
                          0.012, bounds.height))

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = PLOT_DIR / f"sleeping_paper_post_var_building{building}_grid.{extension}"
        fig.savefig(path, dpi=400, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buildings", type=int, nargs="+",
                        default=saved_buildings())
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 9, "pdf.fonttype": 42,
    })
    for building in args.buildings:
        plot_building(building)


if __name__ == "__main__":
    main()
