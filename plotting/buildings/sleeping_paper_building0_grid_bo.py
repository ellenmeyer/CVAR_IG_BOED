"""Paper figures comparing saved utility grids and one-sensor BO optima."""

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

from plotting.buildings.plotBObuildings import load_rectangles, load_surface
from plotting.buildings.sleeping_plot_bo import flags_for_building
from scripts.buildings.sleeping_symmetry_bo import canonical_points, symmetry_group


ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9)
BUILDINGS = (0, 2, 3, 8, 10, 12, 13, 15, 23)
BO_DIR = ROOT / "data" / "buildings" / "sleeping_bo" / "final"
PLOT_DIR = ROOT / "plots" / "building" / "sleeping_bo" / "paper_plots"


def canonical_location(point, group, flags):
    return canonical_points(np.asarray(point, dtype=float).reshape(1, 1, 2),
                            group, flags).reshape(2)


def load_bo(building, alpha, flags):
    path = BO_DIR / (
        f"building={building}_sensors=1_alpha={alpha:g}"
        f"_noise=0.0001_samples=10000_seed=6_sym={flags[0]},{flags[1]},{flags[2]}.npz"
    )
    with np.load(path) as result:
        return np.asarray(result["best_d"], dtype=float).reshape(2), float(result["best_sq"])


def plot_building(building):
    flags = flags_for_building(building)
    sq, saved_alphas, x, y = load_surface(
        building, Xsm=flags[0], Ysm=flags[1], Dsm=flags[2]
    )
    rectangles = load_rectangles(building)
    allowed = np.ones(x.shape, dtype=bool)
    for x_min, y_min, x_max, y_max in rectangles:
        allowed &= ~((x >= x_min) & (x <= x_max) &
                     (y >= y_min) & (y <= y_max))
    fields = []
    for alpha in ALPHAS:
        matches = np.flatnonzero(np.isclose(saved_alphas, alpha))
        if len(matches) != 1:
            raise ValueError(f"Missing alpha={alpha:g} in the saved grid")
        fields.append(sq[:, :, matches[0]])
    group = symmetry_group(*flags)

    fig = plt.figure(figsize=(9.8, 5.3))
    grid = fig.add_gridspec(2, 6,
                            width_ratios=(1, 0.07, 1, 0.07, 1, 0.07),
                            left=0.07, right=0.98, bottom=0.12, top=0.94,
                            wspace=0.48, hspace=0.23)
    panels = [fig.add_subplot(grid[row, col])
              for row, col in ((0, 0), (0, 2), (0, 4), (1, 0), (1, 2))]
    color_axes = [fig.add_subplot(grid[row, col])
                  for row, col in ((0, 1), (0, 3), (0, 5), (1, 1), (1, 3))]
    for panel_index, (ax, cax, alpha, field) in enumerate(
            zip(panels, color_axes, ALPHAS, fields)):
        lower, upper = float(np.min(field[allowed])), float(np.max(field[allowed]))
        levels = np.linspace(lower, upper, 41)
        # Match one_building.py: mask the building grid nodes and let
        # contourf show the footprint without an overlaid rectangle.
        contour = ax.contourf(x, y, np.where(allowed, field, np.nan),
                              levels=levels, cmap="viridis", corner_mask=False)
        colorbar = fig.colorbar(contour, cax=cax,
                                ticks=np.linspace(lower, upper, 3), format="%.2f")
        colorbar.set_label(r"$\widehat{U}_{\alpha}(\xi)$", rotation=90,
                           fontsize=8, labelpad=2)
        colorbar.ax.tick_params(labelsize=6)
        # Use the same representative for both points so symmetry does not
        # make nearly identical optima appear far apart on the full-domain map.
        grid_y, grid_x = np.unravel_index(np.argmax(np.where(allowed, field, -np.inf)),
                                          field.shape)
        grid_point = canonical_location((x[grid_y, grid_x], y[grid_y, grid_x]),
                                        group, flags)
        bo_point, bo_value = load_bo(building, alpha, flags)
        bo_point = canonical_location(bo_point, group, flags)
        grid_value = float(field[grid_y, grid_x])
        ax.scatter(grid_point[0], grid_point[1], marker="x", s=75,
                   color="#D55E00", linewidths=1.9, zorder=5,
                   clip_on=False)
        ax.scatter(bo_point[0], bo_point[1], marker="o", s=110,
                   facecolors="none", edgecolors="#0072B2",
                   linewidths=1.8, zorder=6, clip_on=False)
        ax.set_title(rf"$\alpha={alpha:g}$", fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xticks((0, 0.5, 1))
        ax.set_yticks((0, 0.5, 1))
        ax.tick_params(direction="in", top=True, right=True, labelsize=7,
                       labelleft=panel_index in (0, 3))
        print(f"building={building} alpha={alpha:g} grid={grid_value:.6f} at {grid_point} "
              f"BO={bo_value:.6f} at {bo_point}")
    legend_ax = fig.add_subplot(grid[1, 4:])
    legend_ax.axis("off")
    handles = [
        Line2D([], [], color="#0072B2", marker="o", markersize=8,
               markerfacecolor="none", markeredgewidth=1.8, linestyle="None",
               label="Best BO placement"),
        Line2D([], [], color="#D55E00", marker="x", markersize=8,
               markeredgewidth=1.9, linestyle="None",
               label="Best grid placement"),
    ]
    legend_ax.legend(handles=handles, loc="upper center", frameon=False,
                     fontsize=8, handletextpad=0.6)
    fig.supxlabel(r"$\xi_1$", y=0.035)
    fig.supylabel(r"$\xi_2$", x=0.025)
    fig.canvas.draw()
    for ax, cax in zip(panels, color_axes):
        bounds = ax.get_position()
        cax.set_position((bounds.x1 + 0.008, bounds.y0,
                          0.012, bounds.height))

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = PLOT_DIR / f"sleeping_paper_building{building}_grid_vs_bo.{extension}"
        fig.savefig(path, dpi=400, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buildings", type=int, nargs="+", default=BUILDINGS)
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 9, "pdf.fonttype": 42,
    })
    for building in args.buildings:
        plot_building(building)


if __name__ == "__main__":
    main()
