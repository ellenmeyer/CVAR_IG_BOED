"""Paper matrix of saved one-sensor utility grids and BO optima for eight buildings."""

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
from plotting.buildings.sleeping_paper_building0_grid_bo import (
    ALPHAS, PLOT_DIR, canonical_location, load_bo,
)
from plotting.buildings.sleeping_plot_bo import flags_for_building
from scripts.buildings.sleeping_symmetry_bo import symmetry_group


BUILDINGS = (2, 3, 8, 10, 12, 13, 15, 23)
OUTPUT_STEM = "sleeping_paper_eight_buildings_grid_vs_bo_matrix"


def main():
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 9, "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(len(BUILDINGS), len(ALPHAS),
                             figsize=(14.8, 19.8),
                             gridspec_kw={"left": 0.075, "right": 0.955,
                                          "bottom": 0.065, "top": 0.955,
                                          "wspace": 0.45, "hspace": 0.07})
    colorbars = []
    for row, building in enumerate(BUILDINGS):
        flags = flags_for_building(building)
        group = symmetry_group(*flags)
        sq, saved_alphas, x, y = load_surface(
            building, Xsm=flags[0], Ysm=flags[1], Dsm=flags[2]
        )
        allowed = np.ones(x.shape, dtype=bool)
        for x_min, y_min, x_max, y_max in load_rectangles(building):
            allowed &= ~((x >= x_min) & (x <= x_max) &
                         (y >= y_min) & (y <= y_max))

        for col, alpha in enumerate(ALPHAS):
            ax = axes[row, col]
            matches = np.flatnonzero(np.isclose(saved_alphas, alpha))
            if len(matches) != 1:
                raise ValueError(f"Missing alpha={alpha:g} for building {building}")
            field = sq[:, :, matches[0]]
            lower = float(np.min(field[allowed]))
            upper = float(np.max(field[allowed]))
            contour = ax.contourf(
                x, y, np.where(allowed, field, np.nan),
                levels=np.linspace(lower, upper, 41), cmap="viridis",
                corner_mask=False,
            )
            grid_y, grid_x = np.unravel_index(
                np.argmax(np.where(allowed, field, -np.inf)), field.shape
            )
            grid_point = canonical_location(
                (x[grid_y, grid_x], y[grid_y, grid_x]), group, flags
            )
            bo_point, _ = load_bo(building, alpha, flags)
            bo_point = canonical_location(bo_point, group, flags)
            ax.scatter(*grid_point, marker="x", s=38, color="#D55E00",
                       linewidths=1.35, zorder=5, clip_on=False)
            ax.scatter(*bo_point, marker="o", s=53, facecolors="none",
                       edgecolors="#0072B2", linewidths=1.4,
                       zorder=6, clip_on=False)
            ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
            ax.set_xticks((0, 0.5, 1))
            ax.set_yticks((0, 0.5, 1))
            ax.tick_params(direction="in", top=True, right=True,
                           labelsize=7, labelbottom=row == len(BUILDINGS) - 1,
                           labelleft=col == 0)
            if row == 0:
                ax.set_title(rf"$\alpha={alpha:g}$", fontsize=11, pad=7)
            if col == 0:
                ax.set_ylabel(r"$\xi_2$", labelpad=3)
            if row == len(BUILDINGS) - 1:
                ax.set_xlabel(r"$\xi_1$", labelpad=3)
            colorbars.append((ax, contour, lower, upper))

    # Place each colorbar after equal-aspect axes have reached their final size.
    fig.canvas.draw()
    for ax, contour, lower, upper in colorbars:
        bounds = ax.get_position()
        cax = fig.add_axes((bounds.x1 + 0.004, bounds.y0,
                            0.009, bounds.height))
        cbar = fig.colorbar(contour, cax=cax,
                            ticks=np.linspace(lower, upper, 3), format="%.2f")
        cbar.ax.tick_params(labelsize=6, length=2, pad=1)
        cbar.set_label(r"$\widehat{U}_{\alpha}(\xi)$", rotation=90,
                       fontsize=7, labelpad=2)

    for row, building in enumerate(BUILDINGS):
        bounds = axes[row, 0].get_position()
        fig.text(0.014, (bounds.y0 + bounds.y1) / 2,
                 f"Building {row+1}", ha="center", va="center",
                 rotation=90, fontsize=10)

    handles = [
        Line2D([], [], color="#0072B2", marker="o", markersize=7,
               markerfacecolor="none", markeredgewidth=1.4,
               linestyle="None", label="Best BO placement"),
        Line2D([], [], color="#D55E00", marker="x", markersize=7,
               markeredgewidth=1.4, linestyle="None",
               label="Best grid placement"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.018))
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = PLOT_DIR / f"{OUTPUT_STEM}.{extension}"
        fig.savefig(path, dpi=300)
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
