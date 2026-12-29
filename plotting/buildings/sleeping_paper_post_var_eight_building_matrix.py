"""Paper matrix of posterior variance grids for eight buildings."""

from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from plotting.buildings.sleeping_paper_post_var_building_grid import (
    ALPHAS, PLOT_DIR, load_grid, panel_data,
)


BUILDINGS = (2, 3, 8, 10, 12, 13, 15, 23)
OUTPUT_STEM = "sleeping_paper_post_var_eight_buildings_grid_matrix"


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
        sq, saved_alphas, x, y, allowed = load_grid(building)
        for col, alpha in enumerate(ALPHAS):
            ax = axes[row, col]
            field, lower, upper, point, value = panel_data(
                sq, saved_alphas, x, y, allowed, alpha
            )
            contour = ax.contourf(
                x, y, field, levels=np.linspace(lower, upper, 41),
                cmap="viridis", corner_mask=False,
            )
            ax.scatter(*point, marker="x", s=38, color="#D55E00",
                       linewidths=1.35, zorder=5, clip_on=False)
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
            print(f"building={building} alpha={alpha:g} max={value:.6f} at {point}")

    fig.canvas.draw()
    for ax, contour, lower, upper in colorbars:
        bounds = ax.get_position()
        cax = fig.add_axes((bounds.x1 + 0.004, bounds.y0,
                            0.009, bounds.height))
        cbar = fig.colorbar(contour, cax=cax,
                            ticks=np.linspace(lower, upper, 3), format="%.2f")
        cbar.ax.tick_params(labelsize=6, length=2, pad=1)
        cbar.set_label(r"$\widehat{U}^{\mathrm{PV}}_{\alpha}(\xi)$",
                       rotation=90, fontsize=7, labelpad=2)

    for row, building in enumerate(BUILDINGS):
        bounds = axes[row, 0].get_position()
        fig.text(0.014, (bounds.y0 + bounds.y1) / 2,
                 f"Building {row+1}", ha="center", va="center",
                 rotation=90, fontsize=10)

    fig.legend(
        handles=[Line2D([], [], color="#D55E00", marker="x", markersize=7,
                        markeredgewidth=1.4, linestyle="None",
                        label="Maximum grid placement")],
        loc="lower center", frameon=False, fontsize=9,
        bbox_to_anchor=(0.5, 0.018)
    )
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = PLOT_DIR / f"{OUTPUT_STEM}.{extension}"
        fig.savefig(path, dpi=300)
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
