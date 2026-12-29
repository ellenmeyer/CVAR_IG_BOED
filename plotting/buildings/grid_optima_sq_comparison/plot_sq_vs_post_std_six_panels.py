"""Six-panel SQ and posterior-standard-deviation grids for selected buildings.

The saved ``post_var`` grids contain superquantiles of *negative* posterior
standard deviation. Negating them gives CVaR of posterior standard deviation,
whose best design is the grid minimum.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from plotting.buildings.plotBObuildings import load_rectangles
from plotting.buildings.sleeping_paper_building0_grid_bo import canonical_location
from plotting.buildings.sleeping_plot_bo import flags_for_building
from scripts.buildings.sleeping_symmetry_bo import symmetry_group


BUILDINGS = (0, 2, 3, 8, 10, 12, 13, 15, 23)
ALPHAS = (0.0, 0.25, 0.75)
NOISE = 0.0001
SAMPLES = 10000
GRID = 101
DATA_DIR = ROOT / "data" / "buildings"
OUT_DIR = ROOT / "plots" / "buildings" / "grid_optima_sq_comparison"
RED = "#C9252D"


def grid_path(building, posterior):
    flags = flags_for_building(building)
    prefix = "post_var_building" if posterior else "building"
    return DATA_DIR / (
        f"{prefix}={building}sym={flags[0]},{flags[1]},{flags[2]}"
        f"_noise={NOISE}_samples={SAMPLES}_grid_num={GRID}.npz"
    )


def load_fields(building, posterior, allowed):
    path = grid_path(building, posterior)
    with np.load(path) as data:
        values = np.asarray(data["sq"], dtype=float)
        saved_alphas = np.asarray(data["alphas"], dtype=float)
        if float(data["noise"]) != NOISE or int(data["samples"]) != SAMPLES:
            raise ValueError(f"Unexpected noise or sample count in {path}")
    if values.shape != (GRID, GRID, len(saved_alphas)):
        raise ValueError(f"Unexpected grid shape in {path}: {values.shape}")

    fields = []
    for alpha in ALPHAS:
        matches = np.flatnonzero(np.isclose(saved_alphas, alpha, atol=1e-12))
        if len(matches) != 1:
            raise ValueError(f"Missing alpha={alpha:g} in {path}")
        field = -values[:, :, matches[0]] if posterior else values[:, :, matches[0]]
        valid = allowed & np.isfinite(field)
        if not np.any(valid):
            raise ValueError(f"No valid grid points for alpha={alpha:g} in {path}")
        fields.append(np.ma.array(field, mask=~valid))
    return fields


def plot_building(building):
    coords = np.linspace(0.0, 1.0, GRID)
    x, y = np.meshgrid(coords, coords)
    rectangles = load_rectangles(building)
    allowed = np.ones((GRID, GRID), dtype=bool)
    for x0, y0, x1, y1 in rectangles:
        allowed &= ~((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))

    columns = (load_fields(building, False, allowed),
               load_fields(building, True, allowed))
    flags = flags_for_building(building)
    group = symmetry_group(*flags)
    fig = plt.figure(figsize=(9.5, 11.8))
    grid = fig.add_gridspec(
        3, 4, width_ratios=(1, 0.035, 1, 0.035),
        left=0.085, right=0.945, bottom=0.095, top=0.95,
        wspace=0.20, hspace=0.09)
    axes = np.array([[fig.add_subplot(grid[row, col * 2])
                      for col in range(2)] for row in range(3)])
    color_axes = np.array([[fig.add_subplot(grid[row, col * 2 + 1])
                            for col in range(2)] for row in range(3)])
    axes[0, 0].set_title(r"$U_{\alpha}$ (maximize)", fontsize=12, pad=8)
    axes[0, 1].set_title(
        r"$\mathrm{CVaR}(\mathrm{std}_p)_{\alpha}$ (minimize)",
        fontsize=12, pad=8)

    for row, alpha in enumerate(ALPHAS):
        for col in range(2):
            ax = axes[row, col]
            field = columns[col][row]
            low, high = float(field.min()), float(field.max())
            if np.isclose(low, high):
                high = low + 1e-12
            # Match plotting/buildings/one_building.py: mask the building
            # nodes and let contourf draw their white footprints directly.
            contour = ax.contourf(
                x, y, field.filled(np.nan), levels=np.linspace(low, high, 41),
                cmap="viridis", corner_mask=False, zorder=0)
            colorbar = fig.colorbar(
                contour, cax=color_axes[row, col],
                ticks=np.linspace(low, high, 3), format="%.3g")
            colorbar.ax.tick_params(labelsize=7, length=2, pad=1)
            colorbar.set_label(
                (rf"$U_{{{alpha:g}}}$ (nats)" if col == 0 else
                 rf"$\mathrm{{CVaR}}(\mathrm{{std}}_p)_{{{alpha:g}}}$"),
                rotation=90, fontsize=8, labelpad=2)

            candidate = field.filled(np.inf if col else -np.inf)
            iy, ix = np.unravel_index(
                np.argmin(candidate) if col else np.argmax(candidate),
                candidate.shape)
            raw_point = np.array((x[iy, ix], y[iy, ix]), dtype=float)
            point = canonical_location(raw_point, group, flags)
            grid_ix, grid_iy = np.rint(point * (GRID - 1)).astype(int)
            if field.mask[grid_iy, grid_ix] or not np.isclose(
                    field[grid_iy, grid_ix], field[iy, ix],
                    atol=1e-10, rtol=0):
                raise ValueError(f"Symmetry moved the optimum off its grid orbit: "
                                 f"building={building}, alpha={alpha:g}")
            ax.scatter(*point, marker="x", s=116, color="white",
                       linewidths=4.2, zorder=4, clip_on=False)
            ax.scatter(*point, marker="x", s=85, color=RED,
                       linewidths=2.4, zorder=5, clip_on=False)
            ax.text(0.035, 0.965, rf"$\alpha={alpha:g}$",
                    transform=ax.transAxes, ha="left", va="top", fontsize=10,
                    bbox={"facecolor": "white", "edgecolor": "none",
                          "alpha": 0.86, "pad": 2.5}, zorder=6)
            ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
            ax.set_xticks((0, 0.5, 1))
            ax.set_yticks((0, 0.5, 1))
            ax.tick_params(direction="in", top=True, right=True,
                           labelsize=8, labelbottom=row == 2, labelleft=col == 0)
            direction = "minimum" if col else "maximum"
            print(f"Building {building}, alpha={alpha:g}, {direction} "
                  f"{float(field[iy, ix]):.6g} at {tuple(point)}")

    fig.text(0.5, 0.052, r"$\xi_1$",
             ha="center", fontsize=10)
    fig.text(0.026, 0.5, r"$\xi_2$",
             va="center", rotation=90, fontsize=10)
    fig.legend(handles=[Line2D([], [], marker="x", linestyle="None", color=RED,
                               markeredgewidth=2.4, markersize=9,
                               label="Optimal design")],
               loc="lower center", bbox_to_anchor=(0.5, 0.005),
               frameon=False, fontsize=9)
    fig.canvas.draw()
    for row in range(3):
        for col in range(2):
            bounds = axes[row, col].get_position()
            color_axes[row, col].set_position(
                (bounds.x1 + 0.004, bounds.y0, 0.012, bounds.height))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"building={building}_sq_vs_post_std_six_panels"
    for extension in ("pdf", "png"):
        path = OUT_DIR / f"{stem}.{extension}"
        fig.savefig(path, dpi=350, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 9, "axes.labelsize": 10,
                         "pdf.fonttype": 42})
    for building in BUILDINGS:
        plot_building(building)


if __name__ == "__main__":
    main()
