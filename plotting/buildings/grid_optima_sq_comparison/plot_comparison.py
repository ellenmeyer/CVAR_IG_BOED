"""Maps and value tables for the nine grid-optimum building comparisons."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from plotting.buildings.plotBObuildings import load_rectangles


BUILDINGS = (0, 2, 3, 8, 10, 12, 13, 15, 23)
DATA = ROOT / "data" / "buildings" / "grid_optima_sq_comparison"
OUT = ROOT / "plots" / "buildings" / "grid_optima_sq_comparison"
COLORS = ("#0072B2", "#E69F00", "#CC79A7")
ROW_NAMES = (r"SQ $\alpha=0$", r"SQ $\alpha=.25$", r"SQ $\alpha=.75$",
             r"PV $\alpha=0$", r"PV $\alpha=.25$", r"PV $\alpha=.75$")


def read(building):
    with np.load(DATA / f"building={building}_noise=0.0001_samples=10000.npz") as z:
        return z["canonical_points"], z["evaluated_sq"], z["flags"]


def sq_background(building, flags):
    path = ROOT / "data" / "buildings" / (
        f"building={building}sym={bool(flags[0])},{bool(flags[1])},{bool(flags[2])}"
        "_noise=0.0001_samples=10000_grid_num=101.npz")
    with np.load(path) as z:
        index = int(np.flatnonzero(np.isclose(z["alphas"], .25))[0])
        surface = z["sq"][:, :, index]
    coordinates = np.linspace(0, 1, 101)
    x, y = np.meshgrid(coordinates, coordinates)
    valid = np.isfinite(surface)
    for x0, y0, x1, y1 in load_rectangles(building):
        valid &= ~((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
    low, high = np.min(surface[valid]), np.max(surface[valid])
    scaled = (surface - low) / max(high - low, 1e-12)
    return x, y, np.ma.array(scaled, mask=~valid)


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        path = OUT / f"{stem}.{suffix}"
        if path.exists():
            raise FileExistsError(path)
        fig.savefig(path, bbox_inches="tight", dpi=400)
        print(f"Saved {path}")
    plt.close(fig)


def plot_maps():
    fig, axes = plt.subplots(3, 3, figsize=(9.0, 8.6),
                             sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, building in zip(axes.flat, BUILDINGS):
        points, _, flags = read(building)
        x, y, surface = sq_background(building, flags)
        ax.contourf(x, y, surface, levels=np.linspace(0, 1, 21),
                    cmap="Greys", alpha=.42, corner_mask=False, zorder=0)
        for x0, y0, x1, y1 in load_rectangles(building):
            ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0,
                                   facecolor="0.82", edgecolor="0.32",
                                   linewidth=0.6, zorder=1))
        if flags[0]:
            ax.axvline(0.5, color="0.72", linestyle=":", linewidth=0.8)
        if flags[1]:
            ax.axhline(0.5, color="0.72", linestyle=":", linewidth=0.8)
        if flags[2]:
            ax.plot([0, 1], [0, 1], color="0.72", linestyle=":", linewidth=0.8)
        for i, (x, y) in enumerate(points):
            ax.scatter(x, y, s=75 if i < 3 else 87,
                       marker="o" if i < 3 else "^",
                       facecolor=COLORS[i % 3] if i < 3 else "white",
                       edgecolor="black" if i < 3 else COLORS[i % 3],
                       linewidth=1.1 if i < 3 else 1.8, zorder=3+i)
        ax.set_title(f"Building {building}", fontsize=10)
        ax.set(xlim=(-0.025, 1.025), ylim=(-0.025, 1.025), aspect="equal")
        ax.set_xticks((0, .5, 1))
        ax.set_yticks((0, .5, 1))
        ax.tick_params(direction="in", top=True, right=True)
    fig.supxlabel("Sensor $x$ coordinate")
    fig.supylabel("Sensor $y$ coordinate")
    handles = [Line2D([], [], marker="o", color="none", markerfacecolor="0.4",
                      markeredgecolor="black", label="SQ grid maximum"),
               Line2D([], [], marker="^", color="none", markerfacecolor="white",
                      markeredgecolor="0.4", label="Posterior variance grid maximum")]
    handles += [Line2D([], [], marker="s", color="none", markerfacecolor=c,
                       markeredgecolor="none", label=rf"Selection $\alpha={a:g}$")
                for c, a in zip(COLORS, (0, .25, .75))]
    fig.legend(handles=handles, loc="upper center", ncol=5,
               bbox_to_anchor=(.5, 1.045), frameon=False, fontsize=8)
    fig.text(.5, -.005, r"Background: $\alpha=0.25$ SQ grid, scaled within each building",
             ha="center", fontsize=8)
    save(fig, "six_grid_optima_on_sq_grid")


def plot_values():
    matrix = np.stack([read(b)[1] for b in BUILDINGS], axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.7),
                             constrained_layout=True)
    for j, ax in enumerate(axes):
        values = matrix[:, :, j]
        # Color expresses performance relative to the six choices for each building.
        scaled = (values - values.min(axis=0)) / np.maximum(
            values.max(axis=0) - values.min(axis=0), 1e-12)
        ax.imshow(scaled, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
        for row in range(6):
            for col in range(len(BUILDINGS)):
                ax.text(col, row, f"{values[row, col]:.3f}",
                        ha="center", va="center", fontsize=8,
                        color="white" if scaled[row, col] > .55 else "black",
                        weight="bold" if row == np.argmax(values[:, col]) else "normal")
        ax.set_xticks(range(len(BUILDINGS)), BUILDINGS)
        ax.set_yticks(range(6), ROW_NAMES)
        ax.set_xlabel("Building")
        ax.set_title(rf"Evaluated SQ, $\alpha={(.25, .75)[j]:g}$ (nats)")
        ax.axhline(2.5, color="white", linewidth=1.3)
        ax.tick_params(length=0)
    save(fig, "evaluated_superquantile_tables")


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 9, "axes.labelsize": 10,
                         "pdf.fonttype": 42})
    plot_maps()
    if not (OUT / "evaluated_superquantile_tables.pdf").exists():
        plot_values()


if __name__ == "__main__":
    main()
