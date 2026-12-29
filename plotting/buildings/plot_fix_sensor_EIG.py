"""Plot fixed-sensor EIG_fixed_theta grids for five alphas."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "buildings" / "fixed_sensor_eig"
PLOT_DIR = ROOT / "plots" / "building" / "sleeping_bo" / "fixed_sensor_eig"
BUILDINGS = (0, 2, 3, 8, 10, 12, 13, 15, 23)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9)


def plot_building(building, noise, samples, grid_num, seed, allow_partial=False):
    paths = {
        alpha: DATA_DIR / (
            f"building={building}_alpha={alpha:g}_noise={noise}"
            f"_samples={samples}_grid_num={grid_num}_seed={seed}.npz"
        ) for alpha in ALPHAS
    }
    ready = tuple(alpha for alpha in ALPHAS if paths[alpha].exists())
    if not ready:
        raise FileNotFoundError(f"No N={samples} surfaces for building {building}")
    if not allow_partial and len(ready) != len(ALPHAS):
        raise FileNotFoundError(f"Building {building} has {len(ready)} of five surfaces")
    surfaces = {}
    for alpha in ready:
        with np.load(paths[alpha]) as data:
            surfaces[alpha] = (data["eig_fixed_theta"].copy(),
                               data["valid"].copy(), data["design"].copy())
    levels = np.linspace(0, 10, 41)
    partial = allow_partial and len(ready) < len(ALPHAS)
    if partial:
        fig, axes = plt.subplots(1, len(ready), squeeze=False,
                                 figsize=(3.9 * len(ready), 3.8),
                                 gridspec_kw={"left": 0.09, "right": 0.92,
                                              "bottom": 0.20, "top": 0.91,
                                              "wspace": 0.62})
    else:
        fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.2),
                                 gridspec_kw={"left": 0.075, "right": 0.94,
                                              "bottom": 0.09, "top": 0.94,
                                              "wspace": 0.48, "hspace": 0.22})
    coords = np.linspace(0, 1, grid_num)
    x, y = np.meshgrid(coords, coords)
    for index, (ax, alpha) in enumerate(zip(axes.flat, ready)):
        field, valid, design = surfaces[alpha]
        contour = ax.contourf(
            x, y, np.where(valid, field, np.nan),
            levels=levels, cmap="magma", extend="max",
            corner_mask=False,
        )
        ax.scatter(design[0], design[1], marker="o", s=60,
                   facecolors="none", edgecolors="#00C5D3",
                   linewidths=1.8, zorder=5, clip_on=False)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.set_title(rf"$\alpha={alpha:g}$", fontsize=10)
        ax.set_xticks((0, 0.5, 1))
        ax.set_yticks((0, 0.5, 1))
        ax.tick_params(direction="in", top=True, right=True, labelsize=8,
                       labelbottom=partial or index >= 3,
                       labelleft=index == 0 if partial else index % 3 == 0)
        if partial or index >= 3:
            ax.set_xlabel(r"$x$")
        if (partial and index == 0) or (not partial and index % 3 == 0):
            ax.set_ylabel(r"$y$")

    if not partial:
        axes[1, 2].axis("off")

    fig.canvas.draw()
    if partial:
        bounds = axes[0, len(ready) - 1].get_position()
        cax = fig.add_axes((bounds.x1 + 0.014, bounds.y0,
                            0.015, bounds.height))
    else:
        top = axes[0, 2].get_position()
        bottom = axes[1, 0].get_position()
        cax = fig.add_axes((top.x1 + 0.014, bottom.y0,
                            0.014, top.y1 - bottom.y0))
    bar = fig.colorbar(contour, cax=cax,
                       ticks=np.arange(0, 11, 2), format="%.0f")
    bar.set_label(r"$\widehat{\mathrm{EIG}}(\theta;d^*_{\alpha})$",
                  rotation=90, fontsize=8, labelpad=3)
    bar.ax.tick_params(labelsize=7)
    handle = Line2D([], [], marker="o", markersize=7, color="#00C5D3",
                    markerfacecolor="none", markeredgewidth=1.8,
                    linestyle="None", label="Grid-optimal sensor")
    if partial:
        fig.legend(handles=[handle], loc="lower center", frameon=False,
                   fontsize=9, bbox_to_anchor=(0.5, 0.025))
    else:
        axes[1, 2].legend(handles=[handle], loc="center", frameon=False,
                          fontsize=9)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    extensions = ("png",) if partial else ("pdf", "png")
    for extension in extensions:
        suffix = "_progress" if partial else ""
        path = PLOT_DIR / (
            f"building={building}_fixed_sensor_eig_N={samples}{suffix}.{extension}"
        )
        fig.savefig(path, dpi=350, bbox_inches="tight", pad_inches=0.08)
        print(f"Saved {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buildings", nargs="+", type=int, default=BUILDINGS)
    parser.add_argument("--noise", type=float, default=0.0001)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--grid-num", type=int, default=101)
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 9, "pdf.fonttype": 42,
    })
    for building in args.buildings:
        plot_building(building, args.noise, args.samples, args.grid_num,
                      args.seed, args.allow_partial)


if __name__ == "__main__":
    main()
