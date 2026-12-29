"""Plot fixed-sensor EIG(alpha=0) minus another alpha by contaminant location."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "buildings" / "fixed_sensor_eig"
PLOT_DIR = ROOT / "plots" / "building" / "sleeping_bo" / "fixed_sensor_eig" / "differences"
BUILDINGS = (0, 2, 3, 8, 10, 12, 13, 15, 23)


def load_surface(building, alpha, samples, noise, grid_num, seed):
    path = DATA_DIR / (
        f"building={building}_alpha={alpha:g}_noise={noise}"
        f"_samples={samples}_grid_num={grid_num}_seed={seed}.npz"
    )
    with np.load(path) as data:
        return (data["eig_fixed_theta"].copy(), data["valid"].copy(),
                data["design"].copy())


def plot_building(building, samples, noise, grid_num, seed, subtract_alpha):
    eig_0, valid_0, design_0 = load_surface(
        building, 0.0, samples, noise, grid_num, seed
    )
    eig_other, valid_other, design_other = load_surface(
        building, subtract_alpha, samples, noise, grid_num, seed
    )
    valid = valid_0 & valid_other
    difference = eig_0 - eig_other
    limit = float(np.max(np.abs(difference[valid])))
    if limit == 0:
        limit = 1.0
    coords = np.linspace(0, 1, grid_num)
    x, y = np.meshgrid(coords, coords)

    fig, ax = plt.subplots(figsize=(5.3, 4.9))
    fig.subplots_adjust(left=0.12, right=0.80, bottom=0.18, top=0.95)
    levels = np.linspace(-limit, limit, 41)
    contour = ax.contourf(
        x, y, np.where(valid, difference, np.nan), levels=levels,
        cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
        corner_mask=False,
    )
    ax.scatter(*design_0, marker="o", s=72, facecolors="none",
               edgecolors="#00A6B2", linewidths=1.8,
               clip_on=False, zorder=5)
    ax.scatter(*design_other, marker="x", s=66, color="#D55E00",
               linewidths=1.8, clip_on=False, zorder=6)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal",
           xlabel=r"$x$", ylabel=r"$y$")
    ax.set_xticks((0, 0.5, 1))
    ax.set_yticks((0, 0.5, 1))
    ax.tick_params(direction="in", top=True, right=True, labelsize=8)
    fig.canvas.draw()
    bounds = ax.get_position()
    cax = fig.add_axes((bounds.x1 + 0.022, bounds.y0, 0.025, bounds.height))
    bar = fig.colorbar(contour, cax=cax,
                       ticks=np.linspace(-limit, limit, 5), format="%.1f")
    bar.set_label(
        rf"$\widehat{{\mathrm{{EIG}}}}_{{\alpha=0}}-"
        rf"\widehat{{\mathrm{{EIG}}}}_{{\alpha={subtract_alpha:g}}}$",
        rotation=90, fontsize=9, labelpad=6,
    )
    bar.ax.tick_params(labelsize=8)
    handles = [
        Line2D([], [], color="#00A6B2", marker="o", markerfacecolor="none",
               markeredgewidth=1.8, linestyle="None", markersize=7,
               label=r"$\alpha=0$ sensor"),
        Line2D([], [], color="#D55E00", marker="x", markeredgewidth=1.8,
               linestyle="None", markersize=7,
               label=rf"$\alpha={subtract_alpha:g}$ sensor"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               fontsize=8, bbox_to_anchor=(0.46, 0.025))
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"building={building}_eig_alpha0_minus_alpha{subtract_alpha:g}_N={samples}"
    for extension in ("pdf", "png"):
        path = PLOT_DIR / f"{stem}.{extension}"
        fig.savefig(path, dpi=350, bbox_inches="tight", pad_inches=0.08)
        print(f"Saved {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buildings", nargs="+", type=int, default=BUILDINGS)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--noise", type=float, default=0.0001)
    parser.add_argument("--grid-num", type=int, default=101)
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--subtract-alpha", type=float, default=0.9)
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 9, "pdf.fonttype": 42,
    })
    for building in args.buildings:
        plot_building(building, args.samples, args.noise, args.grid_num,
                      args.seed, args.subtract_alpha)


if __name__ == "__main__":
    main()
