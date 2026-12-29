"""Create a paper-ready 3 by 3 grid of building BO results at alpha=0.5."""

import argparse

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from plotBObuildings import ROOT, draw_sq_bo, load_bo, load_surface, load_rectangles


def main():
    plt.rcParams["pdf.fonttype"] = 42
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buildings", nargs=9, type=int, required=True)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--noise", type=float, default=1e-4)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--grid", type=int, default=101)
    parser.add_argument("--seed", type=int, default=2457)
    args = parser.parse_args()
    if len(set(args.buildings)) != 9 or 0 not in args.buildings:
        parser.error("Provide nine distinct buildings, including building 0")

    fig, axes = plt.subplots(3, 3, figsize=(12, 12), constrained_layout=True)
    for ax, building in zip(axes.flat, args.buildings):
        sq, alphas, x, y = load_surface(building, args.noise, args.samples, args.grid)
        bo = load_bo(building, args.alpha, args.noise, args.samples, args.seed)
        contour, _ = draw_sq_bo(ax, building, args.alpha, sq, alphas, x, y, bo,
                                annotate=False, legend=False, trajectory=False)
        field = sq[:, :, np.flatnonzero(np.isclose(alphas, args.alpha))[0]].copy()
        for rect in load_rectangles(building):
            field[(x >= rect[0]) & (x <= rect[2]) &
                  (y >= rect[1]) & (y <= rect[3])] = np.nan
        max_idx = np.unravel_index(np.nanargmax(field), field.shape)
        ax.scatter(x[max_idx], y[max_idx], marker="X", s=75,
                   facecolor="cyan", edgecolor="black", linewidth=0.7, zorder=9)
        ax.set_title(f"Building {building}", fontsize=12)
        ax.tick_params(labelsize=8)
        ax.set_xlabel("x", fontsize=9)
        ax.set_ylabel("y", fontsize=9)
        cbar = fig.colorbar(contour, ax=ax, fraction=0.045, pad=0.02)
        cbar.locator = MaxNLocator(nbins=4)
        cbar.update_ticks()
        cbar.ax.tick_params(labelsize=7)

    legend = [
        Line2D([], [], marker="s", linestyle="None", color="black",
               markerfacecolor="white", markersize=7, label="Initial evaluations"),
        Line2D([], [], marker="o", linestyle="None", color="firebrick",
               markersize=7, label="BO evaluations (red)"),
        Line2D([], [], marker="*", linestyle="None", color="magenta",
               markeredgecolor="black", markersize=12, label="Best BO point"),
        Line2D([], [], marker="X", linestyle="None", color="cyan",
               markeredgecolor="black", markersize=8, label="Grid maximum"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.03), frameon=False)
    save_dir = ROOT / "plots" / "buildings" / "bo"
    save_dir.mkdir(parents=True, exist_ok=True)
    stem = f"paper_grid_alpha_{args.alpha}_buildings_" + "-".join(map(str, args.buildings))
    for suffix in ("png", "pdf"):
        path = save_dir / f"{stem}.{suffix}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
