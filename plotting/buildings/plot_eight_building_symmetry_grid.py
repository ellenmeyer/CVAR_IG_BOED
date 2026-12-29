"""Combine the eight building symmetry surfaces into one 8-by-5 figure."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

from plotBObuildings import ROOT, load_bo, load_rectangles, load_surface
from plot_symmetry_utility_panels import most_symmetric_flags


BUILDINGS = (2, 3, 8, 10, 12, 13, 15, 23)
SAVE_DIR = ROOT / "plots" / "buildings" / "composites"


def draw_figure(buildings=BUILDINGS, noise=1e-4, samples=10000,
                grid=101, seed=2457):
    if len(buildings) != 8 or len(set(buildings)) != 8:
        raise ValueError("Provide eight distinct buildings")
    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(8, 5, figsize=(19, 29), layout="constrained")
    reference_alphas = None

    for row, building in enumerate(buildings):
        flags, _ = most_symmetric_flags(building, noise, samples, grid)
        sq, alphas, x, y = load_surface(building, noise, samples, grid, *flags)
        if sq.shape != (grid, grid, 5):
            raise ValueError(f"Expected five 101-by-101 fields for building {building}")
        if reference_alphas is None:
            reference_alphas = alphas
        elif not np.allclose(alphas, reference_alphas):
            raise ValueError(f"Alpha values differ for building {building}")

        rectangles = load_rectangles(building)
        blocked = np.zeros((grid, grid), dtype=bool)
        for x1, y1, x2, y2 in rectangles:
            blocked |= (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
        symmetry_label = "".join("T" if flag else "F" for flag in flags)

        for col, alpha in enumerate(alphas):
            ax = axes[row, col]
            field = sq[:, :, col]
            valid = field[~blocked]
            if not np.isfinite(valid).all() or valid.min() >= valid.max():
                raise ValueError(f"Invalid field for building {building}, alpha={alpha:g}")
            levels = np.linspace(valid.min(), valid.max(), 32)
            contour = ax.contourf(x, y, np.clip(field, levels[0], levels[-1]),
                                  levels=levels, cmap="viridis", corner_mask=False)
            for x1, y1, x2, y2 in rectangles:
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1,
                                       facecolor="white", edgecolor="black",
                                       linewidth=0.5, zorder=4))
            best = load_bo(building, float(alpha), noise, samples, seed)["best_d"].ravel()
            if best.size != 2 or not np.isfinite(best).all():
                raise ValueError(f"Invalid BO point for building {building}, alpha={alpha:g}")
            ax.scatter(best[0], best[1], marker="*", s=95,
                       facecolor="magenta", edgecolor="black", linewidth=0.55,
                       zorder=8, clip_on=False)
            ax.set(xlim=(0, 1), ylim=(0, 1))
            ax.set_aspect("equal")
            ax.tick_params(labelsize=6, length=2, pad=1)
            if row == 0:
                ax.set_title(rf"$\alpha={alpha:g}$", fontsize=11, pad=7)
            if row == 7:
                ax.set_xlabel("\xi_1", fontsize=8)
            else:
                ax.tick_params(labelbottom=False)
            if col == 0:
                ax.set_ylabel("\xi_2", fontsize=8)
                ax.text(0.02, 0.98, f"Building {row+1}  |  sym {symmetry_label}",
                        transform=ax.transAxes, ha="left", va="top", fontsize=7.5,
                        zorder=10,
                        bbox=dict(facecolor="white", edgecolor="none",
                                  alpha=0.82, pad=1.5))
            else:
                ax.tick_params(labelleft=False)

            colorbar = fig.colorbar(contour, ax=ax, fraction=0.043, pad=0.016,
                                    format="%.2f")
            colorbar.locator = MaxNLocator(nbins=3)
            colorbar.update_ticks()
            colorbar.ax.tick_params(labelsize=5.5, length=2, pad=1)

    fig.suptitle(r"Building superquantile utility $\widehat{U}_\alpha(\design)$ at all saved risk levels",
                 fontsize=17)
    star = Line2D([], [], marker="*", linestyle="None", markersize=12,
                  markerfacecolor="magenta", markeredgecolor="black",
                  label="Best location from Bayesian optimization")
    fig.legend(handles=[star], loc="outside lower center", frameon=False, fontsize=10)
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    stem = "eight_buildings_symmetry_8x5_" + "-".join(map(str, buildings))
    paths = []
    for suffix in ("pdf", "png"):
        path = SAVE_DIR / f"{stem}.{suffix}"
        fig.savefig(path, dpi=200)
        paths.append(path)
    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buildings", nargs=8, type=int, default=BUILDINGS)
    parser.add_argument("--noise", type=float, default=1e-4)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--grid", type=int, default=101)
    parser.add_argument("--seed", type=int, default=2457)
    args = parser.parse_args()
    for path in draw_figure(args.buildings, args.noise, args.samples,
                            args.grid, args.seed):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
