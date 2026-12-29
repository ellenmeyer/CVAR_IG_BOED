"""Overlay building BO evaluations on the saved superquantile surface."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "buildings"
BO_DATA_DIR = DATA_DIR / "bo"
SAVE_DIR = ROOT / "plots" / "buildings" / "bo"


def load_surface(building, noise=1e-4, samples=10000, grid=101,
                 Xsm=False, Ysm=False, Dsm=False):
    path = DATA_DIR / (f"building={building}sym={Xsm},{Ysm},{Dsm}"
                       f"_noise={noise}_samples={samples}_grid_num={grid}.npz")
    with np.load(path) as data:
        sq = data["sq"].copy()
        alphas = data["alphas"].copy()
    coords = np.linspace(0, 1, sq.shape[0])
    x, y = np.meshgrid(coords, coords)
    return sq, alphas, x, y


def load_bo(building, alpha, noise=1e-4, samples=10000, seed=2457):
    path = BO_DATA_DIR / (f"building_{building}_BO_alpha_{alpha}"
                          f"_noise_{noise}_samples_{samples}_seed_{seed}.npz")
    with np.load(path, allow_pickle=True) as data:
        # Accept the older one-object archive as well as the new numeric archive.
        source = data["arr_0"].item() if "arr_0" in data.files else data
        results = {key: np.asarray(source[key], dtype=float)
                   for key in ("best_d", "best_sq", "all_d", "all_sq")}
        results["n_initial_points"] = (
            int(data["n_initial_points"]) if "n_initial_points" in data.files else 8
        )
    return results


def load_rectangles(building):
    path = ROOT / "buildings(1)" / f"buildings_{building} (1).txt"
    with path.open() as handle:
        return np.array([[float(value) for value in line.split()]
                         for line in handle.readlines()[1:]]).reshape(-1, 4)


def draw_sq_bo(ax, building, alpha, sq, alphas, x, y, bo,
               *, annotate=True, legend=True, trajectory=True):
    """Draw one panel; return surface and BO point artists for colorbars."""
    matching = np.flatnonzero(np.isclose(alphas, alpha))
    if len(matching) != 1:
        raise ValueError(f"alpha={alpha} is absent from the saved SQ grid")
    field = sq[:, :, matching[0]]
    rectangles = load_rectangles(building)
    blocked = np.zeros(field.shape, dtype=bool)
    for rect in rectangles:
        blocked |= ((x >= rect[0]) & (x <= rect[2]) &
                    (y >= rect[1]) & (y <= rect[3]))
    outside = field[~blocked]
    levels = np.linspace(np.nanmin(outside), np.nanmax(outside), 40)
    clipped_field = np.clip(field, levels[0], levels[-1])
    contour = ax.contourf(x, y, clipped_field, levels=levels, cmap="viridis",
                          corner_mask=False)
    for rect in rectangles:
        ax.add_patch(Rectangle(
            (rect[0], rect[1]), rect[2] - rect[0], rect[3] - rect[1],
            facecolor="white", edgecolor="black", linewidth=0.6, zorder=4,
        ))
    points = bo["all_d"]
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"Invalid BO point shape for building {building}")
    n_initial = min(bo["n_initial_points"], len(points))
    if trajectory and len(points) > 1:
        ax.plot(points[:, 0], points[:, 1], color="white", linewidth=0.8,
                alpha=0.55, zorder=3)
    ax.scatter(points[:n_initial, 0], points[:n_initial, 1],
               marker="s", s=55, facecolors="white", edgecolors="black",
               linewidths=1, zorder=5, label="Initial evaluations")

    point_artist = None
    if len(points) > n_initial:
        iterations = np.arange(n_initial + 1, len(points) + 1)
        point_artist = ax.scatter(
            points[n_initial:, 0], points[n_initial:, 1],
            c=iterations, cmap="Reds", norm=Normalize(1, len(points)),
            s=48, edgecolors="black", linewidths=0.5, zorder=6,
            label="BO evaluations",
        )
    best = bo["best_d"].ravel()
    ax.scatter(best[0], best[1], marker="*", s=210, facecolor="magenta",
               edgecolor="black", linewidth=0.9, zorder=8, label="Best BO point")
    if annotate:
        for i, (px, py) in enumerate(points, start=1):
            if i == 1 or i % 5 == 0:
                ax.annotate(str(i), (px, py), xytext=(4, 4),
                            textcoords="offset points", fontsize=7, color="black", zorder=9)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="X", ylabel="Y",
           title=f"Building {building} | α={alpha:g}")
    ax.set_aspect("equal")
    if legend:
        ax.legend(loc="best", fontsize=8)
    return contour, point_artist


def plot_sq_bo(building, alpha, *, noise=1e-4, samples=10000,
               grid=101, seed=2457, Xsm=False, Ysm=False, Dsm=False):
    sq, alphas, x, y = load_surface(building, noise, samples, grid, Xsm, Ysm, Dsm)
    bo = load_bo(building, alpha, noise, samples, seed)
    fig, ax = plt.subplots(figsize=(9, 7))
    contour, point_artist = draw_sq_bo(ax, building, alpha, sq, alphas, x, y, bo)
    fig.colorbar(contour, ax=ax, pad=0.02, label="Superquantile utility")
    if point_artist is not None:
        fig.colorbar(point_artist, ax=ax, pad=0.07, label="BO evaluation number")
    fig.tight_layout()
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    path = SAVE_DIR / (f"building_{building}_BO_alpha_{alpha}"
                       f"_noise_{noise}_samples_{samples}_seed_{seed}_surface.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved {path}")
    return fig, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b", type=int, required=True)
    parser.add_argument("--alpha", type=float, nargs="+",
                        default=[0.0, 0.25, 0.5, 0.75, 0.9])
    parser.add_argument("--noise", type=float, default=1e-4)
    parser.add_argument("--N", type=int, default=10000)
    parser.add_argument("--grid", type=int, default=101)
    parser.add_argument("--seed", type=int, default=2457)
    parser.add_argument("--Xsm", action="store_true")
    parser.add_argument("--Ysm", action="store_true")
    parser.add_argument("--Dsm", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    for alpha in args.alpha:
        fig, _ = plot_sq_bo(args.b, alpha, noise=args.noise, samples=args.N,
                            grid=args.grid, seed=args.seed,
                            Xsm=args.Xsm, Ysm=args.Ysm, Dsm=args.Dsm)
        if args.show:
            plt.show()
        plt.close(fig)


if __name__ == "__main__":
    main()
