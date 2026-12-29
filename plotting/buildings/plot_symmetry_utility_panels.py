"""Plot every saved alpha for each building's most symmetric utility surface."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

from plotBObuildings import ROOT, load_bo, load_rectangles, load_surface


BUILDINGS = (0, 2, 3, 8, 10, 12, 13, 15, 23)
SAVE_DIR = ROOT / "plots" / "buildings" / "symmetry_panels"


def most_symmetric_flags(building, noise, samples, grid):
    pattern = (f"building={building}sym=*_noise={noise}"
               f"_samples={samples}_grid_num={grid}.npz")
    candidates = []
    for path in (ROOT / "data" / "buildings").glob(pattern):
        encoded = path.name.split("sym=", 1)[1].split("_noise=", 1)[0]
        parts = encoded.split(",")
        if len(parts) != 3 or any(part not in ("True", "False") for part in parts):
            continue
        flags = tuple(part == "True" for part in parts)
        candidates.append((sum(flags), flags, path))
    if not candidates:
        raise FileNotFoundError(f"No surface archive for building {building}: {pattern}")
    _, flags, path = max(candidates, key=lambda item: (item[0], item[1]))
    return flags, path


def plot_building(building, noise=1e-4, samples=10000, grid=101, seed=2457):
    flags, source = most_symmetric_flags(building, noise, samples, grid)
    sq, alphas, x, y = load_surface(building, noise, samples, grid, *flags)
    if sq.shape != (grid, grid, len(alphas)):
        raise ValueError(f"Unexpected surface shape in {source}: {sq.shape}")
    if len(alphas) != 5:
        raise ValueError(f"Expected five saved alpha values for building {building}")

    rectangles = load_rectangles(building)
    blocked = np.zeros((grid, grid), dtype=bool)
    for x1, y1, x2, y2 in rectangles:
        blocked |= (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
    if blocked.all():
        raise ValueError(f"No unblocked grid points for building {building}")

    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), layout="constrained")
    for ax, (index, alpha) in zip(axes.flat, enumerate(alphas)):
        field = sq[:, :, index]
        valid = field[~blocked]
        if not np.isfinite(valid).all() or valid.max() <= valid.min():
            raise ValueError(f"Invalid utility field for building {building}, alpha={alpha}")
        levels = np.linspace(valid.min(), valid.max(), 41)
        contour = ax.contourf(x, y, np.clip(field, levels[0], levels[-1]),
                              levels=levels, cmap="viridis", corner_mask=False)
        for x1, y1, x2, y2 in rectangles:
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1,
                                   facecolor="white", edgecolor="black",
                                   linewidth=0.8, zorder=4))
        result = load_bo(building, float(alpha), noise, samples, seed)
        best = result["best_d"].ravel()
        if best.size != 2 or not np.isfinite(best).all():
            raise ValueError(f"Invalid BO optimum for building {building}, alpha={alpha}")
        ax.scatter(best[0], best[1], marker="*", s=260,
                   facecolor="magenta", edgecolor="black", linewidth=0.9,
                   zorder=8, clip_on=False)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="X", ylabel="Y")
        ax.set_title(rf"$\alpha={alpha:g}$", pad=15)
        ax.set_aspect("equal")
        colorbar = fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.025,
                                format="%.2f")
        colorbar.locator = MaxNLocator(nbins=5)
        colorbar.update_ticks()
        colorbar.set_label(r"$U_{\alpha}$", fontsize=11)
        colorbar.ax.tick_params(labelsize=8)

    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    star = Line2D([], [], marker="*", linestyle="None", markersize=15,
                  markerfacecolor="magenta", markeredgecolor="black",
                  label="BO best location")
    legend_ax.legend(handles=[star], loc="center", frameon=False, fontsize=13)
    fig.suptitle(f"Building {building} | symmetry: " +
                 ", ".join(map(str, flags)), fontsize=16)

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    symmetry = "-".join(map(str, flags))
    stem = (f"building_{building}_all_alpha_sym_{symmetry}"
            f"_noise_{noise}_samples_{samples}_seed_{seed}")
    paths = []
    for suffix in ("pdf", "png"):
        path = SAVE_DIR / f"{stem}.{suffix}"
        fig.savefig(path, dpi=300)
        paths.append(path)
    plt.close(fig)
    return source, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buildings", nargs="+", type=int, default=BUILDINGS)
    parser.add_argument("--noise", type=float, default=1e-4)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--grid", type=int, default=101)
    parser.add_argument("--seed", type=int, default=2457)
    args = parser.parse_args()
    for building in args.buildings:
        source, paths = plot_building(building, args.noise, args.samples,
                                      args.grid, args.seed)
        print(f"Building {building}: {source.name}")
        for path in paths:
            print(f"Saved {path}")


if __name__ == "__main__":
    main()
