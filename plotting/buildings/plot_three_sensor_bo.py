"""Compare the best multi-sensor BO placements across all saved risk levels."""

import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from plotBObuildings import ROOT, load_rectangles


DATA_DIR = ROOT / "data" / "buildings" / "bo_multi_sensor"
SAVE_DIR = ROOT / "plots" / "buildings" / "bo_multi_sensor"
ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9)
SENSOR_COLORS = ("#0072B2", "#D55E00", "#009E73")


def load_result(args, alpha):
    stem = (f"building={args.b}_sensors={args.sensors}_alpha={alpha}"
            f"_noise={args.noise}_samples={args.samples}"
            f"_seed={args.seed}_calls={args.calls}_initial={args.initial}"
            f"_candidates={args.candidates}_kappa={args.kappa}")
    path = DATA_DIR / f"{stem}.npz"
    with np.load(path) as data:
        best = np.asarray(data["best_d"], dtype=float)
        best_sq = float(data["best_sq"])
        saved_alpha = float(data["alpha"])
    if best.shape != (args.sensors, 2) or not np.isfinite(best).all():
        raise ValueError(f"Invalid {args.sensors}-sensor placement in {path}")
    if not np.isclose(saved_alpha, alpha):
        raise ValueError(f"Alpha mismatch in {path}")
    return best, best_sq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b", type=int, default=1)
    parser.add_argument("--sensors", type=int, default=3)
    parser.add_argument("--noise", type=float, default=1e-4)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--calls", type=int, default=30)
    parser.add_argument("--initial", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=10000)
    parser.add_argument("--kappa", type=float, default=1.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.sensors < 1:
        parser.error("--sensors must be positive")

    # Load every input before creating any output, so missing runs fail clearly.
    results = [load_result(args, alpha) for alpha in ALPHAS]
    rectangles = load_rectangles(args.b)
    colors = (SENSOR_COLORS[:args.sensors] if args.sensors <= len(SENSOR_COLORS)
              else [plt.get_cmap("hsv", args.sensors)(i)
                    for i in range(args.sensors)])

    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(1, len(ALPHAS), figsize=(18, 4.6),
                             sharex=True, sharey=True, layout="constrained")
    for ax, alpha, (best, best_sq) in zip(axes, ALPHAS, results):
        ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect="equal")
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.grid(color="0.88", linewidth=0.6, zorder=0)
        for x1, y1, x2, y2 in rectangles:
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1,
                                   facecolor="0.78", edgecolor="0.2",
                                   linewidth=1, zorder=2))
        for sensor, ((x, y), color) in enumerate(zip(best, colors), start=1):
            ax.scatter(x, y, s=165, color=color, edgecolor="black",
                       linewidth=0.9, zorder=3)
            ax.text(x, y, str(sensor), color="white", fontsize=9,
                    fontweight="bold", ha="center", va="center", zorder=4)
        ax.set_title(rf"$\alpha={alpha:g}$  |  best SQ = {best_sq:.3f}", fontsize=11)
        ax.set_xlabel("X")
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Y")
    fig.suptitle(f"Building {args.b}: best {args.sensors}-sensor BO placements", fontsize=15)
    handles = [Line2D([], [], marker="o", linestyle="None", markersize=10,
                      markerfacecolor=color, markeredgecolor="black",
                      label=f"Sensor {i}")
               for i, color in enumerate(colors, start=1)]
    handles.append(Rectangle((0, 0), 1, 1, facecolor="0.78",
                             edgecolor="0.2", label="Building"))
    fig.legend(handles=handles, loc="outside lower center",
               ncol=min(args.sensors + 1, 6),
               frameon=False)

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"building={args.b}_sensors={args.sensors}_all_alphas_locations_seed={args.seed}"
    paths = [SAVE_DIR / f"{stem}.{suffix}" for suffix in ("png", "pdf")]
    if not args.overwrite:
        for path in paths:
            if path.exists():
                raise FileExistsError(f"Output already exists: {path}")
    for path in paths:
        fig.savefig(path, dpi=300)
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
