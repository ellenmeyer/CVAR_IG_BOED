"""Plot convergence of the saved symmetry-aware multi-sensor BO paths."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "buildings" / "sleeping_bo" / "final"
PLOT_DIR = ROOT / "plots" / "building" / "sleeping_bo"
ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9)


def load_path(building, sensors, alpha):
    pattern = (f"building={building}_sensors={sensors}_alpha={alpha:g}"
               "_noise=0.0001_samples=10000_seed=6_sym=*.npz")
    paths = list(DATA_DIR.glob(pattern))
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected one saved BO path for {pattern}; found {len(paths)}")
    with np.load(paths[0]) as data:
        values = np.asarray(data["all_sq"], dtype=float)
        best = np.asarray(data["best_so_far"], dtype=float)
        initial = int(data["n_initial_points"])
        complete = bool(data["complete"])
    if not complete or values.size != best.size or not np.allclose(best, np.maximum.accumulate(values)):
        raise ValueError(f"Incomplete or inconsistent BO path: {paths[0]}")
    return values, best, initial


def plot_convergence(building, sensors):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.3), sharex=True)
    for ax, alpha in zip(axes.flat, ALPHAS):
        values, best, initial = load_path(building, sensors, alpha)
        evaluations = np.arange(1, len(values) + 1)
        ax.scatter(evaluations, values, color="0.65", s=8, zorder=2)
        ax.step(evaluations, best, where="post", color="#0072B2",
                linewidth=1.5, zorder=3)
        ax.axvline(initial + 0.5, color="0.35", linestyle="--",
                   linewidth=0.8, zorder=1)
        ax.set_title(rf"$\alpha={alpha:g}$", fontsize=9)
        ax.set_xlim(0.5, len(values) + 0.5)
        ax.set_xticks((1, 8, 15, 22, 30) if len(values) == 30
                      else (1, 8, 25, 50, 75, len(values)))
        ax.tick_params(direction="in", top=True, right=True, labelsize=7)
        ax.grid(axis="y", color="0.90", linewidth=0.5, zorder=0)
        span = max(np.ptp(values), 1e-5)
        ax.set_ylim(np.min(values) - 0.06 * span, np.max(values) + 0.08 * span)
    axes.flat[-1].axis("off")
    fig.supxlabel("Evaluation", y=0.025)
    fig.supylabel(r"Estimated utility $\widehat{U}_{\alpha}$", x=0.015)
    fig.suptitle(f"Building {building}: {sensors} sensors", y=0.985, fontsize=10)
    handles = [
        Line2D([], [], color="0.65", marker="o", linestyle="None", markersize=3,
               label="Observed utility"),
        Line2D([], [], color="#0072B2", linewidth=1.5, label="Best so far"),
        Line2D([], [], color="0.35", linestyle="--", linewidth=0.8,
               label="End of initial evaluations"),
    ]
    axes.flat[-1].legend(handles=handles, loc="center", frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.105, right=0.97, bottom=0.11, top=0.88,
                        wspace=0.24, hspace=0.28)
    stem = f"sleeping_building={building}_sensors={sensors}_convergence"
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = PLOT_DIR / f"{stem}.{extension}"
        fig.savefig(path, dpi=350, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buildings", type=int, nargs="+",
                        default=[building for building in range(30) if building not in (6, 7)])
    parser.add_argument("--sensors", type=int, nargs="+", choices=(2, 3), default=[2, 3])
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 9, "pdf.fonttype": 42,
    })
    for building in args.buildings:
        for sensors in args.sensors:
            plot_convergence(building, sensors)


if __name__ == "__main__":
    main()
