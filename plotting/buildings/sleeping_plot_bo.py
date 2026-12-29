"""Plot the new symmetry-aware building BO results without editing old plots."""

import argparse
from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from plotting.buildings.plotBObuildings import draw_sq_bo, load_rectangles, load_surface


DATA_DIR = ROOT / "data" / "buildings" / "sleeping_bo" / "final"
PLOT_DIR = ROOT / "plots" / "building" / "sleeping_bo"
ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9)
SENSOR_COLOR = "#0072B2"


def result_path(building, sensors, alpha, flags):
    return DATA_DIR / (
        f"building={building}_sensors={sensors}_alpha={alpha:g}"
        f"_noise=0.0001_samples=10000_seed=6"
        f"_sym={flags[0]},{flags[1]},{flags[2]}.npz"
    )


def load_result(path):
    with np.load(path) as data:
        return {name: data[name].copy() for name in
                ("best_d", "best_sq", "all_d", "all_sq", "n_initial_points")}


def single_sensor_plot(building, alpha, flags):
    path = result_path(building, 1, alpha, flags)
    if not path.exists():
        return False
    result = load_result(path)
    result["all_d"] = result["all_d"].reshape(-1, 2)
    result["best_d"] = result["best_d"].reshape(2)
    sq, alphas, x, y = load_surface(
        building, Xsm=flags[0], Ysm=flags[1], Dsm=flags[2]
    )
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    contour, _ = draw_sq_bo(
        ax, building, alpha, sq, alphas, x, y, result,
        annotate=False, legend=False, trajectory=True
    )
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(rf"Building {building}, $\alpha={alpha:g}$", fontsize=10)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.04,
                 label=r"$\widehat{U}_{\alpha}$")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", frameon=False,
               fontsize=7, bbox_to_anchor=(0.48, 0.005))
    fig.subplots_adjust(left=0.11, right=0.91, top=0.91, bottom=0.20)
    stem = f"sleeping_building={building}_sensors=1_alpha={alpha:g}"
    save_figure(fig, stem)
    return True


def multisensor_plot(building, sensors, flags):
    paths = [result_path(building, sensors, alpha, flags) for alpha in ALPHAS]
    if not all(path.exists() for path in paths):
        return False
    rectangles = load_rectangles(building)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.3),
                             sharex=True, sharey=True)
    panels = list(axes.flat)
    for ax, alpha, path in zip(panels, ALPHAS, paths):
        result = load_result(path)
        locations = result["best_d"].reshape(sensors, 2)
        for rectangle in rectangles:
            ax.add_patch(Rectangle(
                (rectangle[0], rectangle[1]),
                rectangle[2] - rectangle[0], rectangle[3] - rectangle[1],
                facecolor="0.84", edgecolor="0.3", linewidth=0.6, zorder=1
            ))
        ax.scatter(locations[:, 0], locations[:, 1],
                   color=SENSOR_COLOR, marker="o", s=26, zorder=3,
                   edgecolors="black", linewidths=0.45,
                   label="Sensor location")
        ax.set(xlim=(-0.04, 1.04), ylim=(-0.04, 1.04))
        ax.set_aspect("equal")
        ax.set_title(rf"$\alpha={alpha:g}$", fontsize=9)
        ax.tick_params(direction="in", top=True, right=True, labelsize=7)
    panels[-1].axis("off")
    fig.supxlabel(r"$x$", y=0.025)
    fig.supylabel(r"$y$", x=0.025)
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=1,
               frameon=False, bbox_to_anchor=(0.5, 0.99), fontsize=8)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.10, top=0.88,
                        wspace=0.22, hspace=0.28)
    stem = f"sleeping_building={building}_sensors={sensors}_locations"
    save_figure(fig, stem)
    return True


def save_figure(fig, stem):
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = PLOT_DIR / f"{stem}.{extension}"
        fig.savefig(path, dpi=350, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def flags_for_building(building):
    if building == 8:
        return True, False, False
    if building in (23, 27, 29):
        return False, True, False
    if building in (17, 18, 19, 24, 25, 26):
        return True, True, False
    if building in (13, 14, 15, 16):
        return False, False, True
    if building in (0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 20, 21):
        return True, True, True
    if building in (22, 28):
        return False, False, False
    raise ValueError(f"No model for building {building}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buildings", type=int, nargs="+",
                        default=[b for b in range(30) if b not in (6, 7)])
    parser.add_argument("--multisensor-only", action="store_true",
                        help="Regenerate only the two- and three-sensor figures")
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 9, "pdf.fonttype": 42,
    })
    produced = 0
    for building in args.buildings:
        flags = flags_for_building(building)
        if not args.multisensor_only:
            for alpha in ALPHAS:
                produced += single_sensor_plot(building, alpha, flags)
        for sensors in (2, 3):
            produced += multisensor_plot(building, sensors, flags)
    print(f"Produced {produced} figure sets")


if __name__ == "__main__":
    main()
