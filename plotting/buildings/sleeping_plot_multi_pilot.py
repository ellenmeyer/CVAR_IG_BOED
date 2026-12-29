"""Compare selected 30- and 100-evaluation multi-sensor BO paths."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "buildings" / "sleeping_bo"
PLOT_DIR = ROOT / "plots" / "building" / "sleeping_bo"
CASES = ((29, 2, 0.5), (19, 3, 0.9), (27, 3, 0.9))


def load(case, phase):
    building, sensors, alpha = case
    matches = list((DATA_DIR / phase).glob(
        f"building={building}_sensors={sensors}_alpha={alpha:g}_noise=0.0001"
        "_samples=10000_seed=6_sym=*.npz"
    ))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {phase} file for {case}; found {len(matches)}")
    with np.load(matches[0]) as data:
        return np.asarray(data["all_sq"], dtype=float)


def main():
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 9, "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.2))
    summary = []
    for ax, case in zip(axes, CASES):
        original = load(case, "final")
        extended = load(case, "pilot")
        if len(original) != 30 or len(extended) != 100 or not np.allclose(original, extended[:30]):
            raise ValueError(f"Pilot path does not extend the original path: {case}")
        best = np.maximum.accumulate(extended)
        evaluations = np.arange(1, len(best) + 1)
        ax.step(evaluations, best, where="post", color="#0072B2", linewidth=1.5)
        ax.axvline(30.5, color="0.35", linestyle="--", linewidth=0.8)
        ax.set_title(rf"Building {case[0]}, {case[1]} sensors, $\alpha={case[2]:g}$", fontsize=9)
        ax.set_xlim(1, 100)
        ax.set_xticks((1, 30, 50, 75, 100))
        ax.tick_params(direction="in", top=True, right=True, labelsize=7)
        ax.grid(axis="y", color="0.90", linewidth=0.5)
        old_best, new_best = float(best[29]), float(best[-1])
        summary.append({
            "building": case[0], "sensors": case[1], "alpha": case[2],
            "best_at_30": old_best, "best_at_100": new_best,
            "relative_gain": (new_best - old_best) / abs(old_best),
            "best_evaluation": int(np.argmax(extended) + 1),
            "last_10_gain": float(best[-1] - best[-11]),
        })
    fig.supxlabel("Evaluation", y=0.035)
    fig.supylabel(r"Best estimated utility $\widehat{U}_{\alpha}$", x=0.025)
    fig.legend(handles=[
        Line2D([], [], color="#0072B2", linewidth=1.5, label="Best so far"),
        Line2D([], [], color="0.35", linestyle="--", linewidth=0.8,
               label="Original 30-evaluation stop"),
    ], loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.2, top=0.76, wspace=0.3)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = PLOT_DIR / f"sleeping_multi_convergence_pilot.{extension}"
        fig.savefig(path, dpi=350, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)
    output = DATA_DIR / "multi_convergence_pilot_summary.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
