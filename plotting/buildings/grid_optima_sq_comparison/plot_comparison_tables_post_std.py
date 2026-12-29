"""Relabel the saved grid-optimum comparison tables for posterior std CVaR.

Each cell remains the evaluated superquantile from the original table. Rows
identify the criterion used to select the design location on the saved grid.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
BUILDINGS = (0, 2, 3, 8, 10, 12, 13, 15, 23)
DATA = ROOT / "data" / "buildings" / "grid_optima_sq_comparison"
OUT = ROOT / "plots" / "buildings" / "grid_optima_sq_comparison"
ALPHAS = (0, 0.25, 0.75)
ROW_NAMES = tuple(rf"$\alpha={alpha:g}$" for alpha in ALPHAS) * 2
GROUP_NAMES = (r"$U_\alpha$", r"$\mathrm{CVaR}(\mathrm{std}_p)$")


def draw_group_label(ax, label, center, lower, upper):
    """Place a vertical section label and a small bracket left of the rows."""
    x_bar = -0.11
    x_cap = -0.095
    ax.plot([x_bar, x_bar], [lower, upper], color="0.25", linewidth=1.0,
            transform=ax.transAxes, clip_on=False)
    for y in (lower, upper):
        ax.plot([x_bar, x_cap], [y, y], color="0.25", linewidth=1.0,
                transform=ax.transAxes, clip_on=False)
    ax.text(-0.14, center, label, ha="center", va="center", rotation=90,
            fontsize=10, transform=ax.transAxes, clip_on=False)


def evaluated_sq(building):
    path = DATA / f"building={building}_noise=0.0001_samples=10000.npz"
    with np.load(path) as data:
        values = np.asarray(data["evaluated_sq"], dtype=float)
        methods = tuple(str(method) for method in data["design_methods"])
        alphas = np.asarray(data["design_alphas"], dtype=float)
    if values.shape != (6, 2):
        raise ValueError(f"Unexpected evaluated SQ shape in {path}: {values.shape}")
    if methods != ("SQ",) * 3 + ("PV",) * 3 or not np.allclose(alphas, ALPHAS * 2):
        raise ValueError(f"Unexpected design selection order in {path}")
    return values


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 9, "axes.labelsize": 10,
                         "pdf.fonttype": 42})
    matrix = np.stack([evaluated_sq(building) for building in BUILDINGS], axis=1)
    OUT.mkdir(parents=True, exist_ok=True)
    for evaluation, alpha in enumerate((0.25, 0.75)):
        fig, ax = plt.subplots(figsize=(7.8, 4.2))
        fig.subplots_adjust(left=0.28, right=0.98, bottom=0.17, top=0.87)
        ax.text(-0.18, 0.5, "Optimal design based on:", ha="center",
                va="center", rotation=90, fontsize=10,
                transform=ax.transAxes, clip_on=False)
        values = matrix[:, :, evaluation]
        # Preserve the original table's within-building color normalization.
        scaled = (values - values.min(axis=0)) / np.maximum(
            values.max(axis=0) - values.min(axis=0), 1e-12)
        ax.imshow(scaled, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
        for row in range(6):
            for col in range(len(BUILDINGS)):
                ax.text(col, row, f"{values[row, col]:.3f}",
                        ha="center", va="center", fontsize=8,
                        color="white" if scaled[row, col] > .55 else "black",
                        weight="bold" if row == np.argmax(values[:, col]) else "normal")
        ax.set_xticks(range(len(BUILDINGS)), range(len(BUILDINGS)))
        ax.set_yticks(range(6), ROW_NAMES)
        ax.set_xlabel("Building")
        ax.set_title(rf"$U_{{{alpha:g}}}$ (nats)")
        ax.axhline(2.5, color="white", linewidth=1.3)
        ax.tick_params(length=0)
        ax.tick_params(axis="y", pad=5)
        draw_group_label(ax, GROUP_NAMES[0], 0.75, 0.515, 0.985)
        draw_group_label(ax, GROUP_NAMES[1], 0.25, 0.015, 0.485)

        for extension in ("pdf", "png"):
            path = OUT / f"superquantile_table_alpha={alpha:g}.{extension}"
            fig.savefig(path, bbox_inches="tight", dpi=400)
            print(f"Saved {path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
