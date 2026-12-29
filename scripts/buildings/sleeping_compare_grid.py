"""Compare saved one-sensor BO results with matching building symmetry grids."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.buildings.sleeping_symmetry_bo import symmetry_group
from src.bo import load_buildings


def compare(path, tolerance_fraction):
    with np.load(path) as result:
        building = int(result["building"])
        alpha = float(result["alpha"])
        noise = float(result["noise"])
        samples = int(result["samples"])
        flags = tuple(bool(result[name]) for name in ("Xsm", "Ysm", "Dsm"))
        best = np.asarray(result["best_d"], dtype=float).reshape(2)
        value = float(result["best_sq"])
        evaluations = len(result["all_sq"])

    grid_path = ROOT / "data" / "buildings" / (
        f"building={building}sym={flags[0]},{flags[1]},{flags[2]}"
        f"_noise={noise}_samples={samples}_grid_num=101.npz"
    )
    with np.load(grid_path) as grid:
        matching = np.flatnonzero(np.isclose(grid["alphas"], alpha))
        if len(matching) != 1:
            raise ValueError(f"Alpha {alpha} is missing from {grid_path}")
        surface = grid["sq"][:, :, matching[0]]

    coordinates = np.linspace(0.0, 1.0, surface.shape[0])
    x, y = np.meshgrid(coordinates, coordinates)
    allowed = np.ones(surface.shape, dtype=bool)
    for rectangle in load_buildings(building):
        allowed &= ~((x >= rectangle[0]) & (x <= rectangle[2]) &
                     (y >= rectangle[1]) & (y <= rectangle[3]))
    grid_best = float(np.max(surface[allowed]))
    tolerance = max(0.01, tolerance_fraction * abs(grid_best))
    near_best = allowed & (surface >= grid_best - tolerance)
    near_locations = np.column_stack((x[near_best], y[near_best]))
    orbit = [best @ matrix.T + offset
             for matrix, offset in symmetry_group(*flags)]
    distance = min(float(np.min(np.linalg.norm(near_locations - point, axis=1)))
                   for point in orbit)
    grid_indices = np.argwhere(allowed & np.isclose(surface, grid_best, atol=1e-12))
    grid_y, grid_x = grid_indices[0]
    return dict(
        building=building, alpha=alpha, Xsm=flags[0], Ysm=flags[1],
        Dsm=flags[2], evaluations=evaluations,
        grid_best=grid_best, bo_best=value, gap=grid_best - value,
        tolerance=tolerance, within_tolerance=(grid_best - value <= tolerance),
        distance_to_near_grid_best=distance,
        grid_x=coordinates[grid_x], grid_y=coordinates[grid_y],
        bo_x=best[0], bo_y=best[1],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pilot", "final"), default="final")
    parser.add_argument("--tolerance-fraction", type=float, default=0.01)
    args = parser.parse_args()
    data_dir = ROOT / "data" / "buildings" / "sleeping_bo" / args.phase
    paths = sorted(data_dir.glob("building=*_sensors=1_*.npz"))
    rows = [compare(path, args.tolerance_fraction) for path in paths]
    if not rows:
        raise FileNotFoundError(f"No one-sensor BO results in {data_dir}")
    summary = ROOT / "data" / "buildings" / "sleeping_bo" / f"{args.phase}_grid_comparison.csv"
    with summary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    refine_list = ROOT / "data" / "buildings" / "sleeping_bo" / f"{args.phase}_refine_cases.txt"
    with refine_list.open("w") as handle:
        for row in rows:
            if not row["within_tolerance"]:
                handle.write(f"{row['building']} {row['alpha']:g}\n")
    print(f"Saved {summary}")
    print(f"Saved {refine_list}")
    print(f"Compared {len(rows)} cases; {sum(not row['within_tolerance'] for row in rows)} "
          "below the grid tolerance")
    for row in sorted(rows, key=lambda item: item["gap"], reverse=True)[:10]:
        print(f"building={row['building']} alpha={row['alpha']:g} "
              f"gap={row['gap']:.4f} distance={row['distance_to_near_grid_best']:.3f}")


if __name__ == "__main__":
    main()
