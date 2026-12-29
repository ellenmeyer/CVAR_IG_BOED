"""Summarize completion and validate saved symmetry-aware BO search paths."""

import csv
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.buildings.sleeping_symmetry_bo import canonical_points, symmetry_group
from src.bo import is_in_building, load_buildings


DATA_DIR = ROOT / "data" / "buildings" / "sleeping_bo"
BUILDINGS = [b for b in range(30) if b not in (6, 7)]
ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9)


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
    return False, False, False


def main():
    report = dict(expected=len(BUILDINGS) * 3 * len(ALPHAS),
                  complete=0, missing=[], incomplete=[], invalid=[],
                  skipped_missing_models=[6, 7])
    for building in BUILDINGS:
        flags = flags_for_building(building)
        group = symmetry_group(*flags)
        rectangles = load_buildings(building)
        for sensors in (1, 2, 3):
            for alpha in ALPHAS:
                path = DATA_DIR / "final" / (
                    f"building={building}_sensors={sensors}_alpha={alpha:g}"
                    f"_noise=0.0001_samples=10000_seed=6"
                    f"_sym={flags[0]},{flags[1]},{flags[2]}.npz"
                )
                if not path.exists():
                    report["missing"].append(str(path.relative_to(ROOT)))
                    continue
                with np.load(path) as data:
                    locations = data["all_d"]
                    scores = data["all_sq"]
                    complete = bool(data["complete"])
                    requested = int(data["n_calls"])
                    best = float(data["best_sq"])
                if not complete or len(scores) != requested:
                    report["incomplete"].append(str(path.relative_to(ROOT)))
                    continue
                canonical = canonical_points(locations, group, flags)
                if (not np.allclose(locations.reshape(len(locations), -1), canonical) or
                    not np.isfinite(scores).all() or
                    not np.isclose(best, np.max(scores)) or
                    any(is_in_building(point, rectangles)
                        for configuration in locations for point in configuration)):
                    report["invalid"].append(str(path.relative_to(ROOT)))
                    continue
                report["complete"] += 1

    comparison = DATA_DIR / "final_grid_comparison.csv"
    if comparison.exists():
        with comparison.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        report["one_sensor_grid_cases"] = len(rows)
        report["one_sensor_below_grid_tolerance"] = sum(
            row["within_tolerance"] == "False" for row in rows
        )
        report["worst_grid_gap"] = max(float(row["gap"]) for row in rows)
    output = DATA_DIR / "audit.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
