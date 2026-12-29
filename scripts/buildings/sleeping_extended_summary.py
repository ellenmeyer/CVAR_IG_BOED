"""Audit 100-evaluation multi-sensor BO paths against the original 30 calls."""

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "buildings" / "sleeping_bo"
ORIGINAL = BASE / "final"
EXTENDED = BASE / "extended"
ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9)
BUILDINGS = tuple(building for building in range(30) if building not in (6, 7))


def main():
    rows = []
    for sensors in (2, 3):
        for building in BUILDINGS:
            for alpha in ALPHAS:
                pattern = (f"building={building}_sensors={sensors}_alpha={alpha:g}"
                           "_noise=0.0001_samples=10000_seed=6_sym=*.npz")
                originals = list(ORIGINAL.glob(pattern))
                extensions = list(EXTENDED.glob(pattern))
                if len(originals) != 1 or len(extensions) != 1:
                    raise FileNotFoundError(f"Expected one original and extension for {pattern}")
                with np.load(originals[0]) as source, np.load(extensions[0]) as result:
                    old = np.asarray(source["all_sq"], dtype=float)
                    new = np.asarray(result["all_sq"], dtype=float)
                    if (len(old) != 30 or len(new) != 100 or
                            not bool(result["complete"]) or
                            not np.array_equal(old, new[:30]) or
                            not np.allclose(result["best_so_far"],
                                            np.maximum.accumulate(new))):
                        raise ValueError(f"Invalid extended path: {extensions[0]}")
                    best = np.maximum.accumulate(new)
                    old_best, new_best = float(best[29]), float(best[-1])
                    locations = np.asarray(result["best_d"]).reshape(sensors, 2)
                    row = dict(
                        building=building, sensors=sensors, alpha=alpha,
                        best_at_30=old_best, best_at_100=new_best,
                        gain=new_best - old_best,
                        relative_gain=(new_best - old_best) / abs(old_best),
                        best_evaluation=int(np.argmax(new) + 1),
                        last_10_gain=float(best[-1] - best[-11]),
                        last_20_gain=float(best[-1] - best[-21]),
                        search_path=str(extensions[0].relative_to(ROOT)),
                    )
                    for sensor, location in enumerate(locations, start=1):
                        row[f"sensor_{sensor}_x"] = float(location[0])
                        row[f"sensor_{sensor}_y"] = float(location[1])
                    rows.append(row)
    fields = [
        "building", "sensors", "alpha", "best_at_30", "best_at_100",
        "gain", "relative_gain", "best_evaluation", "last_10_gain",
        "last_20_gain", "sensor_1_x", "sensor_1_y", "sensor_2_x",
        "sensor_2_y", "sensor_3_x", "sensor_3_y", "search_path",
    ]
    output = BASE / "extended_comparison.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    audit = {
        "cases": len(rows),
        "improved": sum(row["gain"] > 1e-10 for row in rows),
        "best_in_final_10": sum(row["best_evaluation"] >= 91 for row in rows),
        "best_in_final_20": sum(row["best_evaluation"] >= 81 for row in rows),
        "median_relative_gain": float(np.median([row["relative_gain"] for row in rows])),
        "maximum_relative_gain": float(max(row["relative_gain"] for row in rows)),
        "by_sensors": {},
    }
    for sensors in (2, 3):
        subset = [row for row in rows if row["sensors"] == sensors]
        audit["by_sensors"][str(sensors)] = {
            "cases": len(subset),
            "improved": sum(row["gain"] > 1e-10 for row in subset),
            "best_in_final_10": sum(row["best_evaluation"] >= 91 for row in subset),
            "best_in_final_20": sum(row["best_evaluation"] >= 81 for row in subset),
            "median_relative_gain": float(np.median([row["relative_gain"] for row in subset])),
        }
    audit_path = BASE / "extended_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Saved {output} and {audit_path}")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
