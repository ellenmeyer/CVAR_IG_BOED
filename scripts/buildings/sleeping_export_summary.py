"""Export the selected symmetry-aware BO placements to a compact CSV."""

import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "buildings" / "sleeping_bo" / "final"
OUTPUT = ROOT / "data" / "buildings" / "sleeping_bo" / "final_results.csv"


def main():
    fields = ["building", "sensors", "alpha", "best_sq", "evaluations",
              "noise", "samples", "mc_seed", "bo_seed", "Xsm", "Ysm", "Dsm",
              "sensor_1_x", "sensor_1_y", "sensor_2_x", "sensor_2_y",
              "sensor_3_x", "sensor_3_y", "search_path"]
    rows = []
    for path in DATA_DIR.glob("building=*_sensors=*_alpha=*.npz"):
        with np.load(path) as data:
            if not bool(data["complete"]):
                continue
            locations = data["best_d"].reshape(-1, 2)
            row = dict(
                building=int(data["building"]), sensors=int(data["sensors"]),
                alpha=float(data["alpha"]), best_sq=float(data["best_sq"]),
                evaluations=len(data["all_sq"]), noise=float(data["noise"]),
                samples=int(data["samples"]), mc_seed=int(data["seed"]),
                bo_seed=int(data["bo_seed"]) if "bo_seed" in data.files else int(data["seed"]),
                Xsm=bool(data["Xsm"]), Ysm=bool(data["Ysm"]),
                Dsm=bool(data["Dsm"]), search_path=str(path.relative_to(ROOT)),
            )
            for sensor, location in enumerate(locations, start=1):
                row[f"sensor_{sensor}_x"] = float(location[0])
                row[f"sensor_{sensor}_y"] = float(location[1])
            rows.append(row)
    rows.sort(key=lambda row: (row["building"], row["sensors"], row["alpha"]))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} completed results to {OUTPUT}")


if __name__ == "__main__":
    main()
