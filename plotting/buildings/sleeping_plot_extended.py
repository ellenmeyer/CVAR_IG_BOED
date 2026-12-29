"""Plot placements and convergence for the extended multi-sensor BO runs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sleeping_plot_bo as locations
import sleeping_plot_convergence as convergence


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "buildings" / "sleeping_bo" / "extended"
PLOT_DIR = ROOT / "plots" / "building" / "sleeping_bo" / "extended"


def main():
    locations.DATA_DIR = DATA_DIR
    locations.PLOT_DIR = PLOT_DIR
    convergence.DATA_DIR = DATA_DIR
    convergence.PLOT_DIR = PLOT_DIR
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 9, "pdf.fonttype": 42,
    })
    count = 0
    for building in range(30):
        if building in (6, 7):
            continue
        flags = locations.flags_for_building(building)
        for sensors in (2, 3):
            if not locations.multisensor_plot(building, sensors, flags):
                raise FileNotFoundError(f"Incomplete placement for building={building}, sensors={sensors}")
            convergence.plot_convergence(building, sensors)
            count += 2
    print(f"Produced {count} extended figure sets")


if __name__ == "__main__":
    main()
