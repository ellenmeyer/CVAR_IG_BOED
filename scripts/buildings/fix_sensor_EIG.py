"""Call Experiment.EIG_fixed_theta at every grid location with a fixed sensor."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
from mpi4py import MPI


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.oed2 import Experiment
from src.modelPrior import BuildingModel, BuildingPrior
from src.net import Net  # Saved torch models resolve this class from __main__.
from src.bo import load_buildings


DATA_DIR = ROOT / "data" / "buildings"
SAVE_DIR = DATA_DIR / "fixed_sensor_eig"
BUILDINGS = (0, 2, 3, 8, 10, 12, 13, 15, 23)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9)


def symmetry_flags(building):
    if building == 8:
        return True, False, False
    if building == 23:
        return False, True, False
    if building in (13, 15):
        return False, False, True
    return True, True, True


def grid_best_design(building, alpha, noise, grid_num, grid_samples):
    flags = symmetry_flags(building)
    path = DATA_DIR / (
        f"building={building}sym={flags[0]},{flags[1]},{flags[2]}"
        f"_noise={noise}_samples={grid_samples}_grid_num={grid_num}.npz"
    )
    with np.load(path) as data:
        matches = np.flatnonzero(np.isclose(data["alphas"], alpha))
        if len(matches) != 1:
            raise ValueError(f"Expected one alpha={alpha:g} in {path}")
        surface = np.asarray(data["sq"][:, :, matches[0]], dtype=float)
    coords = np.linspace(0, 1, grid_num)
    x, y = np.meshgrid(coords, coords)
    valid = np.ones((grid_num, grid_num), dtype=bool)
    for x_min, y_min, x_max, y_max in load_buildings(building):
        valid &= ~((x >= x_min) & (x <= x_max) &
                   (y >= y_min) & (y <= y_max))
    row, col = np.unravel_index(
        np.argmax(np.where(valid, surface, -np.inf)), surface.shape
    )
    return np.array([x[row, col], y[row, col]]), float(surface[row, col]), valid, path


def fixed_theta_surface(experiment, design, samples, grid_num, comm):
    coords = np.linspace(0, 1, grid_num)
    x, y = np.meshgrid(coords, coords)
    points = np.column_stack((x.ravel(), y.ravel()))
    chunks = np.array_split(np.arange(len(points)), comm.Get_size())
    indices = chunks[comm.Get_rank()]
    local_values = np.empty(len(indices), dtype=float)
    for local_index, point_index in enumerate(indices):
        theta = points[point_index:point_index + 1]
        local_values[local_index] = experiment.EIG_fixed_theta(theta, samples, design)
        if (local_index + 1) % 100 == 0:
            print(f"rank={comm.Get_rank()} grid points="
                  f"{local_index + 1}/{len(indices)}", flush=True)
    pieces = comm.gather(local_values, root=0)
    if comm.Get_rank() == 0:
        return np.concatenate(pieces).reshape(grid_num, grid_num)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buildings", nargs="+", type=int, default=BUILDINGS)
    parser.add_argument("--alphas", nargs="+", type=float, default=ALPHAS)
    parser.add_argument("--noise", type=float, default=0.0001)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--grid-samples", type=int, default=10000)
    parser.add_argument("--grid-num", type=int, default=101)
    parser.add_argument("--seed", type=int, default=6)
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    if rank == 0:
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
    comm.Barrier()
    for building in args.buildings:
        prior = BuildingPrior(building)
        model = BuildingModel(building)
        experiment = Experiment(prior, model, args.noise, args.seed)
        for alpha in args.alphas:
            started = time.time()
            design, grid_value, valid, grid_path = grid_best_design(
                building, alpha, args.noise, args.grid_num, args.grid_samples
            )
            values = fixed_theta_surface(experiment, design, args.samples,
                                         args.grid_num, comm)
            if rank != 0:
                continue
            path = SAVE_DIR / (
                f"building={building}_alpha={alpha:g}_noise={args.noise}"
                f"_samples={args.samples}_grid_num={args.grid_num}_seed={args.seed}.npz"
            )
            np.savez_compressed(
                path, eig_fixed_theta=values, valid=valid, design=design,
                grid_best_utility=grid_value, grid_source=str(grid_path.relative_to(ROOT)),
                building=building, alpha=alpha, noise=args.noise,
                samples=args.samples, grid_num=args.grid_num, seed=args.seed,
                runtime_sec=time.time() - started,
            )
            print(f"Saved {path} sensor={design} alpha={alpha:g}", flush=True)


if __name__ == "__main__":
    main()
