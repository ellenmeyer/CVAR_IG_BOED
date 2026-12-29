"""Re-evaluate SQ at six grid-selected locations for nine buildings."""

from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.modelPrior import BuildingModel, BuildingPrior
from src.net import Net  # Required by the saved torch models during unpickling.
from src.oed2 import Experiment, opt_for_alpha
from plotting.buildings.plotBObuildings import load_rectangles


BUILDINGS = (0, 2, 3, 8, 10, 12, 13, 15, 23)
ALPHAS = (0.0, 0.25, 0.75)
NOISE, SAMPLES, GRID, SEED = 0.0001, 10000, 101, 6
OUT = ROOT / "data" / "buildings" / "grid_optima_sq_comparison"


def flags_for(building):
    if building in (0, 2, 3, 10, 12):
        return True, True, True
    if building == 8:
        return True, False, False
    if building in (13, 15):
        return False, False, True
    if building == 23:
        return False, True, False
    raise ValueError(building)


def canonical(point, flags):
    """Enumerate the closure of the reflections used in run_sym.sh."""
    candidates = {tuple(np.round(point, 12))}
    while True:
        expanded = set(candidates)
        for x, y in candidates:
            if flags[0]:
                expanded.add((round(1 - x, 12), y))
            if flags[1]:
                expanded.add((x, round(1 - y, 12)))
            if flags[2]:
                expanded.add((y, x))
        if expanded == candidates:
            break
        candidates = expanded
    valid = [(x, y) for x, y in candidates
             if (not flags[0] or x <= 0.5 + 1e-12)
             and (not flags[1] or y <= 0.5 + 1e-12)
             and (not flags[2] or y >= x - 1e-12)]
    if not valid:
        raise ValueError(f"No canonical point for {point}, {flags}")
    return np.array(min(valid))


def grid_path(building, flags, posterior):
    prefix = "post_var_building" if posterior else "building"
    return ROOT / "data" / "buildings" / (
        f"{prefix}={building}sym={flags[0]},{flags[1]},{flags[2]}"
        f"_noise={NOISE}_samples={SAMPLES}_grid_num={GRID}.npz")


def grid_maxima(building, flags, posterior):
    path = grid_path(building, flags, posterior)
    with np.load(path) as z:
        surface, grid_alphas = z["sq"], z["alphas"]
        if float(z["noise"]) != NOISE or int(z["samples"]) != SAMPLES:
            raise ValueError(f"Wrong noise or sample count in {path}")
    coords = np.linspace(0, 1, GRID)
    x, y = np.meshgrid(coords, coords)
    allowed = np.ones((GRID, GRID), dtype=bool)
    for x0, y0, x1, y1 in load_rectangles(building):
        allowed &= ~((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
    points, values = [], []
    for alpha in ALPHAS:
        match = np.flatnonzero(np.isclose(grid_alphas, alpha))
        if len(match) != 1:
            raise ValueError(f"Missing alpha={alpha} in {path}")
        field = surface[:, :, match[0]]
        valid = allowed & np.isfinite(field)
        iy, ix = np.unravel_index(np.argmax(np.where(valid, field, -np.inf)), field.shape)
        points.append((x[iy, ix], y[iy, ix]))
        values.append(field[iy, ix])
    return np.asarray(points), np.asarray(values), str(path)


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    for building in BUILDINGS:
        path = OUT / f"building={building}_noise={NOISE}_samples={SAMPLES}.npz"
        if path.exists():
            print(f"Already exists: {path}", flush=True)
            continue
        flags = flags_for(building)
        sq_points, sq_grid, sq_path = grid_maxima(building, flags, False)
        pv_points, pv_grid, pv_path = grid_maxima(building, flags, True)
        original = np.vstack((sq_points, pv_points))
        points = np.vstack([canonical(p, flags) for p in original])
        exp = Experiment(BuildingPrior(building), BuildingModel(building), NOISE, SEED)
        utilities = np.empty((6, SAMPLES))
        for i, point in enumerate(points):
            utilities[i] = exp.utils_batched(SAMPLES, point)
            print(f"Building {building}: evaluated location {i + 1}/6", flush=True)
        evaluated = np.array([[opt_for_alpha(u, a) for a in (0.25, 0.75)]
                              for u in utilities])
        np.savez_compressed(path, building=building, flags=np.asarray(flags),
                            design_methods=np.array(["SQ"] * 3 + ["PV"] * 3),
                            design_alphas=np.array(ALPHAS * 2),
                            original_points=original, canonical_points=points,
                            grid_maxima=np.r_[sq_grid, pv_grid],
                            evaluated_alphas=np.array((0.25, 0.75)),
                            evaluated_sq=evaluated, utilities=utilities,
                            noise=NOISE, samples=SAMPLES, seed=SEED,
                            sq_grid_path=sq_path, pv_grid_path=pv_path)
        print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
