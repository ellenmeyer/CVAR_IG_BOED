"""Building BO with the symmetry flags used by buildings.py.

The one-sensor search uses the same fundamental region as buildings.py.
For multiple sensors, symmetry acts on the entire unordered configuration.
Each evaluation is checkpointed so an interrupted batch can resume.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from skopt.learning import GaussianProcessRegressor
from skopt.learning.gaussian_process.kernels import Matern
from skopt.optimizer import Optimizer
from skopt.space import Real


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.bo import is_in_building, load_buildings, sample_valid_points
from src.modelPrior import BuildingModel, BuildingPrior
from src.net import Net  # Required when the existing model files are unpickled.
from src.oed2 import Experiment, opt_for_alpha


def symmetry_group(xsm, ysm, dsm):
    """Return the closure of the X, Y, and diagonal reflections."""
    identity = (np.eye(2, dtype=int), np.zeros(2, dtype=int))
    generators = []
    if xsm:
        generators.append((np.diag([-1, 1]), np.array([1, 0])))
    if ysm:
        generators.append((np.diag([1, -1]), np.array([0, 1])))
    if dsm:
        generators.append((np.array([[0, 1], [1, 0]]), np.zeros(2, dtype=int)))
    group = [identity]
    seen = {(tuple(identity[0].flat), tuple(identity[1]))}
    for matrix, offset in group:
        for generator, shift in generators:
            new_matrix = generator @ matrix
            new_offset = generator @ offset + shift
            key = (tuple(new_matrix.flat), tuple(new_offset))
            if key not in seen:
                seen.add(key)
                group.append((new_matrix, new_offset))
    return group


def canonical_points(points, group, flags):
    """Map each complete sensor placement to one orbit representative."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 3 or points.shape[-1] != 2:
        raise ValueError("Expected points with shape (candidates, sensors, 2)")
    sensors = points.shape[1]
    choices = []
    valid_choices = []
    for matrix, offset in group:
        transformed = points @ matrix.T + offset
        if sensors > 1:
            order = np.lexsort((transformed[:, :, 1], transformed[:, :, 0]), axis=1)
            transformed = np.take_along_axis(transformed, order[:, :, None], axis=1)
            valid = np.ones(len(points), dtype=bool)
        else:
            x, y = transformed[:, 0, 0], transformed[:, 0, 1]
            valid = np.ones(len(points), dtype=bool)
            if flags[0]:
                valid &= x <= 0.5 + 1e-12
            if flags[1]:
                valid &= y <= 0.5 + 1e-12
            if flags[2]:
                valid &= y + 1e-12 >= x
        choices.append(transformed.reshape(len(points), -1))
        valid_choices.append(valid)

    choices = np.stack(choices)
    valid_choices = np.stack(valid_choices)
    if not np.all(np.any(valid_choices, axis=0)):
        raise ValueError("A symmetry orbit has no point in the fundamental region")
    sortable = np.where(valid_choices[:, :, None], choices, np.inf)
    keys = tuple(sortable[:, :, column] for column in reversed(range(sortable.shape[2])))
    best_operation = np.lexsort(keys, axis=0)[0]
    return choices[best_operation, np.arange(len(points))]


def random_candidates(count, sensors, buildings, group, flags, rng, box=None):
    bounds = ((box[0], box[1]), (box[2], box[3])) if box else ((0.0, 1.0), (0.0, 1.0))
    raw = np.asarray(sample_valid_points(
        buildings, bounds, count * sensors, rng
    )).reshape(count, sensors, 2)
    return canonical_points(raw, group, flags)


def grid_candidates(buildings, group, flags, box=None):
    coordinates = np.linspace(0.0, 1.0, 101)
    x, y = np.meshgrid(coordinates, coordinates)
    raw = np.column_stack((x.ravel(), y.ravel())).reshape(-1, 1, 2)
    canonical = np.unique(canonical_points(raw, group, flags), axis=0)
    return np.asarray([
        d for d in canonical
        if not is_in_building(d, buildings) and
        (box is None or box[0] - 1e-12 <= d[0] <= box[1] + 1e-12 and
         box[2] - 1e-12 <= d[1] <= box[3] + 1e-12)
    ])


def geometry_initial_points(buildings, group, flags):
    """Space-filling starts plus points just outside building corners."""
    raw = []
    for x in np.linspace(0.0, 1.0, 5):
        for y in np.linspace(0.0, 1.0, 5):
            raw.append((x, y))
    for x_min, y_min, x_max, y_max in buildings:
        for x_edge in (x_min, x_max):
            for y_edge in (y_min, y_max):
                for dx in (-0.01, 0.01, -0.03, 0.03):
                    for dy in (-0.01, 0.01, -0.03, 0.03):
                        raw.append((x_edge + dx, y_edge + dy))
    raw = np.clip(np.asarray(raw), 0.0, 1.0).reshape(-1, 1, 2)
    canonical = canonical_points(raw, group, flags)
    unique = []
    seen = set()
    for point in canonical:
        key = tuple(np.round(point, 10))
        if key not in seen and not is_in_building(point, buildings):
            seen.add(key)
            unique.append(point)
    return np.asarray(unique)


def make_optimizer(sensors, seed, kappa):
    dimensions = [Real(0.0, 1.0, name=f"{axis}{sensor + 1}")
                  for sensor in range(sensors) for axis in ("x", "y")]
    regressor = GaussianProcessRegressor(
        kernel=Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=2.5),
        alpha=1e-10, normalize_y=True, n_restarts_optimizer=3,
    )
    return Optimizer(
        dimensions=dimensions, base_estimator=regressor, acq_func="LCB",
        acq_func_kwargs={"kappa": kappa}, n_initial_points=0, random_state=seed,
    )


def save_checkpoint(path, locations, values, args, alpha, runtime, rng, complete):
    locations = np.asarray(locations, dtype=float).reshape(-1, args.sensors, 2)
    values = np.asarray(values, dtype=float)
    best_index = int(np.argmax(values))
    payload = dict(
        all_d=locations, all_sq=values,
        best_d=locations[best_index], best_sq=values[best_index],
        best_so_far=np.maximum.accumulate(values),
        building=args.b, sensors=args.sensors, alpha=alpha, noise=args.noise,
        samples=args.samples, seed=args.seed,
        bo_seed=args.bo_seed,
        Xsm=args.Xsm, Ysm=args.Ysm, Dsm=args.Dsm,
        n_calls=args.n_calls, n_initial_points=args.n_initial_points,
        n_candidates=args.n_candidates, kappa=args.kappa,
        geometry_initial=args.geometry_initial,
        box=np.asarray(args.box if args.box else (0.0, 1.0, 0.0, 1.0)),
        runtime_sec=runtime, complete=complete,
        rng_state=json.dumps(rng.bit_generator.state),
    )
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **payload)
    os.replace(temporary, path)


def run_alpha(experiment, buildings, group, args, alpha, data_dir):
    stem = (f"building={args.b}_sensors={args.sensors}_alpha={alpha:g}"
            f"_noise={args.noise}_samples={args.samples}_seed={args.seed}"
            f"_sym={args.Xsm},{args.Ysm},{args.Dsm}")
    if args.bo_seed != args.seed:
        stem += f"_bo_seed={args.bo_seed}"
    if args.geometry_initial:
        stem += "_geometry=1"
    if args.box:
        stem += "_box=" + ",".join(f"{value:g}" for value in args.box)
    path = data_dir / f"{stem}.npz"
    rng = np.random.default_rng(args.bo_seed + int(round(alpha * 1000)) + args.sensors * 10000)
    locations = []
    values = []
    previous_runtime = 0.0
    if path.exists():
        with np.load(path) as old:
            if (int(old["n_initial_points"]) != args.n_initial_points or
                int(old["n_candidates"]) != args.n_candidates or
                float(old["kappa"]) != args.kappa or
                int(old["samples"]) != args.samples or
                (int(old["bo_seed"]) if "bo_seed" in old.files else args.seed) != args.bo_seed or
                (bool(old["geometry_initial"]) if "geometry_initial" in old.files else False) != args.geometry_initial or
                not np.allclose(old["box"] if "box" in old.files else (0, 1, 0, 1),
                                args.box if args.box else (0, 1, 0, 1))):
                raise ValueError(f"BO settings differ from checkpoint: {path}")
            locations = old["all_d"].reshape(-1, 2 * args.sensors).tolist()
            values = old["all_sq"].tolist()
            previous_runtime = float(old["runtime_sec"])
            rng.bit_generator.state = json.loads(str(old["rng_state"]))
        if len(values) >= args.n_calls:
            print(f"Complete: {path}", flush=True)
            return path

    optimizer = make_optimizer(args.sensors, args.bo_seed, args.kappa)
    if len(values) >= args.n_initial_points:
        optimizer.tell(locations, [-value for value in values])
    fixed_grid = grid_candidates(buildings, group, (args.Xsm, args.Ysm, args.Dsm), args.box) \
        if args.sensors == 1 else None
    geometry_starts = geometry_initial_points(
        buildings, group, (args.Xsm, args.Ysm, args.Dsm)
    ) if args.geometry_initial else np.empty((0, 2))
    if args.box:
        geometry_starts = np.asarray([
            point for point in geometry_starts
            if args.box[0] <= point[0] <= args.box[1] and
               args.box[2] <= point[1] <= args.box[3]
        ]).reshape(-1, 2)
    start = time.monotonic()

    while len(values) < args.n_calls:
        if len(values) < args.n_initial_points:
            if len(values) < len(geometry_starts):
                candidate = geometry_starts[len(values)]
            else:
                candidate = random_candidates(
                    1, args.sensors, buildings, group,
                    (args.Xsm, args.Ysm, args.Dsm), rng, args.box
                )[0]
        else:
            pool = random_candidates(
                args.n_candidates, args.sensors, buildings, group,
                (args.Xsm, args.Ysm, args.Dsm), rng, args.box
            )
            if fixed_grid is not None:
                pool = np.vstack((pool, fixed_grid))
            pool = np.unique(pool, axis=0)
            means, stds = optimizer.models[-1].predict(pool, return_std=True)
            ranked = np.argsort(means - args.kappa * stds)
            visited = {tuple(np.round(d, 12)) for d in locations}
            candidate = next((pool[i] for i in ranked
                              if tuple(np.round(pool[i], 12)) not in visited), None)
            if candidate is None:
                raise RuntimeError("No unevaluated acquisition candidate")

        design = np.asarray(candidate).reshape(args.sensors, 2)
        if any(is_in_building(point, buildings) for point in design):
            raise ValueError(f"Proposed sensor inside a building: {design}")
        utilities = experiment.utils_batched(args.samples, design)
        score = float(opt_for_alpha(utilities, alpha))
        if not np.isfinite(score):
            raise ValueError(f"Nonfinite SQ at {design}")
        locations.append(np.asarray(candidate).tolist())
        values.append(score)
        if len(values) == args.n_initial_points:
            optimizer.tell(locations, [-value for value in values])
        elif len(values) > args.n_initial_points:
            optimizer.tell(np.asarray(candidate).tolist(), -score)
        runtime = previous_runtime + time.monotonic() - start
        save_checkpoint(path, locations, values, args, alpha, runtime, rng,
                        len(values) == args.n_calls)
        print(f"building={args.b} sensors={args.sensors} alpha={alpha:g} "
              f"[{len(values)}/{args.n_calls}] SQ={score:.6f} "
              f"best={max(values):.6f}", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b", type=int, required=True)
    parser.add_argument("--sensors", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--Xsm", action="store_true")
    parser.add_argument("--Ysm", action="store_true")
    parser.add_argument("--Dsm", action="store_true")
    parser.add_argument("--noise", type=float, default=1e-4)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--bo-seed", type=int, default=None,
                        help="BO search seed; Monte Carlo seed remains --seed")
    parser.add_argument("--geometry-initial", action="store_true",
                        help="Start one-sensor BO near domain and building geometry")
    parser.add_argument("--box", type=float, nargs=4, default=None,
                        metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
                        help="Optional one-sensor local search box")
    parser.add_argument("--alphas", type=float, nargs="+",
                        default=[0.0, 0.25, 0.5, 0.75, 0.9])
    parser.add_argument("--n-calls", type=int, default=30)
    parser.add_argument("--n-initial-points", type=int, default=8)
    parser.add_argument("--n-candidates", type=int, default=5000)
    parser.add_argument("--kappa", type=float, default=2.0)
    parser.add_argument("--phase", choices=("pilot", "final", "extended"), default="final")
    args = parser.parse_args()
    if args.bo_seed is None:
        args.bo_seed = args.seed
    if args.geometry_initial and args.sensors != 1:
        parser.error("--geometry-initial is only supported for one sensor")
    if args.box:
        x_min, x_max, y_min, y_max = args.box
        if args.sensors != 1 or not (0 <= x_min < x_max <= 1 and
                                    0 <= y_min < y_max <= 1):
            parser.error("--box requires one sensor and bounds within [0, 1]")
        if args.Xsm and x_max > 0.5 or args.Ysm and y_max > 0.5:
            parser.error("--box extends beyond the symmetry half-domain")
        if args.Dsm and y_min < x_max:
            parser.error("--box must satisfy y >= x for diagonal symmetry")
    if not (0 <= args.b <= 29 and args.samples > 0 and args.noise > 0 and
            0 < args.n_initial_points <= args.n_calls and args.n_candidates > 0 and
            args.kappa >= 0 and args.alphas and
            all(0 <= alpha < 1 for alpha in args.alphas)):
        parser.error("Invalid BO arguments")

    os.chdir(ROOT)  # The existing building loader uses relative paths.
    data_dir = ROOT / "data" / "buildings" / "sleeping_bo" / args.phase
    data_dir.mkdir(parents=True, exist_ok=True)
    buildings = load_buildings(args.b)
    experiment = Experiment(BuildingPrior(args.b), BuildingModel(args.b),
                            args.noise, args.seed)
    group = symmetry_group(args.Xsm, args.Ysm, args.Dsm)
    for alpha in args.alphas:
        run_alpha(experiment, buildings, group, args, alpha, data_dir)


if __name__ == "__main__":
    main()
