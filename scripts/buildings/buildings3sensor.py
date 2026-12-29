import os
import sys
import time
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skopt.learning import GaussianProcessRegressor
from skopt.learning.gaussian_process.kernels import Matern
from skopt.optimizer import Optimizer
from skopt.space import Real

# ---------------------------------------------------------
# paths
# ---------------------------------------------------------
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)
DATA_DIR = os.path.join(BASE_DIR, "data", "buildings", "bo_multi_sensor")
PLOT_DIR = os.path.join(BASE_DIR, "plots", "buildings", "bo_multi_sensor")

# ---------------------------------------------------------
# project imports
# ---------------------------------------------------------
from src.bo import load_buildings, sample_valid_points
from src.oed2 import Experiment, opt_for_alpha
from src.modelPrior import BuildingModel, BuildingPrior
from src.net import Net


# =========================================================
# CLI
# =========================================================
def parse_args():
    p = argparse.ArgumentParser(
        description="Bayesian optimization of N sensor locations in a building domain"
    )
    p.add_argument("--b", type=int, required=True) #building number
    p.add_argument("--noise", type=float, required=True)
    p.add_argument("--sensors", type=int, default=3) #number of sensor locations
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--samples", type=int, default=10000)
    p.add_argument(
        "--alphas", type=float, nargs="+",
        default=[0.0, 0.25, 0.5, 0.75, 0.9]
    )
    p.add_argument("--n-calls", type=int, default=30)
    p.add_argument("--n-initial-points", type=int, default=8)
    p.add_argument("--n-candidates", type=int, default=10000)
    p.add_argument("--kappa", type=float, default=1.0)
    args = p.parse_args()

    if args.sensors < 1 or args.samples < 1 or args.noise <= 0:
        p.error("sensors, samples, and noise must be positive")
    if args.n_initial_points < 1 or args.n_calls < args.n_initial_points:
        p.error("n-calls must be at least n-initial-points, which must be positive")
    if args.n_candidates < 1 or args.kappa < 0:
        p.error("n-candidates must be positive and kappa must be nonnegative")
    if not args.alphas or any(not 0 <= alpha < 1 for alpha in args.alphas):
        p.error("alphas must contain values in [0, 1)")
    return args


def run_bo(exp, alpha, args, buildings):
    """Optimize all sensor coordinates together using the existing SQ utility."""
    rng = np.random.default_rng(args.seed)
    bounds_2d = ((0.0, 1.0), (0.0, 1.0))
    dimensions = [Real(0.0, 1.0, name=f"{axis}{i+1}")
                  for i in range(args.sensors) for axis in ("x", "y")]
    gpr = GaussianProcessRegressor(
        kernel=Matern(length_scale=1.0,
                      length_scale_bounds=(1e-2, 1e2), nu=2.5),
        alpha=1e-10, normalize_y=True, n_restarts_optimizer=5,
    )
    optimizer = Optimizer(
        dimensions=dimensions, base_estimator=gpr, acq_func="LCB",
        acq_func_kwargs={"kappa": args.kappa}, n_initial_points=0,
        random_state=args.seed,
    )

    def evaluate(d):
        locations = np.asarray(d, dtype=float).reshape(args.sensors, 2)
        utilities = exp.utils_batched(args.samples, locations)
        sq = float(opt_for_alpha(utilities, alpha))
        if not np.isfinite(sq):
            raise ValueError(f"Non-finite SQ for sensor locations {locations}")
        return sq

    # Each group of N valid 2D points is one joint sensor placement.
    initial = np.asarray(
        sample_valid_points(buildings, bounds_2d,
                            args.n_initial_points * args.sensors, rng)
    ).reshape(args.n_initial_points, 2 * args.sensors)
    all_d = initial.tolist()
    all_sq = []
    for i, d in enumerate(all_d):
        sq = evaluate(d)
        all_sq.append(sq)
        print(f"alpha={alpha} [{i+1}/{args.n_calls}] SQ={sq:.6f} d={np.asarray(d).reshape(-1, 2)}", flush=True)
    optimizer.tell(all_d, [-sq for sq in all_sq])

    for i in range(args.n_initial_points, args.n_calls):
        candidates = np.asarray(
            sample_valid_points(buildings, bounds_2d,
                                args.n_candidates * args.sensors, rng)
        ).reshape(args.n_candidates, 2 * args.sensors)
        gp_model = optimizer.models[-1]
        means, stds = gp_model.predict(candidates, return_std=True)
        d = candidates[np.argmin(means - args.kappa * stds)].tolist()
        sq = evaluate(d)
        all_d.append(d)
        all_sq.append(sq)
        optimizer.tell(d, -sq)
        print(f"alpha={alpha} [{i+1}/{args.n_calls}] SQ={sq:.6f} d={np.asarray(d).reshape(-1, 2)}", flush=True)

    best_idx = int(np.argmax(all_sq))
    return {
        "best_d": np.asarray(all_d[best_idx]).reshape(args.sensors, 2),
        "best_sq": all_sq[best_idx],
        "all_d": np.asarray(all_d).reshape(args.n_calls, args.sensors, 2),
        "all_sq": np.asarray(all_sq),
    }


def plot_convergence(all_sq, alpha, path):
    iterations = np.arange(1, len(all_sq) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(iterations, all_sq, "o--", alpha=0.6, label="SQ at each evaluation")
    ax.plot(iterations, np.maximum.accumulate(all_sq), "r-",
            linewidth=2, label="Best SQ so far")
    ax.set_xlabel("BO evaluation")
    ax.set_ylabel("SQ")
    ax.set_title(f"Convergence, alpha = {alpha}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# =========================================================
# MAIN
# =========================================================
def main():
    args = parse_args()
    os.chdir(BASE_DIR) # BuildingModel and load_buildings use relative paths.
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    buildings = load_buildings(args.b)
    prior = BuildingPrior(args.b)
    model = BuildingModel(args.b)
    exp = Experiment(prior, model, args.noise, args.seed)

    for alpha in args.alphas:
        stem = (
            f"building={args.b}_sensors={args.sensors}_alpha={alpha}"
            f"_noise={args.noise}_samples={args.samples}"
            f"_seed={args.seed}_calls={args.n_calls}"
            f"_initial={args.n_initial_points}_candidates={args.n_candidates}"
            f"_kappa={args.kappa}"
        )
        path = os.path.join(DATA_DIR, f"{stem}.npz")
        plot_path = os.path.join(PLOT_DIR, f"{stem}.png")
        if os.path.exists(path) or os.path.exists(plot_path):
            raise FileExistsError(f"BO result or plot already exists: {stem}")
        t0 = time.time()
        results = run_bo(exp, alpha, args, buildings)
        runtime = time.time() - t0
        np.savez_compressed(
            path, **results, alpha=alpha, building=args.b,
            sensors=args.sensors, noise=args.noise, samples=args.samples,
            seed=args.seed, n_calls=args.n_calls,
            n_initial_points=args.n_initial_points,
            n_candidates=args.n_candidates, kappa=args.kappa,
            runtime_sec=runtime,
        )
        plot_convergence(results["all_sq"], alpha, plot_path)
        print(f"Saved: {path}")
        print(f"Saved: {plot_path}")
        print(f"Best SQ: {results['best_sq']:.6f}")
        print(f"Best sensor locations:\n{results['best_d']}", flush=True)


if __name__ == "__main__":
    main()
