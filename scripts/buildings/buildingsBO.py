"""Run building-aware Bayesian optimization for one building and several alphas."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.bo import load_buildings, plot_results_2d, run_bayesian_optimization_2d
from src.modelPrior import BuildingModel, BuildingPrior
from src.net import Net  # Required by the existing serialized building models.
from src.oed2 import Experiment, opt_for_alpha


class FastBuildingExperiment(Experiment):
    """Reuse the same Monte Carlo draws with a narrow Gaussian likelihood window.

    For the scalar building response, points over eight noise standard deviations
    from an observation have negligible likelihood. Sorting predictions avoids
    constructing the full 10,000-by-10,000 likelihood matrix for each BO call.
    """

    def SQ(self, alpha, N, d):
        theta = self.prior(N, self.seeds[0])
        predictions = np.asarray(self.eval_model(theta, d)).ravel()
        noise_rng = np.random.default_rng(self.seeds[1])
        observations = predictions + noise_rng.normal(0, self.std_noise, size=N)
        sorted_predictions = np.sort(predictions)
        radius = 8 * self.std_noise
        left = np.searchsorted(sorted_predictions, observations - radius)
        right = np.searchsorted(sorted_predictions, observations + radius)
        log_const = 0.5 * np.log(2 * np.pi * self.var_noise)
        utilities = np.empty(N)

        for i, y in enumerate(observations):
            # Handle exceptionally remote observations without truncating them.
            if left[i] == right[i]:
                deltas = y - sorted_predictions
            else:
                deltas = y - sorted_predictions[left[i]:right[i]]
            loglikes = -0.5 * deltas**2 / self.var_noise - log_const
            logsum = logsumexp(loglikes)
            weights = np.exp(loglikes - logsum)
            utilities[i] = np.sum(weights * loglikes) - (logsum - np.log(N))

        return opt_for_alpha(utilities, alpha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b", type=int, required=True, help="Building number")
    parser.add_argument("--alphas", nargs="+", type=float,
                        default=[0.0, 0.25, 0.5, 0.75, 0.9])
    parser.add_argument("--noise", type=float, default=1e-4)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2457)
    parser.add_argument("--n-calls", type=int, default=30)
    parser.add_argument("--n-initial-points", type=int, default=8)
    parser.add_argument("--kappa", type=float, default=1.0)
    parser.add_argument("--n-candidates", type=int, default=10000)
    parser.add_argument("--force", action="store_true", help="Recompute completed runs")
    parser.add_argument("--show", action="store_true", help="Display each convergence plot")
    args = parser.parse_args()

    if args.samples < 1 or args.noise <= 0 or args.n_calls < args.n_initial_points:
        parser.error("samples and noise must be positive; n-calls must be at least n-initial-points")
    if args.n_initial_points < 1 or args.n_candidates < 1:
        parser.error("n-initial-points and n-candidates must be positive")
    if any(not 0 <= alpha < 1 for alpha in args.alphas):
        parser.error("all alpha values must be in [0, 1)")

    layout = ROOT / "buildings(1)" / f"buildings_{args.b} (1).txt"
    model_file = ROOT / "buildings(1)" / f"diff_net_buildings_{args.b} (1).pt"
    for path in (layout, model_file):
        if not path.exists():
            parser.error(f"Required building input is missing: {path}")

    data_dir = ROOT / "data" / "buildings" / "bo"
    plot_dir = ROOT / "plots" / "buildings" / "bo"
    data_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    prior = BuildingPrior(args.b)
    model = BuildingModel(args.b)
    experiment = FastBuildingExperiment(prior, model, args.noise, args.seed)
    buildings = load_buildings(args.b)

    for alpha in args.alphas:
        stem = (f"building_{args.b}_BO_alpha_{alpha}"
                f"_noise_{args.noise}_samples_{args.samples}_seed_{args.seed}")
        data_path = data_dir / f"{stem}.npz"
        plot_path = plot_dir / f"{stem}.png"
        if data_path.exists() and plot_path.exists() and not args.force:
            with np.load(data_path, allow_pickle=True) as previous:
                if ("n_calls" in previous.files and
                    int(previous["n_calls"]) == args.n_calls and
                    int(previous["n_initial_points"]) == args.n_initial_points and
                    int(previous["n_candidates"]) == args.n_candidates and
                    float(previous["kappa"]) == args.kappa):
                    print(f"Already complete: {data_path}", flush=True)
                    continue

        results = run_bayesian_optimization_2d(
            experiment=experiment, al=alpha, N=args.samples,
            bounds_2d=((0.0, 1.0), (0.0, 1.0)), building_num=args.b,
            n_calls=args.n_calls, n_initial_points=args.n_initial_points,
            kappa=args.kappa, n_candidates=args.n_candidates,
            random_state=args.seed, verbose=True,
        )
        all_d = np.asarray(results["all_d"], dtype=float)
        all_sq = np.asarray(results["all_sq"], dtype=float)
        best_idx = int(np.argmax(all_sq))
        best_d = all_d[best_idx]
        best_sq = all_sq[best_idx]
        if not np.isfinite(all_sq).all() or any(
            np.any((all_d[:, 0] >= b[0]) & (all_d[:, 0] <= b[2]) &
                   (all_d[:, 1] >= b[1]) & (all_d[:, 1] <= b[3]))
            for b in buildings
        ):
            raise ValueError(f"Invalid BO result for building {args.b}, alpha {alpha}")

        np.savez_compressed(
            data_path, best_d=best_d, best_sq=best_sq,
            all_d=all_d, all_sq=all_sq, building=args.b, alpha=alpha,
            noise=args.noise, samples=args.samples, seed=args.seed,
            n_calls=args.n_calls, n_initial_points=args.n_initial_points,
            kappa=args.kappa, n_candidates=args.n_candidates,
        )
        fig = plot_results_2d(results, alpha)
        fig.savefig(plot_path, dpi=300, bbox_inches="tight")
        print(f"Saved {data_path}\nSaved {plot_path}", flush=True)
        if args.show:
            plt.show()
        plt.close(fig)


if __name__ == "__main__":
    main()
