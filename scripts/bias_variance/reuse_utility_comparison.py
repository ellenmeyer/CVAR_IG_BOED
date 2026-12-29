"""Save Gaussian utility samples from the four reuse methods in oed3.py.

N=M=L for methods with inner samples. Each saved realization contains exactly
N utilities because subtract=0. The same outer seed is used by every method.
"""

import argparse
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.modelPrior import GaussianModel, GaussianPrior
from src.oed3 import Experiment


OUT = ROOT / "data" / "new_bias_variance" / "reuse_utility_comparison"
METHODS = ("utils", "utils_some_reuse", "utils_no_reuse_RATIO",
           "utils_analytical")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d", type=float, default=3.0)
    parser.add_argument("--var-noise", type=float, nargs="+", default=(0.5, 0.0001))
    parser.add_argument("--samples", type=int, nargs="+", default=(500, 1000, 5000, 10000))
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--batch-size", type=int, default=256)
    return parser.parse_args()


def generate(N, d, noise, seed, batch_size):
    exp = Experiment(GaussianPrior(0, 2), GaussianModel, noise, seed)
    samples = {
        "utils": exp.utils_batched(N, d, 0, batch_size),
        "utils_some_reuse": exp.utils_batched_some_reuse(N, N, d, 0, batch_size),
        "utils_no_reuse_RATIO": exp.utils_batched_no_reuse_RATIO(
            N, N, N, d, 0, batch_size),
        "utils_analytical": exp.utils_analytical(N, d, 0),
    }
    for name, values in samples.items():
        samples[name] = np.asarray(values, dtype=float).reshape(-1)
        if samples[name].shape != (N,):
            raise ValueError(f"{name} returned {samples[name].shape}, expected ({N},)")
    return samples


def main():
    args = parse_args()
    if args.trials < 1 or args.batch_size < 1 or any(N < 1 for N in args.samples):
        raise ValueError("Trials, batch size, and sample sizes must be positive")
    if any(noise <= 0 for noise in args.var_noise):
        raise ValueError("Noise variances must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    trial_seeds = np.arange(args.seed, args.seed + args.trials, dtype=np.uint64)

    for noise in args.var_noise:
        for N in args.samples:
            path = OUT / (f"reuse_utilities_raw_N={N}_d={args.d:g}_"
                          f"noise={noise:g}_trials={args.trials}.npz")
            if path.exists():
                print(f"Already saved {path}", flush=True)
                continue
            arrays = {name: np.empty((args.trials, N), dtype=float) for name in METHODS}
            for trial, seed in enumerate(trial_seeds):
                samples = generate(N, args.d, noise, int(seed), args.batch_size)
                for name in METHODS:
                    arrays[name][trial] = samples[name]
                print(f"noise={noise:g}, N={N:,}, trial={trial + 1}/{args.trials}",
                      flush=True)

            finite_counts = np.array([np.isfinite(arrays[name]).sum() for name in METHODS])
            means = np.array([arrays[name].mean() if finite_counts[i] == arrays[name].size
                              else np.nan for i, name in enumerate(METHODS)])
            variances = np.array([arrays[name].var() if finite_counts[i] == arrays[name].size
                                  else np.nan for i, name in enumerate(METHODS)])
            np.savez_compressed(path, **arrays, methods=np.array(METHODS),
                                means=means, variances=variances,
                                finite_counts=finite_counts, N=N, d=args.d,
                                var_noise=noise, var_prior=2.0, trials=args.trials,
                                seed=args.seed, trial_seeds=trial_seeds,
                                batch_size=args.batch_size)
            print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
