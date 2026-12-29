"""Measure SQ runtime versus N for the three Gaussian reuse methods.

Run from any directory, for example:
    python scripts/time/runtime_vs_n.py --trials 100

Each timing includes utility generation and the alpha optimization, matching
the SQ calls in scripts/testing/oed_timer_tester.py. Results are checkpointed
after every measurement, so an interrupted run can be resumed with --resume.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from src.modelPrior import GaussianModel, GaussianPrior
from src.oed2 import Experiment, opt_for_alpha


DATA_DIR = BASE_DIR / "data" / "time"
METHODS = ("no_reuse_ratio", "some_reuse", "all_reuse")


def utility(exp, method, n, d):
    if method == "no_reuse_ratio":
        return exp.utils_batched_no_reuse_RATIO(n, n, n, d)
    if method == "some_reuse":
        return exp.utils_batched_some_reuse(n, n, d)
    return exp.utils_batched(n, d)


def save(path, args, seeds, seconds, estimates):
    temp_path = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temp_path,
        sample_sizes=np.asarray(args.samples, dtype=np.int64),
        methods=np.asarray(METHODS),
        seeds=seeds,
        seconds=seconds,
        estimates=estimates,
        alpha=args.alpha,
        d=args.d,
        noise=args.noise,
        m_prior=args.m_prior,
        var_prior=args.var_prior,
        trials=args.trials,
        trials_per_n=np.asarray(args.trials_per_n, dtype=np.int64),
        seed=args.seed,
    )
    os.replace(temp_path, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, nargs="+", default=[1000, 5000, 10000, 50000])
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--trials-per-n", type=int, nargs="+",
                        help="Trial counts matching --samples; overrides --trials")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--d", type=float, default=3.0)
    parser.add_argument("--noise", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--m-prior", type=float, default=0.0)
    parser.add_argument("--var-prior", type=float, default=2.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.trials_per_n is None:
        args.trials_per_n = [args.trials] * len(args.samples)
    if len(args.trials_per_n) != len(args.samples):
        parser.error("--trials-per-n must have one count for each sample size")
    if args.trials < 1 or any(n < 1 for n in args.samples) or any(t < 1 for t in args.trials_per_n):
        parser.error("trials and sample sizes must be positive")
    if not 0 <= args.alpha < 1 or args.noise <= 0 or args.var_prior <= 0:
        parser.error("require 0 <= alpha < 1 and positive variances")
    if len(set(args.samples)) != len(args.samples):
        parser.error("sample sizes must be unique")

    args.trials = max(args.trials_per_n)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    trial_label = "-".join(map(str, args.trials_per_n))
    output = args.output or DATA_DIR / (
        f"runtime_vs_n_d={args.d}_noise={args.noise}_alpha={args.alpha}"
        f"_trials={trial_label}.npz"
    )
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    seeds = np.random.default_rng(args.seed).integers(
        0, 2**32, size=args.trials, dtype=np.uint64
    )
    shape = (len(args.samples), args.trials, len(METHODS))
    seconds = np.full(shape, np.nan)
    estimates = np.full(shape, np.nan)

    if args.resume:
        with np.load(output) as saved:
            for key, expected in (
                ("sample_sizes", args.samples), ("methods", METHODS),
                ("seeds", seeds), ("alpha", args.alpha), ("d", args.d),
                ("noise", args.noise), ("m_prior", args.m_prior),
                ("var_prior", args.var_prior), ("trials", args.trials),
                ("trials_per_n", args.trials_per_n),
            ):
                if not np.array_equal(saved[key], expected):
                    raise ValueError(f"Cannot resume: {key} differs in {output}")
            seconds = saved["seconds"].copy()
            estimates = saved["estimates"].copy()
    elif output.exists():
        parser.error(f"Output exists: {output}; use --resume or --output")

    prior = GaussianPrior(args.m_prior, args.var_prior)
    # Run each N from smallest to largest; rotate method order by trial so
    # systematic changes in the machine do not always favor one method.
    for n_idx, n in enumerate(args.samples):
        for trial in range(args.trials_per_n[n_idx]):
            order = np.roll(np.arange(len(METHODS)), trial % len(METHODS))
            for method_idx in order:
                if np.isfinite(seconds[n_idx, trial, method_idx]):
                    continue
                method = METHODS[method_idx]
                exp = Experiment(prior, GaussianModel, args.noise, int(seeds[trial]))
                start = time.perf_counter()
                value = opt_for_alpha(utility(exp, method, n, args.d), args.alpha)
                elapsed = time.perf_counter() - start
                seconds[n_idx, trial, method_idx] = elapsed
                estimates[n_idx, trial, method_idx] = value
                save(output, args, seeds, seconds, estimates)
                print(f"N={n} trial={trial + 1}/{args.trials_per_n[n_idx]} {method}: {elapsed:.3f} s", flush=True)

    print(f"Saved {output}")


if __name__ == "__main__":
    main()
