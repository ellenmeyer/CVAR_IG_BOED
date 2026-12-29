"""MPI bias and variance study of the no-reuse ratio estimator over N, M, or L."""

import argparse
import os
import sys
import time

import numpy as np
from mpi4py import MPI


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data", "reuse_study", "no_reuse_nml")

from src.oed2 import Experiment, opt_for_alpha
from src.modelPrior import GaussianModel, GaussianPrior
from src.analyticals import analyticalSQ


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vary", choices=("N", "M", "L"), required=True)
    p.add_argument("--values", type=int, nargs="+",
                   default=[1000, 5000, 10000, 50000])
    p.add_argument("--fixed", type=int, default=10000)
    p.add_argument("--d", type=float, default=3.0)
    p.add_argument("--noise", type=float, default=0.5)
    p.add_argument("--trials", type=int, default=500)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--alphas", type=float, nargs="+",
                   default=[0.0, 0.25, 0.5, 0.75, 0.9])
    p.add_argument("--m_prior", type=float, default=0.0)
    p.add_argument("--var_prior", type=float, default=2.0)
    p.add_argument("--output-dir", default=DATA_DIR)
    args = p.parse_args()
    if (args.fixed < 1 or args.trials < 2 or args.noise <= 0 or
            args.var_prior <= 0 or any(value < 1 for value in args.values)):
        p.error("fixed, values, noise, and prior variance must be positive; trials >= 2")
    if len(set(args.values)) != len(args.values):
        p.error("values must be distinct")
    if not args.alphas or any(not 0 <= alpha < 1 for alpha in args.alphas):
        p.error("alphas must lie in [0, 1)")
    return args


def config_for(args, value):
    config = {"N": args.fixed, "M": args.fixed, "L": args.fixed}
    config[args.vary] = value
    return config


def result_path(args, config):
    stem = (f"no_reuse_ratio_vary={args.vary}_N={config['N']}"
            f"_M={config['M']}_L={config['L']}_d={args.d}"
            f"_noise={args.noise}_trials={args.trials}_seed={args.seed}.npz")
    return os.path.join(args.output_dir, stem)


def main():
    args = parse_args()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    alphas = np.asarray(args.alphas, dtype=np.float64)

    prior = GaussianPrior(args.m_prior, args.var_prior)
    rng = np.random.default_rng(args.seed)
    trial_seeds = rng.integers(0, 2**32 - 1, size=args.trials,
                               dtype=np.uint64)
    true_sq = np.asarray([analyticalSQ(float(alpha), args.d,
                                       args.var_prior, args.noise)
                          for alpha in alphas])

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        existing = [result_path(args, config_for(args, value))
                    for value in args.values
                    if os.path.exists(result_path(args, config_for(args, value)))]
        if existing:
            print(f"Refusing to overwrite: {existing}", flush=True)
    else:
        existing = None
    existing = comm.bcast(existing, root=0)
    if existing:
        raise FileExistsError(existing[0])

    for value in args.values:
        config = config_for(args, value)
        local_estimates = np.zeros((args.trials, len(alphas)), dtype=np.float64)
        t0 = time.time()
        for k, trial_idx in enumerate(range(rank, args.trials, size)):
            exp = Experiment(prior, GaussianModel, args.noise,
                             int(trial_seeds[trial_idx]))
            utilities = exp.utils_batched_no_reuse_RATIO(
                config["N"], config["M"], config["L"], args.d)
            if not np.isfinite(utilities).all():
                print(f"Non-finite utilities at {config}, trial {trial_idx}",
                      flush=True)
                comm.Abort(1)
            for a_idx, alpha in enumerate(alphas):
                estimate = float(opt_for_alpha(utilities, float(alpha)))
                if not np.isfinite(estimate):
                    print(f"Non-finite estimate at {config}, trial {trial_idx}, "
                          f"alpha={alpha}", flush=True)
                    comm.Abort(1)
                local_estimates[trial_idx, a_idx] = estimate
            if rank == 0 and (k + 1) % 5 == 0:
                print(f"{args.vary}={value}: rank 0 completed {k + 1} "
                      f"local trials in {time.time() - t0:.1f} s", flush=True)

        estimates = (np.zeros_like(local_estimates) if rank == 0 else None)
        comm.Reduce(local_estimates, estimates, op=MPI.SUM, root=0)
        runtime_sec = comm.reduce(time.time() - t0, op=MPI.MAX, root=0)
        if rank == 0:
            path = result_path(args, config)
            partial_path = path + ".partial.npz"
            np.savez_compressed(
                partial_path, estimates=estimates,
                means=np.mean(estimates, axis=0),
                variances=np.var(estimates, axis=0),
                counts=np.full(len(alphas), args.trials, dtype=np.int64),
                true_sq=true_sq, alphas=alphas,
                N=config["N"], M=config["M"], L=config["L"],
                varying=args.vary, varied_value=value,
                method="no_reuse_RATIO", d=args.d, noise=args.noise,
                m_prior=args.m_prior, var_prior=args.var_prior,
                trials=args.trials, seed=args.seed, mpi_ranks=size,
                runtime_sec=runtime_sec)
            if os.path.exists(path):
                raise FileExistsError(path)
            os.replace(partial_path, path)
            print(f"Saved {path} | runtime {runtime_sec:.1f} s", flush=True)


if __name__ == "__main__":
    main()
