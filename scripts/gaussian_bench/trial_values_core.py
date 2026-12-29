"""Shared implementation for the trial-preserving Gaussian MPI studies."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
from mpi4py import MPI


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.modelPrior import GaussianModel, GaussianPrior
from src.oed2 import Experiment, opt_for_alpha


DATA_DIR = ROOT / "data" / "gaussian_bench" / "trial_values"


def main(estimator):
    p = argparse.ArgumentParser()
    p.add_argument("--noise", type=float, required=True)
    p.add_argument("--N", type=int, nargs="+", default=[500, 1000])
    p.add_argument("--trials", type=int, default=1000)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--d-min", type=float, default=0.0)
    p.add_argument("--d-max", type=float, default=3.0)
    p.add_argument("--d-points", type=int, default=101)
    p.add_argument("--alphas", type=float, nargs="+",
                   default=[0.0, 0.25, 0.5, 0.75, 0.9])
    p.add_argument("--m_prior", type=float, default=0.0)
    p.add_argument("--var_prior", type=float, default=2.0)
    p.add_argument("--local-rank", type=int, default=0)
    p.add_argument("--local-size", type=int, default=1)
    args = p.parse_args()

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    if args.local_size > 1:
        if size != 1 or not (0 <= args.local_rank < args.local_size):
            raise ValueError("Local workers require one MPI rank per process")
        rank, size = args.local_rank, args.local_size
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    d_values = np.linspace(args.d_min, args.d_max, args.d_points)
    alphas = np.asarray(args.alphas)
    trial_seeds = np.random.default_rng(args.seed).integers(
        0, 2**32 - 1, size=args.trials, dtype=np.uint64)
    indices = np.arange(rank, args.trials, size, dtype=np.int64)
    prior = GaussianPrior(args.m_prior, args.var_prior)

    for N in args.N:
        path = DATA_DIR / (f"{estimator}_N={N}_noise={args.noise}"
                           f"_trials={args.trials}_rank={rank:03d}.npz")
        if path.exists():
            raise FileExistsError(path)
        shape = (len(indices), len(d_values))
        if estimator == "sq":
            shape += (len(alphas),)
        values = np.empty(shape, dtype=np.float64)
        t0 = time.time()
        for local_i, trial_i in enumerate(indices):
            exp = Experiment(prior, GaussianModel, args.noise,
                             int(trial_seeds[trial_i]))
            for d_i, d in enumerate(d_values):
                if estimator == "sq":
                    util = exp.utils_batched(N, d)
                    values[local_i, d_i] = [
                        opt_for_alpha(util, a) for a in alphas]
                else:
                    values[local_i, d_i] = exp.EIG_batched(N, d)
            if local_i % 10 == 0:
                print(f"{estimator} N={N} noise={args.noise} rank={rank} "
                      f"trial={local_i + 1}/{len(indices)}", flush=True)
        np.savez_compressed(
            path, values=values, trial_indices=indices,
            trial_seeds=trial_seeds[indices], d_values=d_values,
            alphas=alphas if estimator == "sq" else np.array([]),
            N=N, noise=args.noise, trials=args.trials, seed=args.seed,
            mpi_ranks=comm.Get_size(), local_workers=args.local_size,
            runtime_sec=time.time() - t0,
            m_prior=args.m_prior, var_prior=args.var_prior)
        print(f"Saved {path}", flush=True)
        if args.local_size == 1:
            comm.Barrier()

