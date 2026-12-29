"""MPI EIG study for the linear Gaussian problem, saved after each sample size.

Example: mpiexec -n 8 python scripts/bias_variance_studies/eig_vs_n_fast_mpi_memory.py
"""

import os
import sys
import time
import argparse
import numpy as np
from mpi4py import MPI


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data", "reuse_study")

from src.oed2 import Experiment
from src.modelPrior import GaussianModel, GaussianPrior


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--d", type=float, default=3.0)
    p.add_argument("--noise", type=float, default=0.5,
                   help="Observation noise variance")
    p.add_argument("--trials", type=int, default=1000)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--samples", type=int, nargs="+",
                   default=[5000, 10000, 50000, 100000])
    p.add_argument("--m_prior", type=float, default=0.0)
    p.add_argument("--var_prior", type=float, default=2.0)
    args = p.parse_args()
    if args.noise <= 0 or args.var_prior <= 0 or args.trials < 1:
        p.error("noise, var_prior, and trials must be positive")
    if not args.samples or any(n < 1 for n in args.samples):
        p.error("all sample sizes must be positive")
    if len(set(args.samples)) != len(args.samples):
        p.error("sample sizes must be distinct")
    return args


def main():
    args = parse_args()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    prior = GaussianPrior(args.m_prior, args.var_prior)
    rng = np.random.default_rng(args.seed)
    trial_seeds = rng.integers(0, 2**32 - 1, size=args.trials,
                               dtype=np.uint64)

    if rank == 0:
        os.makedirs(DATA_DIR, exist_ok=True)

    for N in args.samples:
        local_sum = np.zeros(1, dtype=np.float64)
        local_sumsq = np.zeros(1, dtype=np.float64)
        local_count = np.zeros(1, dtype=np.int64)
        t0 = time.time()

        for k, trial_idx in enumerate(range(rank, args.trials, size)):
            exp = Experiment(prior, GaussianModel, args.noise,
                             int(trial_seeds[trial_idx]))
            eig = exp.EIG_batched(N, args.d)
            local_sum[0] += eig
            local_sumsq[0] += eig * eig
            local_count[0] += 1
            if rank == 0 and (k + 1) % 10 == 0:
                print(f"[rank0] N={N}: completed {k + 1} local trials",
                      flush=True)

        global_sum = np.zeros_like(local_sum)
        global_sumsq = np.zeros_like(local_sumsq)
        global_count = np.zeros_like(local_count)
        comm.Reduce(local_sum, global_sum, op=MPI.SUM, root=0)
        comm.Reduce(local_sumsq, global_sumsq, op=MPI.SUM, root=0)
        comm.Reduce(local_count, global_count, op=MPI.SUM, root=0)
        runtime_max = comm.reduce(time.time() - t0, op=MPI.MAX, root=0)

        if rank == 0:
            means = global_sum / global_count
            variances = global_sumsq / global_count - means**2
            fname = (f"eig_vs_n_fast_memory_d={args.d}_noise={args.noise}"
                     f"_trials={args.trials}_samples={[N]}.npz")
            path = os.path.join(DATA_DIR, fname)
            np.savez_compressed(
                path, means=means, variances=variances, counts=global_count,
                sample_sizes=np.array([N], dtype=np.int64), d=args.d,
                noise=args.noise, trials=args.trials, seed=args.seed,
                m_prior=args.m_prior, var_prior=args.var_prior,
                mpi_ranks=size, runtime_sec=runtime_max,
            )
            print(f"Saved {path}: mean={means[0]}, variance={variances[0]}",
                  flush=True)


if __name__ == "__main__":
    main()
