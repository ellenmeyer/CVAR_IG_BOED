"""Compare utils_batched batch sizes on the linear Gaussian benchmark.

Example:
    mpiexec -n 8 .venv/bin/python scripts/gaussian_bench/compare_utils_batch_sizes.py \
        --noise 0.5 --d-points 101
"""

import argparse
import os
import sys
import time

import numpy as np
from mpi4py import MPI


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DATA_DIR = os.path.join(BASE_DIR, "data", "gaussian_bench")
sys.path.append(BASE_DIR)

from src.oed2 import Experiment, opt_for_alpha
from src.modelPrior import GaussianModel, GaussianPrior


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--noise", type=float, required=True)
    p.add_argument("--N", type=int, nargs="+", default=[500, 1000])
    p.add_argument("--d-min", type=float, default=0.0)
    p.add_argument("--d-max", type=float, default=3.0)
    p.add_argument("--d-points", type=int, default=1001)
    p.add_argument("--trials", type=int, default=1000)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--alphas", type=float, nargs="+",
                   default=[0.0, 0.25, 0.5, 0.75, 0.9])
    p.add_argument("--m_prior", type=float, default=0.0)
    p.add_argument("--var_prior", type=float, default=2.0)
    p.add_argument("--output-dir", default=DATA_DIR)
    return p.parse_args()


def main():
    args = parse_args()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    d_values = np.linspace(args.d_min, args.d_max, args.d_points)
    alphas = np.asarray(args.alphas, dtype=np.float64)
    batch_sizes = np.array([128, 256])
    prior = GaussianPrior(args.m_prior, args.var_prior)
    trial_seeds = np.random.default_rng(args.seed).integers(
        0, 2**32 - 1, size=args.trials, dtype=np.uint64
    )

    for N in args.N:
        shape = (len(d_values), len(alphas), len(batch_sizes))
        local_sum = np.zeros(shape)
        local_sumsq = np.zeros(shape)
        local_diff_sum = np.zeros(shape[:2])
        local_diff_sumsq = np.zeros(shape[:2])
        local_max_abs_diff = np.zeros(shape[:2])
        local_max_abs_util_diff = np.zeros(len(d_values))
        local_batch_runtime = np.zeros(len(batch_sizes))
        local_count = 0
        t0 = time.time()

        for trial_idx in range(rank, args.trials, size):
            exp = Experiment(prior, GaussianModel, args.noise,
                             int(trial_seeds[trial_idx]))
            for d_idx, d in enumerate(d_values):
                values = np.empty((len(alphas), len(batch_sizes)))
                utilities = []
                for b_idx, batch_size in enumerate(batch_sizes):
                    batch_t0 = time.perf_counter()
                    util = exp.utils_batched(N, d, batch_size=int(batch_size))
                    local_batch_runtime[b_idx] += time.perf_counter() - batch_t0
                    utilities.append(util)
                    for a_idx, alpha in enumerate(alphas):
                        values[a_idx, b_idx] = opt_for_alpha(util, alpha)

                local_sum[d_idx] += values
                local_sumsq[d_idx] += values**2
                diff = values[:, 1] - values[:, 0]
                local_diff_sum[d_idx] += diff
                local_diff_sumsq[d_idx] += diff**2
                local_max_abs_diff[d_idx] = np.maximum(
                    local_max_abs_diff[d_idx], np.abs(diff)
                )
                local_max_abs_util_diff[d_idx] = max(
                    local_max_abs_util_diff[d_idx],
                    np.max(np.abs(utilities[1] - utilities[0]))
                )
            local_count += 1
            if rank == 0:
                print(f"N={N}: finished trial {trial_idx}", flush=True)

        runtime_local = time.time() - t0
        global_sum = np.zeros_like(local_sum)
        global_sumsq = np.zeros_like(local_sumsq)
        global_diff_sum = np.zeros_like(local_diff_sum)
        global_diff_sumsq = np.zeros_like(local_diff_sumsq)
        global_max_abs_diff = np.zeros_like(local_max_abs_diff)
        global_max_abs_util_diff = np.zeros_like(local_max_abs_util_diff)
        global_batch_runtime = np.zeros_like(local_batch_runtime)
        comm.Reduce(local_sum, global_sum, op=MPI.SUM, root=0)
        comm.Reduce(local_sumsq, global_sumsq, op=MPI.SUM, root=0)
        comm.Reduce(local_diff_sum, global_diff_sum, op=MPI.SUM, root=0)
        comm.Reduce(local_diff_sumsq, global_diff_sumsq, op=MPI.SUM, root=0)
        comm.Reduce(local_max_abs_diff, global_max_abs_diff, op=MPI.MAX, root=0)
        comm.Reduce(local_max_abs_util_diff, global_max_abs_util_diff,
                    op=MPI.MAX, root=0)
        comm.Reduce(local_batch_runtime, global_batch_runtime,
                    op=MPI.SUM, root=0)
        count = comm.reduce(local_count, op=MPI.SUM, root=0)
        runtime_sec = comm.reduce(runtime_local, op=MPI.MAX, root=0)

        if rank == 0:
            means = global_sum / count
            variances = np.maximum(global_sumsq / count - means**2, 0)
            diff_mean = global_diff_sum / count
            diff_variance = np.maximum(
                global_diff_sumsq / count - diff_mean**2, 0
            )
            os.makedirs(args.output_dir, exist_ok=True)
            path = os.path.join(
                args.output_dir,
                f"utils_batch_comparison_N={N}_noise={args.noise}"
                f"_trials={args.trials}_dpoints={args.d_points}.npz"
            )
            np.savez_compressed(
                path, means=means, variances=variances,
                diff_mean=diff_mean, diff_variance=diff_variance,
                max_abs_diff=global_max_abs_diff,
                max_abs_util_diff=global_max_abs_util_diff,
                d_values=d_values, alphas=alphas, batch_sizes=batch_sizes,
                N=N, noise=args.noise, trials=count, seed=args.seed,
                mpi_ranks=size, runtime_sec=runtime_sec,
                batch_runtime_sec=global_batch_runtime,
            )
            print(f"Saved: {path}")
            print(f"Max |superquantile difference|: "
                  f"{np.max(global_max_abs_diff):.6g}")
            print(f"Max |utility difference|: "
                  f"{np.max(global_max_abs_util_diff):.6g}")
            print(f"Runtime: {runtime_sec:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()
