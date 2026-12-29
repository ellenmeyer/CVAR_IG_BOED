# 1D version of scripts/gaussian_bench/reuse_only.py

import os
import sys
import time
import argparse
import numpy as np
from mpi4py import MPI

# ---------------------------------------------------------
# paths
# ---------------------------------------------------------
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_DIR = os.path.join(BASE_DIR, "data", "1d")
os.makedirs(DATA_DIR, exist_ok=True)

# ---------------------------------------------------------
# project imports
# ---------------------------------------------------------
from src.oed2 import Experiment, opt_for_alpha
from src.modelPrior import TestModel_1D, UniformPrior


# =========================================================
# CLI
# =========================================================
def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument("--noise", type=float, required=True)

    p.add_argument("--N", type=int, default=10000)

    p.add_argument("--d-min", type=float, default=0.0)
    p.add_argument("--d-max", type=float, default=1.0)
    p.add_argument("--d-points", type=int, default=101)

    p.add_argument("--trials", type=int, default=1000)
    p.add_argument("--seed", type=int, default=2457)

    p.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 0.75, 0.9]
    )

    p.add_argument("--a", type=float, default=0.0)
    p.add_argument("--b", type=float, default=1.0)
    p.add_argument("--output-dir", default=DATA_DIR)

    return p.parse_args()


# =========================================================
# MAIN
# =========================================================
def main():

    args = parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    alphas = np.asarray(args.alphas, dtype=np.float64)

    d_values = np.linspace(
        args.d_min,
        args.d_max,
        args.d_points,
        dtype=np.float64
    )

    n_d = len(d_values)
    n_alpha = len(alphas)

    shape = (n_d, n_alpha)

    prior = UniformPrior(
        args.a,
        args.b
    )

    model = TestModel_1D

    rng = np.random.default_rng(args.seed)

    trial_seeds = rng.integers(
        0,
        2**32 - 1,
        size=args.trials,
        dtype=np.uint64
    )

    local_trials = range(rank, args.trials, size)

    # -----------------------------------------------------
    # accumulators
    # -----------------------------------------------------
    local_sum = np.zeros(shape, dtype=np.float64)
    local_sumsq = np.zeros(shape, dtype=np.float64)
    local_count = np.zeros(shape, dtype=np.int64)

    # -----------------------------------------------------
    # run
    # -----------------------------------------------------
    t0 = time.time()

    for k, trial_idx in enumerate(local_trials):

        seed = int(trial_seeds[trial_idx])

        exp = Experiment(
            prior,
            model,
            args.noise,
            seed
        )

        if rank == 0:
            print(
                f"[rank0] starting trial {trial_idx}",
                flush=True
            )

        for d_idx, d in enumerate(d_values):

            util = exp.utils_batched(
                args.N,
                d
            )

            for a_idx, alpha in enumerate(alphas):

                val = opt_for_alpha(
                    util,
                    alpha
                )

                local_sum[d_idx, a_idx] += val
                local_sumsq[d_idx, a_idx] += val * val
                local_count[d_idx, a_idx] += 1

            if rank == 0 and d_idx % 100 == 0:
                print(
                    f"[rank0] trial {trial_idx}: "
                    f"d={d_idx}/{n_d}",
                    flush=True
                )

        if rank == 0:
            print(
                f"[rank0] finished trial {trial_idx}",
                flush=True
            )

    runtime_local = time.time() - t0

    # -----------------------------------------------------
    # reductions
    # -----------------------------------------------------
    global_sum = np.zeros_like(local_sum)
    global_sumsq = np.zeros_like(local_sumsq)
    global_count = np.zeros_like(local_count)

    comm.Reduce(
        local_sum,
        global_sum,
        op=MPI.SUM,
        root=0
    )

    comm.Reduce(
        local_sumsq,
        global_sumsq,
        op=MPI.SUM,
        root=0
    )

    comm.Reduce(
        local_count,
        global_count,
        op=MPI.SUM,
        root=0
    )

    runtime_max = comm.reduce(
        runtime_local,
        op=MPI.MAX,
        root=0
    )

    # -----------------------------------------------------
    # finalize
    # -----------------------------------------------------
    if rank == 0:

        means = global_sum / global_count

        variances = (
            global_sumsq / global_count
            - means**2
        )

        fname = (
            f"reuse_only_vs_d_1d"
            f"_N={args.N}"
            f"_noise={args.noise}"
            f"_trials={args.trials}.npz"
        )

        os.makedirs(args.output_dir, exist_ok=True)
        path = os.path.join(
            args.output_dir,
            fname
        )

        np.savez_compressed(
            path,
            means=means,
            variances=variances,
            counts=global_count,
            d_values=d_values,
            alphas=alphas,
            N=args.N,
            noise=args.noise,
            seed=args.seed,
            a=args.a,
            b=args.b,
            trials=args.trials,
            mpi_ranks=size,
            runtime_sec=runtime_max,
        )

        print("\n==============================")
        print("DONE")
        print("Saved:", path)
        print("Means shape:", means.shape)
        print("Runtime:", runtime_max)
        print("==============================")


if __name__ == "__main__":
    main()
