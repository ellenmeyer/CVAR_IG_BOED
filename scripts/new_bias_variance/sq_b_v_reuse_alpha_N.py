
#
# High-performance MPI version
# Only computes mean + variance (no giant gather)
# Uses Welford-style moment accumulation via sums/sumsq
# Designed for large trial counts and large N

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

DATA_DIR = os.path.join(BASE_DIR, "data", "new_bias_variance")
os.makedirs(DATA_DIR, exist_ok=True)

# ---------------------------------------------------------
# project imports
# ---------------------------------------------------------
from src.oed4 import Experiment, opt_for_alpha
from src.modelPrior import GaussianModel, GaussianPrior


# =========================================================
# CLI
# =========================================================
def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--d", type=float, required=True)
    p.add_argument("--noise", type=float, required=True)

    p.add_argument("--trials", type=int, default=500)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--batch_size", type=int, default = 256)

    p.add_argument(
        "--samples",
        type=int,
        nargs="+",
        default=[500, 1000, 2500, 5000, 10000]
    )

    p.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 0.75, 0.9]
    )

    p.add_argument("--m_prior", type=float, default=0.0)
    p.add_argument("--var_prior", type=float, default=2.0)

    return p.parse_args()


# =========================================================
# MAIN
# =========================================================
def main():

    args = parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # -----------------------------------------------------
    # arrays
    # -----------------------------------------------------
    alphas = np.asarray(args.alphas, dtype=np.float64)
    sample_sizes = np.asarray(args.samples, dtype=np.int64)

    n_alpha = len(alphas)
    n_sizes = len(sample_sizes)

    # methods:
    # 0 reuse
    # 1 reuse2
    # 2 some_reuse
    # 3 no_reuse
    # 4 analytical_kl
    n_methods = 5

    shape = (n_sizes, n_alpha, n_methods)

    # -----------------------------------------------------
    # setup
    # -----------------------------------------------------
    prior = GaussianPrior(args.m_prior, args.var_prior)
    model = GaussianModel

    # deterministic seeds
    rng = np.random.default_rng(args.seed)
    trial_seeds = rng.integers(
        0, 2**32 - 1,
        size=args.trials,
        dtype=np.uint64
    )

    # cyclic distribution balances load
    local_trials = range(rank, args.trials, size)

    # -----------------------------------------------------
    # local accumulators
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

        if rank == 0 and k % 10 == 0:
            print(f"[rank0] completed {k} local trials", flush=True)

        for s_idx, N in enumerate(sample_sizes):

            # ---------------------------------------------
            # compute utilities once, alpha loop cheap
            # ---------------------------------------------
            
            #all reuse
            util = exp.utils_batched(N, args.d, args.batch_size)
            for a_idx, alpha in enumerate(alphas):
                val = opt_for_alpha(util, alpha)
                local_sum[s_idx, a_idx, 0] += val
                local_sumsq[s_idx, a_idx, 0] += val * val
                local_count[s_idx, a_idx, 0] += 1
            del util
            
            #all reuse 2 (inner samples are the same for each outer sample, but different then y generating samples)
            util = exp.utils_2N_batched(N, args.d, args.batch_size)
            for a_idx, alpha in enumerate(alphas):
                val = opt_for_alpha(util, alpha)
                local_sum[s_idx, a_idx, 1] += val
                local_sumsq[s_idx, a_idx, 1] += val * val
                local_count[s_idx, a_idx, 1] += 1
            del util
            
            #some reuse    
            util = exp.utils_batched_some_reuse(N, N, args.d, args.batch_size)
            for a_idx, alpha in enumerate(alphas):
                val = opt_for_alpha(util, alpha)
                local_sum[s_idx, a_idx, 2] += val
                local_sumsq[s_idx, a_idx, 2] += val * val
                local_count[s_idx, a_idx, 2] += 1
            del util
            
            #no reuse    
            counter, util = exp.utils_batched_no_reuse_RATIO_stable(N, N, N, args.d, args.batch_size)
            for a_idx, alpha in enumerate(alphas):
                val = opt_for_alpha(util, alpha)
                local_sum[s_idx, a_idx, 3] += val
                local_sumsq[s_idx, a_idx, 3] += val * val
                local_count[s_idx, a_idx, 3] += 1
            del util
            
            #analytical 
            util = exp.utils_analytical(N, args.d )
            for a_idx, alpha in enumerate(alphas):
                val = opt_for_alpha(util, alpha)
                local_sum[s_idx, a_idx, 4] += val
                local_sumsq[s_idx, a_idx, 4] += val * val
                local_count[s_idx, a_idx, 4] += 1
            del util

    runtime_local = time.time() - t0
    #print(local_sum[0])

    # -----------------------------------------------------
    # global reductions
    # -----------------------------------------------------
    global_sum = np.zeros_like(local_sum)
    global_sumsq = np.zeros_like(local_sumsq)
    global_count = np.zeros_like(local_count)

    comm.Reduce(local_sum, global_sum, op=MPI.SUM, root=0)
    comm.Reduce(local_sumsq, global_sumsq, op=MPI.SUM, root=0)
    comm.Reduce(local_count, global_count, op=MPI.SUM, root=0)

    runtime_max = comm.reduce(runtime_local, op=MPI.MAX, root=0)

    # -----------------------------------------------------
    # root finalize
    # -----------------------------------------------------
    if rank == 0:

        means = global_sum / global_count
        
        print("Means shape:", means.shape)
        print(means[0,0,:])
        print(global_sum[0,0,:])
        print(global_count[0,0,:])
    
        variances = global_sumsq / global_count - means**2
        
        print("Var")
        print(variances[0,0,:])

        method_names = np.array(
            ["reuse", "reuse2", "some_reuse", "no_reuse", "analytical_kl"],
            dtype=object
        )

        fname = (
            f"b_v_data_reuses"
            f"_d={args.d}"
            f"_noise={args.noise}"
            f"_trials={args.trials}"
            f"_alphas={args.alphas}"
            f"_samples={args.samples}.npz"
        )

        path = os.path.join(DATA_DIR, fname)

        np.savez_compressed(
            path,
            means=means,
            variances=variances,
            counts=global_count,
            alphas=alphas,
            sample_sizes=sample_sizes,
            methods=method_names,
            d=args.d,
            noise=args.noise,
            trials=args.trials,
            mpi_ranks=size,
            runtime_sec=runtime_max,
        )

        print("\n================================")
        print("DONE")
        print("Saved:", path)
        print("Ranks:", size)
        print("Runtime:", runtime_max, "sec")
        print("================================")


if __name__ == "__main__":
    main()