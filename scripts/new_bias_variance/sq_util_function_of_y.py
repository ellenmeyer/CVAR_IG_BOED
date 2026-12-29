
#this is for comparing the bias and variance of KL divergence as a function of y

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
        "--samples", #M=L
        type=int,
        nargs="+",
        default=[500, 1000, 2500, 5000, 10000]
    )
    p.add_argument(
        "--num_Y",
        type=int,
        default = 1000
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
    sample_sizes = np.asarray(args.samples, dtype=np.int64)

    n_sizes = len(sample_sizes)

    # methods:
    # 0 no_reuse
    # 1 some_reuse
 
    n_methods = 2

    shape = (n_sizes, args.num_Y, n_methods)

    # -----------------------------------------------------
    # setup
    # -----------------------------------------------------
    prior = GaussianPrior(args.m_prior, args.var_prior)
    model = GaussianModel

    # deterministic seeds
    rng = np.random.default_rng(args.seed)
    trial_seeds = rng.integers(
        0, 2**32 - 1,
        size=args.trials+2,
        dtype=np.uint64
    )
    
    #MAKE Y
    # generate samples from the prior
    theta = prior(args.num_Y, trial_seeds[-1]) #use the last two seeds to generate Y
    G = model(theta, args.d)
    y_dim = np.size(G, axis = 1)
        
    #generate noise samples
    noise_rng = np.random.default_rng(trial_seeds[-2])
    epsilon = noise_rng.normal(0,args.noise,size = (args.num_Y, y_dim))
    #print("Epsilon",epsilon)
        
    Y = G + epsilon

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

            #some reuse
            util = exp.utils_batched_some_reuse_for_util(Y, N, args.d, args.batch_size)
            local_sum[s_idx, :, 0] += util
            local_sumsq[s_idx,:, 0] += util * util
            local_count[s_idx,:, 0] += np.ones(args.num_Y, dtype = int)
            del util
    
            #no reuse    
            counter, util = exp.utils_batched_no_reuse_RATIO_stable_for_util(Y, N, N, args.d, args.batch_size)
            local_sum[s_idx, :, 1] += util
            local_sumsq[s_idx,:, 1] += util * util
            local_count[s_idx,:, 1] += counter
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
            ["some_reuse", "no_reuse"],
            dtype=object
        )

        fname = (
            f"util_b_v"
            f"_d={args.d}"
            f"_numY={args.num_Y}"
            f"_noise={args.noise}"
            f"_trials={args.trials}"
            f"_samples={args.samples}.npz"
        )

        path = os.path.join(DATA_DIR, fname)

        np.savez_compressed(
            path,
            Y=Y,
            means=means,
            variances=variances,
            counts=global_count,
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