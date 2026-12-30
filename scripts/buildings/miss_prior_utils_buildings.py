#this is for comparing eig for a variety of different "true" priors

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

DATA_DIR = os.path.join(BASE_DIR, "data", "building/misspec_prior")
os.makedirs(DATA_DIR, exist_ok=True)

# ---------------------------------------------------------
# project imports
# ---------------------------------------------------------
from src.oed4 import Experiment 
from src.modelPrior import BuildingModel, BuildingPrior
from src.net import Net
# =========================================================
# CLI
# =========================================================
def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--b", type=int, required=True)
    p.add_argument("--d", type=float, nargs="+", required=True)
    p.add_argument("--noise", type=float, required=True)
    p.add_argument("--alpha", type=float, required=True)

    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seed", type=int, default=785)
    p.add_argument("--batch_size", type=int, default = 256)

    p.add_argument("--num_Y", type=int, default = 10000)


    return p.parse_args()

def true_prior_e(theta, util, alpha, spots):
    num_priors= np.size(spots, axis= 0)
    stop = int(np.ceil((1-alpha)*np.size(theta, axis = 0)))
    print(stop)
    eigs = np.zeros(num_priors)
    for i, sp in enumerate(spots):
        distance = np.sqrt(np.sum((sp - theta)**2, axis= 1)) 
        sort_ind = distance.argsort()
        util_sorted = util[sort_ind]
        eigs[i] = np.sum(util_sorted[0:stop])/stop
    return eigs
        
        
    

# =========================================================
# MAIN
# =========================================================
def main():

    args = parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()


    # -----------------------------------------------------
    # setup and arrays
    # -----------------------------------------------------
    
    prior = BuildingPrior(args.b)
    model = BuildingModel(args.b)
    a = 0
    bb = 1
    
    num_side = 6
    num_prior = num_side**2
    start = a + (1-args.alpha)
    end = bb - (1-args.alpha)
    x = np.linspace(start, end, num_side)
    y = x
    centerx, centery = np.meshgrid(x,y)
    centers = np.column_stack((centerx.flatten(), centery.flatten()))
    
    #print(centers)
 
    # deterministic seeds
    rng = np.random.default_rng(args.seed)
    trial_seeds = rng.integers(
        0, 2**32 - 1,
        size=args.trials,
        dtype=np.uint64
    )

    # cyclic distribution balances load
    local_trials = range(rank, args.trials, size)
    shape = (len(local_trials), num_prior)

    # -----------------------------------------------------
    # local accumulators
    # -----------------------------------------------------
    local_val = np.zeros(shape, dtype=np.float64)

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

        #full reuse
        theta, Y, util = exp.utils_batched_for_util(args.num_Y, args.d, args.batch_size)
        true_prior_eigs = true_prior_e(theta, util, args.alpha, centers)
        local_val[k,:] = true_prior_eigs


    runtime_local = time.time() - t0

    # -----------------------------------------------------
    # global reductions
    # -----------------------------------------------------
    gathered_list = comm.gather(local_val, root=0)

    runtime_max = comm.reduce(runtime_local, op=MPI.MAX, root=0)

    # -----------------------------------------------------
    # root finalize
    # -----------------------------------------------------
    if rank == 0:

        fin_array = np.vstack(gathered_list)

        fname = (
            f"eig_for_true_priors"
            f"_building={args.b}"
            f"_d={args.d}"
            f"_numY={args.num_Y}"
            f"_noise={args.noise}"
            f"_trials={args.trials}.npz"
        )

        path = os.path.join(DATA_DIR, fname)

        np.savez_compressed(
            path,
            building = args.b,
            alpha = args.alpha, 
            centers=centers,
            eigs = fin_array,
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