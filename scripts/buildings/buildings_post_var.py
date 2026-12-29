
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

DATA_DIR = os.path.join(BASE_DIR, "data", "buildings")
os.makedirs(DATA_DIR, exist_ok=True)

# ---------------------------------------------------------
# project imports
# ---------------------------------------------------------
from src.comparisons import Experiment, opt_for_alpha
from src.modelPrior import BuildingModel, BuildingPrior
from src.net import Net

# =========================================================
# CLI
# =========================================================
def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--b", type=int, required=True) #building number
    p.add_argument("--noise", type=float, required=True)

    p.add_argument("--seed", type=int, default=12345)

    p.add_argument("--samples", type=int, default= 10000)

    p.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 0.75, 0.9]
    )

    p.add_argument("--grid_num", type=int, default=101) #must be odd
    p.add_argument("--Xsm",action='store_true')
    p.add_argument("--Ysm",action='store_true')
    p.add_argument("--Dsm",action='store_true')

    return p.parse_args()


# =========================================================
# MAIN
# =========================================================
def main():

    args = parse_args()
    
    half = int((args.grid_num+1)/2)
    design_x = np.linspace(0, 1, args.grid_num)
    design_y = design_x
    Xfull,Yfull = np.meshgrid(design_x,design_y)
    
    #do computations for symmetry
    if(args.Xsm):
        #print("hi1")
        design_x = design_x[:half] #splits in half
        half_size = design_x.size
    if(args.Ysm):
        #print("hi2")
        design_y = design_y[:half] #splits in half
        half_size = design_y.size
        
    X, Y = np.meshgrid(design_x, design_y)
    
    if(args.Dsm):
        #print("hi3")
        if(args.Xsm and args.Ysm):
            i_idx, j_idx = np.tril_indices(half)
        else: 
            i_idx, j_idx = np.tril_indices(args.grid_num)   
        Xflat = X[i_idx, j_idx]
        Yflat = Y[i_idx, j_idx]
    else:
        #print("hi4")
        Xflat = X.flatten()
        Yflat = Y.flatten()
        #print(Xflat,Yflat)
    
    num = Xflat.size

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    
    # Determine the chunk handled by this rank
    chunk_size = num // size
    start = rank * chunk_size
    end = (rank + 1) * chunk_size if rank != size - 1 else num  # Last rank handles leftovers

    # -----------------------------------------------------
    # arrays
    # -----------------------------------------------------
    alphas = np.asarray(args.alphas, dtype=np.float64)

    n_alpha = len(alphas)

    shape = (n_alpha, end - start) 
    
    # -----------------------------------------------------
    # setup
    # -----------------------------------------------------
    prior = BuildingPrior(args.b)
    model = BuildingModel(args.b)

    # -----------------------------------------------------
    # local accumulators
    # -----------------------------------------------------
    local_sq = np.zeros(shape, dtype=np.float64)
    
    # -----------------------------------------------------
    # run
    # -----------------------------------------------------
    t0 = time.time()
    
    exp = Experiment(
        prior,
        model,
        args.noise,
        args.seed
    )

    for i in range(start, end):
        #print(Xflat[i], Yflat[i])
        if (i-start) % 100 == 0:
            print("rank: ", rank, "staus: ", i-start, flush=True)
        util_reuse = exp.util_post_var_batched(args.samples, args.samples, np.array([Xflat[i], Yflat[i]]))
        for a_idx, alpha in enumerate(alphas):
            local_sq[a_idx, i-start] = opt_for_alpha(util_reuse, alpha)

    runtime_local = time.time() - t0

    # -----------------------------------------------------
    # global reductions and reconstruct grid
    # -----------------------------------------------------
    global_sq = comm.gather(local_sq.T, root = 0)
    runtime_max = comm.reduce(runtime_local, op=MPI.MAX, root=0)
    
    if rank == 0:
        print("actual num:", num)
        
        sq_part = (np.array([item for sublist in global_sq for item in sublist]))
        print(sq_part.shape)
        #print(sq_part)
        #reconstruct full grid
        sq = np.zeros((args.grid_num,args.grid_num,n_alpha))
        #print(i_idx)
        #print(j_idx)
        print(half)
        
        if(args.Dsm):
            sq[i_idx, j_idx,:] = sq_part
            sq = sq + np.transpose(sq,(1,0,2)) #reflect across axis and divide repeated center diagonal by 2
            sq[np.arange(args.grid_num), np.arange(args.grid_num), :] /=2
            if args.Xsm and args.Ysm:
                sq[half:,:,:] = np.flip(sq[:half-1,:,:],axis=0)
                sq[:,half:,:] = np.flip(sq[:,:half-1,:],axis=1)
        elif args.Xsm and args.Ysm:
            sq_part = sq_part.reshape(half_size,half_size,n_alpha)
            sq[:half, :half,:] = sq_part
            sq[half:,:,:] = np.flip(sq[:half-1,:,:],axis=0)     
            sq[:,half:,:] = np.flip(sq[:,:half-1,:],axis=1)
        elif(args.Xsm):
            sq_part = sq_part.reshape(args.grid_num,half_size,n_alpha)
            sq[:, :half,:] = sq_part
            sq[:,half:,:] = np.flip(sq[:,:half-1,:],axis=1)
        elif(args.Ysm):
            sq_part = sq_part.reshape(half_size,args.grid_num,n_alpha)
            sq[:half, :,:] = sq_part
            sq[half:,:,:] = np.flip(sq[:half-1,:,:],axis=0)
        else:
            sq = sq_part.reshape(args.grid_num,args.grid_num,n_alpha)
         

    # -----------------------------------------------------
    # save data
    # -----------------------------------------------------
    if rank == 0:


        fname = (
            f"post_var_building={args.b}"
            f"sym={args.Xsm},{args.Ysm},{args.Dsm}"
            f"_noise={args.noise}"
            f"_samples={args.samples}"
            f"_grid_num={args.grid_num}.npz"
        )

        path = os.path.join(DATA_DIR, fname)

        np.savez_compressed(
            path,
            sq = sq,
            alphas=alphas,
            noise=args.noise,
            samples=args.samples,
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