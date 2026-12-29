
import os
import sys
import time
import argparse
import numpy as np
from mpi4py import MPI
from scipy.special import logsumexp

# ---------------------------------------------------------
# paths
# ---------------------------------------------------------
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_DIR = os.path.join(BASE_DIR, "data", "buildings/utils")
os.makedirs(DATA_DIR, exist_ok=True)

# ---------------------------------------------------------
# project imports
# ---------------------------------------------------------
from src.oed2 import Experiment, opt_for_alpha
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

    p.add_argument("--grid_num", type=int, default=101) #must be odd
    p.add_argument("--Xsm",action='store_true')
    p.add_argument("--Ysm",action='store_true')
    p.add_argument("--Dsm",action='store_true')
    p.add_argument("--selected", action="store_true",
                   help="Save utilities only at the four paper-figure grid locations")

    return p.parse_args()


def selected_grid_locations(args):
    """Return grid maxima for 0/.5/.9 and the grid minimum for 0."""
    path = os.path.join(
        BASE_DIR, "data", "buildings",
        f"building={args.b}sym=False,False,False_noise={args.noise}"
        f"_samples={args.samples}_grid_num={args.grid_num}.npz",
    )
    with np.load(path) as data:
        sq = data["sq"]
        alphas = data["alphas"]
    if sq.shape[:2] != (args.grid_num, args.grid_num):
        raise ValueError(f"Unexpected surface shape in {path}: {sq.shape}")
    xs, ys = np.meshgrid(np.linspace(0, 1, args.grid_num),
                         np.linspace(0, 1, args.grid_num))
    blocked = np.zeros(xs.shape, dtype=bool)
    layout = os.path.join(BASE_DIR, "buildings(1)", f"buildings_{args.b} (1).txt")
    with open(layout) as handle:
        for line in handle.readlines()[1:]:
            x1, y1, x2, y2 = map(float, line.split())
            blocked |= ((xs >= x1) & (xs <= x2) &
                        (ys >= y1) & (ys <= y2))
    alpha_indices = []
    for alpha in (0.0, 0.5, 0.9):
        match = np.flatnonzero(np.isclose(alphas, alpha))
        if len(match) != 1:
            raise ValueError(f"Missing alpha={alpha} in {path}")
        alpha_indices.append(int(match[0]))
    locations = []
    for index, maximize in ((alpha_indices[0], True),
                            (alpha_indices[1], True),
                            (alpha_indices[2], True),
                            (alpha_indices[0], False)):
        field = np.where(blocked, np.nan, sq[:, :, index])
        flat = np.nanargmax(field) if maximize else np.nanargmin(field)
        locations.append(np.unravel_index(flat, field.shape))
    coordinates = np.array([[xs[index], ys[index]] for index in locations])
    return np.asarray(locations, dtype=int), coordinates


def utilities_at_location(experiment, samples, location):
    """Compute scalar building utilities using a negligible 8-sigma likelihood cutoff."""
    theta = experiment.prior(samples, experiment.seeds[0])
    predictions = np.asarray(experiment.eval_model(theta, location)).ravel()
    rng = np.random.default_rng(experiment.seeds[1])
    observations = predictions + rng.normal(0, experiment.std_noise, samples)
    ordered = np.sort(predictions)
    radius = 8 * experiment.std_noise
    left = np.searchsorted(ordered, observations - radius)
    right = np.searchsorted(ordered, observations + radius)
    log_const = 0.5 * np.log(2 * np.pi * experiment.var_noise)
    utility = np.empty(samples)
    for i, value in enumerate(observations):
        nearby = ordered[left[i]:right[i]]
        if nearby.size == 0:
            nearby = ordered
        loglikes = -0.5 * ((value - nearby) / experiment.std_noise) ** 2 - log_const
        logsum = logsumexp(loglikes)
        utility[i] = np.exp(loglikes - logsum) @ loglikes - (logsum - np.log(samples))
    return utility


def save_selected(args):
    indices, locations = selected_grid_locations(args)
    prior = BuildingPrior(args.b)
    model = BuildingModel(args.b)
    experiment = Experiment(prior, model, args.noise, args.seed)
    start = time.time()
    unique, inverse = np.unique(locations, axis=0, return_inverse=True)
    utility = np.stack([utilities_at_location(experiment, args.samples, point)
                        for point in unique])[inverse]
    path = os.path.join(
        DATA_DIR, f"selected_utils_building={args.b}_noise={args.noise}"
                  f"_samples={args.samples}_grid_num={args.grid_num}_seed={args.seed}.npz",
    )
    np.savez_compressed(path, util=utility, locations=locations, indices=indices,
                        labels=np.array(["best α=0", "best α=0.5",
                                         "best α=0.9", "worst α=0"]),
                        seed=args.seed, noise=args.noise, samples=args.samples,
                        runtime_sec=time.time() - start)
    print(f"Saved {path}; locations={locations.tolist()}", flush=True)


# =========================================================
# MAIN
# =========================================================
def main():

    args = parse_args()
    if args.selected:
        save_selected(args)
        return
    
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
    shape = (args.samples, end - start) 
    
    # -----------------------------------------------------
    # setup
    # -----------------------------------------------------
    prior = BuildingPrior(args.b)
    model = BuildingModel(args.b)

    # -----------------------------------------------------
    # local accumulators
    # -----------------------------------------------------
    local_util = np.zeros(shape, dtype=np.float64)
    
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
        local_util[:,i] = exp.utils_batched(args.samples, np.array([Xflat[i], Yflat[i]]))

    runtime_local = time.time() - t0

    # -----------------------------------------------------
    # global reductions and reconstruct grid
    # -----------------------------------------------------
    global_util = comm.gather(local_util.T, root = 0)
    runtime_max = comm.reduce(runtime_local, op=MPI.MAX, root=0)
    
    if rank == 0:
        print("actual num:", num)
        
        util_part = (np.array([item for sublist in global_util for item in sublist]))
        print(util_part.shape)
        #print(util_part)
        #reconstruct full grid
        util = np.zeros((args.grid_num,args.grid_num,args.samples))
        print(i_idx)
        print(j_idx)
        print(half)
        
        if(args.Dsm):
            util[i_idx, j_idx,:] = util_part
            util = util + np.transpose(util,(1,0,2)) #reflect across axis and divide repeated center diagonal by 2
            util[np.arange(args.grid_num), np.arange(args.grid_num), :] /=2
            if args.Xsm and args.Ysm:
                util[half:,:,:] = np.flip(util[:half-1,:,:],axis=0)
                util[:,half:,:] = np.flip(util[:,:half-1,:],axis=1)
        elif args.Xsm and args.Ysm:
            util_part = util_part.reshape(half_size,half_size,args.samples)
            util[:half, :half,:] = util_part
            util[half:,:,:] = np.flip(util[:half-1,:,:],axis=0)     
            util[:,half:,:] = np.flip(util[:,:half-1,:],axis=1)
        elif(args.Xsm):
            util_part = util_part.reshape(args.grid_num,half_size,args.samples)
            util[:, :half,:] = util_part
            util[:,half:,:] = np.flip(util[:,:half-1,:],axis=1)
        elif(args.Ysm):
            util_part = util_part.reshape(half_size,args.grid_num,args.samples)
            util[:half, :,:] = util_part
            util[half:,:,:] = np.flip(util[:half-1,:,:],axis=0)
        else:
            util = util_part.reshape(args.grid_num,args.grid_num,args.samples)
         

    # -----------------------------------------------------
    # save data
    # -----------------------------------------------------
    if rank == 0:

        fname = (
            f"utils_building={args.b}"
            f"sym={args.Xsm},{args.Ysm},{args.Dsm}"
            f"_noise={args.noise}"
            f"_samples={args.samples}"
            f"_grid_num={args.grid_num}.npz"
        )

        path = os.path.join(DATA_DIR, fname)

        np.savez_compressed(
            path,
            util = util,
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
