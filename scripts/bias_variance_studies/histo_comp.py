import os
import sys
import time
import argparse
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# paths
# ---------------------------------------------------------
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_DIR = os.path.join(BASE_DIR, "data", "bias_variance_study")
os.makedirs(DATA_DIR, exist_ok=True)

# ---------------------------------------------------------
# project imports
# ---------------------------------------------------------
from src.oed2 import Experiment, opt_for_alpha
from src.modelPrior import GaussianModel, GaussianPrior


# =========================================================
# CLI
# =========================================================
def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--d", type=float, required=True)
    p.add_argument("--noise", type=float, required=True)

    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--seed", type=int, default=12345)

    p.add_argument(
        "--N",
        type=int,
        default=10000
    )
    
    p.add_argument(
        "--M",
        type=int,
        default=10000
    )
    
    p.add_argument(
        "--L",
        type=int,
        default=10000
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


    # -----------------------------------------------------
    # run
    # -----------------------------------------------------
    t0 = time.time()
    fig, ax = plt.subplots()
    for i in np.arange(args.trials):
        print("trial", i)

        seed = int(trial_seeds[i])

        exp = Experiment(
            prior,
            model,
            args.noise,
            seed
        )
            # ---------------------------------------------
            # compute utilities once
            # ---------------------------------------------
        #all reuse
        util = exp.utils_batched(args.N, args.d)
        ax = plot_histos(util, ax, "green")
        del util
            
        #no reuse
        #util = exp.utils_batched_no_reuse_RATIO(args.N, args.M, args.L, args.d)
        #fig, ax = plt.subplots()
        #ax = plot_histos(util, ax, "blue")
        #plt.show()
        #del util
  
        #some reuse    
        util = exp.utils_batched_some_reuse(args.N, args.M, args.d)
        #fig, ax = plt.subplots()
        ax = plot_histos(util, ax, "red")
        del util

    runtime = time.time() - t0
    print(runtime)
    
    plt.show()
    
    
# =========================================================
# histoplotter
# =========================================================
def plot_histos(utils, ax, color):
    ax.hist(utils, color = color, alpha = 0.1)
    print("hi")
    return ax




if __name__ == "__main__":
    main()