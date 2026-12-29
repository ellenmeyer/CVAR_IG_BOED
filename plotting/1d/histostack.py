import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "data",
    "1d"
)

SAVE_DIR = os.path.join(
    BASE_DIR,
    "plots",
    "1d"
)

os.makedirs(SAVE_DIR, exist_ok=True)

sys.path.append(BASE_DIR)

from histo_plotter import histo_plotter
from src.oed2 import opt_for_alpha

# ---------------------------------------------------------
# Load SQ results
# ---------------------------------------------------------
def load_sq(noise, N):

    seed = 2457

    fname = (
        f"SQ"
        f"_noise_{noise}"
        f"_samples_{N}"
        f"_seed_{seed}.npz"
    )

    path = os.path.join(DATA_DIR, fname)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing SQ file:\n{path}"
        )

    data = np.load(path)

    return {
        "sq": data["sq"],
        "d_values": data["d"],
        "util": data["utils"],
        "alphas": data["alphas"],
    }

# ---------------------------------------------------------
# Plot Histogram stack
# ---------------------------------------------------------
def histograms(alpha, loc_ind, sq_results, noise, samples):    
    
    util = sq_results["util"]
    d_vals = sq_results["d_values"][loc_ind]
    num = len(loc_ind)
    
    fig, ax = plt.subplots(num,sharex = True)
    for i in np.arange(num):
        sq = opt_for_alpha(util[:,loc_ind[i]], alpha)
        lines, _ = histo_plotter(ax[i], util[:, loc_ind[i]], alpha, np.array([d_vals[i]]), sq, 2, 5, 11, 0.05, stack=True)
    fig.supylabel('Density')
    fig.supxlabel(r' $u(y, \xi )$')
    fig.suptitle(r' $\alpha = %.2f$' %alpha)
    ax[0].legend(handles = lines,bbox_to_anchor = (0.5,0.95),loc='lower center', ncol=3)
    save_path = os.path.join(
        SAVE_DIR,
        f"histostack_alpha={alpha},d={d_vals},noise={noise},samples={samples}.png"
    )
    plt.savefig(save_path, dpi=300)
    print(f"Saved:\n{save_path}")

# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--noise",
        type=float,
        required=True
    )
    
    parser.add_argument(
        "--samples",
        type=int,
        required=True
    )
    
    parser.add_argument(
        "--alpha",
        type=float,
        required=True
    )
    parser.add_argument(
        "--dind",
        type=int,
        nargs="+",
        default=[0, 20, 40, 60, 80, 100]
    )

    args = parser.parse_args()

    sq_results = load_sq(args.noise, args.samples)

    histograms(args.alpha, args.dind, sq_results, args.noise, args.samples)
    
        



if __name__ == "__main__":
    main()