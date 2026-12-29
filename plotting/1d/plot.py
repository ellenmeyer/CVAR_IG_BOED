import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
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

# ---------------------------------------------------------
# Load EIG results
# ---------------------------------------------------------
def load_eig(noise, N):
    seed = 2457

    fname = (
        f"EIG"
        f"_noise_{noise}"
        f"_samples_{N}"
        f"_seed_{seed}.npz"
    )

    path = os.path.join(DATA_DIR, fname)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing EIG file:\n{path}"
        )

    data = np.load(path)

    return {
        "eig": data["eig"],
        "d_values": data["d"],
    }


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
# Plot SQ
# ---------------------------------------------------------
def plot_sq_vs_d(
    sq_results,
    noise, 
    samples
):

    d_values = sq_results["d_values"]
    alphas = sq_results["alphas"]

    plt.figure(figsize=(10, 7))
    
    plt.title("Superquantile Risk")
    for j, a in enumerate(alphas):
        plt.plot(d_values, sq_results["sq"][j,:], linewidth = 2, label = r'$\alpha= $ %f' % a )
    plt.xlabel(r'$\xi$')
    plt.ylabel(r'$U_{\alpha}(\xi)$')
    plt.legend()

    save_path = os.path.join(
        SAVE_DIR,
        f"sq_vs_d_noise={noise},samples={samples}.png"
    )

    plt.savefig(
        save_path,
        dpi=300
    )

    print(f"Saved:\n{save_path}")
    
# ---------------------------------------------------------
# Plot EIG
# ---------------------------------------------------------
def plot_eig_vs_d(
    eig_results,
    noise, 
    samples
):

    d_values = eig_results["d_values"]

    plt.figure(figsize=(10, 7))
    
    plt.title("Expected Utility")
    plt.plot(d_values, eig_results["eig"], linewidth = 2)
    plt.xlabel(r'$\xi$')
    plt.ylabel(r'$U(\xi)$')
    

    save_path = os.path.join(
        SAVE_DIR,
        f"eig_vs_d_noise={noise},samples={samples}.png"
    )

    plt.savefig(
        save_path,
        dpi=300
    )

    print(f"Saved:\n{save_path}")
    
# ---------------------------------------------------------
# Plot Histograms
# ---------------------------------------------------------
def histograms(sq_results, d_idx, noise, samples):    
    
    alphas = sq_results["alphas"]
    util = sq_results["util"]
    sq = sq_results["sq"]
    d_vals = sq_results["d_values"]
    
    fig, ax = plt.subplots()
    lines, ax = histo_plotter(ax, util[:, d_idx], -1, np.array([d_vals[d_idx]]), sq[0,d_idx], 2, 5, 11, 0.05, False)
    save_path = os.path.join(
        SAVE_DIR,
        f"sq_hist_alpha={0}_d={d_vals[d_idx]}_noise={noise}_samples={samples}.png"
        )
    plt.savefig(save_path, dpi=300)
    print(f"Saved:\n{save_path}")
    for j, a in enumerate(alphas[1:]):
        fig, ax = plt.subplots()
        print(a)
        lines, ax = histo_plotter(ax, util[:, d_idx], a, np.array([d_vals[d_idx]]), sq[j+1,d_idx], 2, 5, 11, 0.05, False)
        save_path = os.path.join(
            SAVE_DIR,
            f"sq_hist_alpha={a}_d={d_vals[d_idx]}_noise={noise}_samples={samples}.png"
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

    args = parser.parse_args()

    eig_results = load_eig(args.noise, args.samples) 
    sq_results = load_sq(args.noise, args.samples)


    plot_eig_vs_d(eig_results,args.noise, args.samples)
    plot_sq_vs_d(sq_results,args.noise, args.samples)
    histograms(sq_results,20, args.noise, args.samples)
    
        



if __name__ == "__main__":
    main()