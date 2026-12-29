"""Rerun the original semi-analytical study into separate data and plot folders."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpi4py import MPI
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "bias_variance_studies"))
import semi_analytical
import visual

RUN_NAME = "semi_analytical_rerun_2026-09-29"
DATA_DIR = ROOT / "data" / "bias_variance_study" / RUN_NAME
PLOT_DIR = ROOT / "plots" / "bias_variance_study" / RUN_NAME


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--d", type=float, required=True)
    parser.add_argument("--noise", type=float, required=True)
    parser.add_argument("--trials", type=int, default=1000)
    args, _ = parser.parse_known_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    semi_analytical.DATA_DIR = str(DATA_DIR)
    semi_analytical.main()

    if MPI.COMM_WORLD.Get_rank() == 0:
        path = DATA_DIR / (f"semi_analytical_d={args.d}_noise={args.noise}"
                           f"_trials={args.trials}.npz")
        with np.load(path) as data:
            means = data["means"].copy()
            variances = data["variances"].copy()
            sample_sizes = data["sample_sizes"].copy()
            alphas = data["alphas"].copy()
        visual.SAVE_DIR = str(PLOT_DIR)
        visual.plot_means(means, variances, sample_sizes, alphas,
                          args.d, args.noise)
        visual.plot_bias(means, variances, sample_sizes, alphas,
                         args.d, args.noise)
        visual.plot_variances(variances, sample_sizes, alphas,
                              args.d, args.noise)
        plt.close("all")
        print(f"Saved reproduced plots in {PLOT_DIR}", flush=True)


if __name__ == "__main__":
    main()
