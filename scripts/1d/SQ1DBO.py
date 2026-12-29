import os
import sys

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_DIR = os.path.join(BASE_DIR, "data/1d")
os.makedirs(DATA_DIR, exist_ok=True)

import numpy as np
import matplotlib.pyplot as plt
from src.oed2 import Experiment
from src.oed2 import opt_for_alpha
from src.bo import run_bayesian_optimization, plot_convergence
from src.modelPrior import TestModel_1D, UniformPrior

#problem set up
a = 0 # uniform prior between 0 and 1
b = 1
var_noise = 1e-4
seed = 2457
d = np.linspace(0,1, 101)

alpha = 0.25
num_samples = 1000

myprior = UniformPrior(a, b)
mymodel = TestModel_1D

# --- Instantiate Experiment ------------------------------------ #
exp_1d = Experiment(
    prior      = myprior,
    eval_model = mymodel,
    var_noise  = var_noise,
    seed       = seed,
)

#sq_val = exp_1d.SQ(alpha, N, d)

# --- Run 1-D optimization ------------------------------------- #
results_1d = run_bayesian_optimization(
    experiment       = exp_1d,
    alpha            = alpha,
    N                = num_samples,
    bounds_1d        = (0, 1),   
    bounds_2d        = None,
    n_calls          = 25,
    n_initial_points = 5,
    kappa            = 2.576,
    verbose          = True,
)

# --- Plot convergence ----------------------------------------- #
fig = plot_convergence(results_1d, alpha)
plt.show()

# --- Save Results --------------------------------------------- #    

# Extract ONLY plain numerical data
results_1d = results_1d["1d"]

all_d = np.array(
    results_1d["all_d"],
    dtype=np.float64
)

all_sq = np.array(
    results_1d["all_sq"],
    dtype=np.float64
)

best_d = float(results_1d["best_d"])
best_sq = float(results_1d["best_sq"])

# Create a completely new dictionary
results_to_save = {
    "best_d": best_d,
    "best_sq": best_sq,
    "all_d": all_d,
    "all_sq": all_sq,
}

run_name = f"SQ_BO_alpha_{alpha}_noise_{var_noise}_samples_{num_samples}_seed_{seed}.npz"
filename = os.path.join(DATA_DIR, run_name)

np.savez(filename, results_to_save)