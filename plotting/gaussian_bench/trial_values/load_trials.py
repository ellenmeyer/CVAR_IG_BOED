"""Read the per-rank trial files from the new Gaussian study."""

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "gaussian_bench" / "trial_values"
OUT = ROOT / "plots" / "gaussian_bench" / "trial_values"


def load(estimator, N, noise, trials=1000):
    paths = sorted(DATA.glob(f"{estimator}_N={N}_noise={noise}_trials={trials}_rank=*.npz"))
    if not paths:
        raise FileNotFoundError(f"No {estimator} trial files for N={N}, noise={noise}")
    values, indices = [], []
    for path in paths:
        with np.load(path) as z:
            values.append(z["values"])
            indices.append(z["trial_indices"])
            d_values = z["d_values"]
            alphas = z["alphas"]
    order = np.argsort(np.concatenate(indices))
    indices = np.concatenate(indices)[order]
    if not np.array_equal(indices, np.arange(trials)):
        raise ValueError(f"Missing or duplicated trial indices: {estimator}, N={N}, noise={noise}")
    return np.concatenate(values, axis=0)[order], d_values, alphas
