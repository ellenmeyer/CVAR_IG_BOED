"""Save paired per-observation SQ and EIG quantities at d=2."""

from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.modelPrior import GaussianModel, GaussianPrior
from src.oed2 import Experiment


def eig_observations(exp, N, d, batch_size=256):
    theta = exp.prior(N, exp.seeds[0])
    G = exp.eval_model(theta, d)
    y_dim = G.shape[1]
    epsilon = np.random.default_rng(exp.seeds[1]).normal(
        0, exp.std_noise, size=(N, y_dim))
    Y = G + epsilon
    log_const = 0.5 * y_dim * np.log(2 * np.pi * exp.var_noise)
    logpdf = -0.5 * np.sum(epsilon**2, axis=1) / exp.var_noise - log_const
    result = np.empty(N)
    for start in range(0, N, batch_size):
        stop = min(start + batch_size, N)
        diff = Y[start:stop, None, :] - G[None, :, :]
        loglikes = -0.5 * np.sum(diff**2, axis=2) / exp.var_noise - log_const
        log_evidence = logsumexp(loglikes, axis=1) - np.log(N)
        result[start:stop] = logpdf[start:stop] - log_evidence
    return result


def main():
    destination = ROOT / "data" / "gaussian_bench" / "utility_histograms"
    destination.mkdir(parents=True, exist_ok=True)
    N, d, seed = 10000, 2.0, 12345
    for noise in (0.5, 0.0001):
        path = destination / f"paired_utilities_N={N}_d={d:g}_noise={noise}.npz"
        if path.exists():
            raise FileExistsError(path)
        exp = Experiment(GaussianPrior(0, 2), GaussianModel, noise, seed)
        sq_utilities = exp.utils_batched(N, d)
        eig_utilities = eig_observations(exp, N, d)
        reference = exp.EIG_batched(N, d)
        if not np.isclose(np.mean(eig_utilities), reference, rtol=1e-12, atol=1e-12):
            raise AssertionError("EIG observations do not match EIG_batched")
        np.savez_compressed(path, sq_utilities=sq_utilities,
                            eig_utilities=eig_utilities, N=N, d=d,
                            noise=noise, seed=seed, eig_batched=reference)
        print(f"Saved {path}; SQ mean={sq_utilities.mean():.6f}, "
              f"EIG mean={eig_utilities.mean():.6f}", flush=True)


if __name__ == "__main__":
    main()
