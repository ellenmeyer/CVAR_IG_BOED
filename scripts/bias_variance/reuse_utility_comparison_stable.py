"""Recompute the oed3 no-reuse ratio utility in a stable log representation.

This uses the same Gaussian draws and ratio formula as oed3.py. The utility
is saved as sign and log absolute value, so values beyond float64 remain
available. Finite float64 values and decimal strings for out-of-range values
are saved for convenience. The raw oed3 outputs remain in separate files.
"""

from pathlib import Path
import sys

import mpmath as mp
import numpy as np
from scipy.special import logsumexp


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.modelPrior import GaussianModel, GaussianPrior
from src.oed3 import Experiment


DATA = ROOT / "data" / "new_bias_variance" / "reuse_utility_comparison"
METHODS = ("utils", "utils_some_reuse", "utils_no_reuse_RATIO",
           "utils_analytical")
LOG_MAX_FLOAT = np.log(np.finfo(float).max)


def stable_no_reuse(N, d, noise, seed, batch_size):
    exp = Experiment(GaussianPrior(0, 2), GaussianModel, noise, seed)
    theta = exp.prior(N, exp.seeds[0])
    G = exp.eval_model(theta, d)
    y_dim = G.shape[1]
    epsilon = np.random.default_rng(exp.seeds[1]).normal(
        0, exp.std_noise, size=(N, y_dim))
    Y = G + epsilon
    inner_rng = np.random.default_rng(exp.seeds[2])
    seeds_M = inner_rng.integers(0, 2**32, size=N)
    seeds_L = inner_rng.integers(0, 2**32, size=N)
    log_const = 0.5 * y_dim * np.log(2 * np.pi * noise)
    sign = np.empty(N, dtype=np.int8)
    logabs = np.empty(N)

    for start in range(0, N, batch_size):
        stop = min(start + batch_size, N)
        B = stop - start
        GM = np.empty((B, N, y_dim))
        GL = np.empty((B, N, y_dim))
        for i in range(B):
            GM[i] = exp.eval_model(exp.prior(N, seeds_M[start + i]), d)
            GL[i] = exp.eval_model(exp.prior(N, seeds_L[start + i]), d)
        loglikes_M = (-0.5 / noise) * np.sum((Y[start:stop, None, :] - GM)**2,
                                                axis=2) - log_const
        loglikes_L = (-0.5 / noise) * np.sum((Y[start:stop, None, :] - GL)**2,
                                                axis=2) - log_const
        logsum_M = logsumexp(loglikes_M, axis=1)
        logsum_L = logsumexp(loglikes_L, axis=1)
        log_evidence_M = logsum_M - np.log(N)
        log_evidence_L = logsum_L - np.log(N)
        weights_M = np.exp(loglikes_M - logsum_M[:, None])
        weighted_loglike = np.sum(weights_M * loglikes_M, axis=1)
        delta = weighted_loglike - log_evidence_L
        sign[start:stop] = np.sign(delta).astype(np.int8)
        with np.errstate(divide="ignore"):
            logabs[start:stop] = (log_evidence_M - log_evidence_L
                                  + np.log(np.abs(delta)))

    return sign, logabs


def finite_values(sign, logabs):
    values = np.full(logabs.shape, np.nan)
    in_range = np.isfinite(logabs) & (logabs <= LOG_MAX_FLOAT)
    with np.errstate(over="ignore", under="ignore"):
        values[in_range] = sign[in_range] * np.exp(logabs[in_range])
    values[sign == 0] = 0.0
    return values


def log_moments(sign, logabs):
    log_sum, mean_sign = logsumexp(logabs.ravel(), b=sign.ravel(),
                                   return_sign=True)
    log_mean_abs = log_sum - np.log(sign.size)
    log_second = logsumexp(2 * logabs.ravel()) - np.log(sign.size)
    if mean_sign == 0:
        log_variance = log_second
    else:
        ratio = np.exp(2 * log_mean_abs - log_second)
        log_variance = log_second + np.log1p(-ratio)
    return int(mean_sign), log_mean_abs, log_variance


def process(path):
    with np.load(path) as raw:
        N = int(raw["N"])
        d = float(raw["d"])
        noise = float(raw["var_noise"])
        trials = int(raw["trials"])
        seeds = raw["trial_seeds"].copy()
        batch_size = int(raw["batch_size"])
        arrays = {name: raw[name].copy() for name in METHODS}
        seed = int(raw["seed"])

    destination = DATA / path.name.replace("_raw_", "_stable_")
    if destination.exists():
        print(f"Already saved {destination}", flush=True)
        return

    signs = np.empty((trials, N), dtype=np.int8)
    logabs = np.empty((trials, N))
    for trial, trial_seed in enumerate(seeds):
        signs[trial], logabs[trial] = stable_no_reuse(
            N, d, noise, int(trial_seed), batch_size)
        print(f"Stable no reuse: noise={noise:g}, N={N:,}, "
              f"trial={trial + 1}/{trials}", flush=True)
    arrays["utils_no_reuse_RATIO"] = finite_values(signs, logabs)

    overflow = np.flatnonzero(~np.isfinite(arrays["utils_no_reuse_RATIO"]))
    with mp.workdps(40):
        decimal_values = [mp.nstr(int(signs.ravel()[i]) *
                                 mp.exp(mp.mpf(str(logabs.ravel()[i]))), 20)
                          for i in overflow]

    means = np.array([arrays[name].mean() for name in METHODS])
    variances = np.array([arrays[name].var() for name in METHODS])
    mean_signs = np.sign(np.nan_to_num(means, nan=0.0)).astype(np.int8)
    with np.errstate(divide="ignore"):
        mean_logabs = np.log(np.abs(means))
        variance_log = np.log(variances)
    mean_signs[2], mean_logabs[2], variance_log[2] = log_moments(signs, logabs)
    if mean_logabs[2] <= LOG_MAX_FLOAT:
        means[2] = mean_signs[2] * np.exp(mean_logabs[2])
    else:
        means[2] = np.nan
    if variance_log[2] <= LOG_MAX_FLOAT:
        variances[2] = np.exp(variance_log[2])
    else:
        variances[2] = np.nan

    with np.load(path) as raw:
        raw_no_reuse = raw["utils_no_reuse_RATIO"].copy()
    comparable = np.isfinite(raw_no_reuse) & np.isfinite(arrays["utils_no_reuse_RATIO"])
    with np.errstate(invalid="ignore", over="ignore"):
        relative_error = (
            np.abs(raw_no_reuse[comparable] -
                   arrays["utils_no_reuse_RATIO"][comparable]) /
            np.maximum(1, np.abs(arrays["utils_no_reuse_RATIO"][comparable]))
        )
    max_relative_error = float(np.max(relative_error)) if comparable.any() else np.nan

    np.savez_compressed(destination, **arrays, methods=np.array(METHODS),
                        utils_no_reuse_RATIO_sign=signs,
                        utils_no_reuse_RATIO_logabs=logabs,
                        overflow_indices=overflow,
                        overflow_decimal=np.array(decimal_values, dtype=str),
                        means=means, variances=variances,
                        mean_signs=mean_signs, mean_logabs=mean_logabs,
                        variance_log=variance_log,
                        max_raw_relative_error=max_relative_error,
                        N=N, d=d, var_noise=noise, var_prior=2.0,
                        trials=trials, seed=seed, trial_seeds=seeds,
                        batch_size=batch_size)
    print(f"Saved {destination}; out-of-range utilities={overflow.size}; "
          f"max raw relative error={max_relative_error:.3g}", flush=True)


def main():
    paths = sorted(DATA.glob("reuse_utilities_raw_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No raw utility data in {DATA}")
    for path in paths:
        process(path)


if __name__ == "__main__":
    main()
