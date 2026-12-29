"""Compare fixed-observation KL estimators with the linear Gaussian KL."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.analyticals import analyticalKL
from src.modelPrior import GaussianModel, GaussianPrior


def _log_likelihoods(y_values, sample_count, seeds, prior, model, d, var_noise,
                     batch_size=32):
    """Use one independently seeded inner prior draw for each fixed y."""
    result = np.empty((len(y_values), sample_count))
    log_const = 0.5 * np.log(2 * np.pi * var_noise)
    for start in range(0, len(y_values), batch_size):
        stop = min(start + batch_size, len(y_values))
        predictions = np.empty((stop - start, sample_count))
        for i in range(start, stop):
            theta = prior(sample_count, int(seeds[i]))
            predictions[i - start] = model(theta, d).ravel()
        residual = y_values[start:stop, None] - predictions
        result[start:stop] = -0.5 * residual**2 / var_noise - log_const
    return result


def some_reuse_at_y(y_values, M, d, var_noise, prior, model, seeds):
    """Fixed-y version of Experiment.utils_batched_some_reuse."""
    loglikes = _log_likelihoods(y_values, M, seeds, prior, model, d, var_noise)
    logsum = logsumexp(loglikes, axis=1)
    log_evidence = logsum - np.log(M)
    weights = np.exp(loglikes - logsum[:, None])
    return np.sum(weights * loglikes, axis=1) - log_evidence


def no_reuse_ratio_at_y(y_values, M, L, d, var_noise, prior, model,
                        numerator_seeds, denominator_seeds):
    """Fixed-y version of Experiment.utils_batched_no_reuse_RATIO."""
    loglikes_m = _log_likelihoods(
        y_values, M, numerator_seeds, prior, model, d, var_noise
    )
    loglikes_l = _log_likelihoods(
        y_values, L, denominator_seeds, prior, model, d, var_noise
    )
    log_evidence_m = logsumexp(loglikes_m, axis=1) - np.log(M)
    log_evidence_l = logsumexp(loglikes_l, axis=1) - np.log(L)
    ratio = np.exp(log_evidence_m - log_evidence_l)
    weights = np.exp(loglikes_m - logsumexp(loglikes_l, axis=1)[:, None]) * (L / M)
    term1 = np.sum(weights * loglikes_m, axis=1)
    return term1 - log_evidence_l * ratio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d", type=float, default=3.0)
    parser.add_argument("--noise", type=float, default=0.5,
                        help="Observation noise variance")
    parser.add_argument("--m-prior", type=float, default=0.0)
    parser.add_argument("--var-prior", type=float, default=2.0)
    parser.add_argument("--M", type=int, nargs="+", default=[500, 1000, 5000, 10000],
                        help="Inner sample sizes; L equals M for each run")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--y-points", type=int, default=81)
    parser.add_argument("--y-sigmas", type=float, default=2.0,
                        help="Half-width of y range in predictive standard deviations")
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    if args.noise <= 0 or args.var_prior <= 0 or min(*args.M, args.trials) < 1:
        parser.error("noise, var-prior, all M values, and trials must be positive")
    if len(set(args.M)) != len(args.M):
        parser.error("M values must be distinct")
    if args.y_points < 2 or args.y_sigmas <= 0:
        parser.error("y-points must be at least 2 and y-sigmas must be positive")

    predictive_mean = args.d * args.m_prior
    predictive_sd = np.sqrt(args.d**2 * args.var_prior + args.noise)
    y_values = np.linspace(predictive_mean - args.y_sigmas * predictive_sd,
                           predictive_mean + args.y_sigmas * predictive_sd,
                           args.y_points)
    analytical = analyticalKL(y_values, args.d, args.m_prior,
                              args.var_prior, args.noise)
    prior = GaussianPrior(args.m_prior, args.var_prior)
    rng = np.random.default_rng(args.seed)
    data_dir = ROOT / "data" / "bias_variance_study"
    data_dir.mkdir(parents=True, exist_ok=True)
    for M in args.M:
        estimates = np.empty((args.trials, len(y_values), 2))
        for trial in range(args.trials):
            numerator_seeds = rng.integers(0, 2**32, size=len(y_values))
            denominator_seeds = rng.integers(0, 2**32, size=len(y_values))
            estimates[trial, :, 0] = some_reuse_at_y(
                y_values, M, args.d, args.noise, prior, GaussianModel, numerator_seeds
            )
            estimates[trial, :, 1] = no_reuse_ratio_at_y(
                y_values, M, M, args.d, args.noise, prior, GaussianModel,
                numerator_seeds, denominator_seeds
            )
            if (trial + 1) % 10 == 0 or trial + 1 == args.trials:
                print(f"M=L={M}: trial {trial + 1}/{args.trials}", flush=True)

        means = estimates.mean(axis=0)
        variances = estimates.var(axis=0)
        path = data_dir / f"kl_vs_y_M={M}_d={args.d}_noise={args.noise}.npz"
        np.savez_compressed(
            path, y_values=y_values, analytical=analytical,
            means=means, variances=variances,
            counts=np.full_like(means, args.trials, dtype=int),
            methods=np.array(["some_reuse", "no_reuse_RATIO"]),
            d=args.d, noise=args.noise, m_prior=args.m_prior,
            var_prior=args.var_prior, M=M, L=M,
            trials=args.trials, y_sigmas=args.y_sigmas, seed=args.seed,
        )
        print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
