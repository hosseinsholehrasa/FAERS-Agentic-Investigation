#!/usr/bin/env python3
"""EBGM by the Gamma-Poisson Shrinker (GPS), DuMouchel (1999), "Bayesian Data Mining in Large
Frequency Tables, with an Application to the FDA Spontaneous Reporting System", The American
Statistician 53(3).

Model:
    N_ij | lambda_ij ~ Poisson(E_ij * lambda_ij)
    lambda_ij ~ pi * Gamma(alpha1, beta1) + (1 - pi) * Gamma(alpha2, beta2)

N is the observed co-report count and E the expected count under independence. The five
hyperparameters are fitted by maximum likelihood over all (N, E) pairs supplied. EBGM is
exp(E[log lambda | N, E]); EBGM05 is the 5th percentile of the same posterior.

The prior is fitted on the cohort's drug x reaction grid, including zero counts, not on all
drugs in FAERS. This is an independent implementation; its results may differ slightly from
the openEBGM R package.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize
from scipy.special import digamma
from scipy.stats import nbinom, gamma as gamma_dist


def _nb_logpmf(n: np.ndarray, e: np.ndarray, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """log P(N=n | E=e) marginalizing a Poisson(E*lambda) likelihood over a
    Gamma(alpha, beta) prior on lambda -- i.e. N is Negative-Binomial with
    r=alpha, p=beta/(beta+e)."""
    p = beta / (beta + e)
    return nbinom.logpmf(n, alpha, p)


def _neg_log_likelihood(
    theta: np.ndarray, n: np.ndarray, e: np.ndarray, min_count: int | None = None
) -> float:
    # Unconstrained parametrization: log for positivity (alpha, beta),
    # logit for the (0,1)-constrained mixture weight pi.
    log_a1, log_b1, log_a2, log_b2, logit_pi = theta
    a1, b1 = np.exp(log_a1), np.exp(log_b1)
    a2, b2 = np.exp(log_a2), np.exp(log_b2)
    pi = 1.0 / (1.0 + np.exp(-logit_pi))

    log_p1 = np.log(pi) + _nb_logpmf(n, e, a1, b1)
    log_p2 = np.log(1.0 - pi) + _nb_logpmf(n, e, a2, b2)

    m = np.maximum(log_p1, log_p2)
    log_mix = m + np.log(np.exp(log_p1 - m) + np.exp(log_p2 - m))

    if min_count:
        # n is left-truncated at min_count (generate_candidate_signals only
        # keeps pairs with a >= config.MIN_CASE_COUNT before this is ever
        # called) -- fitting the untruncated NB-mixture likelihood on
        # truncated data biases the fit toward "elevated" pairs, since the
        # low/zero-count cells that anchor the "nothing going on" component
        # are excluded by construction. Standard left-truncation correction:
        # divide each pair's likelihood by P(N >= min_count | that pair's E),
        # i.e. subtract log P(N >= min_count) computed under the SAME
        # pi-weighted mixture (not per-component truncation).
        p1 = b1 / (b1 + e)
        p2 = b2 / (b2 + e)
        sf1 = nbinom.sf(min_count - 1, a1, p1)
        sf2 = nbinom.sf(min_count - 1, a2, p2)
        # Clip before log: for tiny e with small alpha, P(N >= min_count)
        # can underflow to exactly 0.0, and log(0) = -inf here would flip
        # sign under the subtraction below and corrupt the whole sum.
        mixture_sf = np.clip(pi * sf1 + (1.0 - pi) * sf2, 1e-300, 1.0)
        log_trunc = np.log(mixture_sf)
        log_mix = log_mix - log_trunc

    return -np.sum(log_mix)


# DuMouchel-style starting values: component 1 is a tight prior near
# lambda=1 (the "most pairs are unremarkable" component), component 2 is a
# diffuse prior capturing the smaller population of genuinely elevated
# pairs. These are starting points for the optimizer, not fixed values --
# the optimizer is free to converge with the
# roles swapped from this starting intent. fit_gps() reorders its return
# value so "component 1" always means "the majority-weight component" by
# convention, regardless of which one the optimizer's internal indices
# landed on -- see fit_gps()'s relabelling step.
_INITIAL_PARAMS = dict(alpha1=0.2, beta1=0.1, alpha2=2.0, beta2=4.0, pi=1.0 / 3.0)


def fit_gps(n: np.ndarray, e: np.ndarray, min_count: int | None = None) -> dict[str, float]:
    """Fit the 5 GPS hyperparameters by MLE over every (N, E) pair supplied.
    Fit once on the whole table, not per pair.

    min_count: pass the threshold here ONLY if n/e were pre-filtered to
    N >= that threshold -- see _neg_log_likelihood's truncation correction.
    generate_candidate_signals fits on disproportionality.py's zero-inclusive
    build_gps_fit_table() grid (N >= 0, untruncated), so it passes
    min_count=None. Leave None whenever the table isn't truncated."""

    n = np.asarray(n, dtype=float)
    e = np.asarray(e, dtype=float)

    init_pi = _INITIAL_PARAMS["pi"]
    theta0 = np.array([
        np.log(_INITIAL_PARAMS["alpha1"]),
        np.log(_INITIAL_PARAMS["beta1"]),
        np.log(_INITIAL_PARAMS["alpha2"]),
        np.log(_INITIAL_PARAMS["beta2"]),
        np.log(init_pi / (1.0 - init_pi)),  # logit(pi), refined by the optimizer
    ])

    result = optimize.minimize(
        _neg_log_likelihood,
        theta0,
        args=(n, e, min_count),
        method="Nelder-Mead",
        options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-6},
    )

    if not result.success:
        import warnings

        warnings.warn(
            f"GPS fit did not converge (scipy message: {result.message!r}) -- "
            "downstream EBGM/EBGM05 come from an unconverged optimum; check "
            "the 'converged' flag in the returned dict before trusting them.",
            RuntimeWarning,
            stacklevel=2,
        )

    log_a1, log_b1, log_a2, log_b2, logit_pi = result.x
    alpha1, alpha2 = float(np.exp(log_a1)), float(np.exp(log_a2))
    pi = float(1.0 / (1.0 + np.exp(-logit_pi)))

    # The optimizer can report success on a degenerate boundary solution (mixture collapsed
    # to one component), for example when the fitting table has no background pairs. Raise
    # rather than use it.
    if not (0.01 < pi < 0.99) or min(alpha1, alpha2) < 1e-3:
        raise RuntimeError(
            f"GPS fit converged to a degenerate solution: alpha1={alpha1:.4g} "
            f"alpha2={alpha2:.4g} pi={pi:.4g}. This usually means the fitting "
            "table has no real 'background' population (e.g. it's restricted "
            "to an already-elevated/channeled subset) -- check what data was "
            "passed to fit_gps, not just these hyperparameters."
        )

    beta1, beta2 = float(np.exp(log_b1)), float(np.exp(log_b2))

    # Order the components so component 1 has the majority weight. The mixture is symmetric,
    # so EBGM and EBGM05 do not change.
    if pi < 0.5:
        alpha1, alpha2 = alpha2, alpha1
        beta1, beta2 = beta2, beta1
        pi = 1.0 - pi

    return {
        "alpha1": alpha1,
        "beta1": beta1,
        "alpha2": alpha2,
        "beta2": beta2,
        "pi": pi,
        "converged": bool(result.success),
        "n_pairs_fit": int(len(n)),
    }


def posterior_component_weight(n: np.ndarray, e: np.ndarray, params: dict[str, float]) -> np.ndarray:
    """Q_ij: posterior probability a pair belongs to component 1, given its
    own (N, E). Used to weight the two-component posterior mean/quantiles."""
    a1, b1, a2, b2, pi = (
        params["alpha1"], params["beta1"], params["alpha2"], params["beta2"], params["pi"],
    )
    log_p1 = np.log(pi) + _nb_logpmf(n, e, a1, b1)
    log_p2 = np.log(1.0 - pi) + _nb_logpmf(n, e, a2, b2)
    m = np.maximum(log_p1, log_p2)
    log_denom = m + np.log(np.exp(log_p1 - m) + np.exp(log_p2 - m))
    return np.exp(log_p1 - log_denom)


def ebgm(n: np.ndarray, e: np.ndarray, params: dict[str, float]) -> np.ndarray:
    """exp(E[log(lambda_ij) | N, E]) -- DuMouchel's actual EBGM (the name is
    "geometric" mean, not arithmetic): for X ~ Gamma(shape=a, rate=b),
    E[log X] = digamma(a) - log(b). The two-component posterior mixture's
    geometric mean is the Q-weighted average IN LOG SPACE, exponentiated at
    the end -- NOT the Q-weighted average of the two components' arithmetic
    means (that would be E[lambda], a strictly larger quantity by Jensen's
    inequality, and not what "EBGM" refers to in DuMouchel 1999 or openEBGM)."""
    n = np.asarray(n, dtype=float)
    e = np.asarray(e, dtype=float)
    q = posterior_component_weight(n, e, params)
    a1, b1, a2, b2 = params["alpha1"], params["beta1"], params["alpha2"], params["beta2"]
    log_mean1 = digamma(a1 + n) - np.log(b1 + e)
    log_mean2 = digamma(a2 + n) - np.log(b2 + e)
    return np.exp(q * log_mean1 + (1 - q) * log_mean2)


def ebgm_lower_bound(
    n: np.ndarray, e: np.ndarray, params: dict[str, float], quantile: float = 0.05
) -> np.ndarray:
    """EBGM05 (or another quantile) per pair: the given quantile of the
    two-component Gamma posterior mixture
        Q*Gamma(alpha1+N, beta1+E) + (1-Q)*Gamma(alpha2+N, beta2+E)
    found by bisection on the mixture CDF, one pair at a time (cheap per
    call; the table sizes here -- thousands of pairs -- make a Python loop
    fine without needing a vectorized quantile solver)."""

    n = np.asarray(n, dtype=float)
    e = np.asarray(e, dtype=float)
    q = posterior_component_weight(n, e, params)
    a1, b1, a2, b2 = params["alpha1"], params["beta1"], params["alpha2"], params["beta2"]

    post_a1 = a1 + n
    post_b1 = b1 + e
    post_a2 = a2 + n
    post_b2 = b2 + e

    out = np.empty(len(n))
    for i in range(len(n)):
        qi = q[i]

        def mixture_cdf(x, qi=qi, pa1=post_a1[i], pb1=post_b1[i], pa2=post_a2[i], pb2=post_b2[i]):
            # scipy's gamma uses shape/scale; our Gamma(shape=a, rate=b) has scale=1/b
            return (
                qi * gamma_dist.cdf(x, a=pa1, scale=1.0 / pb1)
                + (1 - qi) * gamma_dist.cdf(x, a=pa2, scale=1.0 / pb2)
            )

        # Bracket the root: the ARITHMETIC posterior mean (not ebgm(), which
        # is the geometric mean) is a safe, generous upper bound here, since
        # any distribution's arithmetic mean always exceeds any of its
        # lower quantiles -- true regardless of which mean ebgm() reports.
        mean_est = qi * post_a1[i] / post_b1[i] + (1 - qi) * post_a2[i] / post_b2[i]
        hi = max(mean_est * 5, 1.0)
        lo = 1e-6

        root_fn = lambda x: mixture_cdf(x) - quantile  # noqa: E731
        for _ in range(6):
            try:
                out[i] = optimize.brentq(root_fn, lo, hi, xtol=1e-6)
                break
            except ValueError:
                # Not bracketed: CDF(hi) still below the target quantile
                # (widen hi) or CDF(lo) already above it (shrink lo towards
                # 0 isn't possible -- widen hi is the only real failure
                # mode in practice, but check both ends defensively).
                if root_fn(lo) > 0:
                    lo /= 10
                else:
                    hi *= 10
        else:
            out[i] = optimize.brentq(root_fn, lo, hi, xtol=1e-6)

    return out
