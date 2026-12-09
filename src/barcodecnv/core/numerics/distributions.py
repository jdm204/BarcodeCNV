"""Pure statistical distribution log-likelihoods and bounded MLE solvers.

Domain-independent numerical estimators used across calling stages:
- Negative-binomial detection-rate dispersion fit and exact log-space inversion.
- Left-truncated Normal bounded MLE and log-likelihood.
- Robust Student-t bounded linear regression and log-likelihood.
- Callable-site heterozygosity binomial-power MLE and log-likelihood.
- Beta-binomial allele log-PMF and ASE-outlier phased pair log-likelihood.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import betaln, gammaln, log_ndtr

LTN_T_BOUNDS: tuple[float, float] = (-2.0, 2.0)
LTN_SIG_BOUNDS: tuple[float, float] = (0.2, 4.0)
LTN_BOUND_TOL: float = 1e-3
LTN_RELAX_T: float = 0.25
LTN_RELAX_SIG_FACTOR: float = 1.25


def fit_nb_dispersion(mean_x: np.ndarray, frac_cells: np.ndarray) -> float:
    """Fit global NB dispersion r from p_g = 1 - (1 + mean_x / r)^(-r)."""
    if len(mean_x) < 10:
        return 2.0

    def loss(log_r: float) -> float:
        r = float(np.exp(log_r))
        pred = 1.0 - (1.0 + mean_x / r) ** (-r)
        return float(np.median((frac_cells - pred) ** 2))

    opt = minimize_scalar(loss, bounds=(-3.0, 4.0), method="bounded")
    return float(np.exp(opt.x))


def fit_left_truncated_normal_detailed(
    u: np.ndarray,
    u_min: float,
    *,
    t_bounds: tuple[float, float] = LTN_T_BOUNDS,
    sig_bounds: tuple[float, float] = LTN_SIG_BOUNDS,
) -> tuple[float, float, float, tuple[str, ...]]:
    """Bounded MLE of (mu, sigma) for X ~ N(mu, sigma^2) left-truncated at u_min.

    Parameterises in ``(t, log_sig)`` with ``t = (u_min - mu) / sig`` bounded to
    ``t_bounds`` (default ``[-2.0, 2.0]``) and ``sig`` bounded to ``sig_bounds``
    (default ``[0.2, 4.0]``). Returns ``(mu, sigma, t, active_bounds)``, where
    ``active_bounds`` lists every box constraint reached at the optimum.
    """
    if len(u) < 2:
        return float(u_min), 1.0, 0.0, ()

    t_lo, t_hi = float(t_bounds[0]), float(t_bounds[1])
    s_lo, s_hi = float(sig_bounds[0]), float(sig_bounds[1])
    ls_lo, ls_hi = float(np.log(s_lo)), float(np.log(s_hi))

    def nll(theta: np.ndarray) -> float:
        t = float(theta[0])
        log_sig = float(theta[1])
        sig = float(np.exp(log_sig))
        mu = u_min - t * sig
        log_pdf = -0.5 * np.log(2.0 * np.pi) - log_sig - 0.5 * ((u - mu) / sig) ** 2
        log_surv = float(log_ndtr(-t))
        return -float(np.sum(log_pdf - log_surv))

    s_init = float(np.clip(np.std(u), max(0.4, s_lo), min(3.0, s_hi)))
    t_init = float(
        np.clip(
            (u_min - (float(np.median(u)) - 0.3)) / s_init,
            max(t_lo + 0.1, -1.5),
            min(t_hi - 0.1, 1.5),
        )
    )
    res = minimize(
        nll,
        np.array([t_init, np.log(s_init)], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(t_lo, t_hi), (ls_lo, ls_hi)],
    )
    t = float(res.x[0])
    log_sig = float(res.x[1])
    sig = float(np.exp(log_sig))
    mu = float(u_min - t * sig)

    active: list[str] = []
    if t <= t_lo + LTN_BOUND_TOL:
        active.append("t_lower")
    if t >= t_hi - LTN_BOUND_TOL:
        active.append("t_upper")
    if log_sig <= ls_lo + LTN_BOUND_TOL:
        active.append("sigma_lower")
    if log_sig >= ls_hi - LTN_BOUND_TOL:
        active.append("sigma_upper")
    return mu, sig, t, tuple(active)


def fit_left_truncated_normal(u: np.ndarray, u_min: float) -> tuple[float, float]:
    """Bounded MLE of (mu, sigma) for X ~ N(mu, sigma^2) left-truncated at u_min."""
    mu, sig, _, _ = fit_left_truncated_normal_detailed(u, u_min)
    return mu, sig


def trunc_norm_ll(
    u: np.ndarray, mu: float, sig: float, u_min: float, log_fold: float
) -> np.ndarray:
    m = mu + log_fold
    log_pdf = -0.5 * np.log(2.0 * np.pi) - np.log(sig) - 0.5 * ((u - m) / sig) ** 2
    log_surv = float(log_ndtr((m - u_min) / sig))
    return log_pdf - log_surv


def fit_shrunk_ref_student_t(
    x_ref: np.ndarray, y_u: np.ndarray, *, df: float = 4.0
) -> tuple[float, float, float]:
    """Fit robust Student-t(df) regression y_u ~ beta0 + beta1 * x_ref, beta1 in [0, 1]."""

    def nll(theta: np.ndarray) -> float:
        b0 = float(theta[0])
        b1 = float(theta[1])
        ls = float(np.clip(theta[2], -3.0, 3.0))
        s = float(np.exp(ls))
        z = (y_u - (b0 + b1 * x_ref)) / s
        return float(np.sum(ls + 0.5 * (df + 1.0) * np.log1p((z * z) / df)))

    init = np.array(
        [float(np.median(y_u)), 0.5, np.log(max(float(np.std(y_u)) * 0.5, 0.3))]
    )
    res = minimize(
        nll,
        init,
        method="L-BFGS-B",
        bounds=[(None, None), (0.0, 1.0), (-3.0, 3.0)],
    )
    return float(res.x[0]), float(res.x[1]), float(np.exp(res.x[2]))


def student_t_ll(res: np.ndarray, scale: float, *, df: float = 4.0) -> np.ndarray:
    c = (
        gammaln(0.5 * (df + 1.0))
        - gammaln(0.5 * df)
        - 0.5 * np.log(df * np.pi)
        - np.log(scale)
    )
    return c - 0.5 * (df + 1.0) * np.log1p((res / scale) ** 2 / df)


def fit_callable_site_het_rate(c_eff: np.ndarray, has_het: np.ndarray) -> float:
    """Exact 1D MLE of per-site heterozygosity q under P(y=1|c) = 1 - (1 - q)^c."""
    if len(c_eff) < 5 or has_het.sum() == 0:
        return 0.25
    if has_het.sum() == len(has_het):
        return 0.85

    def nll(q: float) -> float:
        log1mq = np.log1p(-q)
        p_hom = np.exp(c_eff * log1mq)
        p_het = np.maximum(1.0 - p_hom, 1e-12)
        return -float(
            np.sum(has_het * np.log(p_het) + (1.0 - has_het) * c_eff * log1mq)
        )

    opt = minimize_scalar(nll, bounds=(0.02, 0.90), method="bounded")
    return float(np.clip(opt.x, 0.02, 0.90))


def callable_loh_loglik(
    c_eff: np.ndarray, has_het: np.ndarray, q_site: float
) -> np.ndarray:
    """Per-gene log-likelihood of observing >=1 callable het site given c_eff sites.

    Genes with ``c_eff == 0`` (unassayed) receive strictly ``0.0`` log-likelihood.
    """
    out = np.zeros(len(c_eff), dtype=np.float64)
    pos = c_eff > 0
    if not np.any(pos):
        return out
    c = c_eff[pos]
    y = has_het[pos]
    log1mq = float(np.log1p(-np.clip(q_site, 1e-6, 1.0 - 1e-6)))
    p_hom = np.exp(c * log1mq)
    p_het = np.maximum(1.0 - p_hom, 1e-12)
    out[pos] = y * np.log(p_het) + (1.0 - y) * c * log1mq
    return out


def nb_invert_detection(frac: np.ndarray, r_hat: float, n_cells: int):
    """Invert NB detection rate p = 1 - (1 + lam/r)^(-r) to (lam, log_lam)."""
    p_clip = np.clip(
        np.asarray(frac, dtype=np.float64), 0.0, 1.0 - 0.5 / float(n_cells)
    )
    r_safe = max(float(r_hat), 1e-6)
    log_cap = float(np.log1p(1e6 / r_safe))
    log_term = np.minimum((-1.0 / r_safe) * np.log1p(-p_clip), log_cap)
    lam = r_safe * np.expm1(log_term)
    return lam, np.log(np.maximum(lam, 1e-12))


def bb_logpmf(k: np.ndarray, n: np.ndarray, p: float, conc: float) -> np.ndarray:
    a = p * conc
    b = (1.0 - p) * conc
    c_bin = -np.log(n + 1.0) - betaln(n - k + 1.0, k + 1.0)
    return c_bin + betaln(k + a, n - k + b) - betaln(a, b)


def bb_ase_logpmf(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    return bb_logpmf(k, n, 0.5, 1.0)


def bb_phased_pair_ll(
    k0, k1, n, theta: float, conc: float, p_ase: float, lin: float, lout: float, ll_ase
):
    """Compute (phase_0, phase_1) allele log-likelihoods with optional ASE outlier mixture."""
    l0 = bb_logpmf(k0, n, theta, conc)
    l1 = bb_logpmf(k1, n, theta, conc)
    if p_ase > 0:
        l0 = np.logaddexp(lin + l0, lout + ll_ase)
        l1 = np.logaddexp(lin + l1, lout + ll_ase)
    return l0, l1
