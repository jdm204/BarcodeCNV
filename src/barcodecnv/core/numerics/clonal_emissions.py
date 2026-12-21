"""Clonal detection, reference and allele likelihoods on active genes."""

import numpy as np
from scipy.special import expit, logsumexp

from .clonal_hmm import ClonalState
from .distributions import bb_ase_logpmf, bb_phased_pair_ll, student_t_ll, trunc_norm_ll
from .quadrature_rules import beta_uniform_quadrature


def expression_emissions(
    log_rates,
    log_folds,
    *,
    mean,
    sigma,
    minimum,
    ref_mask,
    prediction,
    residual_sd,
    ref_weight,
    student_df,
):
    """Use the fitted panel where supported and truncated detection elsewhere."""
    result = np.empty((len(log_rates), len(log_folds)))
    for k, lf in enumerate(log_folds):
        if ref_mask is None:
            result[:, k] = trunc_norm_ll(log_rates, mean, sigma, minimum, float(lf))
            continue
        result[ref_mask, k] = ref_weight * student_t_ll(
            log_rates[ref_mask] - (prediction[ref_mask] + float(lf)),
            residual_sd,
            df=student_df,
        )
        if np.any(~ref_mask):
            result[~ref_mask, k] = trunc_norm_ll(
                log_rates[~ref_mask], mean, sigma, minimum, float(lf)
            )
    return result


def allele_emissions(
    states: tuple[ClonalState, ...],
    h1,
    h2,
    representative,
    *,
    callable_loh,
    callable_het,
    concentration,
    ase_probability,
):
    """Combine callable-site evidence with one phased representative per gene."""
    result = np.zeros((len(h1), len(states), 2))
    if callable_loh is not None:
        for k, state in enumerate(states):
            result[:, k, :] += (callable_loh if state.is_loh else callable_het)[:, None]
    idx = np.flatnonzero(representative)
    if len(idx):
        first = h1[idx]
        total = first + h2[idx]
        ase = bb_ase_logpmf(first, total)
        lin = float(np.log1p(-ase_probability)) if ase_probability > 0 else 0.0
        lout = float(np.log(ase_probability)) if ase_probability > 0 else -np.inf
        for k, state in enumerate(states):
            l0, l1 = bb_phased_pair_ll(
                first,
                total - first,
                total,
                float(state.theta_major),
                concentration,
                ase_probability,
                lin,
                lout,
                ase,
            )
            result[idx, k, 0] += l0
            result[idx, k, 1] += l1
    return result


def offset_prior(sd, probability):
    """Normalized regional offset grid and prior log odds of CNA versus offset."""
    grid = np.linspace(-2.0, 2.0, 41, dtype=np.float64)
    weights = -0.5 * (grid / float(sd)) ** 2
    weights -= float(logsumexp(weights))
    return grid, weights, float(np.log((1.0 - probability) / probability))


def compare_reference_offset(
    log_rates,
    residuals,
    log_fold,
    *,
    mean,
    sigma,
    minimum,
    ref_weight,
    residual_sd,
    student_df,
    offsets,
    weights,
    prior_odds,
    allele_cna,
    allele_base,
):
    """Compare a copy change against a regional reference bias on the same genes."""
    detection_cna = float(
        np.sum(trunc_norm_ll(log_rates, mean, sigma, minimum, log_fold))
    )
    detection_base = float(np.sum(trunc_norm_ll(log_rates, mean, sigma, minimum, 0.0)))
    ref_cna = float(
        ref_weight
        * np.sum(student_t_ll(residuals - log_fold, residual_sd, df=student_df))
    )
    ref_grid = np.array(
        [
            ref_weight
            * float(
                np.sum(student_t_ll(residuals - float(d), residual_sd, df=student_df))
            )
            for d in offsets
        ]
    )
    ref_offset = float(logsumexp(weights + ref_grid))
    log_bf = (detection_cna + ref_cna + allele_cna) - (
        detection_base + ref_offset + allele_base
    )
    return log_bf, float(expit(log_bf + prior_odds))


def ancestral_bayes_factor(
    ll_entity: np.ndarray, k_state: int, log_init: np.ndarray
) -> tuple[float, int, int, int]:
    """Compare universal shared state ``k_state`` vs shared background with exceptions.

    Under ``H_shared``, all ``E`` barcodes share ``k_state``. Under
    ``H_exception``, a shared background ``k_state`` has an unknown fraction
    ``f ~ Beta(1, 1)`` of exception barcodes drawing an alternative state
    ``j != k_state`` (weighted by normalized ``log_init[j]``), conditioned on
    at least one exception. This avoids charging ``log_init[k_state]`` ``E``
    times against the agreeing barcodes in large cohorts.

    Parameters
    ----------
    ll_entity : ndarray of shape (E, K)
        Per-entity segment log-likelihoods across all ``K`` HMM states.
    k_state : int
        Index of the proposed clonal state.
    log_init : ndarray of shape (K,)
        Normalized log prior weights over states.

    Returns
    -------
    ancestral_log_bf, n_informative, n_supporting, n_conflicting
    """
    n_ent, k_states = ll_entity.shape
    if n_ent < 2 or k_states < 2:
        return float("nan"), 0, 0, 0

    thr_supp = float(np.log(3.0))
    thr_conf = float(np.log(10.0))
    n_info = 0
    n_supp = 0
    n_conf = 0
    for e in range(n_ent):
        row = ll_entity[e]
        ll_k = float(row[k_state])
        others = np.delete(row, k_state)
        ll_best_other = float(np.max(others)) if len(others) else -np.inf
        lr = ll_k - ll_best_other
        span = float(np.max(row) - np.min(row))
        if abs(lr) >= thr_supp or span >= 2.0:
            n_info += 1
        if lr >= thr_supp:
            n_supp += 1
        elif lr <= -thr_conf:
            n_conf += 1

    # Shared ancestral model: all E entities share the proposed state k_state.
    a = ll_entity[:, k_state].astype(np.float64)
    ll_shared = float(np.sum(a))

    # Alternative-state marginal log-likelihood per entity (given exception != k_state).
    alt_idx = np.array([j for j in range(k_states) if j != k_state], dtype=np.int64)
    log_alt_prior = log_init[alt_idx] - float(logsumexp(log_init[alt_idx]))
    b = logsumexp(ll_entity[:, alt_idx] + log_alt_prior[None, :], axis=1)

    # Exact Gauss-Legendre integration over exception frequency f ~ Beta(1, 1)
    # conditioned on at least one exception (P(>=1 exception) = E / (E + 1)).
    f_grid, lw_grid = beta_uniform_quadrature(n_ent)
    diff_ba = b - a
    lse_diff = float(logsumexp(diff_ba))

    log_ex_nodes = np.empty(len(f_grid), dtype=np.float64)
    for qi, fq in enumerate(f_grid):
        lf = float(np.log(fq))
        l1mf = float(np.log1p(-fq))
        log_tot = float(np.sum(np.logaddexp(l1mf + a, lf + b)))
        log_none = n_ent * l1mf + ll_shared
        gap = log_none - log_tot
        if gap < -1e-12:
            log_ex_nodes[qi] = log_tot + float(np.log(-np.expm1(gap)))
        else:
            # First-order exact asymptotic when all entities unanimously favour k_state.
            log_ex_nodes[qi] = log_none + (lf - l1mf) + lse_diff

    log_p_at_least_one = float(np.log(n_ent / float(n_ent + 1)))
    ll_exception = float(logsumexp(log_ex_nodes + lw_grid)) - log_p_at_least_one
    return float(ll_shared - ll_exception), n_info, n_supp, n_conf
