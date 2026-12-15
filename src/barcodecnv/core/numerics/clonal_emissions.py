"""Clonal detection, reference and allele likelihoods on active genes."""

import numpy as np
from scipy.special import expit, logsumexp

from .clonal_hmm import ClonalState
from .distributions import bb_ase_logpmf, bb_phased_pair_ll, student_t_ll, trunc_norm_ll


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
