"""Conditional regional genotype likelihoods under a shared cohort template.

All functions here consume likelihood factors that separate over barcodes.
A finite divergence redraws a clone state from the baseline state distribution.
Each region integrates a single template after combining the clone messages.
"""

import numpy as np
from numba import njit
from scipy.special import logsumexp


@njit(cache=True)
def root_message(group_log_likelihood, prior, eta):
    """Log likelihood for each root state, after summing a clone's genotype."""
    out = np.empty_like(group_log_likelihood)
    for r in range(len(out)):
        row = group_log_likelihood[r]
        top = np.max(row)
        if top == -np.inf or eta == 0:
            out[r] = row
            continue
        likelihood = np.exp(row - top)
        marginal = np.sum(likelihood * prior)
        out[r] = top + np.log((1 - eta) * likelihood + eta * marginal)
    return out


@njit(cache=True)
def root_region_evidence(root_weights):
    values = np.empty(len(root_weights))
    for r in range(len(values)):
        top = np.max(root_weights[r])
        values[r] = (
            top if top == -np.inf else top + np.log(np.exp(root_weights[r] - top).sum())
        )
    return values


def clone_predictive_prior(root_weights, prior, eta):
    """Log prior on a new clone given root evidence from other clones."""
    z = logsumexp(root_weights, axis=-1, keepdims=True)
    if not np.isfinite(z).all():
        raise ValueError("other clone evidence is impossible under the cohort prior")
    with np.errstate(divide="ignore"):
        return np.logaddexp(
            np.log1p(-eta) + root_weights - z, np.log(eta) + np.log(prior)
        )


def conditional_root_priors(x, groups, prior, eta):
    """Root log weights omitting each clone in turn for predictive checks."""
    labels = sorted(set(groups) - {0})
    messages = {g: root_message(x[groups == g].sum(0), prior, eta) for g in labels}
    lp = np.broadcast_to(np.log(prior), x.shape[1:])
    # Direct sums also handle exact-zero likelihoods without inf-inf.
    return {g: sum((messages[h] for h in labels if h != g), start=lp) for g in labels}


def category_log_masses(group_likelihoods, prior, eta, baseline):
    """Integrate disjoint all-baseline, common-altered, and disagreement cases.

    At each added clone, propagate paths which already disagreed, plus paths
    whose first disagreement occurs at this clone. This keeps very small
    heterogeneity likelihoods accurate even when the common state is certain.
    """
    groups, regions, states = group_likelihoods.shape
    if not groups:
        raise ValueError("cohort evidence requires an assigned clone")
    with np.errstate(divide="ignore"):
        log_transition = np.log((1 - eta) * np.eye(states) + eta * prior)
    equal, different = agreement_log_masses(
        group[:, None, :] + log_transition for group in group_likelihoods
    )
    common = logsumexp(equal + np.log(prior)[None, :, None], axis=1)
    return np.column_stack(
        (
            common[:, baseline],
            logsumexp(np.delete(common, baseline, axis=1), axis=1),
            logsumexp(different + np.log(prior), axis=1),
        )
    )


def agreement_log_masses(log_weights):
    """Sum independent draws with equal states, and all paths with a disagreement.

    Inputs are log weights with any common batch axes and states on the last
    axis. Equal-state paths keep their last state. Disagreements are disjoint
    by their first unequal draw, preserving arbitrarily small probabilities.
    """
    iterator = iter(log_weights)
    equal = next(iterator)
    different = np.full(equal.shape[:-1], -np.inf)
    for local in iterator:
        # For each previous common genotype k, sum the alternatives l != k.
        before = np.full_like(local, -np.inf)
        after = np.full_like(local, -np.inf)
        before[..., 1:] = np.logaddexp.accumulate(local[..., :-1], axis=-1)
        after[..., :-1] = np.logaddexp.accumulate(local[..., :0:-1], axis=-1)[..., ::-1]
        first_difference = logsumexp(equal + np.logaddexp(before, after), axis=-1)
        different = np.logaddexp(
            different + logsumexp(local, axis=-1), first_difference
        )
        equal = equal + local
    return equal, different
