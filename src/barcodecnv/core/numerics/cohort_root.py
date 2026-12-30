"""Conditional regional genotype likelihoods under a shared cohort template.

All functions here consume likelihood factors that separate over barcodes.
A finite divergence redraws a clone state from the baseline state distribution.
Each region integrates a single template after combining the clone messages.
"""

import numpy as np
from scipy.special import logsumexp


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


def variation_lower_bound(probabilities, haploid_labels, haploid_mask):
    """Bound P(not all assigned clones agree) from clone × region × state marginals.

    All clones having state s is at most as probable as the least likely
    clone having s. Sum over disjoint physical states before complementing.
    """

    if len(probabilities) < 2:
        return np.zeros(probabilities.shape[1])
    agreement = probabilities.min(axis=0).sum(axis=-1)
    if np.any(haploid_mask):
        physical = np.asarray(haploid_labels)
        hap = probabilities[:, haploid_mask, :]
        agreement[haploid_mask] = sum(
            hap[..., physical == cn].sum(axis=-1).min(axis=0)
            for cn in np.unique(physical)
        )
    return np.clip(1.0 - agreement, 0.0, 1.0)
