"""Expression prediction for a gene held out of a native cohort fit."""

import numpy as np
from scipy.special import logsumexp

from .joint_reference import _log_integral


def gene_predictive_score(reference, gene, posterior, segment):
    """Marginal log predictive mass for one gene under the training CN posterior.

    Use the full-data reference workspace to read the omitted gene's observations.
    Conditional on a shared phase component, one state is drawn per clone.
    A fresh gene scale is integrated from its prior. For reference-free genes
    the score is conditional on the observed gene total. Separate gene scores
    are marginal predictions and need not factorize across adjacent genes.
    """
    if not 0 <= segment < len(posterior.cuts) - 1:
        raise ValueError("gene segment is outside the training partition")
    active, terms, centres, referenced, total = reference._terms(gene)
    weights = posterior.component_weights
    groups = np.asarray(posterior.barcode_to_clone or tuple(range(len(active))))
    if groups.shape != active.shape:
        raise ValueError("held-out and training barcode axes disagree")
    if terms is None:
        return 0.0
    groups = groups[active]
    members = [(group, np.flatnonzero(groups == group)) for group in np.unique(groups)]
    with np.errstate(divide="ignore"):
        log_weights = np.log(weights)
        log_state = np.log(
            np.array(
                [
                    [c.probabilities[segment] for c in chains]
                    for chains in posterior.cn_chains
                ]
            )
        )

    def conditional(t):
        likelihood = terms(t)
        score = np.broadcast_to(log_weights, (*np.shape(t), len(weights))).copy()
        for group, indices in members:
            pooled = likelihood[..., indices, :].sum(axis=-2)
            score += logsumexp(pooled[..., None, :] + log_state[:, group], axis=-1)
        return logsumexp(score, axis=-1)

    def normal_component(location, sd):
        if sd == 0:
            return float(conditional(location))
        normalizer = np.log(sd * np.sqrt(2 * np.pi))
        return _log_integral(
            lambda t: conditional(t) - 0.5 * ((t - location) / sd) ** 2 - normalizer,
            np.r_[centres, location + sd * np.array([-8, 0, 8])],
        ).log_value

    if not referenced:
        return float(np.log(total) + _log_integral(conditional, centres).log_value)
    options = reference.depth.options
    sd = options.reference_error_sd
    inlier = normal_component(-0.5 * sd**2, sd)
    eps = options.reference_outlier_probability
    if not eps:
        return inlier
    tail = normal_component(0, options.reference_outlier_log_sd)
    return float(np.logaddexp(np.log1p(-eps) + inlier, np.log(eps) + tail))
