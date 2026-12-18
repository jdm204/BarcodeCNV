"""Within-clone proposals and marginal likelihoods for one extra F81 edge."""

import numpy as np
from numba import njit
from scipy.special import gammaln, roots_jacobi

from .logmath import lae
from .phase_guides import unit


def integrated_reset(log_ratio, prior):
    """Integrate a common reset rate for R independent segments.

    Each segment contributes (1-rate) + rate * P(reset data)/P(copy data).
    Gauss-Jacobi integrates their degree R product with the Beta prior.
    The first axis indexes segments. Stream nodes to bound memory.
    """
    x, w = roots_jacobi(
        len(log_ratio) // 2 + 1, prior.edge_prior_beta - 1, prior.edge_prior_alpha - 1
    )
    total = np.full(log_ratio.shape[1:], -np.inf)
    for rate, weight in zip((x + 1) / 2, w / w.sum()):
        if weight > 0:
            score = np.logaddexp(np.log1p(-rate), np.log(rate) + log_ratio).sum(axis=0)
            total = np.logaddexp(total, np.log(weight) + score)
    return total


def split_prior(size, moved, prior):
    return np.log(prior.concentration) + prior.size_prior_weight * (
        gammaln(moved) + gammaln(size - moved) - gammaln(size)
    )


def balanced_background(record, balanced):
    """Center all inlier and shared outlier terms on balanced emissions.

    The first catalogue entry may itself be imbalanced in polyploid data.
    Nonmembers are fixed to balance only for local proposal generation.
    """
    base = record.emissions[:, balanced, 0]
    odds = np.full_like(record.outliers, -np.inf)
    if record.epsilon and len(record.starts):
        by_locus = np.bincount(
            record.locus, weights=base, minlength=len(record.transitions)
        )
        odds = (
            record.outliers
            + np.log(record.epsilon / (1 - record.epsilon))
            - np.add.reduceat(by_locus, record.starts)
        )
    return record.emissions - base[:, None, None], odds


@njit(cache=True, nogil=True)
def _alleles(obs, P, starts, ends, odds, idx, emissions):
    x = y = -np.log(2.0)
    for j in range(len(starts)):
        x, y = unit(
            x, y, starts[j], ends[j], P, obs, 0.0, odds[j], idx, emissions, 0, 0
        )
    return lae(x, y)


@njit(cache=True, nogil=True)
def carrier_sweep(d, P, starts, ends, odds, full):
    """Coordinate ascent for a shared LOH orientation, starting empty or full."""
    ids = np.full(len(d), full)
    pooled = np.zeros((len(P), 2))
    if full:
        for i in range(len(d)):
            pooled += d[i]
    idx = np.full(len(P), -1)
    score = _alleles(pooled, P, starts, ends, odds, idx, d)
    while True:
        changed = False
        for b in range(len(d)):
            trial = pooled - d[b] if ids[b] else pooled + d[b]
            val = _alleles(trial, P, starts, ends, odds, idx, d)
            if val > score + 1e-10:
                changed = True
                score = val
                ids[b] = not ids[b]
                pooled = trial
        if not changed:
            return ids


def oriented_pairs(model):
    """Count both global flips once, except for self-symmetric pairs."""
    f = model.flip
    return np.array(
        [
            (a, b, int((a, b) != (f[a], f[b])))
            for a in range(len(f))
            for b in range(len(f))
            if (a, b) <= (f[a], f[b])
        ]
    )


@njit(cache=True, nogil=True)
def local_reset(sides, rna, w, lp, mp, states, P, starts, ends, odds, bc, locus, E):
    # sides is candidate by barcode, membership -1 outside group
    out = np.empty(len(sides))
    idx = np.full(len(P), -1)
    obs = np.zeros((len(P), 2))
    for c, side in enumerate(sides):
        pooled = np.zeros((2, len(P), E.shape[1], 2))
        for j in range(len(bc)):
            k = side[bc[j]]
            if k < 0:
                continue
            for u in range(E.shape[1]):
                for h in range(2):
                    pooled[k, locus[j], u, h] += E[j, u, h]
        shared = reset = -np.inf
        for a, b, factor in states:
            for site in range(len(P)):
                obs[site, 0] = pooled[0, site, a, 0] + pooled[1, site, b, 0]
                obs[site, 1] = pooled[0, site, a, 1] + pooled[1, site, b, 1]
            af = _alleles(obs, P, starts, ends, odds, idx, pooled[0])
            r = -np.inf
            for q in range(len(w)):
                r = lae(r, w[q] + rna[c, 0, q, mp[a]] + rna[c, 1, q, mp[b]])
            r += lp[a] + factor * np.log(2.0)
            if a == b:
                shared = lae(shared, r + af)
            reset = lae(reset, r + af + lp[b])
        out[c] = reset - shared
    return out


def branch_gains(results, counts, home, prior):
    """Compare the new leaf, its collapse and moving its members as a block.

    With rate 1/2, exp(joint) = (1 + reset/copy)/2. When all members
    leave a leaf, its emission is constant and its transition sums to one.
    Thus the last placement row scores all existing destinations.
    """
    joint = np.array([r.joint[0] for r in results])
    moved = counts[-1]
    remaining = counts[:-1]
    with np.errstate(divide="ignore"):
        ratio = joint + np.log(np.maximum(0.0, 2 - np.exp(-joint)))
    gain = integrated_reset(ratio, prior) + split_prior(
        remaining[home] + moved, moved, prior
    )
    destinations = sum(r.placement[-1, :-1] for r in results)
    destinations += prior.size_prior_weight * (
        gammaln(remaining + moved) - gammaln(remaining)
    )
    return float(gain), float(destinations.max() - destinations[home])
