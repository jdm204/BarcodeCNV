"""Finite mixtures of catalogue copy states, conditional on joint-cut segment likelihoods."""

import numpy as np
from numba import njit
from scipy.special import gammaln, logsumexp


def log_partition_weights(states, max_items):
    """Prior mass of a labeled allocation with u used states, divided by prod(n_s!).

    K available states has a truncated geometric prior. Given K, draw a uniformly
    random subset of the catalogue and symmetric Dirichlet(1) frequencies on it.
    Integrate both the frequencies and the available subset (including unused states).
    """
    k = np.arange(1, states + 1)
    prior = -np.log(2.0) * k
    prior -= logsumexp(prior)
    size = np.arange(max_items + 1)[:, None]
    out = np.full((max_items + 1, states + 1), -np.inf)
    for u in range(states + 1):
        keep = k >= u
        j = k[keep]
        include = (
            gammaln(j + 1)
            - gammaln(j - u + 1)
            + gammaln(states - u + 1)
            - gammaln(states + 1)
        )
        out[:, u] = logsumexp(
            prior[keep] + include + gammaln(j) - gammaln(size + j), axis=1
        )
    return out


@njit(cache=True)
def _predict(counts, table):
    n = counts.sum()
    u = np.count_nonzero(counts)
    logits = np.empty(len(counts))
    for s, c in enumerate(counts):
        logits[s] = np.log1p(c) + table[n + 1, u + int(c == 0)] - table[n, u]
    return logits


@njit(cache=True)
def _draw(logits):
    weights = np.exp(logits - logits.max())
    cutoff = np.random.random() * weights.sum()
    c = 0.0
    for i in range(len(weights)):
        c += weights[i]
        if c > cutoff:
            return i
    return len(weights) - 1


@njit(cache=True)
def _sample(x, group, n_groups, table, escape, draws, burn, seed, pooled_start):
    np.random.seed(seed)
    n, states = x.shape
    z = np.empty(n, np.int64)
    roots = np.empty(n_groups, np.int64)
    counts = np.zeros(states, np.int64)
    copying = np.zeros(n, np.bool_)
    common = np.argmax(x.sum(axis=0))
    for g in range(n_groups):
        roots[g] = np.argmax(x[group == g].sum(axis=0))
        counts[roots[g]] += 1
    for i in range(n):
        copying[i] = group[i] >= 0 and pooled_start
        if copying[i]:
            z[i] = roots[group[i]]
        else:
            z[i] = common if pooled_start else np.argmax(x[i])
            counts[z[i]] += 1
    result = np.empty((draws, n), np.int16)
    for it in range(burn + 2 * draws):
        for i in np.random.permutation(n):
            if not copying[i]:
                counts[z[i]] -= 1
            logits = _predict(counts, table) + x[i]
            if group[i] >= 0:
                choices = np.empty(states + 1)
                choices[:states] = np.log(escape) + logits
                choices[-1] = np.log1p(-escape) + x[i, roots[group[i]]]
                state = _draw(choices)
                copying[i] = state == states
                z[i] = roots[group[i]] if copying[i] else state
            else:
                z[i] = _draw(logits)
            if not copying[i]:
                counts[z[i]] += 1
        for g in range(n_groups):
            counts[roots[g]] -= 1
            logits = _predict(counts, table)
            for i in range(n):
                if copying[i] and group[i] == g:
                    logits += x[i]
            roots[g] = _draw(logits)
            counts[roots[g]] += 1
            for i in range(n):
                if copying[i] and group[i] == g:
                    z[i] = roots[g]
        # Exchange similar catalogue labels collectively. The allocation prior is symmetric.
        a, b = np.random.randint(states), np.random.randint(states)
        if a != b:
            delta = 0.0
            for i in range(n):
                if z[i] == a:
                    delta += x[i, b] - x[i, a]
                elif z[i] == b:
                    delta += x[i, a] - x[i, b]
            if np.log(np.random.random()) < delta:
                for i in range(n):
                    if z[i] == a:
                        z[i] = b
                    elif z[i] == b:
                        z[i] = a
                for g in range(n_groups):
                    if roots[g] == a:
                        roots[g] = b
                    elif roots[g] == b:
                        roots[g] = a
                counts[a], counts[b] = counts[b], counts[a]
        if it >= burn and (it - burn) % 2 == 0:
            result[(it - burn) // 2] = z
    return result


@njit(cache=True)
def summarize(samples, states):
    draws, n = samples.shape
    same = np.zeros((n, n))
    occupancy = np.zeros(states + 1)
    marginal = np.zeros((n, states))
    for z in samples:
        present = np.zeros(states, np.bool_)
        for i in range(n):
            present[z[i]] = True
            marginal[i, z[i]] += 1
            for j in range(i):
                if z[i] == z[j]:
                    same[j, i] += 1
        occupancy[np.count_nonzero(present)] += 1
    different = 1 - (same + same.T) / draws
    np.fill_diagonal(different, 0.0)
    return occupancy / draws, marginal / draws, different


def fit_region(x, groups=None, draws=512, seed=7311, escape=0.1, threshold=0.99):
    """Infer occupied states and pairwise differences. Flat likelihoods abstain."""
    x = np.asarray(x, float)
    if (
        x.ndim != 2
        or x.shape[1] < 2
        or not np.isfinite(x).all()
        or not 0 < escape < 1
        or not 0 < threshold < 1
        or draws < 1
    ):
        raise ValueError("invalid regional likelihoods or settings")
    n, states = x.shape
    groups = np.zeros(n, int) if groups is None else np.asarray(groups, int)
    if groups.shape != (n,) or (groups < 0).any():
        raise ValueError("invalid external memberships")
    informative = np.ptp(x, axis=1) > 1e-10
    take = np.flatnonzero(informative)
    x = x[take]
    margin = np.zeros((n, states))
    diff = np.full((n, n), np.nan)
    np.fill_diagonal(diff, 0.0)
    edges = np.zeros((n, n), bool)
    occ = np.zeros(states + 1)
    if not len(take):
        occ[0] = 1
        return occ, margin, diff, edges, 0.0
    y = groups[take]
    g = np.full(len(y), -1, int)
    held = [label for label in np.unique(y) if label > 0 and (y == label).sum() > 1]
    for j, label in enumerate(held):
        g[y == label] = j
    weights = log_partition_weights(states, len(y) + len(held))
    chains = [
        summarize(
            _sample(
                x,
                g,
                len(held),
                weights,
                escape,
                draws,
                max(100, draws // 2),
                seed + i,
                i == 0,
            ),
            states,
        )
        for i in range(2)
    ]
    occ = (chains[0][0] + chains[1][0]) / 2
    margin[take] = (chains[0][1] + chains[1][1]) / 2
    ix = np.ix_(take, take)
    diff[ix] = (chains[0][2] + chains[1][2]) / 2
    # At least some direct evidence must favor different over equal states,
    # averaging uniformly over the catalogue under both pair hypotheses.
    unpooled = np.exp(x - logsumexp(x, axis=1, keepdims=True))
    overlap = unpooled @ unpooled.T
    edges[ix] = (np.minimum(chains[0][2], chains[1][2]) >= threshold) & (
        overlap < 1 / states - 1e-12
    )
    np.fill_diagonal(edges, False)
    disagreement = np.max(np.abs(chains[0][2] - chains[1][2]))
    return occ, margin, diff, edges, float(disagreement)
