"""Gene-local allele variation independent of the clone partition."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
from numba import njit

from .hmm import _viterbi
from .logmath import lae


@lru_cache(maxsize=64)
def mixture_rule(n):
    """Integrate over proportions for n barcodes observed in one unit.

    The simplex Jacobian brings the maximum degree to n+1. For large n,
    resolve the O(1/n) endpoint layer with O(sqrt(n)) Legendre nodes.
    """
    nodes = min((n + 3) // 2, int(np.ceil(3 * np.sqrt(n + 1))))
    x, w = np.polynomial.legendre.leggauss(nodes)
    return (1 + x) / 2, w / 2


@njit(cache=True, nogil=True)
def _pair_log_mass(y, lp, h, w):
    """Integrate two catalogue states and a uniform mixing proportion across barcodes."""
    n, s = y.shape
    out = -np.inf
    p = np.empty(len(h))
    for a in range(s):
        for b in range(a + 1):
            top = lp[a] + lp[b]
            if a == b:
                for i in range(n):
                    top += y[i, a]
            else:
                top += np.log(2.0)
                p[:] = 1.0
                for i in range(n):
                    m = max(y[i, a], y[i, b])
                    top += m
                    x = np.exp(y[i, a] - m)
                    v = np.exp(y[i, b] - m)
                    for j in range(len(h)):
                        p[j] *= v + (x - v) * h[j]
                    # Rescale the quadrature products before they can underflow.
                    if i % 48 == 47:
                        u = p.max()
                        top += np.log(u)
                        p /= u
                val = 0.0
                for j in range(len(h)):
                    val += p[j] * w[j]
                top += np.log(val)
            out = lae(out, top)
    return out


@njit(cache=True, nogil=True)
def _symmetric_log_mass(y, lp, flip, h, w):
    """One skew magnitude, with balance and both directions available.

    Draw a catalogue pair conditional on imbalance. The balanced allele
    emission is identical for all equal-copy states. For a uniform simplex
    prior the balanced fraction u has density 2(1-u), and the fraction v
    of the remaining mass assigned to the first direction is uniform.
    """
    balanced = -1
    for a in range(len(lp)):
        if flip[a] == a:
            balanced = a
            break
    if balanced < 0:
        return -np.inf
    total = norm = -np.inf
    p = np.empty((len(h), len(h)))
    for a, b in enumerate(flip):
        if a >= b:
            continue
        top = lae(lp[a], lp[b])
        if top == -np.inf:
            continue
        norm = lae(norm, top)
        p[:] = 1.0
        for i in range(len(y)):
            m = max(y[i, balanced], y[i, a], y[i, b])
            top += m
            f = np.exp(y[i, balanced] - m)
            x = np.exp(y[i, a] - m)
            z = np.exp(y[i, b] - m)
            for j in range(len(h)):
                left = h[j] * f + (1 - h[j]) * z
                slope = (1 - h[j]) * (x - z)
                for k in range(len(h)):
                    p[j, k] *= left + slope * h[k]
            if i % 48 == 47:
                scale = p.max()
                top += np.log(scale)
                p /= scale
        mass = 0.0
        for j in range(len(h)):
            for k in range(len(h)):
                mass += p[j, k] * w[j] * w[k] * 2 * (1 - h[j])
        total = lae(total, top + np.log(mass))
    return total - norm if norm > -np.inf else -np.inf


@njit(cache=True, nogil=True)
def _mixture_log_mass(y, lp, flip, h, w):
    """Average the two regulatory explanations once per unit and phase path."""
    pair = _pair_log_mass(y, lp, h, w)
    symmetric = _symmetric_log_mass(y, lp, flip, h, w)
    if symmetric == -np.inf:
        # A catalogue lacking balance or a skew pair supports only the pair model.
        return pair
    return lae(pair, symmetric) - np.log(2.0)


@njit(cache=True, nogil=True)
def _heterogeneous_guide(P, bc, loc, E, state):
    """Propose phase even when opposite barcode imbalances cancel in the pool.

    Seed from the barcode with most absolute phase evidence. Given its path,
    choose each barcode's own oriented state and pool their phase emissions.
    These assignments only guide sampling. The target still integrates over
    both regulatory models, with no dependence on clone membership.
    """
    strength = np.zeros(bc.max() + 1)
    for i in range(len(loc)):
        strength[bc[i]] += abs(E[i, state, 0] - E[i, state, 1])
    anchor = np.argmax(strength)
    emissions = np.zeros((len(P), 2))
    for i in range(len(loc)):
        if bc[i] == anchor:
            emissions[loc[i]] += E[i, state]
    path, _ = _viterbi(emissions, P[1:], np.zeros(2))
    scores = np.zeros((len(strength), E.shape[1]))
    for i in range(len(loc)):
        scores[bc[i]] += E[i, :, path[loc[i]]]
    states = np.empty(len(strength), np.int64)
    for i in range(len(states)):
        states[i] = np.argmax(scores[i])
    emissions.fill(0.0)
    for i in range(len(loc)):
        emissions[loc[i]] += E[i, states[bc[i]]]
    return emissions


@njit(cache=True, nogil=True)
def _local_log_mass(P, bc, loc, E, lp, flip, h, w, U, g):
    """Enumerate short paths or sample a mixture of phase posteriors."""
    n = len(P)
    s = len(lp)
    exact = n <= 5
    N = 1 << (n - 1) if exact else U.shape[0]
    path = np.zeros((N, n), np.int8)
    wt = np.empty(N)
    if exact:
        for d in range(N):
            wt[d] = 0.0
            for j in range(1, n):
                path[d, j] = (d >> (j - 1)) & 1
                wt[d] += P[j, path[d, j - 1], path[d, j]]
    else:
        m = len(g) + 1
        # The balance weights below assume equal draws from each guide.
        if N % m:
            raise ValueError("Phase draw count must be divisible by guide count")
        L = np.zeros((m, n, 2))
        L[-1] = _heterogeneous_guide(P, bc, loc, E, g[1])
        z = np.zeros(m)
        for i in range(len(loc)):
            for k in range(1, len(g)):
                for b in range(2):
                    L[k, loc[i], b] += E[i, g[k], b]
        for k in range(m):
            F = L[k].copy()
            for j in range(1, n):
                for b in range(2):
                    F[j, b] += lae(F[j - 1, 0] + P[j, 0, b], F[j - 1, 1] + P[j, 1, b])
            z[k] = lae(F[-1, 0], F[-1, 1]) - np.log(2.0)
            for d in range(k, N, m):
                for j in range(n - 1, -1, -1):
                    a = F[j, 0]
                    b = F[j, 1]
                    if j < n - 1:
                        a += P[j + 1, 0, path[d, j + 1]]
                        b += P[j + 1, 1, path[d, j + 1]]
                    path[d, j] = int(U[d, j] < b - lae(a, b))
                if path[d, 0] == 1:
                    for j in range(n):
                        path[d, j] = 1 - path[d, j]
        # Combine both orientations since the likelihood is invariant to a global flip.
        for d in range(N):
            val = -np.inf
            for k in range(m):
                for b in range(2):
                    v = -z[k]
                    for j in range(n):
                        v += L[k, j, path[d, j] ^ b]
                    val = lae(val, v)
            wt[d] = np.log(2.0 * m / N) - val
    total = -np.inf
    for d in range(N):
        if wt[d] == -np.inf:
            continue
        for f in range(d + 1, N):
            if wt[f] == -np.inf:
                continue
            match = True
            for j in range(n):
                if path[d, j] != path[f, j]:
                    match = False
                    break
            if match:
                wt[d] = lae(wt[d], wt[f])
                wt[f] = -np.inf
        y = np.zeros((bc.max() + 1, s))
        for i in range(len(loc)):
            for j in range(s):
                y[bc[i], j] += E[i, j, path[d, loc[i]]]
        total = lae(total, wt[d] + _mixture_log_mass(y, lp, flip, h, w))
    return total


def regulatory_record(record, model, guides, probability, seed):
    """Fold an independent regulatory component into each existing shared ASE flag.

    The outlier mass is e O + (1-e)p M. The inlier coefficient is (1-e)(1-p).
    Both O and M are invariant under reassignment but depend on the observed set.
    """
    if probability == 0 or not len(record.starts):
        return record
    rng = np.random.default_rng(seed)
    order = np.argsort(record.locus, kind="stable")
    bounds = np.searchsorted(
        record.locus[order], np.r_[record.starts, len(record.transitions)]
    )
    mass = np.empty(len(record.starts))
    for j, (start, end) in enumerate(zip(record.starts, record.ends)):
        ix = order[bounds[j] : bounds[j + 1]]
        bar = np.unique(record.barcode[ix], return_inverse=True)[1].ravel()
        h, w = mixture_rule(int(bar.max()) + 1)
        uniforms = (
            np.log(rng.random((96, end - start)))
            if end - start > 5
            else np.empty((0, 0))
        )
        mass[j] = _local_log_mass(
            record.transitions[start:end],
            bar,
            record.locus[ix] - start,
            record.emissions[ix],
            model.log_prior,
            model.flip,
            h,
            w,
            uniforms,
            guides,
        )
    e = record.epsilon
    weight = (1 - e) * probability
    combined = np.logaddexp(
        record.outliers + (np.log(e) if e else -np.inf), mass + np.log(weight)
    )
    return replace(record, epsilon=e + weight, outliers=combined - np.log(e + weight))


def proposal_guides(model):
    """Use the prior and the closest available mild and moderate imbalance states."""
    fractions = np.array(
        [s.h1 / (s.h1 + s.h2) if s.h1 + s.h2 else 0.5 for s in model.states]
    )
    return np.array(
        [0, *[np.argmin(abs(fractions - target)) for target in (2 / 3, 3 / 4)]]
    )
