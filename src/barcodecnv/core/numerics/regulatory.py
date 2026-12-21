"""Gene-local allele variation independent of the clone partition."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
from numba import njit

from .logmath import lae


@lru_cache(maxsize=2)
def mixture_rule(nodes):
    x, w = np.polynomial.legendre.leggauss(nodes)
    return (1 + x) / 2, w / 2


@njit(cache=True, nogil=True)
def _mixture_log_mass(y, lp, h, w):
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
def _local_log_mass(P, bc, loc, E, lp, h, w, U, g):
    """Enumerate short paths or draw from the prior and two constant-state posteriors."""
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
        m = len(g)
        L = np.zeros((m, n, 2))
        z = np.zeros(m)
        for i in range(len(loc)):
            for k in range(1, m):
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
        total = lae(total, wt[d] + _mixture_log_mass(y, lp, h, w))
    return total


def regulatory_record(record, log_prior, guides, probability, seed):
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
    h, w = mixture_rule(32)
    mass = np.empty(len(record.starts))
    for j, (start, end) in enumerate(zip(record.starts, record.ends)):
        ix = order[bounds[j] : bounds[j + 1]]
        bar = np.unique(record.barcode[ix], return_inverse=True)[1].ravel()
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
            log_prior,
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
