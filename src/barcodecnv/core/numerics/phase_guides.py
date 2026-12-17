"""Binary phase and shared ASE integration for oriented clone configurations.

P is a symmetric log transition matrix per locus, identity at the first.
E contains clone log emissions relative to a state-independent baseline.
a and b are half-open locus bounds of the evidence units. Y indexes
oriented states by guide and clone.
"""

import numpy as np
from numba import njit

from .logmath import lae
from .segment_evidence_kernels import _unit_ase_outlier_ll


@njit(cache=True, nogil=True)
def outlier_scores(ase, weights, transitions, starts, ends, baseline):
    """Sum per-barcode ASE log likelihoods within each shared outlier unit."""
    result = np.zeros(len(starts))
    for j in range(len(starts)):
        lo, hi = starts[j], ends[j]
        for i in range(len(ase)):
            result[j] += (
                _unit_ase_outlier_ll(ase[i], weights, transitions, lo, hi)
                - baseline[i, lo:hi].sum()
            )
    return result


@njit(cache=True, nogil=True)
def guide_likelihoods(Y, E, P, a, b, eps, o):
    scores = np.empty(len(Y))
    idx = np.full(len(P), -1)
    for i in range(len(Y)):
        obs = np.zeros((len(P), 2))
        for k, state in enumerate(Y[i]):
            for j in range(len(P)):
                for h in range(2):
                    obs[j, h] += E[k, j, state, h]
        x = y = -np.log(2.0)
        for j in range(len(a)):
            x, y = unit(
                x,
                y,
                a[j],
                b[j],
                P,
                obs,
                np.log1p(-eps),
                o[j] + np.log(eps),
                idx,
                E[0],
                0,
                0,
            )
        scores[i] = lae(x, y)
    return scores


@njit(cache=True, nogil=True)
def unit(x, y, lo, hi, P, obs, oi, od, idx, vals, src, dst):
    """Propagate both the inlier and shared-ASE alternatives through one unit."""
    h = x
    k = y
    for i in range(lo, hi):
        d = P[i, 0, 0]
        f = P[i, 0, 1]
        h, k = lae(h + d, k + f), lae(h + f, k + d)
        x, y = lae(x + d, y + f) + obs[i, 0], lae(x + f, y + d) + obs[i, 1]
        if src != dst and idx[i] >= 0:
            j = idx[i]
            x += vals[j, dst, 0] - vals[j, src, 0]
            y += vals[j, dst, 1] - vals[j, src, 1]
    return lae(x + oi, h + od), lae(y + oi, k + od)


@njit(cache=True, nogil=True)
def cached(Y, E, P, a, b, eps, o):
    """Cache log transfer products in a binary tree for each oriented guide."""
    M = 1
    while M < len(a):
        M *= 2
    H = np.full((len(Y), 2 * M, 2, 2), -np.inf)
    guide_emissions = np.zeros((len(Y), len(P), 2))
    ix = np.full(len(P), -1)
    for v in range(len(Y)):
        for i in range(len(P)):
            for c in range(E.shape[0]):
                for h in range(2):
                    guide_emissions[v, i, h] += E[c, i, Y[v, c], h]
        for j in range(M):
            for s in range(2):
                H[v, j + M, s, s] = 0.0
                if j < len(a):
                    H[v, j + M, s, 0], H[v, j + M, s, 1] = unit(
                        H[v, j + M, s, 0],
                        H[v, j + M, s, 1],
                        a[j],
                        b[j],
                        P,
                        guide_emissions[v],
                        np.log1p(-eps),
                        o[j] + np.log(eps),
                        ix,
                        E[0],
                        0,
                        0,
                    )
        for j in range(M - 1, 0, -1):
            for s in range(2):
                for h in range(2):
                    H[v, j, s, h] = lae(
                        H[v, j * 2, s, 0] + H[v, j * 2 + 1, 0, h],
                        H[v, j * 2, s, 1] + H[v, j * 2 + 1, 1, h],
                    )
    return H, guide_emissions


@njit(cache=True, nogil=True)
def gap(x, y, lo, hi, H):
    """Apply unchanged units [lo, hi) using cached dyadic subintervals."""
    M = len(H) // 2
    while lo < hi:
        j = lo + M
        step = 1
        while j % 2 == 0 and lo + step * 2 <= hi:
            step *= 2
            j //= 2
        x, y = lae(x + H[j, 0, 0], y + H[j, 1, 0]), lae(x + H[j, 0, 1], y + H[j, 1, 1])
        lo += step
    return x, y


@njit(cache=True, nogil=True)
def correct(
    Y,
    flip,
    maps,
    H,
    guide_emissions,
    P,
    a,
    b,
    eps,
    o,
    init,
    orig,
    logrna,
    z,
    brna,
    idx,
    vals,
    units,
    starts,
    af,
    F,
):
    """Exact and sampled guide masses after moving each barcode to each clone.

    A guide fixes the oriented state of every clone. Destinations sharing a
    state therefore share both terms. Recompute only units touched by this
    barcode, retaining the outlier likelihood for the entire cohort.
    """
    B = len(z)
    D, K = Y.shape
    N = af.shape[1]
    exact = np.full((B, K), -np.inf)
    approx = exact.copy()
    S = len(flip)
    for v in range(D):
        for i, home in enumerate(z):
            src = Y[v, home]
            ex = np.full(S, np.nan)
            mc = np.empty(S)
            for k in range(K):
                dst = Y[v, k]
                if np.isnan(ex[dst]):
                    wt = -np.inf
                    for q in range(logrna.shape[1]):
                        wt = lae(
                            wt,
                            logrna[v, q]
                            + brna[q, i, maps[dst]]
                            - brna[q, i, maps[src]],
                        )
                    if dst == src or starts[i] == starts[i + 1]:
                        val = orig[v]
                    else:
                        x, y = init
                        pos = 0
                        for p in range(starts[i], starts[i + 1]):
                            j = units[p]
                            x, y = gap(x, y, pos, j, H[v])
                            x, y = unit(
                                x,
                                y,
                                a[j],
                                b[j],
                                P,
                                guide_emissions[v],
                                np.log1p(-eps),
                                o[j] + np.log(eps),
                                idx[i],
                                vals,
                                src,
                                dst,
                            )
                            pos = j + 1
                        x, y = gap(x, y, pos, len(a), H[v])
                        val = lae(x, y)
                    ex[dst] = wt + val
                    # Sum importance terms in scaled space with the actual barcode delta.
                    top = -np.inf
                    fs = flip[src]
                    fd = flip[dst]
                    for n in range(N):
                        top = max(
                            top,
                            F[v, n, 0] + af[i, n, dst] - af[i, n, src],
                            F[v, n, 1] + af[i, n, fd] - af[i, n, fs],
                        )
                    total = 0.0
                    for n in range(N):
                        total += np.exp(
                            F[v, n, 0] + af[i, n, dst] - af[i, n, src] - top
                        ) + np.exp(F[v, n, 1] + af[i, n, fd] - af[i, n, fs] - top)
                    mc[dst] = wt + top + np.log(total)
                exact[i, k] = lae(exact[i, k], ex[dst])
                approx[i, k] = lae(approx[i, k], mc[dst])
    return exact, approx


@njit(cache=True, nogil=True)
def sample(E, P, a, b, odds, Y, idx, U):
    """Backward likelihoods, then forward conditional draws. -1 denotes ASE."""
    N = len(idx)
    K, L, S, _ = E.shape
    path = np.full((N, L), -1, np.int8)
    V = np.zeros((N, K, S))
    h = np.empty((L, 2, 2))
    for c in range(len(Y)):
        x = y = 0.0
        for v in range(len(a) - 1, -1, -1):
            u, w = x + odds[v], y + odds[v]
            for j in range(b[v] - 1, a[v] - 1, -1):
                for k in range(K):
                    x += E[k, j, Y[c, k], 0]
                    y += E[k, j, Y[c, k], 1]
                h[j, 0, 0], h[j, 0, 1], h[j, 1, 0], h[j, 1, 1] = x, y, u, w
                d, f = P[j, 0, 0], P[j, 0, 1]
                x, y = lae(x + d, y + f), lae(x + f, y + d)
                u, w = lae(u + d, w + f), lae(u + f, w + d)
            x, y = lae(x, u), lae(y, w)
        for n in range(N):
            if idx[n] != c:
                continue
            z = 0
            for v in range(len(a)):
                j = a[v]
                d, f = (0.0, 0.0) if j == 0 else (P[j, z, 0], P[j, z, 1])
                x = lae(d + h[j, 0, 0], f + h[j, 0, 1])
                y = lae(d + h[j, 1, 0], f + h[j, 1, 1])
                flag = int(U[n, L + v] < y - lae(x, y))
                for j in range(a[v], b[v]):
                    d, f = (0.0, 0.0) if j == 0 else (P[j, z, 0], P[j, z, 1])
                    x, y = d + h[j, flag, 0], f + h[j, flag, 1]
                    z = int(U[n, j] < y - lae(x, y))
                    if not flag:
                        path[n, j] = z
                        for k in range(K):
                            for s in range(S):
                                V[n, k, s] += E[k, j, s, z]
    return V, path


@njit(cache=True, nogil=True)
def alleles(paths, ix, E):
    """Barcode allele log scores conditional on the sampled paths."""
    mat = np.zeros((len(paths), E.shape[1]))
    for n in range(len(paths)):
        for i, j in enumerate(ix):
            s = paths[n, j]
            if s >= 0:
                for a in range(E.shape[1]):
                    mat[n, a] += E[i, a, s]
    return mat
