"""F81 integration conditional on homolog and ASE paths.

Tree edges are in postorder. Observed nodes precede unobserved ancestors,
but the root can be any node. Every calculation stays in log space.
"""

import numpy as np
from numba import njit

from .logmath import lae, lse1d_n


@njit(cache=True, nogil=True)
def _message(side, prior, copy, reset):
    common = reset + lse1d_n(side + prior, len(side))
    return np.array([lae(copy + x, common) for x in side])


@njit(cache=True, nogil=True)
def messages(local, prior, edges, rates, root):
    """Integrate ancestral states and return both directed subtree likelihoods."""
    n, s = local.shape
    up = local.copy()
    outside = np.zeros_like(local)
    incoming = np.empty((len(edges), s))
    for i in range(len(edges)):
        a, b = edges[i]
        incoming[i] = _message(up[b], prior, np.log1p(-rates[i]), np.log(rates[i]))
        up[a] += incoming[i]
    total = lse1d_n(up[root] + prior, s)
    copy_mass = np.empty(len(edges))
    sides = np.empty((2 * len(edges), s))
    for i in range(len(edges) - 1, -1, -1):
        a, b = edges[i]
        other = up[a] + outside[a] - incoming[i]
        sides[2 * i] = up[b]
        sides[2 * i + 1] = other
        copy = np.log1p(-rates[i])
        copy_mass[i] = copy + lse1d_n(other + up[b] + prior, s)
        outside[b] = _message(other, prior, copy, np.log(rates[i]))
    return total, up + outside + prior, copy_mass, sides


@njit(cache=True, nogil=True)
def constrained(states, prior, edges, rates, root):
    """Tree prior and unnormalised copy masses with observed nodes fixed."""
    scores = np.empty(len(states))
    copies = np.empty((len(states), len(edges)))
    local = np.zeros((len(edges) + 1, len(prior)))
    for j in range(len(states)):
        local[: states.shape[1]] = -np.inf
        for i, s in enumerate(states[j]):
            local[i, s] = 0.0
        scores[j], _, copies[j], _ = messages(local, prior, edges, rates, root)
    return scores, copies


def tours(k, edges):
    """Visit every destination from each possible barcode home."""
    result = np.empty((k, len(edges), 3), dtype=np.int64)
    for h in range(k):
        order = [h]
        for x in order:
            for i, (a, b) in enumerate(edges):
                if x in (a, b) and a + b - x not in order:
                    result[h, len(order) - 1] = (x, a + b - x, 2 * i + int(x == b))
                    order.append(a + b - x)
        if len(order) != len(edges) + 1:
            raise ValueError("Disconnected phase tree")
    return result


@njit(cache=True, nogil=True)
def _place(scores, posterior, sides, prior, rates, order, z, barcode, weight):
    # Propagate the likelihood ratio for removing each barcode from its home
    # along P(child | parent, data), then insert it at each destination.
    k, s = posterior.shape
    log_copy = np.empty_like(sides)
    log_reset = np.empty_like(sides)
    redraw = np.empty_like(sides)
    for j in range(len(sides)):
        r = rates[j // 2]
        v = sides[j] + prior
        d = lse1d_n(v, s)
        redraw[j] = v - d
        for u in range(s):
            a = np.log1p(-r) + sides[j, u]
            b = np.log(r) + d
            c = lae(a, b)
            log_copy[j, u] = a - c
            log_reset[j, u] = b - c
    # The F81 conditional is a diagonal copy plus a rank-one redraw.
    # Propagate a normalised deletion distribution once per barcode. Use log
    # space for extreme likelihood ranges where reinsertion could underflow.
    cp = np.exp(log_copy)
    rs = np.exp(log_reset)
    draw = np.exp(redraw)
    f = np.empty((len(rates) + 1, s))
    insert = np.empty(s)
    for i, h in enumerate(z):
        top = barcode[i].max()
        bottom = barcode[i].min()
        peak = -np.inf
        for u in range(s):
            peak = max(peak, posterior[h, u] - barcode[i, u])
        # Removing i gives mass <= s * exp(peak). Reinserting it at
        # any node multiplies that mass by at most exp(top). Only skip
        # when *every destination* already dominates this upper bound.
        # Even 512 paths x 51 offsets then omit < 4e-17 relative mass.
        upper = weight + peak + top + np.log(float(s))
        for y in range(k):
            if y != h and scores[i, y] < upper + 48.0:
                break
        else:
            continue
        if top - bottom > 600:
            f[h] = posterior[h] - barcode[i]
            for x, y, j in order[h]:
                reset = lse1d_n(f[x] + log_reset[j], s)
                for u in range(s):
                    f[y, u] = lae(f[x, u] + log_copy[j, u], reset + redraw[j, u])
                if y < k:
                    scores[i, y] = lae(
                        scores[i, y], weight + lse1d_n(f[y] + barcode[i], s)
                    )
            continue
        for u in range(s):
            f[h, u] = np.exp(posterior[h, u] - barcode[i, u] - peak)
            insert[u] = np.exp(barcode[i, u] - top)
        for x, y, j in order[h]:
            reset = 0.0
            for u in range(s):
                reset += f[x, u] * rs[j, u]
            value = 0.0
            for u in range(s):
                f[y, u] = f[x, u] * cp[j, u] + reset * draw[j, u]
                value += f[y, u] * insert[u]
            if y < k:
                scores[i, y] = lae(scores[i, y], weight + peak + top + np.log(value))


@njit(cache=True, nogil=True)
def integrate_with_offsets(
    rna, weights, alleles, path_weights, prior, edges, rates, root, order, z, brna, baf
):
    """Integrate all offsets and paths, also retaining per-offset marginals."""
    k, _, s = rna.shape
    n_offsets = len(weights)
    loc = np.zeros((len(edges) + 1, s))
    post = np.full((k, s), -np.inf)
    copy = np.full(len(edges), -np.inf)
    moves = np.full((len(z), k), -np.inf)
    total_by_offset = np.full(n_offsets, -np.inf)
    copy_by_offset = np.full((n_offsets, len(edges)), -np.inf)
    total = -np.inf
    for n in range(len(path_weights)):
        for q in range(n_offsets):
            weight = path_weights[n] + weights[q]
            if weight == -np.inf:
                continue
            loc[:k] = rna[:, q, :] + alleles[n]
            value, node, cp, sides = messages(loc, prior, edges, rates, root)
            term = value + weight
            total = lae(total, term)
            total_by_offset[q] = lae(total_by_offset[q], term)
            for j in range(len(edges)):
                cterm = cp[j] + weight
                copy[j] = lae(copy[j], cterm)
                copy_by_offset[q, j] = lae(copy_by_offset[q, j], cterm)
            for i in range(k):
                for u in range(s):
                    post[i, u] = lae(post[i, u], node[i, u] + weight)
            if k > 1 and len(z):
                _place(
                    moves,
                    node[:k],
                    sides,
                    prior,
                    rates,
                    order,
                    z,
                    brna[q] + baf[n],
                    weight,
                )
    for i, h in enumerate(z):
        moves[i, h] = total
    return total, post, copy, moves, total_by_offset, copy_by_offset


@njit(cache=True, nogil=True)
def integrate(
    rna, weights, alleles, path_weights, prior, edges, rates, root, order, z, brna, baf
):
    """Integrate all offsets and paths, retaining unnormalised numerators."""
    total, post, copy, moves, _, _ = integrate_with_offsets(
        rna,
        weights,
        alleles,
        path_weights,
        prior,
        edges,
        rates,
        root,
        order,
        z,
        brna,
        baf,
    )
    return total, post, copy, moves
