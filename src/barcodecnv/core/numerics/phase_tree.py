"""F81 integration conditional on homolog and ASE paths.

Tree edges are in postorder. Observed nodes precede unobserved ancestors,
but the root can be any node. Messages and integrated scores stay in log space.
"""

import numpy as np
from numba import njit

from .logmath import lae, lse1d_n, lse_add


@njit(cache=True, nogil=True)
def _message_into(out, side, prior, copy, reset, conditional, direction):
    """Form one F81 message and optionally retain its conditional probabilities.

    Placement needs the same two terms, normalised by this message, in
    each direction. Save them here while the marginal is still available.
    """
    marginal = lse_add(side, prior)
    common = reset + marginal
    for u in range(len(side)):
        same = copy + side[u]
        out[u] = lae(same, common)
        if conditional is not None:
            log_copy, log_reset, redraw = conditional
            log_copy[direction, u] = same - out[u]
            log_reset[direction, u] = common - out[u]
            redraw[direction, u] = side[u] + prior[u] - marginal


@njit(cache=True, nogil=True)
def _upward(node, incoming, prior, edges, rates, conditional):
    for i in range(len(edges)):
        a, b = edges[i]
        _message_into(
            incoming[i],
            node[b],
            prior,
            np.log1p(-rates[i]),
            np.log(rates[i]),
            conditional,
            2 * i,
        )
        for u in range(len(prior)):
            node[a, u] += incoming[i, u]


@njit(cache=True, nogil=True)
def messages(local, prior, edges, rates, root, conditional=None):
    """Integrate ancestors with one upward and one downward pass."""
    n, s = local.shape
    node = local.copy()
    incoming = np.empty((len(edges), s))
    _upward(node, incoming, prior, edges, rates, conditional)
    total = lse_add(node[root], prior)
    copy_mass = np.empty(len(edges))
    other, joint, outside = np.empty(s), np.empty(s), np.empty(s)
    # In reverse postorder the parent already contains its outside
    # message. The child still contains only its subtree likelihood.
    for i in range(len(edges) - 1, -1, -1):
        a, b = edges[i]
        for u in range(s):
            other[u] = node[a, u] - incoming[i, u]
            joint[u] = other[u] + node[b, u]
        copy = np.log1p(-rates[i])
        copy_mass[i] = copy + lse_add(joint, prior)
        _message_into(
            outside, other, prior, copy, np.log(rates[i]), conditional, 2 * i + 1
        )
        for u in range(s):
            node[b, u] += outside[u]
    return total, node + prior, copy_mass


@njit(cache=True, nogil=True)
def constrained(states, prior, edges, rates, root, copy_masses=True):
    """Tree prior and unnormalised copy masses with observed nodes fixed."""
    scores = np.empty(len(states))
    copies = np.empty((len(states) if copy_masses else 0, len(edges)))
    incoming = np.empty((len(edges), len(prior)))
    local = np.zeros((len(edges) + 1, len(prior)))
    for j in range(len(states)):
        local[: states.shape[1]] = -np.inf
        for i, s in enumerate(states[j]):
            local[i, s] = 0.0
        if copy_masses:
            scores[j], _, copies[j] = messages(local, prior, edges, rates, root)
        else:
            # Guide comparisons only need the marginal. Reset hidden nodes
            # because the upward pass accumulates child messages in place.
            local[states.shape[1] :] = 0.0
            _upward(local, incoming, prior, edges, rates, None)
            scores[j] = lse_add(local[root], prior)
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
def _place(
    scores, sums, scales, lower, posterior, conditional, order, z, barcode, weight
):
    # Propagate the likelihood ratio for removing each barcode from its home
    # along P(child | parent, data), then insert it at each destination.
    k, s = posterior.shape
    log_copy, log_reset, redraw = conditional
    # The F81 conditional is a diagonal copy plus a rank-one redraw.
    # Propagate a normalised deletion distribution once per barcode. Use log
    # space for extreme likelihood ranges where reinsertion could underflow.
    cp = np.exp(log_copy)
    rs = np.exp(log_reset)
    draw = np.exp(redraw)
    f = np.empty((order.shape[1] + 1, s))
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
        base = weight + peak + top
        if lower[i] >= base + np.log(float(s)) + 48.0:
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
        # Accumulate ordinary placements in a common scale per barcode.
        # Each destination has at least exp(-600) mass on the largest
        # slice: transport preserves mass and all insertion factors lie
        # in [exp(-600), 1]. Smaller terms lost to underflow are negligible.
        if base > scales[i]:
            shrink = np.exp(scales[i] - base)
            for y in range(k):
                sums[i, y] *= shrink
            scales[i] = base
        factor = np.exp(base - scales[i])
        minimum = np.inf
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
                sums[i, y] += factor * value
                minimum = min(minimum, sums[i, y])
        lower[i] = scales[i] + np.log(minimum)


@njit(cache=True, nogil=True)
def integrate(
    rna, weights, alleles, path_weights, prior, edges, rates, root, order, z, brna, baf
):
    """Integrate all offsets and paths, retaining unnormalised numerators."""
    k, _, s = rna.shape
    loc = np.zeros((len(edges) + 1, s))
    post = np.full((k, s), -np.inf)
    copy = np.full(len(edges), -np.inf)
    moves = np.full((len(z), k), -np.inf)
    sums = np.zeros_like(moves)
    scales = np.full(len(z), -np.inf)
    lower = np.full(len(z), -np.inf)
    total = -np.inf
    conditional = None
    if k > 1 and len(z):
        shape = (2 * len(edges), s)
        conditional = (np.empty(shape), np.empty(shape), np.empty(shape))
    for n in range(len(path_weights)):
        for q in range(len(weights)):
            weight = path_weights[n] + weights[q]
            if weight == -np.inf:
                continue
            loc[:k] = rna[:, q, :] + alleles[n]
            value, node, cp = messages(loc, prior, edges, rates, root, conditional)
            total = lae(total, value + weight)
            for j in range(len(edges)):
                copy[j] = lae(copy[j], cp[j] + weight)
            for i in range(k):
                for u in range(s):
                    post[i, u] = lae(post[i, u], node[i, u] + weight)
            if conditional is not None:
                _place(
                    moves,
                    sums,
                    scales,
                    lower,
                    node[:k],
                    conditional,
                    order,
                    z,
                    brna[q] + baf[n],
                    weight,
                )
    for i, h in enumerate(z):
        for y in range(k):
            if sums[i, y] > 0:
                moves[i, y] = lae(moves[i, y], scales[i] + np.log(sums[i, y]))
        moves[i, h] = total
    return total, post, copy, moves
