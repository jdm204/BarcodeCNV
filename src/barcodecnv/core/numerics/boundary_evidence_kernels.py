"""Numba kernels for Stage-1 shared-boundary search, phase segment trees, and proposals.

Pure numerical computation kernels (no Stage-1 domain objects):
- Exact 2x2 log-semiring phase transfer-matrix products, segment-tree builders/queries,
  O(M) interval/unit operators, phase bridges, and local-evidence evaluation.
- Exact Markov event-probability and per-barcode state-evidence forward sweeps.
- Multi-scale focal gap-contrast and frozen-parameter boundary-relocation scorers.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from .boundary_transitions import _lae, _lse
from .hmm import HMMEngine


def emission_prefix(emission):
    # Remove only state-independent constants; all configurations explain the
    # same observations. This keeps cumulative sums and differences well scaled.
    e = emission - emission.max(-1, keepdims=True)
    return np.concatenate((np.zeros_like(e[:, :1]), np.cumsum(e, axis=1)), axis=1)


def sticky_engine(segments, prior, reset):
    resets = np.broadcast_to(np.asarray(reset, dtype=float), (segments - 1,))
    tr = (1 - resets[:, None, None]) * np.eye(len(prior)) + resets[
        :, None, None
    ] * prior
    with np.errstate(divide="ignore"):
        log_tr = np.log(tr)
    return HMMEngine(log_tr, np.log(prior))


@njit(cache=True, nogil=True)
def _event_probability_numba(marginals, transitions, a, z, allowed):
    n_seg, n_states = marginals.shape
    forward = np.empty(n_states)
    nxt = np.empty(n_states)
    for s in range(n_states):
        ok = True
        if a <= 0 < z:
            ok = allowed[s]
        elif a == 1 or z == 0:
            ok = not allowed[s]
        forward[s] = marginals[0, s] if ok else -np.inf
    for j in range(n_seg - 1):
        jp1 = j + 1
        for t in range(n_states):
            ok = True
            if a <= jp1 < z:
                ok = allowed[t]
            elif (a > 0 and jp1 == a - 1) or (z < n_seg and jp1 == z):
                ok = not allowed[t]
            if not ok:
                nxt[t] = -np.inf
                continue
            mx = -np.inf
            for s in range(n_states):
                v = forward[s] + transitions[j, s, t]
                if v > mx:
                    mx = v
            if mx == -np.inf:
                nxt[t] = -np.inf
            else:
                tot = 0.0
                for s in range(n_states):
                    d = forward[s] + transitions[j, s, t] - mx
                    if d == 0.0:
                        tot += 1.0
                    elif d > -45.0:
                        tot += math.exp(d)
                nxt[t] = mx + math.log(tot)
        for s in range(n_states):
            forward[s] = nxt[s]
    mx = -np.inf
    for s in range(n_states):
        if forward[s] > mx:
            mx = forward[s]
    if mx == -np.inf:
        return 0.0
    tot = 0.0
    for s in range(n_states):
        d = forward[s] - mx
        if d == 0.0:
            tot += 1.0
        elif d > -45.0:
            tot += math.exp(d)
    log_p = mx + math.log(tot)
    return 1.0 if log_p >= 0.0 else math.exp(log_p)


@njit(cache=True, nogil=True, inline="always")
def _mm2(a00, a01, a10, a11, b00, b01, b10, b11):
    """Exact 2x2 log-semiring matrix product."""
    return (
        _lae(a00 + b00, a01 + b10),
        _lae(a00 + b01, a01 + b11),
        _lae(a10 + b00, a11 + b10),
        _lae(a10 + b01, a11 + b11),
    )


@njit(cache=True, nogil=True, inline="always")
def _range_product_scalar(emission, entry, bi, ki, lo, hi):
    """Exact 2x2 log-semiring product of entry[m] + emission[bi, m, ki] over [lo, hi)."""
    t00, t01, t10, t11 = 0.0, -np.inf, -np.inf, 0.0
    for m in range(lo, hi):
        em0 = emission[bi, m, ki, 0]
        em1 = emission[bi, m, ki, 1]
        t00, t01, t10, t11 = _mm2(
            t00,
            t01,
            t10,
            t11,
            entry[m, 0, 0] + em0,
            entry[m, 0, 1] + em1,
            entry[m, 1, 0] + em0,
            entry[m, 1, 1] + em1,
        )
    return t00, t01, t10, t11


@njit(cache=True, nogil=True)
def _copy_op(src, dst):
    """Copy a (B, K, 2, 2) operator array in-place."""
    b_count, k_count = src.shape[0], src.shape[1]
    for bi in range(b_count):
        for ki in range(k_count):
            dst[bi, ki, 0, 0] = src[bi, ki, 0, 0]
            dst[bi, ki, 0, 1] = src[bi, ki, 0, 1]
            dst[bi, ki, 1, 0] = src[bi, ki, 1, 0]
            dst[bi, ki, 1, 1] = src[bi, ki, 1, 1]


@njit(cache=True, nogil=True)
def _mul_into(a, b, out):
    """Batched (B, K, 2, 2) log-semiring 2x2 product without temporary allocations."""
    b_count, k_count = a.shape[0], a.shape[1]
    for bi in range(b_count):
        for ki in range(k_count):
            c00, c01, c10, c11 = _mm2(
                a[bi, ki, 0, 0],
                a[bi, ki, 0, 1],
                a[bi, ki, 1, 0],
                a[bi, ki, 1, 1],
                b[bi, ki, 0, 0],
                b[bi, ki, 0, 1],
                b[bi, ki, 1, 0],
                b[bi, ki, 1, 1],
            )
            out[bi, ki, 0, 0] = c00
            out[bi, ki, 0, 1] = c01
            out[bi, ki, 1, 0] = c10
            out[bi, ki, 1, 1] = c11


@njit(cache=True, nogil=True)
def _build_tree_internal(tree, size):
    for i in range(size - 1, 0, -1):
        _mul_into(tree[2 * i], tree[2 * i + 1], tree[i])


@njit(cache=True, nogil=True)
def _build_tree_from_emissions(emission, entry, size):
    b_count, m_count, k_count = emission.shape[:3]
    tree = np.full((2 * size, b_count, k_count, 2, 2), -np.inf)
    for idx in range(size + m_count, 2 * size):
        for bi in range(b_count):
            for ki in range(k_count):
                tree[idx, bi, ki, 0, 0] = 0.0
                tree[idx, bi, ki, 1, 1] = 0.0
    for bi in range(b_count):
        for m in range(m_count):
            e00 = entry[m, 0, 0]
            e01 = entry[m, 0, 1]
            e10 = entry[m, 1, 0]
            e11 = entry[m, 1, 1]
            dst = size + m
            for ki in range(k_count):
                em0 = emission[bi, m, ki, 0]
                em1 = emission[bi, m, ki, 1]
                tree[dst, bi, ki, 0, 0] = e00 + em0
                tree[dst, bi, ki, 0, 1] = e01 + em1
                tree[dst, bi, ki, 1, 0] = e10 + em0
                tree[dst, bi, ki, 1, 1] = e11 + em1
    _build_tree_internal(tree, size)
    return tree


@njit(cache=True, nogil=True)
def _query_phase_tree(tree, size, a, z):
    b_count, k_count = tree.shape[1], tree.shape[2]
    left_nodes = np.empty(64, dtype=np.int64)
    right_nodes = np.empty(64, dtype=np.int64)
    n_left = 0
    n_right = 0
    aa = a + size
    zz = z + size
    while aa < zz:
        if aa & 1:
            left_nodes[n_left] = aa
            n_left += 1
            aa += 1
        if zz & 1:
            zz -= 1
            right_nodes[n_right] = zz
            n_right += 1
        aa >>= 1
        zz >>= 1

    out = np.full((b_count, k_count, 2, 2), -np.inf)
    if n_left == 0 and n_right == 0:
        for bi in range(b_count):
            for ki in range(k_count):
                out[bi, ki, 0, 0] = 0.0
                out[bi, ki, 1, 1] = 0.0
        return out
    if n_left == 1 and n_right == 0:
        _copy_op(tree[left_nodes[0]], out)
        return out
    if n_left == 0 and n_right == 1:
        _copy_op(tree[right_nodes[0]], out)
        return out

    if n_left > 0:
        _copy_op(tree[left_nodes[0]], out)
        for idx in range(1, n_left):
            _mul_into(out, tree[left_nodes[idx]], out)
    if n_right > 0:
        rbuf = np.empty((b_count, k_count, 2, 2))
        _copy_op(tree[right_nodes[0]], rbuf)
        for idx in range(1, n_right):
            _mul_into(tree[right_nodes[idx]], rbuf, rbuf)
        if n_left == 0:
            return rbuf
        _mul_into(out, rbuf, out)
    return out


@njit(cache=True, nogil=True)
def _compute_interval_ops(emission, entry, starts, ends):
    """Compute exact full [c0, c1) and tail [c0+1, c1) operators for each interval in O(M)."""
    b_count, _, k_count = emission.shape[:3]
    n_int = len(starts)
    full = np.full((n_int, b_count, k_count, 2, 2), -np.inf)
    tail = np.full((n_int, b_count, k_count, 2, 2), -np.inf)
    for bi in range(b_count):
        for s in range(n_int):
            c0 = starts[s]
            c1 = ends[s]
            for ki in range(k_count):
                t00, t01, t10, t11 = _range_product_scalar(
                    emission, entry, bi, ki, c0 + 1, c1
                )
                tail[s, bi, ki, 0, 0] = t00
                tail[s, bi, ki, 0, 1] = t01
                tail[s, bi, ki, 1, 0] = t10
                tail[s, bi, ki, 1, 1] = t11
                em0 = emission[bi, c0, ki, 0]
                em1 = emission[bi, c0, ki, 1]
                f00, f01, f10, f11 = _mm2(
                    entry[c0, 0, 0] + em0,
                    entry[c0, 0, 1] + em1,
                    entry[c0, 1, 0] + em0,
                    entry[c0, 1, 1] + em1,
                    t00,
                    t01,
                    t10,
                    t11,
                )
                full[s, bi, ki, 0, 0] = f00
                full[s, bi, ki, 0, 1] = f01
                full[s, bi, ki, 1, 0] = f10
                full[s, bi, ki, 1, 1] = f11
    return full, tail


@njit(cache=True, nogil=True)
def _compute_fixed_segment_ops(emission, entry, cuts):
    """Compute exact full [c_s, c_{s+1}) and tail [c_s+1, c_{s+1}) segment operators in O(M)."""
    return _compute_interval_ops(emission, entry, cuts[:-1], cuts[1:])


@njit(cache=True, nogil=True)
def _linear_product_range(emission, entry, a, z):
    b_count, _, k_count = emission.shape[:3]
    out = np.full((b_count, k_count, 2, 2), -np.inf)
    for bi in range(b_count):
        for ki in range(k_count):
            t00, t01, t10, t11 = _range_product_scalar(emission, entry, bi, ki, a, z)
            out[bi, ki, 0, 0] = t00
            out[bi, ki, 0, 1] = t01
            out[bi, ki, 1, 0] = t10
            out[bi, ki, 1, 1] = t11
    return out


@njit(cache=True, nogil=True)
def _pure_phase_bridge(entry, lo, hi):
    """Exact 2x2 phase transition product over markers [lo, hi) with zeroed emissions."""
    out = np.full((2, 2), -np.inf)
    p00, p01, p10, p11 = 0.0, -np.inf, -np.inf, 0.0
    for m in range(lo, hi):
        p00, p01, p10, p11 = _mm2(
            p00,
            p01,
            p10,
            p11,
            entry[m, 0, 0],
            entry[m, 0, 1],
            entry[m, 1, 0],
            entry[m, 1, 1],
        )
    out[0, 0] = p00
    out[0, 1] = p01
    out[1, 0] = p10
    out[1, 1] = p11
    return out


@njit(cache=True, nogil=True)
def _compute_unit_ops(emission, entry, u_starts, u_ends):
    """Compute per-unit full, tail, and pure-phase bridge 2x2 operators in O(M)."""
    u_count = len(u_starts)
    unit_bridge = np.full((u_count, 2, 2), -np.inf)
    for u in range(u_count):
        bmat = _pure_phase_bridge(entry, u_starts[u], u_ends[u])
        unit_bridge[u, 0, 0] = bmat[0, 0]
        unit_bridge[u, 0, 1] = bmat[0, 1]
        unit_bridge[u, 1, 0] = bmat[1, 0]
        unit_bridge[u, 1, 1] = bmat[1, 1]
    unit_full, unit_tail = _compute_interval_ops(emission, entry, u_starts, u_ends)
    return unit_full, unit_tail, unit_bridge


@njit(cache=True, nogil=True)
def _range_op_omitting(emission, entry, seg_lo, seg_hi, omit_lo, omit_hi):
    """Exact (B,K,2,2) product over [seg_lo, seg_hi) omitting emissions in [omit_lo, omit_hi)."""
    b_count, _, k_count = emission.shape[:3]
    out = np.full((b_count, k_count, 2, 2), -np.inf)
    for bi in range(b_count):
        for ki in range(k_count):
            t00, t01, t10, t11 = 0.0, -np.inf, -np.inf, 0.0
            for m in range(seg_lo, seg_hi):
                if omit_lo <= m < omit_hi:
                    b00, b01 = entry[m, 0, 0], entry[m, 0, 1]
                    b10, b11 = entry[m, 1, 0], entry[m, 1, 1]
                else:
                    em0, em1 = emission[bi, m, ki, 0], emission[bi, m, ki, 1]
                    b00, b01 = entry[m, 0, 0] + em0, entry[m, 0, 1] + em1
                    b10, b11 = entry[m, 1, 0] + em0, entry[m, 1, 1] + em1
                t00, t01, t10, t11 = _mm2(t00, t01, t10, t11, b00, b01, b10, b11)
            out[bi, ki, 0, 0] = t00
            out[bi, ki, 0, 1] = t01
            out[bi, ki, 1, 0] = t10
            out[bi, ki, 1, 1] = t11
    return out


@njit(cache=True, nogil=True)
def _mul3(left, mid, right):
    """Exact log-semiring product left (B,K,2,2) @ mid (B,K,2,2) @ right (B,K,2,2)."""
    out = np.empty_like(left)
    _mul_into(left, mid, out)
    _mul_into(out, right, out)
    return out


@njit(cache=True, nogil=True)
def _mul_with_bridge(left, bridge, right):
    """Exact log-semiring product left (B,K,2,2) @ bridge (2,2) @ right (B,K,2,2)."""
    b_count, k_count = left.shape[0], left.shape[1]
    out = np.empty((b_count, k_count, 2, 2))
    g00, g01, g10, g11 = bridge[0, 0], bridge[0, 1], bridge[1, 0], bridge[1, 1]
    for bi in range(b_count):
        for ki in range(k_count):
            m00, m01, m10, m11 = _mm2(
                left[bi, ki, 0, 0],
                left[bi, ki, 0, 1],
                left[bi, ki, 1, 0],
                left[bi, ki, 1, 1],
                g00,
                g01,
                g10,
                g11,
            )
            c00, c01, c10, c11 = _mm2(
                m00,
                m01,
                m10,
                m11,
                right[bi, ki, 0, 0],
                right[bi, ki, 0, 1],
                right[bi, ki, 1, 0],
                right[bi, ki, 1, 1],
            )
            out[bi, ki, 0, 0] = c00
            out[bi, ki, 0, 1] = c01
            out[bi, ki, 1, 0] = c10
            out[bi, ki, 1, 1] = c11
    return out


@njit(cache=True, nogil=True)
def _local_evidence_numba(emission_a, tail_op, phase_init_a):
    b_count, k_count = emission_a.shape[0], emission_a.shape[1]
    p0 = phase_init_a[0]
    p1 = phase_init_a[1]
    out = np.empty((b_count, k_count))
    for bi in range(b_count):
        for ki in range(k_count):
            e0 = p0 + emission_a[bi, ki, 0]
            e1 = p1 + emission_a[bi, ki, 1]
            v0 = _lae(e0 + tail_op[bi, ki, 0, 0], e0 + tail_op[bi, ki, 0, 1])
            v1 = _lae(e1 + tail_op[bi, ki, 1, 0], e1 + tail_op[bi, ki, 1, 1])
            out[bi, ki] = _lae(v0, v1)
    return out


@njit(cache=True, nogil=True)
def _contrasts(prefix, left, right, width):
    barcodes, _, states = prefix.shape
    scores = np.zeros((3, right - left - 1))
    for gap in range(left + 1, right):
        lo, hi = max(left, gap - width), min(right, gap + width)
        pooled_left, pooled_right = np.zeros(states), np.zeros(states)
        total, private = 0.0, 0.0
        for b in range(barcodes):
            best_left, best_right, best_span = -np.inf, -np.inf, -np.inf
            for k in range(states):
                before = prefix[b, gap, k] - prefix[b, lo, k]
                after = prefix[b, hi, k] - prefix[b, gap, k]
                best_left = max(best_left, before)
                best_right = max(best_right, after)
                best_span = max(best_span, before + after)
                pooled_left[k] += before
                pooled_right[k] += after
            gain = max(0.0, best_left + best_right - best_span)
            total += gain
            private = max(private, gain)
        ix = gap - left - 1
        scores[0, ix] = total
        scores[1, ix] = private
        scores[2, ix] = max(
            0.0,
            pooled_left.max() + pooled_right.max() - (pooled_left + pooled_right).max(),
        )
    return scores


@njit(cache=True, nogil=True)
def _relocation_scores(prefix, cuts, j, log_q, resets):
    """Integrated scores for moving boundary j, conditional on the transition law."""
    left, right = cuts[j - 1], cuts[j + 1]
    scores = np.zeros(right - left - 1)
    for b in range(len(prefix)):
        forward = log_q[0].copy()
        for seg in range(j - 1):
            forward += prefix[b, cuts[seg + 1]] - prefix[b, cuts[seg]]
            r = resets[seg]
            log_stay = np.log1p(-r) if r < 1.0 else -np.inf
            log_reset = np.log(r) if r > 0.0 else -np.inf
            forward = np.logaddexp(
                log_stay + forward, log_reset + log_q[seg + 1] + _lse(forward)
            )
        back = np.zeros(len(forward))
        for seg in range(len(cuts) - 2, j, -1):
            tail = back + (prefix[b, cuts[seg + 1]] - prefix[b, cuts[seg]])
            r = resets[seg - 1]
            log_stay = np.log1p(-r) if r < 1.0 else -np.inf
            log_reset = np.log(r) if r > 0.0 else -np.inf
            back = np.logaddexp(log_stay + tail, log_reset + _lse(log_q[seg] + tail))
        r = resets[j - 1]
        log_stay = np.log1p(-r) if r < 1.0 else -np.inf
        log_reset = np.log(r) if r > 0.0 else -np.inf
        keep = log_stay + _lse(forward + back + (prefix[b, right] - prefix[b, left]))
        for gap in range(left + 1, right):
            before = _lse(forward + (prefix[b, gap] - prefix[b, left]))
            after = _lse(log_q[j] + back + (prefix[b, right] - prefix[b, gap]))
            scores[gap - left - 1] += np.logaddexp(keep, log_reset + before + after)
    return scores


@njit(cache=True)
def _state_evidence(prefix, cuts, prior, reset):
    """Per-barcode integrated likelihood, O(barcodes * segments * states)."""
    b, _, k = prefix.shape
    result = np.empty(b)
    lp = np.log(prior)
    stay, redraw = np.log1p(-reset), np.log(reset)
    for barcode in range(b):
        forward = lp.copy()
        for j in range(len(cuts) - 1):
            if j:
                m = np.max(forward)
                normal = m + np.log(np.exp(forward - m).sum())
                for s in range(k):
                    forward[s] = np.logaddexp(
                        stay + forward[s], redraw + lp[s] + normal
                    )
            forward += prefix[barcode, cuts[j + 1]] - prefix[barcode, cuts[j]]
        m = np.max(forward)
        result[barcode] = m + np.log(np.exp(forward - m).sum())
    return result
