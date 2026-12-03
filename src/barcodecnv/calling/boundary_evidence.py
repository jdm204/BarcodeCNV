"""Evidence adapters for a shared boundary search.

Counts use additive segment emissions. Dual evidence retains a two-state phase
transfer matrix per CN state and segment; phase is never reset at a CN cut.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit
from scipy.special import logsumexp

from .count_boundary_transitions import _lae, fit_transitions
from .hmm import HMMEngine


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


class BoundaryChain:
    """A small HMM over segments, with an explicit numerical-to-CN state map."""

    def __init__(self, engine, emission, state_map, state_count):
        self.engine, self.emission = engine, emission
        self.state_map = np.asarray(state_map)
        self.posterior = engine.infer(emission)
        self._markov_params = None
        self.probabilities = np.stack(
            [
                self.posterior.probabilities[:, self.state_map == k].sum(1)
                for k in range(state_count)
            ],
            axis=1,
        )
        self.path = self.state_map[engine.viterbi(emission)[0]]

    def _get_markov_parameters(self):
        if self._markov_params is None:
            self._markov_params = self.posterior.markov_parameters()
        return self._markov_params

    def change_probability(self):
        marginals, transitions = self._get_markov_parameters()
        same = self.state_map[:, None] == self.state_map[None, :]
        return np.clip(
            1 - np.exp(marginals[:-1, :, None] + transitions)[:, same].sum(1), 0, 1
        )

    def event_probability(self, a, z, states):
        allowed = np.isin(self.state_map, states)
        marginals, transitions = self._get_markov_parameters()
        return float(_event_probability_numba(marginals, transitions, a, z, allowed))


class CountsBoundaryEvidence:
    def __init__(self, emission, prior):
        from .shared_boundaries import _prefix

        self.prefix = _prefix(emission)
        self.n = emission.shape[1]
        self.prior = prior

    def focal_prefixes(self):
        return (self.prefix,)

    def fit(self, cuts, options, *, relocation_seed=None):
        return fit_transitions(
            np.diff(self.prefix[:, cuts], axis=1),
            self.prior,
            options,
            initial=relocation_seed,
        )

    def upper_bound(self, cuts):
        from .count_boundary_transitions import state_evidence_upper_bound

        return state_evidence_upper_bound(
            np.diff(self.prefix[:, cuts], axis=1), self.prior
        )

    def partition_upper_bound(self, cuts):
        """Tighter subset bound for scorers whose transition fits are expensive."""
        from .count_boundary_transitions import partition_evidence_upper_bound

        return partition_evidence_upper_bound(
            np.diff(self.prefix[:, cuts], axis=1), self.prior
        )

    def evidence(self, cuts, reset):
        from .shared_boundaries import _state_evidence

        return _state_evidence(self.prefix, np.asarray(cuts), self.prior, reset)

    def chains(self, cuts, resets):
        from .shared_boundaries import _engine

        engine = _engine(len(cuts) - 1, self.prior, resets)
        return [
            BoundaryChain(engine, e, np.arange(len(self.prior)), len(self.prior))
            for e in np.diff(self.prefix[:, cuts], axis=1)
        ]

    def local_evidence(self, a, z):
        return self.prefix[:, z] - self.prefix[:, a]


def _multiply(a, b):
    """Batched log-semiring 2 × 2 matrix product, preserving impossible paths."""
    return np.logaddexp(
        a[..., :, 0, None] + b[..., None, 0, :], a[..., :, 1, None] + b[..., None, 1, :]
    )


@njit(cache=True, nogil=True)
def _mul_into(a, b, out):
    """Batched (B, K, 2, 2) log-semiring 2x2 product without temporary allocations."""
    b_count, k_count = a.shape[0], a.shape[1]
    for bi in range(b_count):
        for ki in range(k_count):
            a00 = a[bi, ki, 0, 0]
            a01 = a[bi, ki, 0, 1]
            a10 = a[bi, ki, 1, 0]
            a11 = a[bi, ki, 1, 1]
            b00 = b[bi, ki, 0, 0]
            b01 = b[bi, ki, 0, 1]
            b10 = b[bi, ki, 1, 0]
            b11 = b[bi, ki, 1, 1]
            out[bi, ki, 0, 0] = _lae(a00 + b00, a01 + b10)
            out[bi, ki, 0, 1] = _lae(a00 + b01, a01 + b11)
            out[bi, ki, 1, 0] = _lae(a10 + b00, a11 + b10)
            out[bi, ki, 1, 1] = _lae(a10 + b01, a11 + b11)


@njit(cache=True, nogil=True)
def _build_tree_internal(tree, size):
    for i in range(size - 1, 0, -1):
        _mul_into(tree[2 * i], tree[2 * i + 1], tree[i])


@njit(cache=True, nogil=True)
def _build_tree_from_emissions(emission, entry, size):
    b_count, m_count, k_count = emission.shape[:3]
    tree = np.full((2 * size, b_count, k_count, 2, 2), -np.inf)
    # Fill unused leaf slots with identity.
    for idx in range(size + m_count, 2 * size):
        for bi in range(b_count):
            for ki in range(k_count):
                tree[idx, bi, ki, 0, 0] = 0.0
                tree[idx, bi, ki, 1, 1] = 0.0
    # Populate active leaves directly without materializing an intermediate leaves array.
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
        node = left_nodes[0]
        for bi in range(b_count):
            for ki in range(k_count):
                out[bi, ki, 0, 0] = tree[node, bi, ki, 0, 0]
                out[bi, ki, 0, 1] = tree[node, bi, ki, 0, 1]
                out[bi, ki, 1, 0] = tree[node, bi, ki, 1, 0]
                out[bi, ki, 1, 1] = tree[node, bi, ki, 1, 1]
        return out
    if n_left == 0 and n_right == 1:
        node = right_nodes[0]
        for bi in range(b_count):
            for ki in range(k_count):
                out[bi, ki, 0, 0] = tree[node, bi, ki, 0, 0]
                out[bi, ki, 0, 1] = tree[node, bi, ki, 0, 1]
                out[bi, ki, 1, 0] = tree[node, bi, ki, 1, 0]
                out[bi, ki, 1, 1] = tree[node, bi, ki, 1, 1]
        return out

    # Multiply left nodes left-to-right into out, right nodes right-to-left into rbuf.
    if n_left > 0:
        first = left_nodes[0]
        for bi in range(b_count):
            for ki in range(k_count):
                out[bi, ki, 0, 0] = tree[first, bi, ki, 0, 0]
                out[bi, ki, 0, 1] = tree[first, bi, ki, 0, 1]
                out[bi, ki, 1, 0] = tree[first, bi, ki, 1, 0]
                out[bi, ki, 1, 1] = tree[first, bi, ki, 1, 1]
        for idx in range(1, n_left):
            node = left_nodes[idx]
            for bi in range(b_count):
                for ki in range(k_count):
                    a00 = out[bi, ki, 0, 0]
                    a01 = out[bi, ki, 0, 1]
                    a10 = out[bi, ki, 1, 0]
                    a11 = out[bi, ki, 1, 1]
                    b00 = tree[node, bi, ki, 0, 0]
                    b01 = tree[node, bi, ki, 0, 1]
                    b10 = tree[node, bi, ki, 1, 0]
                    b11 = tree[node, bi, ki, 1, 1]
                    out[bi, ki, 0, 0] = _lae(a00 + b00, a01 + b10)
                    out[bi, ki, 0, 1] = _lae(a00 + b01, a01 + b11)
                    out[bi, ki, 1, 0] = _lae(a10 + b00, a11 + b10)
                    out[bi, ki, 1, 1] = _lae(a10 + b01, a11 + b11)
    if n_right > 0:
        rbuf = np.empty((b_count, k_count, 2, 2))
        first_r = right_nodes[0]
        for bi in range(b_count):
            for ki in range(k_count):
                rbuf[bi, ki, 0, 0] = tree[first_r, bi, ki, 0, 0]
                rbuf[bi, ki, 0, 1] = tree[first_r, bi, ki, 0, 1]
                rbuf[bi, ki, 1, 0] = tree[first_r, bi, ki, 1, 0]
                rbuf[bi, ki, 1, 1] = tree[first_r, bi, ki, 1, 1]
        for idx in range(1, n_right):
            node = right_nodes[idx]
            for bi in range(b_count):
                for ki in range(k_count):
                    a00 = tree[node, bi, ki, 0, 0]
                    a01 = tree[node, bi, ki, 0, 1]
                    a10 = tree[node, bi, ki, 1, 0]
                    a11 = tree[node, bi, ki, 1, 1]
                    b00 = rbuf[bi, ki, 0, 0]
                    b01 = rbuf[bi, ki, 0, 1]
                    b10 = rbuf[bi, ki, 1, 0]
                    b11 = rbuf[bi, ki, 1, 1]
                    rbuf[bi, ki, 0, 0] = _lae(a00 + b00, a01 + b10)
                    rbuf[bi, ki, 0, 1] = _lae(a00 + b01, a01 + b11)
                    rbuf[bi, ki, 1, 0] = _lae(a10 + b00, a11 + b10)
                    rbuf[bi, ki, 1, 1] = _lae(a10 + b01, a11 + b11)
        if n_left == 0:
            return rbuf
        _mul_into(out, rbuf, out)
    return out


@njit(cache=True, nogil=True)
def _compute_fixed_segment_ops(emission, entry, cuts):
    """Compute exact full [c_s, c_{s+1}) and tail [c_s+1, c_{s+1}) segment operators in O(M)."""
    b_count, _, k_count = emission.shape[:3]
    n_seg = len(cuts) - 1
    seg_full = np.full((n_seg, b_count, k_count, 2, 2), -np.inf)
    seg_tail = np.full((n_seg, b_count, k_count, 2, 2), -np.inf)
    for bi in range(b_count):
        for s in range(n_seg):
            c0 = cuts[s]
            c1 = cuts[s + 1]
            for ki in range(k_count):
                t00 = 0.0
                t01 = -np.inf
                t10 = -np.inf
                t11 = 0.0
                for m in range(c0 + 1, c1):
                    em0 = emission[bi, m, ki, 0]
                    em1 = emission[bi, m, ki, 1]
                    b00 = entry[m, 0, 0] + em0
                    b01 = entry[m, 0, 1] + em1
                    b10 = entry[m, 1, 0] + em0
                    b11 = entry[m, 1, 1] + em1
                    n00 = _lae(t00 + b00, t01 + b10)
                    n01 = _lae(t00 + b01, t01 + b11)
                    n10 = _lae(t10 + b00, t11 + b10)
                    n11 = _lae(t10 + b01, t11 + b11)
                    t00, t01, t10, t11 = n00, n01, n10, n11
                seg_tail[s, bi, ki, 0, 0] = t00
                seg_tail[s, bi, ki, 0, 1] = t01
                seg_tail[s, bi, ki, 1, 0] = t10
                seg_tail[s, bi, ki, 1, 1] = t11
                em0 = emission[bi, c0, ki, 0]
                em1 = emission[bi, c0, ki, 1]
                a00 = entry[c0, 0, 0] + em0
                a01 = entry[c0, 0, 1] + em1
                a10 = entry[c0, 1, 0] + em0
                a11 = entry[c0, 1, 1] + em1
                seg_full[s, bi, ki, 0, 0] = _lae(a00 + t00, a01 + t10)
                seg_full[s, bi, ki, 0, 1] = _lae(a00 + t01, a01 + t11)
                seg_full[s, bi, ki, 1, 0] = _lae(a10 + t00, a11 + t10)
                seg_full[s, bi, ki, 1, 1] = _lae(a10 + t01, a11 + t11)
    return seg_full, seg_tail


@njit(cache=True, nogil=True)
def _linear_product_range(emission, entry, a, z):
    b_count, _, k_count = emission.shape[:3]
    out = np.full((b_count, k_count, 2, 2), -np.inf)
    for bi in range(b_count):
        for ki in range(k_count):
            t00 = 0.0
            t01 = -np.inf
            t10 = -np.inf
            t11 = 0.0
            for m in range(a, z):
                em0 = emission[bi, m, ki, 0]
                em1 = emission[bi, m, ki, 1]
                b00 = entry[m, 0, 0] + em0
                b01 = entry[m, 0, 1] + em1
                b10 = entry[m, 1, 0] + em0
                b11 = entry[m, 1, 1] + em1
                n00 = _lae(t00 + b00, t01 + b10)
                n01 = _lae(t00 + b01, t01 + b11)
                n10 = _lae(t10 + b00, t11 + b10)
                n11 = _lae(t10 + b01, t11 + b11)
                t00, t01, t10, t11 = n00, n01, n10, n11
            out[bi, ki, 0, 0] = t00
            out[bi, ki, 0, 1] = t01
            out[bi, ki, 1, 0] = t10
            out[bi, ki, 1, 1] = t11
    return out


@njit(cache=True, nogil=True)
def _compute_unit_ops(emission, entry, u_starts, u_ends):
    """Compute per-unit full, tail, and pure-phase bridge 2x2 operators in O(M)."""
    b_count, _, k_count = emission.shape[:3]
    u_count = len(u_starts)
    unit_full = np.full((u_count, b_count, k_count, 2, 2), -np.inf)
    unit_tail = np.full((u_count, b_count, k_count, 2, 2), -np.inf)
    unit_bridge = np.full((u_count, 2, 2), -np.inf)
    for u in range(u_count):
        c0 = u_starts[u]
        c1 = u_ends[u]
        p00 = 0.0
        p01 = -np.inf
        p10 = -np.inf
        p11 = 0.0
        for m in range(c0, c1):
            e00 = entry[m, 0, 0]
            e01 = entry[m, 0, 1]
            e10 = entry[m, 1, 0]
            e11 = entry[m, 1, 1]
            n00 = _lae(p00 + e00, p01 + e10)
            n01 = _lae(p00 + e01, p01 + e11)
            n10 = _lae(p10 + e00, p11 + e10)
            n11 = _lae(p10 + e01, p11 + e11)
            p00, p01, p10, p11 = n00, n01, n10, n11
        unit_bridge[u, 0, 0] = p00
        unit_bridge[u, 0, 1] = p01
        unit_bridge[u, 1, 0] = p10
        unit_bridge[u, 1, 1] = p11
    for bi in range(b_count):
        for u in range(u_count):
            c0 = u_starts[u]
            c1 = u_ends[u]
            for ki in range(k_count):
                t00 = 0.0
                t01 = -np.inf
                t10 = -np.inf
                t11 = 0.0
                for m in range(c0 + 1, c1):
                    em0 = emission[bi, m, ki, 0]
                    em1 = emission[bi, m, ki, 1]
                    b00 = entry[m, 0, 0] + em0
                    b01 = entry[m, 0, 1] + em1
                    b10 = entry[m, 1, 0] + em0
                    b11 = entry[m, 1, 1] + em1
                    n00 = _lae(t00 + b00, t01 + b10)
                    n01 = _lae(t00 + b01, t01 + b11)
                    n10 = _lae(t10 + b00, t11 + b10)
                    n11 = _lae(t10 + b01, t11 + b11)
                    t00, t01, t10, t11 = n00, n01, n10, n11
                unit_tail[u, bi, ki, 0, 0] = t00
                unit_tail[u, bi, ki, 0, 1] = t01
                unit_tail[u, bi, ki, 1, 0] = t10
                unit_tail[u, bi, ki, 1, 1] = t11
                em0 = emission[bi, c0, ki, 0]
                em1 = emission[bi, c0, ki, 1]
                a00 = entry[c0, 0, 0] + em0
                a01 = entry[c0, 0, 1] + em1
                a10 = entry[c0, 1, 0] + em0
                a11 = entry[c0, 1, 1] + em1
                unit_full[u, bi, ki, 0, 0] = _lae(a00 + t00, a01 + t10)
                unit_full[u, bi, ki, 0, 1] = _lae(a00 + t01, a01 + t11)
                unit_full[u, bi, ki, 1, 0] = _lae(a10 + t00, a11 + t10)
                unit_full[u, bi, ki, 1, 1] = _lae(a10 + t01, a11 + t11)
    return unit_full, unit_tail, unit_bridge


@dataclass(frozen=True)
class GeneSpan:
    """Individual gene span mapped onto a block's marker axis."""

    name: str
    m_lo: int
    m_hi: int
    depth: float
    start_bp: int
    end_bp: int
    ambiguous_snps: int = 0


def select_flank_logo_candidates(
    gene_memberships,
    marker_depths,
    marker_coords,
    m_a: int,
    m_z: int,
    cut_pos: int | None,
    side: int,
    *,
    local_window_bp: int = 2_000_000,
):
    """Select global top-1 and local in-window top-3 individual genes on a flank.

    For local candidates, intersects each gene's marker slice with the physical
    ``local_window_bp`` window adjacent to ``cut_pos``, ranks by observed depth
    strictly inside that intersection (excluding genes with zero in-window
    observations), and returns that same in-window depth as the numerator paired
    with the in-window total depth as denominator.

    Returns ``(flank_total, candidates)`` where each candidate is
    ``(GeneSpan, candidate_depth, denominator_depth)``.
    """
    flank_depths = marker_depths[m_a:m_z]
    flank_total = float(flank_depths.sum())
    if flank_total <= 0.0:
        return flank_total, []

    flank_genes = []
    for g in gene_memberships:
        if g.m_hi <= m_a or g.m_lo >= m_z:
            continue
        ov_a = max(g.m_lo, m_a)
        ov_z = min(g.m_hi, m_z)
        g_depth = float(marker_depths[ov_a:ov_z].sum())
        if g_depth > 0.0:
            flank_genes.append((g, g_depth))
    if not flank_genes:
        return flank_total, []

    candidates = []
    seen = set()
    # 1. Global highest-depth individual gene across the full flank.
    g_glob, d_glob = max(flank_genes, key=lambda item: (item[1], -item[0].m_lo))
    candidates.append((g_glob, d_glob, flank_total))
    seen.add((g_glob.m_lo, g_glob.m_hi))

    # 2. Top-3 highest-depth individual genes measured strictly inside the
    # physical local_window_bp window adjacent to cut_pos.
    if cut_pos is not None and local_window_bp > 0 and marker_coords is not None:
        if side == 0:
            in_win_m = (cut_pos - marker_coords[m_a:m_z, 1]) <= local_window_bp
        else:
            in_win_m = (marker_coords[m_a:m_z, 0] - cut_pos) <= local_window_bp
        if np.any(in_win_m):
            win_depths = np.where(in_win_m, flank_depths, 0.0)
            win_total = float(win_depths.sum())
            if win_total > 0.0:
                win_prefix = np.empty(len(win_depths) + 1, dtype=np.float64)
                win_prefix[0] = 0.0
                np.cumsum(win_depths, out=win_prefix[1:])
                local_genes = []
                for g, _ in flank_genes:
                    rel_a = max(g.m_lo, m_a) - m_a
                    rel_z = min(g.m_hi, m_z) - m_a
                    g_win_depth = float(win_prefix[rel_z] - win_prefix[rel_a])
                    if g_win_depth > 0.0:
                        local_genes.append((g, g_win_depth))
                local_genes.sort(
                    key=lambda item: (-item[1], item[0].m_lo, item[0].m_hi)
                )
                for g_loc, d_loc in local_genes[:3]:
                    key = (g_loc.m_lo, g_loc.m_hi)
                    if key not in seen:
                        candidates.append((g_loc, d_loc, win_total))
                        seen.add(key)

    return flank_total, candidates


@njit(cache=True, nogil=True)
def _pure_phase_bridge(entry, lo, hi):
    """Exact 2x2 phase transition product over markers [lo, hi) with zeroed emissions."""
    out = np.full((2, 2), -np.inf)
    p00 = 0.0
    p01 = -np.inf
    p10 = -np.inf
    p11 = 0.0
    for m in range(lo, hi):
        e00 = entry[m, 0, 0]
        e01 = entry[m, 0, 1]
        e10 = entry[m, 1, 0]
        e11 = entry[m, 1, 1]
        n00 = _lae(p00 + e00, p01 + e10)
        n01 = _lae(p00 + e01, p01 + e11)
        n10 = _lae(p10 + e00, p11 + e10)
        n11 = _lae(p10 + e01, p11 + e11)
        p00, p01, p10, p11 = n00, n01, n10, n11
    out[0, 0] = p00
    out[0, 1] = p01
    out[1, 0] = p10
    out[1, 1] = p11
    return out


@njit(cache=True, nogil=True)
def _range_op_omitting(emission, entry, seg_lo, seg_hi, omit_lo, omit_hi):
    """Exact (B,K,2,2) product over [seg_lo, seg_hi) omitting emissions in [omit_lo, omit_hi)."""
    b_count, _, k_count = emission.shape[:3]
    out = np.full((b_count, k_count, 2, 2), -np.inf)
    for bi in range(b_count):
        for ki in range(k_count):
            t00 = 0.0
            t01 = -np.inf
            t10 = -np.inf
            t11 = 0.0
            for m in range(seg_lo, seg_hi):
                if omit_lo <= m < omit_hi:
                    b00 = entry[m, 0, 0]
                    b01 = entry[m, 0, 1]
                    b10 = entry[m, 1, 0]
                    b11 = entry[m, 1, 1]
                else:
                    em0 = emission[bi, m, ki, 0]
                    em1 = emission[bi, m, ki, 1]
                    b00 = entry[m, 0, 0] + em0
                    b01 = entry[m, 0, 1] + em1
                    b10 = entry[m, 1, 0] + em0
                    b11 = entry[m, 1, 1] + em1
                n00 = _lae(t00 + b00, t01 + b10)
                n01 = _lae(t00 + b01, t01 + b11)
                n10 = _lae(t10 + b00, t11 + b10)
                n11 = _lae(t10 + b01, t11 + b11)
                t00, t01, t10, t11 = n00, n01, n10, n11
            out[bi, ki, 0, 0] = t00
            out[bi, ki, 0, 1] = t01
            out[bi, ki, 1, 0] = t10
            out[bi, ki, 1, 1] = t11
    return out


@njit(cache=True, nogil=True)
def _mul3(left, mid, right):
    """Exact log-semiring product left (B,K,2,2) @ mid (B,K,2,2) @ right (B,K,2,2)."""
    b_count, k_count = left.shape[0], left.shape[1]
    out = np.empty((b_count, k_count, 2, 2))
    for bi in range(b_count):
        for ki in range(k_count):
            a00 = left[bi, ki, 0, 0]
            a01 = left[bi, ki, 0, 1]
            a10 = left[bi, ki, 1, 0]
            a11 = left[bi, ki, 1, 1]
            g00 = mid[bi, ki, 0, 0]
            g01 = mid[bi, ki, 0, 1]
            g10 = mid[bi, ki, 1, 0]
            g11 = mid[bi, ki, 1, 1]
            m00 = _lae(a00 + g00, a01 + g10)
            m01 = _lae(a00 + g01, a01 + g11)
            m10 = _lae(a10 + g00, a11 + g10)
            m11 = _lae(a10 + g01, a11 + g11)
            b00 = right[bi, ki, 0, 0]
            b01 = right[bi, ki, 0, 1]
            b10 = right[bi, ki, 1, 0]
            b11 = right[bi, ki, 1, 1]
            out[bi, ki, 0, 0] = _lae(m00 + b00, m01 + b10)
            out[bi, ki, 0, 1] = _lae(m00 + b01, m01 + b11)
            out[bi, ki, 1, 0] = _lae(m10 + b00, m11 + b10)
            out[bi, ki, 1, 1] = _lae(m10 + b01, m11 + b11)
    return out


@njit(cache=True, nogil=True)
def _mul_with_bridge(left, bridge, right):
    """Exact log-semiring product left (B,K,2,2) @ bridge (2,2) @ right (B,K,2,2)."""
    b_count, k_count = left.shape[0], left.shape[1]
    out = np.empty((b_count, k_count, 2, 2))
    g00 = bridge[0, 0]
    g01 = bridge[0, 1]
    g10 = bridge[1, 0]
    g11 = bridge[1, 1]
    for bi in range(b_count):
        for ki in range(k_count):
            a00 = left[bi, ki, 0, 0]
            a01 = left[bi, ki, 0, 1]
            a10 = left[bi, ki, 1, 0]
            a11 = left[bi, ki, 1, 1]
            m00 = _lae(a00 + g00, a01 + g10)
            m01 = _lae(a00 + g01, a01 + g11)
            m10 = _lae(a10 + g00, a11 + g10)
            m11 = _lae(a10 + g01, a11 + g11)
            b00 = right[bi, ki, 0, 0]
            b01 = right[bi, ki, 0, 1]
            b10 = right[bi, ki, 1, 0]
            b11 = right[bi, ki, 1, 1]
            out[bi, ki, 0, 0] = _lae(m00 + b00, m01 + b10)
            out[bi, ki, 0, 1] = _lae(m00 + b01, m01 + b11)
            out[bi, ki, 1, 0] = _lae(m10 + b00, m11 + b10)
            out[bi, ki, 1, 1] = _lae(m10 + b01, m11 + b11)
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


class PhaseProducts:
    """Linear-memory range products; query cost is logarithmic in marker count."""

    def __init__(self, leaves, *, _tree=None, _size=None):
        if _tree is not None:
            self.size = _size
            self.tree = _tree
            identity = np.full(_tree.shape[1:], -np.inf)
            identity[..., 0, 0] = identity[..., 1, 1] = 0.0
            self.identity = identity
        else:
            self.size = 1 << (leaves.shape[0] - 1).bit_length()
            identity = np.full(leaves.shape[1:], -np.inf)
            identity[..., 0, 0] = identity[..., 1, 1] = 0.0
            self.identity = identity
            self.tree = np.broadcast_to(
                identity, (2 * self.size, *identity.shape)
            ).copy()
            self.tree[self.size : self.size + len(leaves)] = leaves
            _build_tree_internal(self.tree, self.size)
        # Cache small segment operators, never full per-candidate marker arrays.
        self.product = lru_cache(maxsize=4096)(self._product)

    @classmethod
    def from_emissions(cls, emission, entry):
        size = 1 << (emission.shape[1] - 1).bit_length()
        tree = _build_tree_from_emissions(emission, entry, size)
        return cls(None, _tree=tree, _size=size)

    def _product(self, a, z):
        if a >= z:
            return self.identity
        return _query_phase_tree(self.tree, self.size, a, z)


class FixedPhaseProducts:
    """O(M) linear-sweep segment operators for fixed-cut dual evaluation.

    Avoids allocating the O(M * B * K) segment tree when all queried ranges
    align with a known partition (and its single-cut deletions / local runs).
    """

    def __init__(self, emission, entry, cuts):
        self._emission = emission
        self._entry = entry
        cuts_arr = np.asarray(cuts, dtype=np.int64)
        self._cut_to_idx = {int(c): i for i, c in enumerate(cuts_arr)}
        self._seg_full, self._seg_tail = _compute_fixed_segment_ops(
            emission, entry, cuts_arr
        )
        identity = np.full(
            (emission.shape[0], emission.shape[2], 2, 2), -np.inf, dtype=np.float64
        )
        identity[..., 0, 0] = identity[..., 1, 1] = 0.0
        self.identity = identity
        self.product = lru_cache(maxsize=4096)(self._product)

    def _product(self, a, z):
        if a >= z:
            return self.identity
        iz = self._cut_to_idx.get(z)
        if iz is not None:
            ia = self._cut_to_idx.get(a)
            if ia is not None:
                if ia + 1 == iz:
                    return self._seg_full[ia]
                acc = self._seg_full[ia].copy()
                for s in range(ia + 1, iz):
                    _mul_into(acc, self._seg_full[s], acc)
                return acc
            ia_tail = self._cut_to_idx.get(a - 1)
            if ia_tail is not None:
                if ia_tail + 1 == iz:
                    return self._seg_tail[ia_tail]
                acc = self._seg_tail[ia_tail].copy()
                for s in range(ia_tail + 1, iz):
                    _mul_into(acc, self._seg_full[s], acc)
                return acc
        return _linear_product_range(self._emission, self._entry, a, z)


class DualBoundaryEvidence:
    def __init__(
        self,
        emission,
        prior,
        phase,
        phase_initial,
        *,
        fixed_cuts=None,
        unit_bounds=None,
        unit_labels=None,
        unit_depths=None,
        unit_coords=None,
        unit_span_coords=None,
        gene_memberships=None,
        marker_depths=None,
        marker_coords=None,
    ):
        self.prior = prior
        self.phase_initial = phase_initial
        # Remove only constants independent of BOTH CN and phase.
        self.emission = np.ascontiguousarray(
            emission - emission.max(axis=(2, 3), keepdims=True)
        )
        entry = np.ascontiguousarray(
            np.concatenate((np.array([[[0.0, -np.inf], [-np.inf, 0.0]]]), phase))
        )
        self._entry = entry
        self._unit_starts = None
        self._unit_ends = None
        self._unit_to_marker = None
        self._unit_tail = None
        self._unit_bridge = None
        self.unit_labels = unit_labels
        self.unit_depths = (
            None if unit_depths is None else np.asarray(unit_depths, dtype=np.float64)
        )
        self.unit_coords = (
            None if unit_coords is None else np.asarray(unit_coords, dtype=np.int64)
        )
        self._unit_span_coords = (
            None
            if unit_span_coords is None
            else np.asarray(unit_span_coords, dtype=np.int64)
        )
        self.gene_memberships = (
            None if gene_memberships is None else tuple(gene_memberships)
        )
        self._marker_depths = (
            None
            if marker_depths is None
            else np.asarray(marker_depths, dtype=np.float64)
        )
        self._marker_coords = (
            None if marker_coords is None else np.asarray(marker_coords, dtype=np.int64)
        )
        if unit_bounds is not None:
            if fixed_cuts is not None:
                raise ValueError("unit_bounds and fixed_cuts cannot be combined")
            u_starts = np.asarray(unit_bounds[0], dtype=np.int64)
            u_ends = np.asarray(unit_bounds[1], dtype=np.int64)
            self._unit_starts = u_starts
            self._unit_ends = u_ends
            self._unit_to_marker = np.append(u_starts, emission.shape[1])
            self.n = len(u_starts)
            unit_full, unit_tail, unit_bridge = _compute_unit_ops(
                self.emission, entry, u_starts, u_ends
            )
            self._unit_tail = unit_tail
            self._unit_bridge = unit_bridge
            self.products = PhaseProducts(unit_full)
        else:
            self.n = emission.shape[1]
            if fixed_cuts is not None:
                self.products = FixedPhaseProducts(self.emission, entry, fixed_cuts)
            else:
                self.products = PhaseProducts.from_emissions(self.emission, entry)

    def marker_cuts(self, cuts):
        if self._unit_to_marker is None:
            return tuple(int(c) for c in cuts)
        return tuple(int(self._unit_to_marker[c]) for c in cuts)

    def raw_cut_gap(self, grid, ix, cut):
        """Inclusive raw observation gap between the markers flanking ``cut``."""
        m_cut = (
            int(self._unit_to_marker[cut])
            if self._unit_to_marker is not None
            else int(cut)
        )
        return int(grid.end[ix[m_cut - 1]]), int(grid.start[ix[m_cut]] - 1)

    def cut_gap(self, grid, ix, cut):
        """Inclusive allowed cut gap respecting atomic unit genomic extents."""
        if self._unit_span_coords is not None:
            lo = int(self._unit_span_coords[cut - 1, 1])
            hi = int(self._unit_span_coords[cut, 0] - 1)
            if lo <= hi:
                return lo, hi
        return self.raw_cut_gap(grid, ix, cut)

    def focal_prefixes(self):
        from .shared_boundaries import _prefix

        # Mix the marginal phase prior at each observation for proposal
        # ranking. The full phase transfer operators score every candidate.
        values = logsumexp(
            self.emission + self.phase_initial[None, :, None, :], axis=-1
        )
        if self._unit_starts is not None:
            unit_vals = np.empty(
                (values.shape[0], len(self._unit_starts), values.shape[2]),
                dtype=np.float64,
            )
            for u, (lo, hi) in enumerate(zip(self._unit_starts, self._unit_ends)):
                unit_vals[:, u, :] = values[:, lo:hi, :].sum(axis=1)
            return (_prefix(unit_vals),)
        return (_prefix(values),)

    def operators(self, cuts):
        return np.stack(
            [self.products.product(a, z) for a, z in zip(cuts, cuts[1:])], axis=1
        )

    def omitted_operators(self, cuts, omit_unit):
        """Exact segment operators with one unit replaced by its pure-phase bridge."""
        if self._unit_bridge is None:
            raise RuntimeError("omitted_operators requires unit_bounds")
        ops = []
        for a, z in zip(cuts, cuts[1:]):
            if a <= omit_unit < z:
                left = self.products.product(a, omit_unit)
                right = self.products.product(omit_unit + 1, z)
                ops.append(_mul_with_bridge(left, self._unit_bridge[omit_unit], right))
            else:
                ops.append(self.products.product(a, z))
        return np.stack(ops, axis=1)

    def omitted_range_operators(self, cuts, omit_lo, omit_hi):
        """Exact segment operators with marker slice ``[omit_lo, omit_hi)`` omitted.

        Emissions inside ``[omit_lo, omit_hi)`` are zeroed while preserving exact
        phase transitions across the omitted markers. Works for both unit-level
        and marker-level partitions.
        """
        omit_lo = int(omit_lo)
        omit_hi = int(omit_hi)
        if omit_lo >= omit_hi:
            return self.operators(cuts)
        ops = []
        if self._unit_starts is not None:
            m_cuts = self.marker_cuts(cuts)
            for a, z, m_a, m_z in zip(cuts, cuts[1:], m_cuts, m_cuts[1:]):
                if omit_hi <= m_a or omit_lo >= m_z:
                    ops.append(self.products.product(a, z))
                    continue
                ov_lo = max(omit_lo, m_a)
                ov_hi = min(omit_hi, m_z)
                u_ov_lo = max(
                    a, int(np.searchsorted(self._unit_ends, ov_lo, side="right"))
                )
                u_ov_hi = min(
                    z, int(np.searchsorted(self._unit_starts, ov_hi, side="left"))
                )
                if u_ov_lo >= u_ov_hi:
                    ops.append(self.products.product(a, z))
                elif (
                    u_ov_hi - u_ov_lo == 1
                    and omit_lo <= int(self._unit_starts[u_ov_lo])
                    and omit_hi >= int(self._unit_ends[u_ov_lo])
                ):
                    u = u_ov_lo
                    left = self.products.product(a, u)
                    right = self.products.product(u + 1, z)
                    ops.append(_mul_with_bridge(left, self._unit_bridge[u], right))
                else:
                    left = self.products.product(a, u_ov_lo)
                    mid = _range_op_omitting(
                        self.emission,
                        self._entry,
                        int(self._unit_starts[u_ov_lo]),
                        int(self._unit_ends[u_ov_hi - 1]),
                        omit_lo,
                        omit_hi,
                    )
                    right = self.products.product(u_ov_hi, z)
                    ops.append(_mul3(left, mid, right))
        else:
            for a, z in zip(cuts, cuts[1:]):
                if omit_hi <= a or omit_lo >= z:
                    ops.append(self.products.product(a, z))
                    continue
                ov_lo = max(a, omit_lo)
                ov_hi = min(z, omit_hi)
                left = self.products.product(a, ov_lo)
                bridge = _pure_phase_bridge(self._entry, ov_lo, ov_hi)
                right = self.products.product(ov_hi, z)
                ops.append(_mul_with_bridge(left, bridge, right))
        return np.stack(ops, axis=1)

    def _score_ops(self, ops, n_cuts, options):
        from .boundary_phase import fit_phase_transitions, phase_evidence

        penalty = (n_cuts - 2) * options.boundary_penalty
        if options.learn_reset_probabilities:
            fit = fit_phase_transitions(ops, self.prior, self.phase_initial[0], options)
            return float(fit.evidence.sum()) + float(fit.log_prior) - penalty
        ev = phase_evidence(
            ops,
            self.prior,
            self.phase_initial[0],
            np.full(n_cuts - 2, options.reset_probability),
        )
        return float(ev.sum()) - penalty

    def score_omitting_unit(self, cuts, omit_unit, options):
        """Exact penalized partition score when all allele obs in ``omit_unit`` are omitted."""
        ops = self.omitted_operators(cuts, omit_unit)
        return self._score_ops(ops, len(cuts), options)

    def score_omitting_range(self, cuts, omit_lo, omit_hi, options):
        """Exact penalized partition score when markers in ``[omit_lo, omit_hi)`` are omitted."""
        ops = self.omitted_range_operators(cuts, omit_lo, omit_hi)
        return self._score_ops(ops, len(cuts), options)

    def cut_logo_sensitivity(self, cuts, options, *, local_window_bp: int = 2_000_000):
        """Leave-one-gene-out removal gain for every interior cut in ``cuts``.

        Tests omitting individual gene spans (rather than transitively merged
        search islands) on each adjacent flank — both the global highest-depth
        gene on the flank and the top-3 highest-depth genes within
        ``local_window_bp`` of the cut — while preserving phase continuity across
        the omitted gene. Ambiguous SNPs shared by overlapping genes are omitted
        whenever any covering gene is omitted, while SNPs unique to an
        overlapping neighbour are retained.

        Returns an empty dict when gene span memberships are unavailable.
        """
        if self.gene_memberships is None or self._marker_depths is None:
            return {}
        m_cuts = self.marker_cuts(cuts)
        score_cache = {}

        def _cached_omit_score(c_tuple, g_lo, g_hi):
            key = (c_tuple, g_lo, g_hi)
            val = score_cache.get(key)
            if val is None:
                val = self.score_omitting_range(c_tuple, g_lo, g_hi, options)
                score_cache[key] = val
            return val

        out = {}
        for j in range(1, len(cuts) - 1):
            deleted = cuts[:j] + cuts[j + 1 :]
            best_gain = np.inf
            best_gene = ""
            best_frac = 0.0
            best_ambig = 0
            tested_any_gene = False
            if self._unit_span_coords is not None:
                cut_pos = int(
                    (
                        self._unit_span_coords[cuts[j] - 1, 1]
                        + self._unit_span_coords[cuts[j], 0]
                        - 1
                    )
                    // 2
                )
            elif self._marker_coords is not None:
                cut_pos = int(
                    (
                        self._marker_coords[m_cuts[j] - 1, 1]
                        + self._marker_coords[m_cuts[j], 0]
                        - 1
                    )
                    // 2
                )
            else:
                cut_pos = None

            tested_slices = set()
            for side, (m_a, m_z) in enumerate(
                ((m_cuts[j - 1], m_cuts[j]), (m_cuts[j], m_cuts[j + 1]))
            ):
                flank_total, candidates = select_flank_logo_candidates(
                    self.gene_memberships,
                    self._marker_depths,
                    self._marker_coords,
                    m_a,
                    m_z,
                    cut_pos,
                    side,
                    local_window_bp=local_window_bp,
                )
                if flank_total <= 0.0:
                    gain = -float(options.boundary_penalty)
                    if gain < best_gain:
                        best_gain, best_gene, best_frac, best_ambig = gain, "", 0.0, 0
                    tested_any_gene = True
                    continue
                for g_cand, d_cand, denom in candidates:
                    tested_any_gene = True
                    slice_key = (g_cand.m_lo, g_cand.m_hi)
                    frac = min(1.0, float(d_cand / denom)) if denom > 0.0 else 0.0
                    if slice_key in tested_slices:
                        continue
                    tested_slices.add(slice_key)
                    gain = _cached_omit_score(
                        cuts, g_cand.m_lo, g_cand.m_hi
                    ) - _cached_omit_score(deleted, g_cand.m_lo, g_cand.m_hi)
                    if gain < best_gain:
                        best_gain = gain
                        best_gene = g_cand.name
                        best_frac = frac
                        best_ambig = int(g_cand.ambiguous_snps)
            if not tested_any_gene:
                out[j] = dict(
                    logo_removal_gain=float("nan"),
                    dominant_flank_gene="",
                    dominant_flank_obs_fraction=float("nan"),
                    dominant_flank_ambiguous_snps=0,
                    logo_status="no_overlapping_gene",
                )
            else:
                out[j] = dict(
                    logo_removal_gain=float(best_gain),
                    dominant_flank_gene=best_gene,
                    dominant_flank_obs_fraction=float(best_frac),
                    dominant_flank_ambiguous_snps=int(best_ambig),
                    logo_status="tested",
                )
        return out

    def fit(self, cuts, options, *, relocation_seed=None):
        from .boundary_phase import fit_phase_transitions

        return fit_phase_transitions(
            self.operators(cuts),
            self.prior,
            self.phase_initial[0],
            options,
            initial=relocation_seed,
        )

    def upper_bound(self, cuts):
        from .boundary_phase import phase_evidence_upper_bound

        return phase_evidence_upper_bound(
            self.operators(cuts), self.prior, self.phase_initial[0]
        )

    def evidence(self, cuts, reset):
        from .boundary_phase import phase_evidence

        return phase_evidence(
            self.operators(cuts),
            self.prior,
            self.phase_initial[0],
            np.full(len(cuts) - 2, reset),
        )

    def local_evidence(self, a, z):
        # A local constant-state score starts with the phase prior AT its first
        # observation, not the entry transition from the preceding segment.
        if self._unit_starts is not None:
            m_a = int(self._unit_starts[a])
            if a + 1 == z:
                tail = self._unit_tail[a]
            else:
                tail = np.empty_like(self._unit_tail[a])
                _mul_into(self._unit_tail[a], self.products.product(a + 1, z), tail)
            return _local_evidence_numba(
                self.emission[:, m_a],
                tail,
                self.phase_initial[m_a],
            )
        return _local_evidence_numba(
            self.emission[:, a],
            self.products.product(a + 1, z),
            self.phase_initial[a],
        )

    def chains(self, cuts, resets):
        operators = self.operators(cuts)
        k = len(self.prior)
        cn = (1 - resets[:, None, None]) * np.eye(k) + resets[
            :, None, None
        ] * self.prior
        with np.errstate(divide="ignore"):
            cn = np.log(cn)
        result = []
        for op in operators:
            # Integrate interior phase states, keeping phase at segment ends.
            initial = (
                np.log(self.prior)[:, None]
                + logsumexp(self.phase_initial[0][None, :, None] + op[0], axis=1)
            ).ravel()
            transitions = (
                cn[:, :, None, :, None] + op[1:].transpose(0, 2, 1, 3)[:, None]
            ).reshape(len(resets), 2 * k, 2 * k)
            # Backward normalization converts these evidence-bearing factors to
            # an ordinary posterior Markov chain for the existing HMM adapter.
            backward = np.zeros((len(cuts) - 1, 2 * k))
            for j in range(len(resets) - 1, -1, -1):
                backward[j] = logsumexp(transitions[j] + backward[j + 1][None], axis=1)
            tr = transitions + backward[1:, None, :]
            normal = logsumexp(tr, axis=2, keepdims=True)
            # Unreachable phase states can have no continuation under a hard
            # phase constraint. Their transition rows are arbitrary normalized
            # rows: no posterior mass enters them.
            tr = np.subtract(
                tr,
                normal,
                out=np.full_like(tr, -np.log(2 * k)),
                where=np.isfinite(normal),
            )
            ini = initial + backward[0]
            ini -= logsumexp(ini)
            engine = HMMEngine(tr, ini)
            result.append(
                BoundaryChain(
                    engine, np.zeros_like(backward), np.repeat(np.arange(k), 2), k
                )
            )
        return result
