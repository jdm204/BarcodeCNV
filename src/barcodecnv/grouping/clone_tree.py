"""Unrooted Felsenstein-1981 (F81) variational-Bayes clone tree and clade placement.

Models clone-level CN state evolution across joint-cut segments along an
unrooted tree ``T`` whose nodes are:

- Observed clones ``0 .. K-1`` (which may sit either as leaves or as living
  internal ancestors when a daughter clone buds directly off an extant clone),
- Optional unobserved ancestral (Steiner) nodes ``K .. N-1`` of degree >= 3.

On each undirected edge ``e = (u, v)``, segments independently inherit their
parent state with probability ``1 - eps_e`` or reset to a state drawn from the
model's stationary prior ``pi`` with probability ``eps_e ~ Beta(a, b)``.
Because the F81 transition kernel is reversible with stationary distribution
``pi``, the marginal likelihood and variational ELBO are strictly invariant to
the choice of root (Felsenstein's pulley principle).

Sparse barcodes that cannot be resolved to a single clone at ``placement_odds``
are tested against tree bipartitions (clades), placing them onto the tightest
supported clade rather than collapsing directly to an uninformative abstention.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np
import pandas as pd
from numba import config as numba_config
from numba import get_num_threads, njit, prange, set_num_threads
from scipy.special import betaln, digamma, gammaln, logsumexp


@contextmanager
def _numba_threads(threads: int):
    workers = max(1, int(threads))
    previous = get_num_threads()
    max_allowed = int(numba_config.NUMBA_NUM_THREADS)
    target = min(workers, max_allowed)
    if target != previous:
        set_num_threads(target)
        try:
            yield target
        finally:
            set_num_threads(previous)
    else:
        yield target


@njit(cache=True, nogil=True)
def _lae(a: float, b: float) -> float:
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    if a > b:
        d = b - a
        return a if d < -45.0 else a + math.log1p(math.exp(d))
    d = a - b
    return b if d < -45.0 else b + math.log1p(math.exp(d))


@njit(cache=True, nogil=True)
def _digamma_scalar(x: float) -> float:
    """Exact float64 digamma for x > 0 (matches scipy.special.digamma to ~2e-16)."""
    res = 0.0
    while x < 10.0:
        res -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    res += (
        math.log(x)
        - 0.5 * inv
        - inv2
        * (
            (1.0 / 12.0)
            - inv2
            * (
                (1.0 / 120.0)
                - inv2 * ((1.0 / 252.0) - inv2 * ((1.0 / 240.0) - inv2 * (1.0 / 132.0)))
            )
        )
    )
    return res


@njit(cache=True)
def _f81_bp_step(
    pooled: np.ndarray,
    mu_log_w: np.ndarray,
    log_prior: np.ndarray,
    e_parents: np.ndarray,
    e_children: np.ndarray,
    n_nodes: int,
    root: int,
    log_eps: np.ndarray,
    log_1m: np.ndarray,
):
    """Exact O(Q * R * E * S) upward-downward F81 belief propagation pass.

    Parameters
    ----------
    pooled:
        Per-clone summed segment log-likelihoods, shape ``(Q, R, K, S)``.
    mu_log_w:
        Log quadrature weights over cohort reference offset ``q``, shape ``(Q,)``.
    log_prior:
        Log stationary state prior ``log pi(s)``, shape ``(S,)``.
    e_parents, e_children:
        Directed edge arrays of length ``E`` in bottom-up postorder.
    n_nodes:
        Total number of tree nodes (``K`` observed + ``N - K`` Steiner).
    root:
        Root node index for message passing (arbitrary by reversibility).
    log_eps, log_1m:
        Edge transition log-weights ``E[log eps_e]`` and ``E[log(1 - eps_e)]``
        (or exact ``log eps_e``, ``log(1 - eps_e)``), shape ``(E,)``.

    Returns
    -------
    seg_ltree : ndarray, shape (R,)
        Marginal segment log-likelihoods marginalised over states and ``q``.
    seg_l0 : ndarray, shape (R,)
        Clonal (zero-transition) marginal segment log-likelihoods.
    seg_sub_prob : ndarray, shape (R,)
        Exact posterior probability that at least one edge transitions at ``r``.
    m_hat : ndarray, shape (E,)
        Posterior expected number of state-reset transitions along each edge.
    up, down : ndarray, shape (N, Q, R, S)
        Upward and downward F81 belief propagation messages.
    edge_msg : ndarray, shape (E, Q, R, S)
        Upward messages along each edge.
    """
    q_count, r_count, k_count, s_count = pooled.shape
    n_edges = e_parents.shape[0]
    up = np.zeros((n_nodes, q_count, r_count, s_count), dtype=np.float64)
    edge_msg = np.zeros((n_edges, q_count, r_count, s_count), dtype=np.float64)
    down = np.zeros((n_nodes, q_count, r_count, s_count), dtype=np.float64)
    seg_ltree = np.empty(r_count, dtype=np.float64)
    seg_l0 = np.empty(r_count, dtype=np.float64)
    seg_sub_prob = np.empty(r_count, dtype=np.float64)
    m_hat = np.zeros(n_edges, dtype=np.float64)

    for c in range(k_count):
        for q in range(q_count):
            for r in range(r_count):
                for s in range(s_count):
                    up[c, q, r, s] = pooled[q, r, c, s]

    # Bottom-up upward pass
    for ei in range(n_edges):
        p = e_parents[ei]
        c = e_children[ei]
        le = log_eps[ei]
        l1 = log_1m[ei]
        for q in range(q_count):
            for r in range(r_count):
                mx = -np.inf
                for s in range(s_count):
                    v = up[c, q, r, s] + log_prior[s]
                    if v > mx:
                        mx = v
                if np.isfinite(mx):
                    ssum = 0.0
                    for s in range(s_count):
                        ssum += np.exp(up[c, q, r, s] + log_prior[s] - mx)
                    zv = mx + np.log(ssum)
                else:
                    zv = -np.inf
                le_zv = le + zv
                for s in range(s_count):
                    msg = _lae(l1 + up[c, q, r, s], le_zv)
                    edge_msg[ei, q, r, s] = msg
                    up[p, q, r, s] += msg

    sum_log_1m = 0.0
    for ei in range(n_edges):
        sum_log_1m += log_1m[ei]

    # Root marginal evidence, clonal L0, and exact subclonal probability
    ltree_qr = np.empty((q_count, r_count), dtype=np.float64)
    post_q = np.empty((q_count, r_count), dtype=np.float64)
    for r in range(r_count):
        mx_q = -np.inf
        mx_q0 = -np.inf
        l0_q = np.empty(q_count, dtype=np.float64)
        for q in range(q_count):
            mx = -np.inf
            for s in range(s_count):
                v = up[root, q, r, s] + log_prior[s]
                if v > mx:
                    mx = v
            if np.isfinite(mx):
                ssum = 0.0
                for s in range(s_count):
                    ssum += np.exp(up[root, q, r, s] + log_prior[s] - mx)
                lt = mx + np.log(ssum)
            else:
                lt = -np.inf
            ltree_qr[q, r] = lt
            vq = lt + mu_log_w[q]
            if vq > mx_q:
                mx_q = vq

            # Clonal (all-inherit) log-likelihood at (q, r)
            mx0 = -np.inf
            for s in range(s_count):
                tot = log_prior[s]
                for c in range(k_count):
                    tot += pooled[q, r, c, s]
                if tot > mx0:
                    mx0 = tot
            if np.isfinite(mx0):
                s0 = 0.0
                for s in range(s_count):
                    tot = log_prior[s]
                    for c in range(k_count):
                        tot += pooled[q, r, c, s]
                    s0 += np.exp(tot - mx0)
                l0_val = mx0 + np.log(s0)
            else:
                l0_val = -np.inf
            l0_q[q] = l0_val
            vq0 = l0_val + mu_log_w[q]
            if vq0 > mx_q0:
                mx_q0 = vq0

        sq = 0.0
        for q in range(q_count):
            sq += np.exp(ltree_qr[q, r] + mu_log_w[q] - mx_q)
        seg_ltree[r] = mx_q + np.log(sq)

        sq0 = 0.0
        for q in range(q_count):
            sq0 += np.exp(l0_q[q] + mu_log_w[q] - mx_q0)
        seg_l0[r] = mx_q0 + np.log(sq0)

        log_p_clonal = sum_log_1m + seg_l0[r] - seg_ltree[r]
        if log_p_clonal >= 0.0:
            seg_sub_prob[r] = 0.0
        elif log_p_clonal < -50.0:
            seg_sub_prob[r] = 1.0
        else:
            seg_sub_prob[r] = 1.0 - np.exp(log_p_clonal)

        for q in range(q_count):
            post_q[q, r] = np.exp(ltree_qr[q, r] + mu_log_w[q] - seg_ltree[r])

    # Top-down downward pass and expected edge transitions
    for q in range(q_count):
        for r in range(r_count):
            for s in range(s_count):
                down[root, q, r, s] = log_prior[s]

    for ei in range(n_edges - 1, -1, -1):
        p = e_parents[ei]
        c = e_children[ei]
        le = log_eps[ei]
        l1 = log_1m[ei]
        mh = 0.0
        for q in range(q_count):
            for r in range(r_count):
                mx_p = -np.inf
                mx_c = -np.inf
                for s in range(s_count):
                    cp = down[p, q, r, s] + up[p, q, r, s] - edge_msg[ei, q, r, s]
                    if cp > mx_p:
                        mx_p = cp
                    vc = up[c, q, r, s] + log_prior[s]
                    if vc > mx_c:
                        mx_c = vc
                if np.isfinite(mx_p):
                    sp_sum = 0.0
                    for s in range(s_count):
                        cp = down[p, q, r, s] + up[p, q, r, s] - edge_msg[ei, q, r, s]
                        sp_sum += np.exp(cp - mx_p)
                    zp = mx_p + np.log(sp_sum)
                else:
                    zp = -np.inf
                if np.isfinite(mx_c):
                    sc_sum = 0.0
                    for s in range(s_count):
                        sc_sum += np.exp(up[c, q, r, s] + log_prior[s] - mx_c)
                    zc = mx_c + np.log(sc_sum)
                else:
                    zc = -np.inf

                for s in range(s_count):
                    cp = down[p, q, r, s] + up[p, q, r, s] - edge_msg[ei, q, r, s]
                    down[c, q, r, s] = _lae(l1 + cp, le + zp + log_prior[s])

                lr = le + zp + zc - ltree_qr[q, r]
                if lr > 0.0:
                    lr = 0.0
                if lr > -50.0:
                    mh += post_q[q, r] * np.exp(lr)
        m_hat[ei] = mh

    return seg_ltree, seg_l0, seg_sub_prob, m_hat, up, down, edge_msg


def postorder_arrays(edges, n_nodes):
    """Return bottom-up postorder edge arrays ``(e_parents, e_children, root)``."""
    children_set = {c for _, c in edges}
    roots = [u for u in range(n_nodes) if u not in children_set]
    if len(roots) != 1:
        raise ValueError(f"directed tree must have exactly one root, found {roots}")
    root = roots[0]
    children: dict[int, list[int]] = {}
    for p, c in edges:
        children.setdefault(int(p), []).append(int(c))
    e_p: list[int] = []
    e_c: list[int] = []

    def dfs(u: int):
        for v in children.get(u, ()):
            dfs(v)
            e_p.append(u)
            e_c.append(v)

    dfs(root)
    return np.asarray(e_p, dtype=np.int64), np.asarray(e_c, dtype=np.int64), int(root)


def make_star_tree(k: int):
    """Build a canonical star tree over ``k`` observed clones."""
    if k <= 1:
        return [], 1
    if k == 2:
        return [(0, 1)], 2
    return [(k, c) for c in range(k)], k + 1


def normalize_tree(edges, k: int, *, root: int = 0):
    """Canonicalize an unrooted tree on observed nodes ``0..k-1`` + Steiner ``>= k``.

    Prunes degree-0/1 unobserved nodes, contracts degree-2 unobserved nodes,
    relabels remaining Steiner nodes contiguously as ``k..N-1``, and orients
    edges outward from ``root`` (arbitrary by F81 reversibility).
    """
    if k <= 1:
        return [], 1
    adj: dict[int, set[int]] = {i: set() for i in range(k)}
    for u, v in edges:
        u, v = int(u), int(v)
        if u == v:
            continue
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)

    changed = True
    while changed:
        changed = False
        for u in list(adj):
            if u < k:
                continue
            deg = len(adj[u])
            if deg == 0:
                del adj[u]
                changed = True
            elif deg == 1:
                nb = next(iter(adj[u]))
                adj[nb].remove(u)
                del adj[u]
                changed = True
            elif deg == 2:
                a_n, b_n = tuple(adj[u])
                adj[a_n].remove(u)
                adj[b_n].remove(u)
                if a_n != b_n:
                    adj[a_n].add(b_n)
                    adj[b_n].add(a_n)
                del adj[u]
                changed = True

    internals = sorted(u for u in adj if u >= k)
    remap = {i: i for i in range(k)}
    for idx, u in enumerate(internals):
        remap[u] = k + idx
    n_nodes = k + len(internals)
    new_adj = {remap[u]: {remap[v] for v in nbs} for u, nbs in adj.items()}

    if root not in new_adj:
        root = 0
    directed: list[tuple[int, int]] = []
    visited = {root}
    stack = [root]
    while stack:
        u = stack.pop()
        for v in sorted(new_adj[u]):
            if v not in visited:
                visited.add(v)
                directed.append((u, v))
                stack.append(v)
    return directed, n_nodes


def _relabel_partition_and_tree(z, edges):
    """Drop empty clones, relabel ``0..K-1``, and normalize the tree."""
    uniq = sorted({int(v) for v in z})
    k_new = len(uniq)
    old_to_new = {old: new for new, old in enumerate(uniq)}
    z_new = np.array([old_to_new[int(v)] for v in z], dtype=np.int64)
    if k_new <= 1:
        return z_new, [], 1
    k_old = max(uniq) + 1
    dropped = [c for c in range(k_old) if c not in old_to_new]
    next_id = k_new
    node_map = dict(old_to_new)
    for c in dropped:
        node_map[c] = next_id
        next_id += 1
    for u, v in edges:
        for node in (int(u), int(v)):
            if node not in node_map:
                node_map[node] = next_id
                next_id += 1
    mapped_edges = [(node_map[int(u)], node_map[int(v)]) for u, v in edges]
    norm_edges, n_nodes = normalize_tree(mapped_edges, k_new)
    return z_new, norm_edges, n_nodes


def _attach_new_leaf(edges, k_old: int, target_node: int):
    """Attach new observed clone ``k_old`` directly to ``target_node``."""

    def shift(u: int) -> int:
        return u + 1 if u >= k_old else u

    new_edges = [(shift(u), shift(v)) for u, v in edges]
    new_edges.append((shift(target_node), k_old))
    return normalize_tree(new_edges, k_old + 1)


def _tree_partition_prior(z, concentration: float, size_weight: float) -> float:
    counts = np.bincount(z)
    counts = counts[counts > 0]
    return float(
        len(counts) * np.log(concentration) + size_weight * gammaln(counts).sum()
    )


def score_tree_vb(
    ll_grid: np.ndarray,
    mu_log_w: np.ndarray,
    log_prior: np.ndarray,
    z: np.ndarray,
    edges,
    n_nodes: int,
    *,
    alpha_prior: float = 0.50,
    beta_prior: float = 50.0,
    max_iter: int = 15,
    tol: float = 1e-4,
):
    """Score a fixed clone partition and tree via exact coordinate-ascent VB.

    Returns ``(elbo, eps, m_hat, seg_l0, seg_ltree, seg_sub_prob, bp)`` where
    ``bp = (e_p, e_c, root, up, down, edge_msg, log_eps, log_1m)`` and edge
    vectors ``eps``, ``m_hat`` are aligned with postorder ``(e_p, e_c)``.
    """
    q_count, _, r_count, s_count = ll_grid.shape
    k = int(z.max()) + 1
    pooled = np.zeros((q_count, r_count, k, s_count), dtype=np.float64)
    for c in range(k):
        pooled[:, :, c, :] = ll_grid[:, z == c, :, :].sum(axis=1)

    if k <= 1 or len(edges) == 0:
        tot = pooled.sum(axis=2)
        l0_qr = logsumexp(tot + log_prior[None, None, :], axis=-1)
        seg_l0 = logsumexp(l0_qr + mu_log_w[:, None], axis=0)
        zeros = np.zeros(r_count, dtype=np.float64)
        return (
            float(seg_l0.sum()),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            seg_l0,
            seg_l0.copy(),
            zeros,
            None,
        )

    e_p, e_c, root = postorder_arrays(edges, n_nodes)
    n_edges = len(e_p)
    alpha = np.full(n_edges, alpha_prior + 1.0, dtype=np.float64)
    beta = np.full(n_edges, beta_prior + max(r_count - 1, 0), dtype=np.float64)
    base_betaln = float(betaln(alpha_prior, beta_prior))
    prev = -np.inf
    elbo = -np.inf
    seg_l0 = np.zeros(r_count, dtype=np.float64)
    seg_ltree = np.zeros(r_count, dtype=np.float64)
    seg_sub_prob = np.zeros(r_count, dtype=np.float64)
    m_hat = np.zeros(n_edges, dtype=np.float64)
    bp = None

    for _ in range(max_iter):
        psi_sum = digamma(alpha + beta)
        log_eps = digamma(alpha) - psi_sum
        log_1m = digamma(beta) - psi_sum
        seg_ltree, seg_l0, seg_sub_prob, m_hat, up, down, edge_msg = _f81_bp_step(
            pooled, mu_log_w, log_prior, e_p, e_c, n_nodes, root, log_eps, log_1m
        )
        kl = np.sum(
            (betaln(alpha_prior + m_hat, beta_prior + r_count - m_hat) - base_betaln)
            - m_hat * log_eps
            - (r_count - m_hat) * log_1m
        )
        elbo = float(seg_ltree.sum() + kl)
        alpha = alpha_prior + m_hat
        beta = beta_prior + (r_count - m_hat)
        bp = (e_p, e_c, root, up, down, edge_msg, log_eps, log_1m)
        if abs(elbo - prev) < tol:
            break
        prev = elbo

    eps = alpha / (alpha + beta)
    # Recompute exact per-segment posterior subclonal probability at posterior mean eps
    seg_ltree_e, seg_l0_e, seg_sub_prob_e, _, _, _, _ = _f81_bp_step(
        pooled,
        mu_log_w,
        log_prior,
        e_p,
        e_c,
        n_nodes,
        root,
        np.log(np.clip(eps, 1e-12, 1.0 - 1e-12)),
        np.log(np.clip(1.0 - eps, 1e-12, 1.0 - 1e-12)),
    )
    return elbo, eps, m_hat, seg_l0_e, seg_ltree_e, seg_sub_prob_e, bp


@njit(cache=True, nogil=True)
def _f81_bp_iter_r(
    pooled_r,  # (Q, K, S)
    mu_log_w,
    log_prior,
    e_p,
    e_c,
    n_edges,
    n_nodes,
    root,
    log_eps,
    log_1m,
    up,
    down,
    edge_msg,
    zv_arr,
    cp_arr,
    ltree_q,
    m_q,
    m_local,
    delta_old_c,
    delta_tgt_c,
    ll_b_r,  # (Q, S)
):
    """Fused L1-cache upward+downward F81 BP pass for one segment r across all q."""
    q_count, k_count, s_count = pooled_r.shape
    mx_q = -np.inf
    for q in range(q_count):
        for u in range(n_nodes):
            if u < k_count:
                if u == delta_old_c:
                    for s in range(s_count):
                        up[u, s] = pooled_r[q, u, s] - ll_b_r[q, s]
                elif u == delta_tgt_c:
                    for s in range(s_count):
                        up[u, s] = pooled_r[q, u, s] + ll_b_r[q, s]
                else:
                    for s in range(s_count):
                        up[u, s] = pooled_r[q, u, s]
            else:
                for s in range(s_count):
                    up[u, s] = 0.0

        # Upward pass
        for ei in range(n_edges):
            p = e_p[ei]
            c = e_c[ei]
            le = log_eps[ei]
            l1 = log_1m[ei]
            mx = -np.inf
            for s in range(s_count):
                v = up[c, s] + log_prior[s]
                if v > mx:
                    mx = v
            if np.isfinite(mx):
                ss = 0.0
                for s in range(s_count):
                    d = up[c, s] + log_prior[s] - mx
                    if d == 0.0:
                        ss += 1.0
                    elif d > -45.0:
                        ss += math.exp(d)
                zv = mx + math.log(ss)
            else:
                zv = -np.inf
            zv_arr[ei] = zv
            le_zv = le + zv
            for s in range(s_count):
                msg = _lae(l1 + up[c, s], le_zv)
                edge_msg[ei, s] = msg
                up[p, s] += msg

        # Root marginal
        mx = -np.inf
        for s in range(s_count):
            v = up[root, s] + log_prior[s]
            if v > mx:
                mx = v
        if np.isfinite(mx):
            ss = 0.0
            for s in range(s_count):
                d = up[root, s] + log_prior[s] - mx
                if d == 0.0:
                    ss += 1.0
                elif d > -45.0:
                    ss += math.exp(d)
            lt = mx + math.log(ss)
        else:
            lt = -np.inf
        ltree_q[q] = lt
        vq = lt + mu_log_w[q]
        if vq > mx_q:
            mx_q = vq

        # Downward pass reusing zv_arr[ei]
        for s in range(s_count):
            down[root, s] = log_prior[s]
        for ei in range(n_edges - 1, -1, -1):
            p = e_p[ei]
            c = e_c[ei]
            le = log_eps[ei]
            l1 = log_1m[ei]
            mx_p = -np.inf
            for s in range(s_count):
                cp = down[p, s] + up[p, s] - edge_msg[ei, s]
                cp_arr[s] = cp
                if cp > mx_p:
                    mx_p = cp
            if np.isfinite(mx_p):
                sp_s = 0.0
                for s in range(s_count):
                    d = cp_arr[s] - mx_p
                    if d == 0.0:
                        sp_s += 1.0
                    elif d > -45.0:
                        sp_s += math.exp(d)
                zp = mx_p + math.log(sp_s)
            else:
                zp = -np.inf
            zc = zv_arr[ei]
            le_zp = le + zp
            for s in range(s_count):
                down[c, s] = _lae(l1 + cp_arr[s], le_zp + log_prior[s])
            lr = le_zp + zc - lt
            if lr > 0.0:
                lr = 0.0
            m_q[q, ei] = math.exp(lr) if lr > -50.0 else 0.0

    sq = 0.0
    for q in range(q_count):
        sq += math.exp(ltree_q[q] + mu_log_w[q] - mx_q)
    sl = mx_q + math.log(sq)
    for ei in range(n_edges):
        m_local[ei] = 0.0
    for q in range(q_count):
        pq = math.exp(ltree_q[q] + mu_log_w[q] - sl)
        for ei in range(n_edges):
            m_local[ei] += pq * m_q[q, ei]
    return sl


@njit(cache=True, nogil=True)
def _f81_vb_elbo_serial(
    pooled_rqks,  # (R, Q, K, S)
    mu_log_w,
    log_prior,
    e_p,
    e_c,
    n_edges,
    n_nodes,
    root,
    alpha_prior,
    beta_prior,
    max_iter,
    tol,
    delta_old_c,
    delta_tgt_c,
    ll_b_rqs,  # (R, Q, S)
):
    """Exact coordinate-ascent F81 VB ELBO in L1-cache (serial over segments)."""
    r_count, q_count, k_count, s_count = pooled_rqks.shape
    if k_count <= 1 or n_edges == 0:
        total = 0.0
        tot = np.empty(s_count)
        l0_q = np.empty(q_count)
        for r in range(r_count):
            mx_q = -np.inf
            for q in range(q_count):
                for s in range(s_count):
                    tot[s] = log_prior[s]
                for c in range(k_count):
                    if c == delta_old_c:
                        for s in range(s_count):
                            tot[s] += pooled_rqks[r, q, c, s] - ll_b_rqs[r, q, s]
                    elif c == delta_tgt_c:
                        for s in range(s_count):
                            tot[s] += pooled_rqks[r, q, c, s] + ll_b_rqs[r, q, s]
                    else:
                        for s in range(s_count):
                            tot[s] += pooled_rqks[r, q, c, s]
                mx = -np.inf
                for s in range(s_count):
                    if tot[s] > mx:
                        mx = tot[s]
                if np.isfinite(mx):
                    ss = 0.0
                    for s in range(s_count):
                        ss += math.exp(tot[s] - mx)
                    val = mx + math.log(ss)
                else:
                    val = -np.inf
                l0_q[q] = val + mu_log_w[q]
                if l0_q[q] > mx_q:
                    mx_q = l0_q[q]
            sq = 0.0
            for q in range(q_count):
                sq += math.exp(l0_q[q] - mx_q)
            total += mx_q + math.log(sq)
        return total

    alpha = np.full(n_edges, alpha_prior + 1.0)
    beta = np.full(n_edges, beta_prior + max(r_count - 1, 0))
    base_betaln = (
        math.lgamma(alpha_prior)
        + math.lgamma(beta_prior)
        - math.lgamma(alpha_prior + beta_prior)
    )
    log_eps = np.empty(n_edges)
    log_1m = np.empty(n_edges)
    m_hat = np.empty(n_edges)
    m_local = np.empty(n_edges)
    up = np.empty((n_nodes, s_count))
    down = np.empty((n_nodes, s_count))
    edge_msg = np.empty((n_edges, s_count))
    zv_arr = np.empty(n_edges)
    cp_arr = np.empty(s_count)
    ltree_q = np.empty(q_count)
    m_q = np.empty((q_count, n_edges))

    prev = -np.inf
    elbo = -np.inf
    for _ in range(max_iter):
        for ei in range(n_edges):
            ps = _digamma_scalar(alpha[ei] + beta[ei])
            log_eps[ei] = _digamma_scalar(alpha[ei]) - ps
            log_1m[ei] = _digamma_scalar(beta[ei]) - ps
            m_hat[ei] = 0.0

        seg_sum = 0.0
        for r in range(r_count):
            seg_sum += _f81_bp_iter_r(
                pooled_rqks[r],
                mu_log_w,
                log_prior,
                e_p,
                e_c,
                n_edges,
                n_nodes,
                root,
                log_eps,
                log_1m,
                up,
                down,
                edge_msg,
                zv_arr,
                cp_arr,
                ltree_q,
                m_q,
                m_local,
                delta_old_c,
                delta_tgt_c,
                ll_b_rqs[r],
            )
            for ei in range(n_edges):
                m_hat[ei] += m_local[ei]

        kl = 0.0
        for ei in range(n_edges):
            mh = m_hat[ei]
            a_new = alpha_prior + mh
            b_new = beta_prior + (r_count - mh)
            bl = math.lgamma(a_new) + math.lgamma(b_new) - math.lgamma(a_new + b_new)
            kl += (bl - base_betaln) - mh * log_eps[ei] - (r_count - mh) * log_1m[ei]
            alpha[ei] = a_new
            beta[ei] = b_new
        elbo = seg_sum + kl
        if abs(elbo - prev) < tol:
            break
        prev = elbo
    return elbo


@njit(cache=True, nogil=True, parallel=True)
def _f81_vb_elbo_par(
    pooled_rqks,
    mu_log_w,
    log_prior,
    e_p,
    e_c,
    n_edges,
    n_nodes,
    root,
    alpha_prior,
    beta_prior,
    max_iter,
    tol,
):
    """Exact coordinate-ascent F81 VB ELBO parallelised across segments r."""
    r_count, q_count, k_count, s_count = pooled_rqks.shape
    dummy = np.empty((r_count, q_count, s_count))
    if k_count <= 1 or n_edges == 0 or r_count < 16:
        return _f81_vb_elbo_serial(
            pooled_rqks,
            mu_log_w,
            log_prior,
            e_p,
            e_c,
            n_edges,
            n_nodes,
            root,
            alpha_prior,
            beta_prior,
            max_iter,
            tol,
            -1,
            -1,
            dummy,
        )

    alpha = np.full(n_edges, alpha_prior + 1.0)
    beta = np.full(n_edges, beta_prior + max(r_count - 1, 0))
    base_betaln = (
        math.lgamma(alpha_prior)
        + math.lgamma(beta_prior)
        - math.lgamma(alpha_prior + beta_prior)
    )
    log_eps = np.empty(n_edges)
    log_1m = np.empty(n_edges)
    seg_ltree = np.empty(r_count)
    m_hat_r = np.empty((r_count, n_edges))
    prev = -np.inf
    elbo = -np.inf

    for _ in range(max_iter):
        for ei in range(n_edges):
            ps = _digamma_scalar(alpha[ei] + beta[ei])
            log_eps[ei] = _digamma_scalar(alpha[ei]) - ps
            log_1m[ei] = _digamma_scalar(beta[ei]) - ps

        for r in prange(r_count):
            up = np.empty((n_nodes, s_count))
            down = np.empty((n_nodes, s_count))
            edge_msg = np.empty((n_edges, s_count))
            zv_arr = np.empty(n_edges)
            cp_arr = np.empty(s_count)
            ltree_q = np.empty(q_count)
            m_q = np.empty((q_count, n_edges))
            m_local = np.empty(n_edges)
            seg_ltree[r] = _f81_bp_iter_r(
                pooled_rqks[r],
                mu_log_w,
                log_prior,
                e_p,
                e_c,
                n_edges,
                n_nodes,
                root,
                log_eps,
                log_1m,
                up,
                down,
                edge_msg,
                zv_arr,
                cp_arr,
                ltree_q,
                m_q,
                m_local,
                -1,
                -1,
                dummy[r],
            )
            for ei in range(n_edges):
                m_hat_r[r, ei] = m_local[ei]

        kl = 0.0
        for ei in range(n_edges):
            mh = 0.0
            for r in range(r_count):
                mh += m_hat_r[r, ei]
            a_new = alpha_prior + mh
            b_new = beta_prior + (r_count - mh)
            bl = math.lgamma(a_new) + math.lgamma(b_new) - math.lgamma(a_new + b_new)
            kl += (bl - base_betaln) - mh * log_eps[ei] - (r_count - mh) * log_1m[ei]
            alpha[ei] = a_new
            beta[ei] = b_new
        elbo = float(seg_ltree.sum() + kl)
        if abs(elbo - prev) < tol:
            break
        prev = elbo
    return elbo


@njit(cache=True, nogil=True, parallel=True)
def _score_barcode_moves_tree_par(
    pooled_rqks,
    ll_b_rqs,
    old_c,
    mu_log_w,
    log_prior,
    e_p,
    e_c,
    n_edges,
    n_nodes,
    root,
    alpha_prior,
    beta_prior,
    max_iter,
    tol,
):
    """Score all K-1 same-topology barcode moves in parallel with zero pool copy."""
    k_count = pooled_rqks.shape[2]
    elbos = np.full(k_count, -np.inf)
    for tgt in prange(k_count):
        if tgt != old_c:
            elbos[tgt] = _f81_vb_elbo_serial(
                pooled_rqks,
                mu_log_w,
                log_prior,
                e_p,
                e_c,
                n_edges,
                n_nodes,
                root,
                alpha_prior,
                beta_prior,
                max_iter,
                tol,
                old_c,
                tgt,
                ll_b_rqs,
            )
    return elbos


@njit(cache=True, nogil=True, parallel=True)
def _score_topologies_batch_par(
    pooled_rqks,
    mu_log_w,
    log_prior,
    e_p_batch,
    e_c_batch,
    n_edges_batch,
    n_nodes_batch,
    root_batch,
    alpha_prior,
    beta_prior,
    max_iter,
    tol,
):
    """Score a batch of M candidate topologies on a fixed pooled tensor in parallel."""
    m_count = len(n_edges_batch)
    r_count, q_count, _, s_count = pooled_rqks.shape
    dummy = np.empty((r_count, q_count, s_count))
    out = np.empty(m_count)
    for m in prange(m_count):
        ne = n_edges_batch[m]
        out[m] = _f81_vb_elbo_serial(
            pooled_rqks,
            mu_log_w,
            log_prior,
            e_p_batch[m, :ne],
            e_c_batch[m, :ne],
            ne,
            n_nodes_batch[m],
            root_batch[m],
            alpha_prior,
            beta_prior,
            max_iter,
            tol,
            -1,
            -1,
            dummy,
        )
    return out


@njit(cache=True, nogil=True, parallel=True)
def _score_clade_placements_par(
    pooled_rqks,  # (R, Q, K, S)
    ll_brqs,  # (B, R, Q, S)
    z,  # (B,)
    counts,  # (K,)
    mu_log_w,
    log_prior,
    e_p,
    e_c,
    n_nodes,
    root,
    log_eps,
    log_1m,
):
    """Parallel leave-one-out F81 predictive scores across all B barcodes."""
    b_count, r_count, q_count, s_count = ll_brqs.shape
    k_count = pooled_rqks.shape[2]
    n_edges = len(e_p)
    scores_bk = np.zeros((b_count, k_count))

    for bi in prange(b_count):
        c_own = z[bi]
        is_singleton = counts[c_own] == 1
        up = np.empty((n_nodes, s_count))
        down = np.empty((n_nodes, s_count))
        edge_msg = np.empty((n_edges, s_count))
        zv_arr = np.empty(n_edges)
        cp_arr = np.empty(s_count)
        ltree_q = np.empty(q_count)
        log_post_q = np.empty(q_count)
        pred_qc = np.empty((q_count, k_count))
        post_s = np.empty(s_count)
        local_scores = np.zeros(k_count)

        for r in range(r_count):
            mx_q = -np.inf
            for q in range(q_count):
                for u in range(n_nodes):
                    if u < k_count:
                        if u == c_own:
                            if is_singleton:
                                for s in range(s_count):
                                    up[u, s] = 0.0
                            else:
                                for s in range(s_count):
                                    up[u, s] = (
                                        pooled_rqks[r, q, u, s] - ll_brqs[bi, r, q, s]
                                    )
                        else:
                            for s in range(s_count):
                                up[u, s] = pooled_rqks[r, q, u, s]
                    else:
                        for s in range(s_count):
                            up[u, s] = 0.0

                for ei in range(n_edges):
                    p = e_p[ei]
                    c = e_c[ei]
                    le = log_eps[ei]
                    l1 = log_1m[ei]
                    mx = -np.inf
                    for s in range(s_count):
                        v = up[c, s] + log_prior[s]
                        if v > mx:
                            mx = v
                    if np.isfinite(mx):
                        ss = 0.0
                        for s in range(s_count):
                            ss += math.exp(up[c, s] + log_prior[s] - mx)
                        zv = mx + math.log(ss)
                    else:
                        zv = -np.inf
                    zv_arr[ei] = zv
                    le_zv = le + zv
                    for s in range(s_count):
                        msg = _lae(l1 + up[c, s], le_zv)
                        edge_msg[ei, s] = msg
                        up[p, s] += msg

                mx = -np.inf
                for s in range(s_count):
                    v = up[root, s] + log_prior[s]
                    if v > mx:
                        mx = v
                if np.isfinite(mx):
                    ss = 0.0
                    for s in range(s_count):
                        ss += math.exp(up[root, s] + log_prior[s] - mx)
                    lt = mx + math.log(ss)
                else:
                    lt = -np.inf
                ltree_q[q] = lt
                vq = lt + mu_log_w[q]
                if vq > mx_q:
                    mx_q = vq

                for s in range(s_count):
                    down[root, s] = log_prior[s]
                for ei in range(n_edges - 1, -1, -1):
                    p = e_p[ei]
                    c = e_c[ei]
                    le = log_eps[ei]
                    l1 = log_1m[ei]
                    mx_p = -np.inf
                    for s in range(s_count):
                        cp = down[p, s] + up[p, s] - edge_msg[ei, s]
                        cp_arr[s] = cp
                        if cp > mx_p:
                            mx_p = cp
                    if np.isfinite(mx_p):
                        sp_s = 0.0
                        for s in range(s_count):
                            sp_s += math.exp(cp_arr[s] - mx_p)
                        zp = mx_p + math.log(sp_s)
                    else:
                        zp = -np.inf
                    le_zp = le + zp
                    for s in range(s_count):
                        down[c, s] = _lae(l1 + cp_arr[s], le_zp + log_prior[s])

                for c in range(k_count):
                    mx_ps = -np.inf
                    for s in range(s_count):
                        v = up[c, s] + down[c, s]
                        post_s[s] = v
                        if v > mx_ps:
                            mx_ps = v
                    if np.isfinite(mx_ps):
                        sps = 0.0
                        for s in range(s_count):
                            sps += math.exp(post_s[s] - mx_ps)
                        lse_ps = mx_ps + math.log(sps)
                    else:
                        lse_ps = -np.inf
                    mx_pr = -np.inf
                    for s in range(s_count):
                        v = (post_s[s] - lse_ps) + ll_brqs[bi, r, q, s]
                        if v > mx_pr:
                            mx_pr = v
                    if np.isfinite(mx_pr):
                        spr = 0.0
                        for s in range(s_count):
                            spr += math.exp(
                                (post_s[s] - lse_ps) + ll_brqs[bi, r, q, s] - mx_pr
                            )
                        pred_qc[q, c] = mx_pr + math.log(spr)
                    else:
                        pred_qc[q, c] = -np.inf

            if np.isfinite(mx_q):
                sq = 0.0
                for q in range(q_count):
                    sq += math.exp(ltree_q[q] + mu_log_w[q] - mx_q)
                sl = mx_q + math.log(sq)
            else:
                sl = -np.inf
            for q in range(q_count):
                log_post_q[q] = (ltree_q[q] + mu_log_w[q]) - sl
            for c in range(k_count):
                mx_c = -np.inf
                for q in range(q_count):
                    v = log_post_q[q] + pred_qc[q, c]
                    if v > mx_c:
                        mx_c = v
                if np.isfinite(mx_c):
                    sc = 0.0
                    for q in range(q_count):
                        sc += math.exp(log_post_q[q] + pred_qc[q, c] - mx_c)
                    local_scores[c] += mx_c + math.log(sc)
                else:
                    local_scores[c] += -np.inf

        for c in range(k_count):
            scores_bk[bi, c] = local_scores[c]
    return scores_bk


def _pack_topologies(cand_list):
    """Pack a list of (edges, n_nodes) into padded postorder arrays for batch scoring."""
    m = len(cand_list)
    ep_list = []
    ec_list = []
    ne_arr = np.empty(m, dtype=np.int64)
    nn_arr = np.empty(m, dtype=np.int64)
    root_arr = np.empty(m, dtype=np.int64)
    max_e = 1
    for i, (ce, cn) in enumerate(cand_list):
        e_p, e_c, root = postorder_arrays(ce, cn)
        ep_list.append(e_p)
        ec_list.append(e_c)
        ne = len(e_p)
        ne_arr[i] = ne
        nn_arr[i] = cn
        root_arr[i] = root
        if ne > max_e:
            max_e = ne
    ep_batch = np.zeros((m, max_e), dtype=np.int64)
    ec_batch = np.zeros((m, max_e), dtype=np.int64)
    for i in range(m):
        ne = int(ne_arr[i])
        if ne:
            ep_batch[i, :ne] = ep_list[i]
            ec_batch[i, :ne] = ec_list[i]
    return ep_batch, ec_batch, ne_arr, nn_arr, root_arr


def _build_pooled_rqks(ll_brqs: np.ndarray, z: np.ndarray, k: int) -> np.ndarray:
    _, r_count, q_count, s_count = ll_brqs.shape
    pooled = np.zeros((r_count, q_count, k, s_count), dtype=np.float64)
    for c in range(k):
        pooled[:, :, c, :] = ll_brqs[z == c].sum(axis=0)
    return pooled


def optimize_topology(
    ll_grid: np.ndarray,
    mu_log_w: np.ndarray,
    log_prior: np.ndarray,
    z: np.ndarray,
    edges,
    n_nodes: int,
    *,
    alpha_prior: float = 0.50,
    beta_prior: float = 50.0,
    pooled_rqks: np.ndarray | None = None,
    threads: int = 1,
):
    """Optimize unrooted F81 topology for a fixed partition via Steiner collapse + SPR."""
    k = int(z.max()) + 1
    if k <= 2:
        edges, n_nodes = normalize_tree(edges, k)
        res = score_tree_vb(
            ll_grid,
            mu_log_w,
            log_prior,
            z,
            edges,
            n_nodes,
            alpha_prior=alpha_prior,
            beta_prior=beta_prior,
        )
        return (edges, n_nodes, *res)

    if pooled_rqks is None:
        ll_brqs = np.ascontiguousarray(ll_grid.transpose(1, 2, 0, 3))
        pooled_rqks = _build_pooled_rqks(ll_brqs, z, k)

    best_edges, best_n = normalize_tree(edges, k)
    with _numba_threads(threads):
        e_p0, e_c0, root0 = postorder_arrays(best_edges, best_n)
        best_elbo = float(
            _f81_vb_elbo_par(
                pooled_rqks,
                mu_log_w,
                log_prior,
                e_p0,
                e_c0,
                len(e_p0),
                best_n,
                root0,
                alpha_prior,
                beta_prior,
                15,
                1e-4,
            )
        )

        for _ in range(6):
            improved = False
            adj: dict[int, set[int]] = {i: set() for i in range(best_n)}
            for u, v in best_edges:
                adj[u].add(v)
                adj[v].add(u)
            best_sorted = sorted(best_edges)

            # 1. Try collapsing each Steiner node into each observed-clone neighbor
            steiner_cands = []
            for h in range(k, best_n):
                for nb in sorted(adj[h]):
                    if nb >= k:
                        continue
                    cand_edges = []
                    for u, v in best_edges:
                        u2 = nb if u == h else u
                        v2 = nb if v == h else v
                        if u2 != v2:
                            cand_edges.append((u2, v2))
                    ce, cn = normalize_tree(cand_edges, k)
                    if sorted(ce) != best_sorted:
                        steiner_cands.append((ce, cn))
            if steiner_cands:
                ep_b, ec_b, ne_b, nn_b, r_b = _pack_topologies(steiner_cands)
                elbos = _score_topologies_batch_par(
                    pooled_rqks,
                    mu_log_w,
                    log_prior,
                    ep_b,
                    ec_b,
                    ne_b,
                    nn_b,
                    r_b,
                    alpha_prior,
                    beta_prior,
                    15,
                    1e-4,
                )
                for (ce, cn), elbo_c in zip(steiner_cands, elbos):
                    if float(elbo_c) > best_elbo + 1e-4:
                        best_edges, best_n, best_elbo = ce, cn, float(elbo_c)
                        improved = True
                        break
            if improved:
                continue

            # 2. Subtree prune-and-regraft (SPR) onto every node or edge midpoint
            for cut_idx in range(len(best_edges)):
                u_cut, v_cut = best_edges[cut_idx]
                rem = [e for i, e in enumerate(best_edges) if i != cut_idx]
                rem_adj: dict[int, set[int]] = {i: set() for i in range(best_n)}
                for x, y in rem:
                    rem_adj[x].add(y)
                    rem_adj[y].add(x)

                comp_u = {u_cut}
                stack = [u_cut]
                while stack:
                    cur = stack.pop()
                    for nxt in rem_adj[cur]:
                        if nxt not in comp_u:
                            comp_u.add(nxt)
                            stack.append(nxt)

                spr_cands = []
                for tgt in sorted(comp_u):
                    if tgt == u_cut:
                        continue
                    ce, cn = normalize_tree([*rem, (tgt, v_cut)], k)
                    if sorted(ce) != best_sorted:
                        spr_cands.append((ce, cn))

                comp_u_edges = [(x, y) for x, y in rem if x in comp_u and y in comp_u]
                for x, y in comp_u_edges:
                    hub = best_n
                    ce_raw = [e for e in rem if e != (x, y)] + [
                        (x, hub),
                        (hub, y),
                        (hub, v_cut),
                    ]
                    ce, cn = normalize_tree(ce_raw, k)
                    if sorted(ce) != best_sorted:
                        spr_cands.append((ce, cn))

                if spr_cands:
                    ep_b, ec_b, ne_b, nn_b, r_b = _pack_topologies(spr_cands)
                    elbos = _score_topologies_batch_par(
                        pooled_rqks,
                        mu_log_w,
                        log_prior,
                        ep_b,
                        ec_b,
                        ne_b,
                        nn_b,
                        r_b,
                        alpha_prior,
                        beta_prior,
                        15,
                        1e-4,
                    )
                    for (ce, cn), elbo_c in zip(spr_cands, elbos):
                        if float(elbo_c) > best_elbo + 1e-4:
                            best_edges, best_n, best_elbo = ce, cn, float(elbo_c)
                            improved = True
                            break
                if improved:
                    break
            if not improved:
                break

    best_res = score_tree_vb(
        ll_grid,
        mu_log_w,
        log_prior,
        z,
        best_edges,
        best_n,
        alpha_prior=alpha_prior,
        beta_prior=beta_prior,
    )
    return (best_edges, best_n, *best_res)


def _reorder_partition_and_tree(z, edges, n_nodes):
    """Order observed clone labels by descending member count (deterministic tie-break)."""
    k = int(z.max()) + 1
    counts = np.bincount(z, minlength=k)
    first_pos = [int(np.flatnonzero(z == g)[0]) for g in range(k)]
    order = sorted(range(k), key=lambda g: (-int(counts[g]), first_pos[g]))
    remap = {old: new for new, old in enumerate(order)}
    z_final = np.array([remap[int(g)] for g in z], dtype=np.int64)
    if k <= 1:
        return z_final, [], 1
    node_map = dict(remap)
    for u in range(k, n_nodes):
        node_map[u] = u
    mapped_edges = [(node_map[int(u)], node_map[int(v)]) for u, v in edges]
    norm_edges, norm_n = normalize_tree(mapped_edges, k)
    return z_final, norm_edges, norm_n


def fit_f81_clone_tree(
    ll_grid: np.ndarray,
    mu_log_w: np.ndarray,
    prior: np.ndarray,
    options,
    *,
    init_z: np.ndarray | None = None,
):
    """Jointly optimize clone partition ``z`` and unrooted F81 clone tree ``T``."""
    lp = np.log(prior)
    b_count = ll_grid.shape[1]
    a = float(options.edge_prior_alpha)
    b = float(options.edge_prior_beta)
    conc = float(options.concentration)
    log_conc = math.log(conc)
    size_w = float(options.size_prior_weight)
    threads = int(getattr(options, "threads", 1))
    ll_brqs = np.ascontiguousarray(ll_grid.transpose(1, 2, 0, 3))

    def score_pool(pooled_cur, z_cur, edges_cur, n_cur):
        k_cur = pooled_cur.shape[2]
        if k_cur <= 1 or len(edges_cur) == 0:
            e_p = np.empty(0, dtype=np.int64)
            e_c = np.empty(0, dtype=np.int64)
            root = 0
        else:
            e_p, e_c, root = postorder_arrays(edges_cur, n_cur)
        elbo = float(
            _f81_vb_elbo_par(
                pooled_cur,
                mu_log_w,
                lp,
                e_p,
                e_c,
                len(e_p),
                n_cur,
                root,
                a,
                b,
                15,
                1e-4,
            )
        )
        return elbo + _tree_partition_prior(z_cur, conc, size_w)

    starts = [np.zeros(b_count, dtype=np.int64)]
    if init_z is not None and int(np.max(init_z)) > 0:
        starts.append(np.asarray(init_z, dtype=np.int64).copy())

    r_idx = np.arange(ll_grid.shape[2])
    best_overall = None

    with _numba_threads(threads):
        for z0 in starts:
            z = z0.copy()
            k = int(z.max()) + 1
            pooled = _build_pooled_rqks(ll_brqs, z, k)
            counts = np.bincount(z, minlength=k).astype(np.int64)
            edges, n_nodes = make_star_tree(k)
            opt = optimize_topology(
                ll_grid,
                mu_log_w,
                lp,
                z,
                edges,
                n_nodes,
                alpha_prior=a,
                beta_prior=b,
                pooled_rqks=pooled,
                threads=threads,
            )
            edges, n_nodes, *res = opt
            cur_score = float(res[0]) + _tree_partition_prior(z, conc, size_w)

            for _ in range(8):
                changed = False
                k = int(z.max()) + 1
                base_prior = float(
                    k * log_conc + size_w * sum(math.lgamma(int(c)) for c in counts)
                )
                if k > 1 and len(edges) > 0:
                    e_p_cur, e_c_cur, root_cur = postorder_arrays(edges, n_nodes)
                else:
                    e_p_cur = np.empty(0, dtype=np.int64)
                    e_c_cur = np.empty(0, dtype=np.int64)
                    root_cur = 0

                # 1. Single-barcode moves (reassign or bud directly off own clone)
                for bi in range(b_count):
                    old_c = int(z[bi])
                    old_size = int(counts[old_c])
                    ll_b = ll_brqs[bi]
                    best_move = None
                    lg_old = math.lgamma(old_size)
                    lg_old_m1 = math.lgamma(old_size - 1) if old_size > 1 else 0.0

                    if old_size >= 2:
                        if k >= 2:
                            elbos = _score_barcode_moves_tree_par(
                                pooled,
                                ll_b,
                                old_c,
                                mu_log_w,
                                lp,
                                e_p_cur,
                                e_c_cur,
                                len(e_p_cur),
                                n_nodes,
                                root_cur,
                                a,
                                b,
                                15,
                                1e-4,
                            )
                            for tgt in range(k):
                                if tgt == old_c:
                                    continue
                                cnt_t = int(counts[tgt])
                                prior_t = base_prior + size_w * (
                                    (lg_old_m1 - lg_old)
                                    + (math.lgamma(cnt_t + 1) - math.lgamma(cnt_t))
                                )
                                sc = float(elbos[tgt]) + prior_t
                                if sc > cur_score + 1e-4 and (
                                    best_move is None or sc > best_move[0]
                                ):
                                    best_move = (sc, "reassign", tgt, edges, n_nodes)
                        # Budding directly off own clone
                        et_bud, nt_bud = _attach_new_leaf(edges, k, old_c)
                        p_bud = np.concatenate([pooled, ll_b[:, :, None, :]], axis=2)
                        p_bud[:, :, old_c, :] -= ll_b
                        e_pb, e_cb, root_b = postorder_arrays(et_bud, nt_bud)
                        elbo_b = float(
                            _f81_vb_elbo_par(
                                p_bud,
                                mu_log_w,
                                lp,
                                e_pb,
                                e_cb,
                                len(e_pb),
                                nt_bud,
                                root_b,
                                a,
                                b,
                                15,
                                1e-4,
                            )
                        )
                        prior_b = base_prior + log_conc + size_w * (lg_old_m1 - lg_old)
                        sc_b = elbo_b + prior_b
                        if sc_b > cur_score + 1e-4 and (
                            best_move is None or sc_b > best_move[0]
                        ):
                            best_move = (sc_b, "bud", k, et_bud, nt_bud)
                    else:
                        # Singleton old_c disappears when reassigned to tgt
                        for tgt in range(k):
                            if tgt == old_c:
                                continue
                            zt = z.copy()
                            zt[bi] = tgt
                            zt, et, nt = _relabel_partition_and_tree(zt, edges)
                            p_t = np.delete(pooled, old_c, axis=2)
                            tgt_new = tgt if tgt < old_c else tgt - 1
                            p_t[:, :, tgt_new, :] += ll_b
                            sc = score_pool(p_t, zt, et, nt)
                            if sc > cur_score + 1e-4 and (
                                best_move is None or sc > best_move[0]
                            ):
                                best_move = (sc, "drop", tgt, et, nt)

                    if best_move is not None:
                        cur_score, kind, tgt, edges, n_nodes = best_move
                        if kind == "reassign":
                            pooled[:, :, old_c, :] -= ll_b
                            pooled[:, :, tgt, :] += ll_b
                            counts[old_c] -= 1
                            counts[tgt] += 1
                            z[bi] = tgt
                        elif kind == "bud":
                            pooled[:, :, old_c, :] -= ll_b
                            pooled = np.concatenate(
                                [pooled, ll_b[:, :, None, :]], axis=2
                            )
                            counts[old_c] -= 1
                            counts = np.append(counts, np.int64(1))
                            z[bi] = k
                            k += 1
                            e_p_cur, e_c_cur, root_cur = postorder_arrays(
                                edges, n_nodes
                            )
                        else:
                            pooled = np.delete(pooled, old_c, axis=2)
                            tgt_new = tgt if tgt < old_c else tgt - 1
                            pooled[:, :, tgt_new, :] += ll_b
                            z[bi] = tgt
                            z[z > old_c] -= 1
                            counts = np.delete(counts, old_c)
                            counts[tgt_new] += 1
                            k -= 1
                            if k > 1 and len(edges) > 0:
                                e_p_cur, e_c_cur, root_cur = postorder_arrays(
                                    edges, n_nodes
                                )
                            else:
                                e_p_cur = np.empty(0, dtype=np.int64)
                                e_c_cur = np.empty(0, dtype=np.int64)
                                root_cur = 0
                        base_prior = float(
                            k * log_conc
                            + size_w * sum(math.lgamma(int(c)) for c in counts)
                        )
                        changed = True

                # 2. 2-way clone splits seeded by exact shared-mu_ref split Bayes factor
                k = int(z.max()) + 1
                for c in range(k):
                    members = np.flatnonzero(z == c)
                    if len(members) < 4:
                        continue
                    sub_all = ll_grid[:, members, :, :]
                    indep_qr = mu_log_w[:, None] + logsumexp(
                        sub_all + lp[None, None, None, :], axis=-1
                    ).sum(axis=1)
                    clonal_qr = mu_log_w[:, None] + logsumexp(
                        sub_all.sum(axis=1) + lp[None, None, :], axis=-1
                    )
                    bf_r = logsumexp(indep_qr, axis=0) - logsumexp(clonal_qr, axis=0)
                    q_sub = np.argmax(indep_qr, axis=0)
                    sub = ll_grid[q_sub, :, r_idx, :].transpose(1, 0, 2)[members]
                    sub_post = np.exp(
                        sub
                        + lp[None, None, :]
                        - logsumexp(sub + lp[None, None, :], axis=-1, keepdims=True)
                    )
                    top_r = np.argsort(bf_r)[::-1][:10]
                    best_split = None
                    et_sp, nt_sp = _attach_new_leaf(edges, k, c)
                    for r_seed in top_r:
                        if bf_r[r_seed] <= 0.0:
                            continue
                        p_r = sub_post[:, r_seed, :]
                        s0 = int(np.argmax(p_r.mean(axis=0)))
                        side = p_r[:, s0] < 0.5
                        if side.sum() < 2 or (~side).sum() < 2:
                            continue
                        side_members = members[side]
                        zt = z.copy()
                        zt[side_members] = k
                        side_sum = ll_brqs[side_members].sum(axis=0)
                        p_sp = np.concatenate([pooled, side_sum[:, :, None, :]], axis=2)
                        p_sp[:, :, c, :] -= side_sum
                        sc = score_pool(p_sp, zt, et_sp, nt_sp)
                        if sc > cur_score + 1e-4 and (
                            best_split is None or sc > best_split[0]
                        ):
                            best_split = (sc, zt, et_sp, nt_sp, p_sp)
                    if best_split is not None:
                        cur_score, z, edges, n_nodes, pooled = best_split
                        k = int(z.max()) + 1
                        counts = np.bincount(z, minlength=k).astype(np.int64)
                        changed = True
                        break

                # 3. Pairwise clone merges
                k = int(z.max()) + 1
                if k >= 2:
                    best_merge = None
                    for c1 in range(k):
                        for c2 in range(c1 + 1, k):
                            zt = z.copy()
                            zt[zt == c2] = c1
                            zt, et, nt = _relabel_partition_and_tree(zt, edges)
                            p_m = np.delete(pooled, c2, axis=2)
                            p_m[:, :, c1, :] += pooled[:, :, c2, :]
                            sc = score_pool(p_m, zt, et, nt)
                            if sc > cur_score + 1e-4 and (
                                best_merge is None or sc > best_merge[0]
                            ):
                                best_merge = (sc, zt, et, nt, p_m)
                    if best_merge is not None:
                        cur_score, z, edges, n_nodes, pooled = best_merge
                        k = int(z.max()) + 1
                        counts = np.bincount(z, minlength=k).astype(np.int64)
                        changed = True

                # 4. Topology polish (SPR + Steiner collapse)
                opt = optimize_topology(
                    ll_grid,
                    mu_log_w,
                    lp,
                    z,
                    edges,
                    n_nodes,
                    alpha_prior=a,
                    beta_prior=b,
                    pooled_rqks=pooled,
                    threads=threads,
                )
                e2, n2, *r2 = opt
                sc2 = float(r2[0]) + _tree_partition_prior(z, conc, size_w)
                if sc2 > cur_score + 1e-4:
                    cur_score, edges, n_nodes, res = sc2, e2, n2, r2
                    changed = True

                if not changed:
                    break

            if best_overall is None or cur_score > best_overall[0]:
                best_overall = (cur_score, z.copy(), list(edges), int(n_nodes))

    _, z_raw, edges_raw, n_raw = best_overall
    z_final, edges_final, n_final = _reorder_partition_and_tree(z_raw, edges_raw, n_raw)
    elbo, eps, m_hat, seg_l0, seg_ltree, seg_sub_prob, bp = score_tree_vb(
        ll_grid,
        mu_log_w,
        lp,
        z_final,
        edges_final,
        n_final,
        alpha_prior=a,
        beta_prior=b,
    )
    score_final = elbo + _tree_partition_prior(z_final, conc, size_w)
    k_final = int(z_final.max()) + 1

    # Build canonical edge table strictly aligned with postorder bp arrays
    if bp is not None:
        e_p, e_c = bp[0], bp[1]
        edge_rows = [
            dict(
                parent=int(e_p[i]) + 1,
                child=int(e_c[i]) + 1,
                parent_is_observed=bool(int(e_p[i]) < k_final),
                child_is_observed=bool(int(e_c[i]) < k_final),
                expected_events=float(m_hat[i]),
                reset_probability=float(eps[i]),
            )
            for i in range(len(e_p))
        ]
    else:
        edge_rows = []

    return dict(
        z=z_final,
        k=k_final,
        edges=edges_final,
        n_nodes=n_final,
        score=float(score_final),
        elbo=float(elbo),
        eps=eps,
        m_hat=m_hat,
        l0=seg_l0,
        l1=seg_ltree,
        w=seg_sub_prob,
        bp=bp,
        tree_edges=pd.DataFrame(
            edge_rows,
            columns=[
                "parent",
                "child",
                "parent_is_observed",
                "child_is_observed",
                "expected_events",
                "reset_probability",
            ],
        ),
    )


def _tree_bipartition_clades(edges, k: int, n_nodes: int) -> list[tuple[int, ...]]:
    """Return every strict nontrivial bipartition side (1-based clone IDs) of the tree."""
    if k <= 2:
        return []
    adj: dict[int, set[int]] = {i: set() for i in range(n_nodes)}
    for u, v in edges:
        adj[int(u)].add(int(v))
        adj[int(v)].add(int(u))

    clades: set[tuple[int, ...]] = set()
    for u_cut, v_cut in edges:
        u_cut, v_cut = int(u_cut), int(v_cut)
        comp: set[int] = set()
        stack = [v_cut]
        while stack:
            cur = stack.pop()
            if cur in comp:
                continue
            comp.add(cur)
            for nb in adj[cur]:
                if (cur == v_cut and nb == u_cut) or (cur == u_cut and nb == v_cut):
                    continue
                if nb not in comp:
                    stack.append(nb)
        side_a = tuple(sorted(c + 1 for c in comp if c < k))
        side_b = tuple(sorted(c + 1 for c in range(k) if (c + 1) not in side_a))
        for side in (side_a, side_b):
            if 1 < len(side) < k:
                clades.add(side)
    return sorted(clades, key=lambda cl: (len(cl), cl))


def tree_clade_placement(
    ll_grid: np.ndarray,
    mu_log_w: np.ndarray,
    prior: np.ndarray,
    fit: dict,
    barcodes,
    *,
    placement_odds: float = 10.0,
    threads: int = 1,
) -> pd.DataFrame:
    """Prior-free leave-one-out predictive clone and clade placement on the F81 tree."""
    _, b_count, _, _ = ll_grid.shape
    z = np.asarray(fit["z"], dtype=np.int64)
    k = fit["k"]
    log_odds = float(np.log(placement_odds))

    if k <= 1:
        df = pd.DataFrame(
            dict(
                barcode=list(barcodes),
                fit_group=[1] * b_count,
                group=pd.array([1] * b_count, dtype="Int64"),
                credible_groups=[(1,) for _ in range(b_count)],
                clade=[(1,) for _ in range(b_count)],
                log_margin=[np.nan] * b_count,
                clade_log_margin=[np.nan] * b_count,
                status=["assigned"] * b_count,
                is_singleton=[b_count == 1] * b_count,
            )
        )
        return df

    lp = np.log(prior)
    edges = fit["edges"]
    n_nodes = fit["n_nodes"]
    e_p, e_c, root = fit["bp"][0], fit["bp"][1], fit["bp"][2]
    eps_fit = np.clip(fit["eps"], 1e-12, 1.0 - 1e-12)
    log_eps = np.log(eps_fit)
    log_1m = np.log1p(-eps_fit)
    tree_clades = _tree_bipartition_clades(edges, k, n_nodes)

    ll_brqs = np.ascontiguousarray(ll_grid.transpose(1, 2, 0, 3))
    pooled_rqks = _build_pooled_rqks(ll_brqs, z, k)
    counts = np.bincount(z, minlength=k).astype(np.int64)
    with _numba_threads(threads):
        scores_bk = _score_clade_placements_par(
            pooled_rqks,
            ll_brqs,
            z,
            counts,
            mu_log_w,
            lp,
            e_p,
            e_c,
            n_nodes,
            root,
            log_eps,
            log_1m,
        )

    rows = []
    for bi in range(b_count):
        c_own = int(z[bi])
        is_singleton = bool(counts[c_own] == 1)
        scores = scores_bk[bi]

        best_c = int(np.argmax(scores))
        other_scores = np.delete(scores, best_c)
        second_score = float(np.max(other_scores))
        margin = float(scores[best_c] - second_score)
        leaf_mass_margin = float(scores[best_c] - logsumexp(other_scores))
        credible = tuple(
            int(c + 1) for c in range(k) if (scores[best_c] - scores[c]) <= log_odds
        )

        # Unified evidence standard across single leaves (|A|=1) and clades (|A|>=2):
        # min(Delta_mass, Delta_BF) >= log_odds. For |A|=1 this reduces to
        # Delta_mass = scores[best_c] - logsumexp(scores[others]).
        if leaf_mass_margin >= log_odds:
            rows.append(
                dict(
                    barcode=barcodes[bi],
                    fit_group=c_own + 1,
                    group=best_c + 1,
                    credible_groups=credible,
                    clade=(best_c + 1,),
                    log_margin=margin,
                    clade_log_margin=leaf_mass_margin,
                    status="assigned",
                    is_singleton=is_singleton,
                )
            )
        else:
            required = set(credible) if len(credible) > 1 else {best_c + 1}
            qualifying = []
            best_fallback = None
            for cl in tree_clades:
                if not required.issubset(cl):
                    continue
                in_clade = [c for c in range(k) if (c + 1) in cl]
                outside = [c for c in range(k) if (c + 1) not in cl]
                log_post_odds = float(
                    logsumexp(scores[in_clade]) - logsumexp(scores[outside])
                )
                log_bf = float(log_post_odds - np.log(len(in_clade) / len(outside)))
                c_margin = min(log_post_odds, log_bf)
                if best_fallback is None or (len(cl), -c_margin) < (
                    len(best_fallback[0]),
                    -best_fallback[1],
                ):
                    best_fallback = (cl, c_margin)
                if c_margin >= log_odds:
                    qualifying.append((len(cl), -c_margin, cl, c_margin))
            if qualifying:
                qualifying.sort()
                _, _, min_clade, clade_margin = qualifying[0]
                rows.append(
                    dict(
                        barcode=barcodes[bi],
                        fit_group=c_own + 1,
                        group=pd.NA,
                        credible_groups=credible,
                        clade=min_clade,
                        log_margin=margin,
                        clade_log_margin=clade_margin,
                        status="clade",
                        is_singleton=is_singleton,
                    )
                )
            else:
                rows.append(
                    dict(
                        barcode=barcodes[bi],
                        fit_group=c_own + 1,
                        group=pd.NA,
                        credible_groups=credible,
                        clade=credible,
                        log_margin=margin,
                        clade_log_margin=(
                            best_fallback[1] if best_fallback is not None else np.nan
                        ),
                        status="abstained",
                        is_singleton=is_singleton,
                    )
                )

    df = pd.DataFrame(rows)
    df["group"] = pd.array(df["group"], dtype="Int64")
    return df
