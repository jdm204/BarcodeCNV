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


@njit(cache=True, nogil=True)
def _lse1d_n(arr: np.ndarray, n: int) -> float:
    mx = -np.inf
    for i in range(n):
        v = arr[i]
        if v > mx:
            mx = v
    if not np.isfinite(mx):
        return -np.inf
    ss = 0.0
    for i in range(n):
        d = arr[i] - mx
        if d == 0.0:
            ss += 1.0
        elif d > -45.0:
            ss += math.exp(d)
    return mx + math.log(ss)


@njit(cache=True, nogil=True)
def _lse_add(a: np.ndarray, b: np.ndarray, n: int) -> float:
    mx = -np.inf
    for i in range(n):
        v = a[i] + b[i]
        if v > mx:
            mx = v
    if not np.isfinite(mx):
        return -np.inf
    ss = 0.0
    for i in range(n):
        d = a[i] + b[i] - mx
        if d == 0.0:
            ss += 1.0
        elif d > -45.0:
            ss += math.exp(d)
    return mx + math.log(ss)


@njit(cache=True, nogil=True)
def _f81_up_down_q(
    up,
    down,
    edge_msg,
    zv_arr,
    cp_arr,
    log_prior,
    e_p,
    e_c,
    n_edges,
    root,
    log_eps,
    log_1m,
    compute_m,
    m_row,
):
    """Exact upward + downward F81 belief propagation pass for one (r, q) slice."""
    s_count = log_prior.shape[0]
    for ei in range(n_edges):
        p = e_p[ei]
        c = e_c[ei]
        le = log_eps[ei]
        l1 = log_1m[ei]
        zv = _lse_add(up[c], log_prior, s_count)
        zv_arr[ei] = zv
        le_zv = le + zv
        for s in range(s_count):
            msg = _lae(l1 + up[c, s], le_zv)
            edge_msg[ei, s] = msg
            up[p, s] += msg

    lt = _lse_add(up[root], log_prior, s_count)

    for s in range(s_count):
        down[root, s] = log_prior[s]
    for ei in range(n_edges - 1, -1, -1):
        p = e_p[ei]
        c = e_c[ei]
        le = log_eps[ei]
        l1 = log_1m[ei]
        for s in range(s_count):
            em_s = edge_msg[ei, s]
            if math.isfinite(em_s):
                cp_arr[s] = down[p, s] + up[p, s] - em_s
            else:
                cp_arr[s] = down[p, s]
        zp = _lse1d_n(cp_arr, s_count)
        le_zp = le + zp
        for s in range(s_count):
            down[c, s] = _lae(l1 + cp_arr[s], le_zp + log_prior[s])
        if compute_m:
            if math.isfinite(lt) and math.isfinite(le_zp) and math.isfinite(zv_arr[ei]):
                lr = le_zp + zv_arr[ei] - lt
                if lr > 0.0:
                    lr = 0.0
                m_row[ei] = math.exp(lr) if lr > -50.0 else 0.0
            else:
                m_row[ei] = 0.0
    return lt


@njit(cache=True, nogil=True)
def _vb_beta_step(
    m_hat, alpha, beta, alpha_prior, beta_prior, r_count, base_betaln, log_eps, log_1m
):
    """Update variational Beta(alpha, beta) edge posteriors and return KL term."""
    kl = 0.0
    for ei in range(len(m_hat)):
        mh = m_hat[ei]
        a_new = alpha_prior + mh
        b_new = beta_prior + (r_count - mh)
        bl = math.lgamma(a_new) + math.lgamma(b_new) - math.lgamma(a_new + b_new)
        kl += (bl - base_betaln) - mh * log_eps[ei] - (r_count - mh) * log_1m[ei]
        alpha[ei] = a_new
        beta[ei] = b_new
    return kl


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
    """Exact O(Q * R * E * S) upward-downward F81 belief propagation pass."""
    q_count, r_count, k_count, s_count = pooled.shape
    n_edges = e_parents.shape[0]
    up = np.zeros((n_nodes, q_count, r_count, s_count), dtype=np.float64)
    edge_msg = np.zeros((n_edges, q_count, r_count, s_count), dtype=np.float64)
    down = np.zeros((n_nodes, q_count, r_count, s_count), dtype=np.float64)
    seg_ltree = np.empty(r_count, dtype=np.float64)
    seg_l0 = np.empty(r_count, dtype=np.float64)
    seg_sub_prob = np.empty(r_count, dtype=np.float64)
    m_hat = np.zeros(n_edges, dtype=np.float64)

    sum_log_1m = 0.0
    for ei in range(n_edges):
        sum_log_1m += log_1m[ei]

    up_q = np.empty((n_nodes, s_count), dtype=np.float64)
    down_q = np.empty((n_nodes, s_count), dtype=np.float64)
    emsg_q = np.empty((n_edges, s_count), dtype=np.float64)
    zv_arr = np.empty(n_edges, dtype=np.float64)
    cp_arr = np.empty(s_count, dtype=np.float64)
    ltree_q = np.empty(q_count, dtype=np.float64)
    l0_q = np.empty(q_count, dtype=np.float64)
    tot_s = np.empty(s_count, dtype=np.float64)
    m_q = np.empty((q_count, n_edges), dtype=np.float64)

    for r in range(r_count):
        for q in range(q_count):
            for u in range(n_nodes):
                if u < k_count:
                    for s in range(s_count):
                        up_q[u, s] = pooled[q, r, u, s]
                else:
                    for s in range(s_count):
                        up_q[u, s] = 0.0
            ltree_q[q] = _f81_up_down_q(
                up_q,
                down_q,
                emsg_q,
                zv_arr,
                cp_arr,
                log_prior,
                e_parents,
                e_children,
                n_edges,
                root,
                log_eps,
                log_1m,
                True,
                m_q[q],
            )
            for u in range(n_nodes):
                for s in range(s_count):
                    up[u, q, r, s] = up_q[u, s]
                    down[u, q, r, s] = down_q[u, s]
            for ei in range(n_edges):
                for s in range(s_count):
                    edge_msg[ei, q, r, s] = emsg_q[ei, s]
            for s in range(s_count):
                tot = log_prior[s]
                for c in range(k_count):
                    tot += pooled[q, r, c, s]
                tot_s[s] = tot
            l0_q[q] = _lse1d_n(tot_s, s_count)

        sl = _lse_add(ltree_q, mu_log_w, q_count)
        seg_ltree[r] = sl
        seg_l0[r] = _lse_add(l0_q, mu_log_w, q_count)
        if not math.isfinite(sl):
            seg_sub_prob[r] = 0.0
            continue
        if not math.isfinite(seg_l0[r]):
            seg_sub_prob[r] = 1.0
        else:
            log_p_clonal = sum_log_1m + seg_l0[r] - sl
            if log_p_clonal >= 0.0:
                seg_sub_prob[r] = 0.0
            elif log_p_clonal < -50.0:
                seg_sub_prob[r] = 1.0
            else:
                seg_sub_prob[r] = 1.0 - math.exp(log_p_clonal)
        for q in range(q_count):
            if not math.isfinite(ltree_q[q]) or not math.isfinite(mu_log_w[q]):
                continue
            pq = math.exp(ltree_q[q] + mu_log_w[q] - sl)
            for ei in range(n_edges):
                m_hat[ei] += pq * m_q[q, ei]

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
    pool_old_r,  # (Q, S)
    ll_b_r,  # (Q, S)
):
    """Fused L1-cache upward+downward F81 BP pass for one segment r across all q."""
    q_count, k_count, s_count = pooled_r.shape
    for q in range(q_count):
        for u in range(n_nodes):
            if u < k_count:
                if u == delta_old_c:
                    for s in range(s_count):
                        up[u, s] = pool_old_r[q, s]
                elif u == delta_tgt_c:
                    for s in range(s_count):
                        up[u, s] = pooled_r[q, u, s] + ll_b_r[q, s]
                else:
                    for s in range(s_count):
                        up[u, s] = pooled_r[q, u, s]
            else:
                for s in range(s_count):
                    up[u, s] = 0.0
        ltree_q[q] = _f81_up_down_q(
            up,
            down,
            edge_msg,
            zv_arr,
            cp_arr,
            log_prior,
            e_p,
            e_c,
            n_edges,
            root,
            log_eps,
            log_1m,
            True,
            m_q[q],
        )

    sl = _lse_add(ltree_q, mu_log_w, q_count)
    for ei in range(n_edges):
        m_local[ei] = 0.0
    if math.isfinite(sl):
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
    pool_old_rqs,  # (R, Q, S)
    ll_b_rqs,  # (R, Q, S)
):
    """Exact coordinate-ascent F81 VB ELBO in L1-cache (serial over segments)."""
    r_count, q_count, k_count, s_count = pooled_rqks.shape
    if k_count <= 1 or n_edges == 0:
        total = 0.0
        tot = np.empty(s_count)
        l0_q = np.empty(q_count)
        for r in range(r_count):
            for q in range(q_count):
                for s in range(s_count):
                    tot[s] = log_prior[s]
                for c in range(k_count):
                    if c == delta_old_c:
                        for s in range(s_count):
                            tot[s] += pool_old_rqs[r, q, s]
                    elif c == delta_tgt_c:
                        for s in range(s_count):
                            tot[s] += pooled_rqks[r, q, c, s] + ll_b_rqs[r, q, s]
                    else:
                        for s in range(s_count):
                            tot[s] += pooled_rqks[r, q, c, s]
                l0_q[q] = _lse1d_n(tot, s_count)
            total += _lse_add(l0_q, mu_log_w, q_count)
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
                pool_old_rqs[r],
                ll_b_rqs[r],
            )
            for ei in range(n_edges):
                m_hat[ei] += m_local[ei]

        elbo = seg_sum + _vb_beta_step(
            m_hat,
            alpha,
            beta,
            alpha_prior,
            beta_prior,
            r_count,
            base_betaln,
            log_eps,
            log_1m,
        )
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
    m_hat = np.empty(n_edges)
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
                dummy[r],
            )
            for ei in range(n_edges):
                m_hat_r[r, ei] = m_local[ei]

        for ei in range(n_edges):
            mh = 0.0
            for r in range(r_count):
                mh += m_hat_r[r, ei]
            m_hat[ei] = mh
        elbo = float(seg_ltree.sum()) + _vb_beta_step(
            m_hat,
            alpha,
            beta,
            alpha_prior,
            beta_prior,
            r_count,
            base_betaln,
            log_eps,
            log_1m,
        )
        if abs(elbo - prev) < tol:
            break
        prev = elbo
    return elbo


@njit(cache=True, nogil=True, parallel=True)
def _score_barcode_moves_tree_par(
    pooled_rqks,
    pool_old_rqs,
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
                pool_old_rqs,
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

        m_dummy = np.empty(n_edges)
        pred_c_q = np.empty(q_count)

        for r in range(r_count):
            for q in range(q_count):
                for u in range(n_nodes):
                    if u < k_count:
                        if u == c_own:
                            if is_singleton:
                                for s in range(s_count):
                                    up[u, s] = 0.0
                            else:
                                for s in range(s_count):
                                    ll_val = ll_brqs[bi, r, q, s]
                                    if math.isfinite(ll_val):
                                        up[u, s] = pooled_rqks[r, q, u, s] - ll_val
                                    else:
                                        acc = 0.0
                                        for bj in range(b_count):
                                            if bj != bi and z[bj] == c_own:
                                                acc += ll_brqs[bj, r, q, s]
                                        up[u, s] = acc
                        else:
                            for s in range(s_count):
                                up[u, s] = pooled_rqks[r, q, u, s]
                    else:
                        for s in range(s_count):
                            up[u, s] = 0.0

                ltree_q[q] = _f81_up_down_q(
                    up,
                    down,
                    edge_msg,
                    zv_arr,
                    cp_arr,
                    log_prior,
                    e_p,
                    e_c,
                    n_edges,
                    root,
                    log_eps,
                    log_1m,
                    False,
                    m_dummy,
                )

                for c in range(k_count):
                    for s in range(s_count):
                        post_s[s] = up[c, s] + down[c, s]
                    lse_ps = _lse1d_n(post_s, s_count)
                    if math.isfinite(lse_ps):
                        for s in range(s_count):
                            post_s[s] = post_s[s] - lse_ps
                    else:
                        for s in range(s_count):
                            post_s[s] = log_prior[s]
                    pred_qc[q, c] = _lse_add(post_s, ll_brqs[bi, r, q], s_count)

            sl = _lse_add(ltree_q, mu_log_w, q_count)
            if math.isfinite(sl):
                for q in range(q_count):
                    log_post_q[q] = (ltree_q[q] + mu_log_w[q]) - sl
            else:
                for q in range(q_count):
                    log_post_q[q] = mu_log_w[q]
            for c in range(k_count):
                for q in range(q_count):
                    pred_c_q[q] = pred_qc[q, c]
                local_scores[c] += _lse_add(log_post_q, pred_c_q, q_count)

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
                comp_u = tree_edge_component(adj, u_cut, v_cut)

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
                        if np.isfinite(ll_b).all():
                            pool_old = pooled[:, :, old_c, :] - ll_b
                        else:
                            rem = np.flatnonzero(
                                (z == old_c) & (np.arange(b_count) != bi)
                            )
                            pool_old = ll_brqs[rem].sum(axis=0)
                        if k >= 2:
                            elbos = _score_barcode_moves_tree_par(
                                pooled,
                                pool_old,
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
                        p_bud[:, :, old_c, :] = pool_old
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
                        pool_old = None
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
                            pooled[:, :, old_c, :] = pool_old
                            pooled[:, :, tgt, :] += ll_b
                            counts[old_c] -= 1
                            counts[tgt] += 1
                            z[bi] = tgt
                        elif kind == "bud":
                            pooled[:, :, old_c, :] = pool_old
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
                        if np.isfinite(side_sum).all():
                            p_sp[:, :, c, :] -= side_sum
                        else:
                            p_sp[:, :, c, :] = ll_brqs[members[~side]].sum(axis=0)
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
        tree_edges=build_tree_edges_df(bp, k_final, m_hat, eps),
    )


_TREE_EDGE_COLUMNS = [
    "parent",
    "child",
    "parent_is_observed",
    "child_is_observed",
    "expected_events",
    "reset_probability",
]


def build_tree_edges_df(bp, k_observed: int, m_hat, eps) -> pd.DataFrame:
    """Build canonical 1-based tree_edges DataFrame aligned with postorder bp arrays."""
    if bp is None:
        return pd.DataFrame([], columns=_TREE_EDGE_COLUMNS)
    e_p, e_c = bp[0], bp[1]
    rows = [
        dict(
            parent=int(e_p[i]) + 1,
            child=int(e_c[i]) + 1,
            parent_is_observed=bool(int(e_p[i]) < k_observed),
            child_is_observed=bool(int(e_c[i]) < k_observed),
            expected_events=float(m_hat[i]),
            reset_probability=float(eps[i]),
        )
        for i in range(len(e_p))
    ]
    return pd.DataFrame(rows, columns=_TREE_EDGE_COLUMNS)


def build_tree_adj(edges, n_nodes: int) -> dict[int, set[int]]:
    """Build undirected adjacency sets on 0-based tree nodes."""
    adj: dict[int, set[int]] = {i: set() for i in range(n_nodes)}
    for u, v in edges:
        adj[int(u)].add(int(v))
        adj[int(v)].add(int(u))
    return adj


def tree_edge_component(adj: dict[int, set[int]], start: int, blocked: int) -> set[int]:
    """Return all nodes reachable from ``start`` without crossing edge ``(start, blocked)``."""
    comp = {start}
    stack = [start]
    while stack:
        cur = stack.pop()
        for nb in adj[cur]:
            if (cur == start and nb == blocked) or (cur == blocked and nb == start):
                continue
            if nb not in comp:
                comp.add(nb)
                stack.append(nb)
    return comp


def single_clone_placements(barcodes) -> pd.DataFrame:
    """Canonical placements DataFrame when the fitted cohort has a single clone."""
    b_count = len(barcodes)
    return pd.DataFrame(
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


def _tree_bipartition_clades(edges, k: int, n_nodes: int) -> list[tuple[int, ...]]:
    """Return every strict nontrivial bipartition side (1-based clone IDs) of the tree."""
    if k <= 2:
        return []
    adj = build_tree_adj(edges, n_nodes)
    clades: set[tuple[int, ...]] = set()
    for u_cut, v_cut in edges:
        comp = tree_edge_component(adj, int(v_cut), int(u_cut))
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
        return single_clone_placements(barcodes)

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
