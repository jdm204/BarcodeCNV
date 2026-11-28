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

import numpy as np
import pandas as pd
from numba import njit
from scipy.special import betaln, digamma, gammaln, logsumexp


@njit(cache=True)
def _lae(a: float, b: float) -> float:
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    if a > b:
        return a + np.log1p(np.exp(b - a))
    return b + np.log1p(np.exp(a - b))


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

    best_edges, best_n = normalize_tree(edges, k)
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
    best_elbo = best_res[0]

    for _ in range(6):
        improved = False
        adj: dict[int, set[int]] = {i: set() for i in range(best_n)}
        for u, v in best_edges:
            adj[u].add(v)
            adj[v].add(u)

        # 1. Try collapsing each Steiner node into each observed-clone neighbor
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
                if sorted(ce) == sorted(best_edges):
                    continue
                res = score_tree_vb(
                    ll_grid,
                    mu_log_w,
                    log_prior,
                    z,
                    ce,
                    cn,
                    alpha_prior=alpha_prior,
                    beta_prior=beta_prior,
                )
                if res[0] > best_elbo + 1e-4:
                    best_edges, best_n, best_res, best_elbo = ce, cn, res, res[0]
                    improved = True
                    break
            if improved:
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

            for tgt in sorted(comp_u):
                if tgt == u_cut:
                    continue
                ce, cn = normalize_tree([*rem, (tgt, v_cut)], k)
                if sorted(ce) == sorted(best_edges):
                    continue
                res = score_tree_vb(
                    ll_grid,
                    mu_log_w,
                    log_prior,
                    z,
                    ce,
                    cn,
                    alpha_prior=alpha_prior,
                    beta_prior=beta_prior,
                )
                if res[0] > best_elbo + 1e-4:
                    best_edges, best_n, best_res, best_elbo = ce, cn, res, res[0]
                    improved = True
                    break
            if improved:
                break

            comp_u_edges = [(x, y) for x, y in rem if x in comp_u and y in comp_u]
            for x, y in comp_u_edges:
                hub = best_n
                ce_raw = [e for e in rem if e != (x, y)] + [
                    (x, hub),
                    (hub, y),
                    (hub, v_cut),
                ]
                ce, cn = normalize_tree(ce_raw, k)
                if sorted(ce) == sorted(best_edges):
                    continue
                res = score_tree_vb(
                    ll_grid,
                    mu_log_w,
                    log_prior,
                    z,
                    ce,
                    cn,
                    alpha_prior=alpha_prior,
                    beta_prior=beta_prior,
                )
                if res[0] > best_elbo + 1e-4:
                    best_edges, best_n, best_res, best_elbo = ce, cn, res, res[0]
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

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
    size_w = float(options.size_prior_weight)

    def total_score(z_cur, edges_cur, n_cur):
        res = score_tree_vb(
            ll_grid,
            mu_log_w,
            lp,
            z_cur,
            edges_cur,
            n_cur,
            alpha_prior=a,
            beta_prior=b,
        )
        pp = _tree_partition_prior(z_cur, conc, size_w)
        return res[0] + pp, res

    starts = [np.zeros(b_count, dtype=np.int64)]
    if init_z is not None and int(np.max(init_z)) > 0:
        starts.append(np.asarray(init_z, dtype=np.int64).copy())

    r_idx = np.arange(ll_grid.shape[2])
    best_overall = None

    for z0 in starts:
        z = z0.copy()
        k = int(z.max()) + 1
        edges, n_nodes = make_star_tree(k)
        opt = optimize_topology(
            ll_grid, mu_log_w, lp, z, edges, n_nodes, alpha_prior=a, beta_prior=b
        )
        edges, n_nodes, *res = opt
        cur_score = res[0] + _tree_partition_prior(z, conc, size_w)

        for _ in range(8):
            changed = False
            k = int(z.max()) + 1

            # 1. Single-barcode moves (reassign or bud directly off own clone)
            for bi in range(b_count):
                old_c = int(z[bi])
                old_size = int((z == old_c).sum())
                best_move = None
                for tgt in range(k):
                    if tgt == old_c:
                        continue
                    zt = z.copy()
                    zt[bi] = tgt
                    if old_size == 1:
                        zt, et, nt = _relabel_partition_and_tree(zt, edges)
                    else:
                        et, nt = edges, n_nodes
                    sc, rt = total_score(zt, et, nt)
                    if sc > cur_score + 1e-4 and (
                        best_move is None or sc > best_move[0]
                    ):
                        best_move = (sc, zt, et, nt, rt)
                if old_size >= 2:
                    zt = z.copy()
                    zt[bi] = k
                    et, nt = _attach_new_leaf(edges, k, old_c)
                    sc, rt = total_score(zt, et, nt)
                    if sc > cur_score + 1e-4 and (
                        best_move is None or sc > best_move[0]
                    ):
                        best_move = (sc, zt, et, nt, rt)
                if best_move is not None:
                    cur_score, z, edges, n_nodes, res = best_move
                    k = int(z.max()) + 1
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
                for r_seed in top_r:
                    if bf_r[r_seed] <= 0.0:
                        continue
                    p_r = sub_post[:, r_seed, :]
                    s0 = int(np.argmax(p_r.mean(axis=0)))
                    side = p_r[:, s0] < 0.5
                    if side.sum() < 2 or (~side).sum() < 2:
                        continue
                    zt = z.copy()
                    zt[members[side]] = k
                    et, nt = _attach_new_leaf(edges, k, c)
                    sc, rt = total_score(zt, et, nt)
                    if sc > cur_score + 1e-4 and (
                        best_split is None or sc > best_split[0]
                    ):
                        best_split = (sc, zt, et, nt, rt)
                if best_split is not None:
                    cur_score, z, edges, n_nodes, res = best_split
                    k = int(z.max()) + 1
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
                        sc, rt = total_score(zt, et, nt)
                        if sc > cur_score + 1e-4 and (
                            best_merge is None or sc > best_merge[0]
                        ):
                            best_merge = (sc, zt, et, nt, rt)
                if best_merge is not None:
                    cur_score, z, edges, n_nodes, res = best_merge
                    changed = True

            # 4. Topology polish (SPR + Steiner collapse)
            opt = optimize_topology(
                ll_grid, mu_log_w, lp, z, edges, n_nodes, alpha_prior=a, beta_prior=b
            )
            e2, n2, *r2 = opt
            sc2 = r2[0] + _tree_partition_prior(z, conc, size_w)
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
) -> pd.DataFrame:
    """Prior-free leave-one-out predictive clone and clade placement on the F81 tree."""
    q_count, b_count, r_count, s_count = ll_grid.shape
    z = fit["z"]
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

    pooled_full = np.zeros((q_count, r_count, k, s_count), dtype=np.float64)
    for c in range(k):
        pooled_full[:, :, c, :] = ll_grid[:, z == c, :, :].sum(axis=1)

    rows = []
    for bi in range(b_count):
        c_own = int(z[bi])
        c_size = int((z == c_own).sum())
        is_singleton = c_size == 1

        # Leave-bi-out pooled evidence. When bi is a singleton, its node carries
        # zero data so belief propagation computes exact predictive P(s_c | D_{-bi})
        # at every clone c (including c_own as a budding branch) with zero leakage.
        pooled_loo = pooled_full.copy()
        if is_singleton:
            pooled_loo[:, :, c_own, :] = 0.0
        else:
            pooled_loo[:, :, c_own, :] -= ll_grid[:, bi, :, :]

        seg_ltree, _, _, _, up, down, _ = _f81_bp_step(
            pooled_loo, mu_log_w, lp, e_p, e_c, n_nodes, root, log_eps, log_1m
        )
        ltree_qr = logsumexp(up[root] + lp[None, None, :], axis=-1)
        log_post_q = (ltree_qr + mu_log_w[:, None]) - seg_ltree[None, :]

        scores = np.empty(k, dtype=np.float64)
        for c in range(k):
            log_post_s = up[c] + down[c]
            log_post_s -= logsumexp(log_post_s, axis=-1, keepdims=True)
            pred_qr = logsumexp(log_post_s + ll_grid[:, bi, :, :], axis=-1)
            scores[c] = float(logsumexp(log_post_q + pred_qr, axis=0).sum())

        best_c = int(np.argmax(scores))
        second_score = float(np.max(np.delete(scores, best_c)))
        margin = float(scores[best_c] - second_score)
        credible = tuple(
            int(c + 1) for c in range(k) if (scores[best_c] - scores[c]) <= log_odds
        )

        if len(credible) == 1:
            rows.append(
                dict(
                    barcode=barcodes[bi],
                    fit_group=c_own + 1,
                    group=best_c + 1,
                    credible_groups=credible,
                    clade=credible,
                    log_margin=margin,
                    clade_log_margin=margin,
                    status="assigned",
                    is_singleton=is_singleton,
                )
            )
        else:
            containing = [cl for cl in tree_clades if set(credible).issubset(cl)]
            if containing:
                min_clade = min(containing, key=len)
                outside = [c for c in range(k) if (c + 1) not in min_clade]
                clade_margin = float(scores[best_c] - max(scores[c] for c in outside))
                placed_clade = clade_margin >= log_odds
                rows.append(
                    dict(
                        barcode=barcodes[bi],
                        fit_group=c_own + 1,
                        group=pd.NA,
                        credible_groups=credible,
                        clade=min_clade if placed_clade else credible,
                        log_margin=margin,
                        clade_log_margin=clade_margin,
                        status="clade" if placed_clade else "abstained",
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
                        clade_log_margin=np.nan,
                        status="abstained",
                        is_singleton=is_singleton,
                    )
                )

    df = pd.DataFrame(rows)
    df["group"] = pd.array(df["group"], dtype="Int64")
    return df
