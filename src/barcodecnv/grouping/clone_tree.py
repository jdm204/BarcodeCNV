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

import numpy as np
import pandas as pd
from scipy.special import betaln, digamma, gammaln, logsumexp

from ..core.numerics.clone_tree_kernels import (
    _build_pooled_rqks as _build_pooled_rqks,
)
from ..core.numerics.clone_tree_kernels import (
    _digamma_scalar as _digamma_scalar,
)
from ..core.numerics.clone_tree_kernels import (
    _f81_bp_iter_r as _f81_bp_iter_r,
)
from ..core.numerics.clone_tree_kernels import (
    _f81_bp_step as _f81_bp_step,
)
from ..core.numerics.clone_tree_kernels import (
    _f81_up_down_q as _f81_up_down_q,
)
from ..core.numerics.clone_tree_kernels import (
    _f81_vb_elbo_par as _f81_vb_elbo_par,
)
from ..core.numerics.clone_tree_kernels import (
    _f81_vb_elbo_serial as _f81_vb_elbo_serial,
)
from ..core.numerics.clone_tree_kernels import (
    _f81_vb_fit_rates as _f81_vb_fit_rates,
)
from ..core.numerics.clone_tree_kernels import (
    _numba_threads as _numba_threads,
)
from ..core.numerics.clone_tree_kernels import (
    _score_barcode_move_candidates_par as _score_barcode_move_candidates_par,
)
from ..core.numerics.clone_tree_kernels import (
    _score_barcode_moves_tree_par as _score_barcode_moves_tree_par,
)
from ..core.numerics.clone_tree_kernels import (
    _score_clade_placements_par as _score_clade_placements_par,
)
from ..core.numerics.clone_tree_kernels import (
    _score_merge_candidates_par as _score_merge_candidates_par,
)
from ..core.numerics.clone_tree_kernels import (
    _score_topologies_batch_par as _score_topologies_batch_par,
)
from ..core.numerics.clone_tree_kernels import (
    _screen_barcode_tree_move_serial as _screen_barcode_tree_move_serial,
)
from ..core.numerics.clone_tree_kernels import (
    _vb_beta_step as _vb_beta_step,
)
from ..core.numerics.quadrature_rules import (
    as_kernel_offset_log_weights,
    broadcast_offset_log_weights_qr,
)
from .clone_tree_placement import (
    _TREE_EDGE_COLUMNS as _TREE_EDGE_COLUMNS,
)
from .clone_tree_placement import (
    _resolve_barcode_clade_placement,
)
from .clone_tree_placement import (
    _tree_bipartition_clades as _tree_bipartition_clades,
)
from .clone_tree_placement import (
    build_tree_adj as build_tree_adj,
)
from .clone_tree_placement import (
    build_tree_edges_df as build_tree_edges_df,
)
from .clone_tree_placement import (
    single_clone_placements as single_clone_placements,
)
from .clone_tree_placement import (
    tree_edge_component as tree_edge_component,
)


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


def _make_nj_tree(
    pooled_rqks: np.ndarray,
    mu_log_w: np.ndarray,
    log_prior: np.ndarray,
):
    """Build a canonical unrooted Neighbor-Joining tree from clone posteriors."""
    r_count, _, k, _ = pooled_rqks.shape
    if k <= 3:
        return make_star_tree(k)

    mu_rq = as_kernel_offset_log_weights(mu_log_w, r_count)
    lp_rks = (
        logsumexp(pooled_rqks + mu_rq[:, :, None, None], axis=1)
        + log_prior[None, None, :]
    )
    mx = np.max(lp_rks, axis=-1, keepdims=True)
    finite_mx = np.isfinite(mx)
    safe_mx = np.where(finite_mx, mx, 0.0)
    exp_p = np.exp(lp_rks - safe_mx)
    denom = exp_p.sum(axis=-1, keepdims=True)
    prior_fallback = np.exp(log_prior)[None, None, :]
    post_rks = np.where(
        finite_mx & (denom > 0.0), exp_p / np.maximum(denom, 1e-300), prior_fallback
    )
    # Transpose to (K, R, S) so pairwise dot products sum over (R, S).
    post_krs = np.ascontiguousarray(post_rks.transpose(1, 0, 2))
    dist = np.clip(
        1.0 - np.einsum("irs,jrs->ij", post_krs, post_krs) / max(r_count, 1),
        0.0,
        1.0,
    )
    np.fill_diagonal(dist, 0.0)
    dist = 0.5 * (dist + dist.T)

    active = list(range(k))
    next_node = k
    edges: list[tuple[int, int]] = []
    d = dist
    while len(active) > 3:
        m = len(active)
        r_sum = d.sum(axis=1)
        q_mat = (m - 2) * d - r_sum[:, None] - r_sum[None, :]
        np.fill_diagonal(q_mat, np.inf)
        flat_idx = int(np.argmin(q_mat))
        i, j = divmod(flat_idx, m)
        if i > j:
            i, j = j, i
        edges.append((active[i], next_node))
        edges.append((active[j], next_node))
        keep = [idx for idx in range(m) if idx not in (i, j)]
        d_new_vec = np.maximum(0.0, 0.5 * (d[i, keep] + d[j, keep] - d[i, j]))
        m_next = len(keep) + 1
        d_next = np.zeros((m_next, m_next), dtype=np.float64)
        d_next[:-1, :-1] = d[np.ix_(keep, keep)]
        d_next[:-1, -1] = d_new_vec
        d_next[-1, :-1] = d_new_vec
        active = [active[idx] for idx in keep] + [next_node]
        d = d_next
        next_node += 1

    for u in active:
        edges.append((u, next_node))
    return normalize_tree(edges, k)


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


_TOPOLOGY_CHUNK_SIZE = 256


def _merge_tree_topology(edges, k: int, c2: int):
    """Canonicalize tree topology after merging observed clone ``c2`` away (0 <= c2 < k)."""
    if k <= 2:
        return [], 1
    next_id = k - 1
    node_map = {c: c for c in range(c2)}
    for c in range(c2 + 1, k):
        node_map[c] = c - 1
    # Merged clone c2 ceases to be a leaf; treat its former vertex as internal before pruning/contracting.
    node_map[c2] = next_id
    next_id += 1
    for u, v in edges:
        for node in (int(u), int(v)):
            if node not in node_map:
                node_map[node] = next_id
                next_id += 1
    mapped_edges = [(node_map[int(u)], node_map[int(v)]) for u, v in edges]
    return normalize_tree(mapped_edges, k - 1)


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
        mu_qr = broadcast_offset_log_weights_qr(mu_log_w)
        seg_l0 = logsumexp(l0_qr + mu_qr, axis=0)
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

    mu_rq = as_kernel_offset_log_weights(mu_log_w, r_count)
    for _ in range(max_iter):
        psi_sum = digamma(alpha + beta)
        log_eps = digamma(alpha) - psi_sum
        log_1m = digamma(beta) - psi_sum
        seg_ltree, seg_l0, seg_sub_prob, m_hat, up, down, edge_msg = _f81_bp_step(
            pooled, mu_rq, log_prior, e_p, e_c, n_nodes, root, log_eps, log_1m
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
        mu_rq,
        log_prior,
        e_p,
        e_c,
        n_nodes,
        root,
        np.log(np.clip(eps, 1e-12, 1.0 - 1e-12)),
        np.log(np.clip(1.0 - eps, 1e-12, 1.0 - 1e-12)),
    )
    return elbo, eps, m_hat, seg_l0_e, seg_ltree_e, seg_sub_prob_e, bp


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


def _propose_steiner_collapses(
    best_edges,
    best_n: int,
    adj: dict[int, set[int]],
    k: int,
    best_sorted,
):
    """Propose collapsing each Steiner node into each adjacent observed clone."""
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
    return steiner_cands


def _propose_spr_candidates(
    best_edges,
    best_n: int,
    adj: dict[int, set[int]],
    cut_idx: int,
    k: int,
    best_sorted,
):
    """Propose subtree prune-and-regraft candidates for cutting edge ``cut_idx``."""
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
    return spr_cands


def _score_topology_chunk(
    cands,
    prune_below: float,
    pooled_rqks: np.ndarray,
    mu_log_w: np.ndarray,
    log_prior: np.ndarray,
    alpha_prior: float,
    beta_prior: float,
):
    """Score one fixed-size chunk of candidate topologies against a fixed prune bound."""
    ep_b, ec_b, ne_b, nn_b, r_b = _pack_topologies(cands)
    elbos = _score_topologies_batch_par(
        pooled_rqks,
        as_kernel_offset_log_weights(mu_log_w, pooled_rqks.shape[0]),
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
        prune_below,
    )
    best_idx = int(np.argmax(elbos))
    ce, cn = cands[best_idx]
    return ce, cn, float(elbos[best_idx])


def _pick_best_improving_topology(
    cands,
    best_elbo: float,
    pooled_rqks: np.ndarray,
    mu_log_w: np.ndarray,
    log_prior: np.ndarray,
    alpha_prior: float,
    beta_prior: float,
    prune_gap: float = 15.0,
):
    """Score all candidate topologies in fixed chunks and return the global best improvement."""
    if not cands:
        return None
    prune_below = float(best_elbo - prune_gap) if math.isfinite(best_elbo) else -np.inf
    best_hit = None
    best_score = best_elbo
    for start in range(0, len(cands), _TOPOLOGY_CHUNK_SIZE):
        ce, cn, elbo_c = _score_topology_chunk(
            cands[start : start + _TOPOLOGY_CHUNK_SIZE],
            prune_below,
            pooled_rqks,
            mu_log_w,
            log_prior,
            alpha_prior,
            beta_prior,
        )
        thresh = (best_elbo + 1e-4) if best_hit is None else best_score
        if elbo_c > thresh:
            best_hit = (ce, cn, elbo_c)
            best_score = elbo_c
    return best_hit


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
                as_kernel_offset_log_weights(mu_log_w, pooled_rqks.shape[0]),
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
            adj: dict[int, set[int]] = {i: set() for i in range(best_n)}
            for u, v in best_edges:
                adj[u].add(v)
                adj[v].add(u)
            best_sorted = sorted(best_edges)
            seen_topos: set[tuple[tuple[int, int], ...]] = {tuple(best_sorted)}

            # 1. Score all Steiner collapses, selecting the best overall improvement.
            steiner_raw = _propose_steiner_collapses(
                best_edges, best_n, adj, k, best_sorted
            )
            steiner_cands = []
            for ce, cn in steiner_raw:
                key = tuple(ce)
                if key not in seen_topos:
                    seen_topos.add(key)
                    steiner_cands.append((ce, cn))
            hit = _pick_best_improving_topology(
                steiner_cands,
                best_elbo,
                pooled_rqks,
                mu_log_w,
                log_prior,
                alpha_prior,
                beta_prior,
            )
            if hit is not None:
                best_edges, best_n, best_elbo = hit
                continue

            # 2. Score the full deduplicated SPR neighborhood in fixed chunks with a fixed prune bound
            # so candidate selection and pruned outcomes are strictly independent of ``threads``.
            round_prune_below = (
                float(best_elbo - 15.0) if math.isfinite(best_elbo) else -np.inf
            )
            best_spr = None
            best_spr_elbo = best_elbo
            spr_batch: list = []
            for cut_idx in range(len(best_edges)):
                spr_cands = _propose_spr_candidates(
                    best_edges, best_n, adj, cut_idx, k, best_sorted
                )
                for ce, cn in spr_cands:
                    key = tuple(ce)
                    if key not in seen_topos:
                        seen_topos.add(key)
                        spr_batch.append((ce, cn))
                        if len(spr_batch) >= _TOPOLOGY_CHUNK_SIZE:
                            ce_b, cn_b, elbo_b = _score_topology_chunk(
                                spr_batch,
                                round_prune_below,
                                pooled_rqks,
                                mu_log_w,
                                log_prior,
                                alpha_prior,
                                beta_prior,
                            )
                            spr_batch.clear()
                            thresh = (
                                (best_elbo + 1e-4)
                                if best_spr is None
                                else best_spr_elbo
                            )
                            if elbo_b > thresh:
                                best_spr = (ce_b, cn_b, elbo_b)
                                best_spr_elbo = elbo_b
            if spr_batch:
                ce_b, cn_b, elbo_b = _score_topology_chunk(
                    spr_batch,
                    round_prune_below,
                    pooled_rqks,
                    mu_log_w,
                    log_prior,
                    alpha_prior,
                    beta_prior,
                )
                thresh = (best_elbo + 1e-4) if best_spr is None else best_spr_elbo
                if elbo_b > thresh:
                    best_spr = (ce_b, cn_b, elbo_b)
            if best_spr is None:
                break
            best_edges, best_n, best_elbo = best_spr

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


def _score_tree_pool(
    pooled_cur: np.ndarray,
    z_cur: np.ndarray,
    edges_cur,
    n_cur: int,
    mu_log_w: np.ndarray,
    lp: np.ndarray,
    a: float,
    b: float,
    conc: float,
    size_w: float,
) -> float:
    """Compute penalized VB ELBO for a pre-pooled clone tensor and tree."""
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
            as_kernel_offset_log_weights(mu_log_w, pooled_cur.shape[0]),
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


def _try_single_barcode_tree_moves(
    ll_brqs: np.ndarray,
    mu_log_w: np.ndarray,
    lp: np.ndarray,
    z: np.ndarray,
    counts: np.ndarray,
    edges,
    n_nodes: int,
    pooled: np.ndarray,
    cur_score: float,
    a: float,
    b: float,
    conc: float,
    log_conc: float,
    size_w: float,
):
    """Run one sweep of screened single-barcode reassign, bud, and singleton-drop moves."""
    changed = False
    b_count, r_count, q_count, s_count = ll_brqs.shape
    k = int(z.max()) + 1
    base_prior = float(k * log_conc + size_w * sum(math.lgamma(int(c)) for c in counts))
    if k > 1 and len(edges) > 0:
        e_p_cur, e_c_cur, root_cur = postorder_arrays(edges, n_nodes)
        _, log_eps_cur, log_1m_cur = _f81_vb_fit_rates(
            pooled,
            as_kernel_offset_log_weights(mu_log_w, pooled.shape[0]),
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
    else:
        e_p_cur = np.empty(0, dtype=np.int64)
        e_c_cur = np.empty(0, dtype=np.int64)
        root_cur = 0
        log_eps_cur = np.empty(0, dtype=np.float64)
        log_1m_cur = np.empty(0, dtype=np.float64)

    dummy_pool_old = np.empty((r_count, q_count, s_count), dtype=np.float64)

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
                rem = np.flatnonzero((z == old_c) & (np.arange(b_count) != bi))
                pool_old = ll_brqs[rem].sum(axis=0)
            pool_old_screen = pool_old
        else:
            pool_old = None
            pool_old_screen = dummy_pool_old

        delta_ll, bud_upper_delta, screen_ok = _screen_barcode_tree_move_serial(
            pooled,
            pool_old_screen,
            ll_b,
            old_c,
            old_size,
            as_kernel_offset_log_weights(mu_log_w, pooled.shape[0]),
            lp,
            e_p_cur,
            e_c_cur,
            len(e_p_cur),
            n_nodes,
            root_cur,
            log_eps_cur,
            log_1m_cur,
        )

        if old_size >= 2:
            if k >= 2:
                delta_priors: dict[int, float] = {}
                cand_tgts = []
                thr_reassign = -8.0 if old_size <= 2 else -4.0
                for tgt in range(k):
                    if tgt == old_c:
                        continue
                    cnt_t = int(counts[tgt])
                    d_prior = size_w * (
                        (lg_old_m1 - lg_old)
                        + (math.lgamma(cnt_t + 1) - math.lgamma(cnt_t))
                    )
                    delta_priors[tgt] = d_prior
                    if (not screen_ok) or (
                        float(delta_ll[tgt]) + d_prior > thr_reassign
                    ):
                        cand_tgts.append(tgt)
                if cand_tgts:
                    cand_arr = np.asarray(cand_tgts, dtype=np.int64)
                    elbos = _score_barcode_move_candidates_par(
                        pooled,
                        pool_old,
                        ll_b,
                        old_c,
                        cand_arr,
                        as_kernel_offset_log_weights(mu_log_w, pooled.shape[0]),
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
                    for tgt, elbo_t in zip(cand_tgts, elbos):
                        sc = float(elbo_t) + base_prior + delta_priors[tgt]
                        if sc > cur_score + 1e-4 and (
                            best_move is None or sc > best_move[0]
                        ):
                            best_move = (sc, "reassign", tgt, edges, n_nodes)

            # Budding directly off own clone (screened by fixed-edge upper bound)
            bud_prior_delta = log_conc + size_w * (lg_old_m1 - lg_old)
            thr_bud = -6.0 if old_size <= 2 else -2.0
            if (not screen_ok) or (float(bud_upper_delta) + bud_prior_delta > thr_bud):
                et_bud, nt_bud = _attach_new_leaf(edges, k, old_c)
                p_bud = np.concatenate([pooled, ll_b[:, :, None, :]], axis=2)
                p_bud[:, :, old_c, :] = pool_old
                e_pb, e_cb, root_b = postorder_arrays(et_bud, nt_bud)
                elbo_b = float(
                    _f81_vb_elbo_par(
                        p_bud,
                        as_kernel_offset_log_weights(mu_log_w, p_bud.shape[0]),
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
                sc_b = elbo_b + base_prior + bud_prior_delta
                if sc_b > cur_score + 1e-4 and (
                    best_move is None or sc_b > best_move[0]
                ):
                    best_move = (sc_b, "bud", k, et_bud, nt_bud)
        else:
            # Singleton old_c disappears when reassigned to tgt
            scored_drops = []
            for tgt in range(k):
                if tgt == old_c:
                    continue
                cnt_t = int(counts[tgt])
                approx_gain = (
                    float(delta_ll[tgt])
                    - log_conc
                    + size_w * (math.lgamma(cnt_t + 1) - math.lgamma(cnt_t))
                )
                scored_drops.append((approx_gain, tgt))
            if screen_ok:
                scored_drops.sort(key=lambda item: item[0], reverse=True)
                drop_tgts = [tgt for gain, tgt in scored_drops if gain > -12.0]
                if len(drop_tgts) < min(2, len(scored_drops)):
                    drop_tgts = [tgt for _, tgt in scored_drops[:2]]
            else:
                drop_tgts = [tgt for _, tgt in scored_drops]

            for tgt in drop_tgts:
                zt = z.copy()
                zt[bi] = tgt
                zt, et, nt = _relabel_partition_and_tree(zt, edges)
                p_t = np.delete(pooled, old_c, axis=2)
                tgt_new = tgt if tgt < old_c else tgt - 1
                p_t[:, :, tgt_new, :] += ll_b
                sc = _score_tree_pool(p_t, zt, et, nt, mu_log_w, lp, a, b, conc, size_w)
                if sc > cur_score + 1e-4 and (best_move is None or sc > best_move[0]):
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
                pooled = np.concatenate([pooled, ll_b[:, :, None, :]], axis=2)
                counts[old_c] -= 1
                counts = np.append(counts, np.int64(1))
                z[bi] = k
                k += 1
                e_p_cur, e_c_cur, root_cur = postorder_arrays(edges, n_nodes)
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
                    e_p_cur, e_c_cur, root_cur = postorder_arrays(edges, n_nodes)
                else:
                    e_p_cur = np.empty(0, dtype=np.int64)
                    e_c_cur = np.empty(0, dtype=np.int64)
                    root_cur = 0
            base_prior = float(
                k * log_conc + size_w * sum(math.lgamma(int(c)) for c in counts)
            )
            if k >= 2:
                _, log_eps_cur, log_1m_cur = _f81_vb_fit_rates(
                    pooled,
                    as_kernel_offset_log_weights(mu_log_w, pooled.shape[0]),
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
            else:
                log_eps_cur = np.empty(0, dtype=np.float64)
                log_1m_cur = np.empty(0, dtype=np.float64)
            changed = True

    return cur_score, z, counts, edges, n_nodes, pooled, changed


def _try_clone_split_moves(
    ll_grid: np.ndarray,
    ll_brqs: np.ndarray,
    mu_log_w: np.ndarray,
    lp: np.ndarray,
    r_idx: np.ndarray,
    z: np.ndarray,
    counts: np.ndarray,
    edges,
    n_nodes: int,
    pooled: np.ndarray,
    cur_score: float,
    a: float,
    b: float,
    conc: float,
    size_w: float,
):
    """Evaluate 2-way clone splits seeded by likelihood-only 2-state segment proposals."""
    changed = False
    k = int(z.max()) + 1
    mu_qr = broadcast_offset_log_weights_qr(mu_log_w)
    for c in range(k):
        members = np.flatnonzero(z == c)
        m_cnt = len(members)
        if m_cnt < 4:
            continue
        sub_all = ll_grid[:, members, :, :]
        unif_indep_qr = mu_qr + logsumexp(sub_all, axis=-1).sum(axis=1)
        q_sub = np.argmax(unif_indep_qr, axis=0)
        sub_ll = ll_grid[q_sub, :, r_idx, :].transpose(1, 0, 2)[members]
        s0_r = np.argmax(sub_ll.sum(axis=0) + lp[None, :], axis=-1)
        ll0 = sub_ll[:, r_idx, s0_r]
        better = sub_ll > ll0[:, :, None]
        safe_sub = np.where(np.isfinite(sub_ll), sub_ll, 0.0)
        safe_ll0 = np.where(np.isfinite(ll0), ll0, 0.0)
        pos_diff = np.where(
            better,
            np.where(
                np.isfinite(ll0[:, :, None]), safe_sub - safe_ll0[:, :, None], 1.0
            ),
            0.0,
        )
        gain_rs = pos_diff.sum(axis=0)
        n_pos = better.sum(axis=0)
        gain_rs[r_idx, s0_r] = -1.0
        gain_rs[(n_pos < 2) | (n_pos > m_cnt - 2)] = -1.0
        best_s2 = np.argmax(gain_rs, axis=1)
        seg_gain = gain_rs[r_idx, best_s2]
        ranked_r = np.argsort(seg_gain)[::-1]
        best_split = None
        et_sp, nt_sp = _attach_new_leaf(edges, k, c)
        seen_splits: set[bytes] = set()
        for r_seed in ranked_r:
            if seg_gain[r_seed] <= 0.0:
                break
            side = better[:, r_seed, int(best_s2[r_seed])]
            if side.sum() < 2 or (~side).sum() < 2:
                continue
            part_key = ((~side if side[0] else side) if k == 1 else side).tobytes()
            if part_key in seen_splits:
                continue
            seen_splits.add(part_key)
            side_members = members[side]
            zt = z.copy()
            zt[side_members] = k
            side_sum = ll_brqs[side_members].sum(axis=0)
            p_sp = np.concatenate([pooled, side_sum[:, :, None, :]], axis=2)
            if np.isfinite(side_sum).all():
                p_sp[:, :, c, :] -= side_sum
            else:
                p_sp[:, :, c, :] = ll_brqs[members[~side]].sum(axis=0)
            sc = _score_tree_pool(
                p_sp, zt, et_sp, nt_sp, mu_log_w, lp, a, b, conc, size_w
            )
            if sc > cur_score + 1e-4 and (best_split is None or sc > best_split[0]):
                best_split = (sc, zt, et_sp, nt_sp, p_sp)
            if len(seen_splits) >= 10:
                break
        if best_split is not None:
            cur_score, z, edges, n_nodes, pooled = best_split
            k = int(z.max()) + 1
            counts = np.bincount(z, minlength=k).astype(np.int64)
            changed = True
            break
    return cur_score, z, counts, edges, n_nodes, pooled, changed


def _try_clone_merge_moves(
    mu_log_w: np.ndarray,
    lp: np.ndarray,
    z: np.ndarray,
    counts: np.ndarray,
    edges,
    n_nodes: int,
    pooled: np.ndarray,
    cur_score: float,
    a: float,
    b: float,
    conc: float,
    size_w: float,
):
    """Evaluate pairwise clone merges in parallel and accept the best improving merge."""
    changed = False
    k = int(z.max()) + 1
    if k == 2:
        zt = np.zeros_like(z)
        p_m = pooled[:, :, :1, :] + pooled[:, :, 1:2, :]
        sc = _score_tree_pool(p_m, zt, [], 1, mu_log_w, lp, a, b, conc, size_w)
        if sc > cur_score + 1e-4:
            return sc, zt, np.array([len(z)], dtype=np.int64), [], 1, p_m, True
        return cur_score, z, counts, edges, n_nodes, pooled, False

    if k > 2:
        log_conc = math.log(conc)
        base_prior = float(
            k * log_conc + size_w * sum(math.lgamma(int(c)) for c in counts)
        )
        best_merge = None
        best_sc = cur_score
        c1_chunk = []
        c2_chunk = []
        topo_chunk = []
        prior_chunk = []
        prune_chunk = []

        def _flush_merge_chunk():
            nonlocal best_merge, best_sc
            if not c1_chunk:
                return
            c1_arr = np.asarray(c1_chunk, dtype=np.int64)
            c2_arr = np.asarray(c2_chunk, dtype=np.int64)
            prior_arr = np.asarray(prior_chunk, dtype=np.float64)
            ep_b, ec_b, ne_b, nn_b, r_b = _pack_topologies(topo_chunk)
            prune_arr = np.asarray(prune_chunk, dtype=np.float64)
            elbos = _score_merge_candidates_par(
                pooled,
                c1_arr,
                c2_arr,
                ep_b,
                ec_b,
                ne_b,
                nn_b,
                r_b,
                prune_arr,
                as_kernel_offset_log_weights(mu_log_w, pooled.shape[0]),
                lp,
                a,
                b,
                15,
                1e-4,
            )
            scores = elbos + prior_arr
            idx = int(np.argmax(scores))
            sc_c = float(scores[idx])
            thresh = (cur_score + 1e-4) if best_merge is None else best_sc
            if sc_c > thresh:
                best_sc = sc_c
                best_merge = (c1_chunk[idx], c2_chunk[idx], topo_chunk[idx])
            c1_chunk.clear()
            c2_chunk.clear()
            topo_chunk.clear()
            prior_chunk.clear()
            prune_chunk.clear()

        for c1 in range(k):
            cnt1 = int(counts[c1])
            lg1 = math.lgamma(cnt1)
            for c2 in range(c1 + 1, k):
                cnt2 = int(counts[c2])
                et, nt = _merge_tree_topology(edges, k, c2)
                prior_m = (
                    base_prior
                    - log_conc
                    + size_w * (math.lgamma(cnt1 + cnt2) - lg1 - math.lgamma(cnt2))
                )
                c1_chunk.append(c1)
                c2_chunk.append(c2)
                topo_chunk.append((et, nt))
                prior_chunk.append(prior_m)
                prune_chunk.append(
                    (cur_score - prior_m - 15.0)
                    if math.isfinite(cur_score)
                    else -np.inf
                )
                if len(c1_chunk) >= _TOPOLOGY_CHUNK_SIZE:
                    _flush_merge_chunk()
        _flush_merge_chunk()
        if best_merge is not None:
            c1, c2, (et, nt) = best_merge
            zt = z.copy()
            zt[zt == c2] = c1
            zt[zt > c2] -= 1
            p_m = np.delete(pooled, c2, axis=2)
            p_m[:, :, c1, :] += pooled[:, :, c2, :]
            counts = np.bincount(zt, minlength=k - 1).astype(np.int64)
            return best_sc, zt, counts, et, nt, p_m, True
    return cur_score, z, counts, edges, n_nodes, pooled, changed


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
    prior_opts = options.prior
    a = float(prior_opts.edge_prior_alpha)
    b = float(prior_opts.edge_prior_beta)
    conc = float(prior_opts.concentration)
    log_conc = math.log(conc)
    size_w = float(prior_opts.size_prior_weight)
    threads = int(getattr(options, "threads", 1))
    ll_brqs = np.ascontiguousarray(ll_grid.transpose(1, 2, 0, 3))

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
            star_edges, star_n = make_star_tree(k)
            opt = optimize_topology(
                ll_grid,
                mu_log_w,
                lp,
                z,
                star_edges,
                star_n,
                alpha_prior=a,
                beta_prior=b,
                pooled_rqks=pooled,
                threads=threads,
            )
            if k >= 4:
                nj_edges, nj_n = _make_nj_tree(pooled, mu_log_w, lp)
                if nj_edges != star_edges:
                    opt_nj = optimize_topology(
                        ll_grid,
                        mu_log_w,
                        lp,
                        z,
                        nj_edges,
                        nj_n,
                        alpha_prior=a,
                        beta_prior=b,
                        pooled_rqks=pooled,
                        threads=threads,
                    )
                    if float(opt_nj[2]) > float(opt[2]) + 1e-4:
                        opt = opt_nj
            edges, n_nodes, *res = opt
            cur_score = float(res[0]) + _tree_partition_prior(z, conc, size_w)

            for _ in range(8):
                cur_score, z, counts, edges, n_nodes, pooled, ch_bar = (
                    _try_single_barcode_tree_moves(
                        ll_brqs,
                        mu_log_w,
                        lp,
                        z,
                        counts,
                        edges,
                        n_nodes,
                        pooled,
                        cur_score,
                        a,
                        b,
                        conc,
                        log_conc,
                        size_w,
                    )
                )
                cur_score, z, counts, edges, n_nodes, pooled, ch_split = (
                    _try_clone_split_moves(
                        ll_grid,
                        ll_brqs,
                        mu_log_w,
                        lp,
                        r_idx,
                        z,
                        counts,
                        edges,
                        n_nodes,
                        pooled,
                        cur_score,
                        a,
                        b,
                        conc,
                        size_w,
                    )
                )
                cur_score, z, counts, edges, n_nodes, pooled, ch_merge = (
                    _try_clone_merge_moves(
                        mu_log_w,
                        lp,
                        z,
                        counts,
                        edges,
                        n_nodes,
                        pooled,
                        cur_score,
                        a,
                        b,
                        conc,
                        size_w,
                    )
                )
                changed = ch_bar or ch_split or ch_merge
                if not changed:
                    break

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
            as_kernel_offset_log_weights(mu_log_w, pooled_rqks.shape[0]),
            lp,
            e_p,
            e_c,
            n_nodes,
            root,
            log_eps,
            log_1m,
        )

    rows = [
        _resolve_barcode_clade_placement(
            barcodes[bi],
            int(z[bi]),
            bool(counts[int(z[bi])] == 1),
            scores_bk[bi],
            k,
            log_odds,
            tree_clades,
        )
        for bi in range(b_count)
    ]
    df = pd.DataFrame(rows)
    df["group"] = pd.array(df["group"], dtype="Int64")
    return df
