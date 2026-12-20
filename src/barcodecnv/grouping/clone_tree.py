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
from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np
import pandas as pd

from ..core.numerics.clone_tree_kernels import (
    build_pooled_rqks,
    f81_vb_elbo_par,
    f81_vb_fit_rates,
    numba_threads,
    score_barcode_move_candidates_par,
    score_clade_placements_par,
    screen_barcode_tree_move_serial,
)
from ..core.numerics.quadrature_rules import (
    as_kernel_offset_log_weights,
    broadcast_offset_log_weights_qr,
)
from ..core.numerics.tree_scoring import (
    best_merge,
    neighbor_joining_edges,
    postorder_arrays,
    ranked_segment_splits,
    ranked_span_splits,
    score_topology_chunk,
    score_tree_pool,
    score_tree_vb,
    tree_partition_prior,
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
    k = pooled_rqks.shape[2]
    if k <= 3:
        return make_star_tree(k)

    edges = neighbor_joining_edges(pooled_rqks, mu_log_w, log_prior)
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
        ce, cn, elbo_c = score_topology_chunk(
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
        pooled_rqks = build_pooled_rqks(ll_brqs, z, k)

    best_edges, best_n = normalize_tree(edges, k)
    with numba_threads(threads):
        e_p0, e_c0, root0 = postorder_arrays(best_edges, best_n)
        best_elbo = float(
            f81_vb_elbo_par(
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
                            ce_b, cn_b, elbo_b = score_topology_chunk(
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
                ce_b, cn_b, elbo_b = score_topology_chunk(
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


@dataclass(frozen=True)
class _TreeSearch:
    """Likelihood layouts and hyperparameters shared by all starts and moves."""

    grid: np.ndarray
    by_barcode: np.ndarray
    offset_weights: np.ndarray
    log_prior: np.ndarray
    alpha: float
    beta: float
    concentration: float
    size_weight: float
    threads: int

    def optimize(self, state, edges, n_nodes):
        pooled = state.pooled.view()
        pooled.flags.writeable = False
        edges, n_nodes, elbo, *_ = optimize_topology(
            self.grid,
            self.offset_weights,
            self.log_prior,
            state.z,
            edges,
            n_nodes,
            alpha_prior=self.alpha,
            beta_prior=self.beta,
            pooled_rqks=pooled,
            threads=self.threads,
        )
        score = float(elbo) + tree_partition_prior(
            state.z, self.concentration, self.size_weight
        )
        return replace(state, score=score, edges=edges, n_nodes=n_nodes), float(elbo)


@dataclass
class _TreeState:
    """One start owns its arrays. Only the barcode sweep mutates them in place."""

    score: float
    z: np.ndarray
    counts: np.ndarray
    edges: list
    n_nodes: int
    pooled: np.ndarray


def _try_single_barcode_tree_moves(search: _TreeSearch, state: _TreeState):
    """Run one sweep of screened single-barcode reassign, bud, and singleton-drop moves."""
    cur_score, z, counts = state.score, state.z, state.counts
    edges, n_nodes, pooled = state.edges, state.n_nodes, state.pooled
    mu_log_w, lp = search.offset_weights, search.log_prior
    a, b = search.alpha, search.beta
    conc, size_w = search.concentration, search.size_weight
    ll_brqs = search.by_barcode
    log_conc = math.log(conc)
    changed = False
    b_count, r_count, q_count, s_count = ll_brqs.shape
    k = int(z.max()) + 1
    base_prior = float(k * log_conc + size_w * sum(math.lgamma(int(c)) for c in counts))
    if k > 1 and len(edges) > 0:
        e_p_cur, e_c_cur, root_cur = postorder_arrays(edges, n_nodes)
        _, log_eps_cur, log_1m_cur = f81_vb_fit_rates(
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

        delta_ll, bud_upper_delta, screen_ok = screen_barcode_tree_move_serial(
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
                    elbos = score_barcode_move_candidates_par(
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
                    f81_vb_elbo_par(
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
                sc = score_tree_pool(p_t, zt, et, nt, mu_log_w, lp, a, b, conc, size_w)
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
                _, log_eps_cur, log_1m_cur = f81_vb_fit_rates(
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

    return _TreeState(cur_score, z, counts, edges, n_nodes, pooled), changed


def unique_split_sides(sides, k):
    """Take the first ten distinct proposals, ignoring complements for K=1."""
    seen = set()
    for side in sides:
        key = (~side if k == 1 and side[0] else side).tobytes()
        if key in seen:
            continue
        seen.add(key)
        yield side
        if len(seen) == 10:
            break


def span_proposals(z, chromosomes, member_grid, weights, log_prior, prior):
    """Rank contiguous spans once per eligible parent, on either offset grid."""
    mu_qr = broadcast_offset_log_weights_qr(weights)
    for group in range(int(z.max()) + 1):
        members = np.flatnonzero(z == group)
        if len(members) < 2:
            continue
        sides = ranked_span_splits(
            member_grid(members),
            chromosomes,
            mu_qr,
            log_prior,
            prior.concentration,
            prior.size_prior_weight,
        )
        yield group, members, sides


def _fixed_splits(search, state, group, members, sides):
    """Score candidate daughters against the same fixed-grid parent."""
    k = len(state.counts)
    edges, n_nodes = _attach_new_leaf(state.edges, k, group)
    for side in unique_split_sides(sides, k):
        z = state.z.copy()
        z[members[side]] = k
        extra = search.by_barcode[members[side]].sum(axis=0)
        pooled = np.concatenate([state.pooled, extra[:, :, None, :]], axis=2)
        if np.isfinite(extra).all():
            pooled[:, :, group] -= extra
        else:
            pooled[:, :, group] = search.by_barcode[members[~side]].sum(axis=0)
        score = score_tree_pool(
            pooled,
            z,
            edges,
            n_nodes,
            search.offset_weights,
            search.log_prior,
            search.alpha,
            search.beta,
            search.concentration,
            search.size_weight,
        )
        if score > state.score + 1e-4:
            yield _TreeState(score, z, np.bincount(z), edges, n_nodes, pooled)


def _try_clone_split_moves(search: _TreeSearch, state: _TreeState):
    """Accept the best improving segment split in the first qualifying parent."""
    mu_qr = broadcast_offset_log_weights_qr(search.offset_weights)
    for group in range(len(state.counts)):
        members = np.flatnonzero(state.z == group)
        if len(members) < 4:
            continue
        sides = ranked_segment_splits(search.grid, members, mu_qr, search.log_prior)
        moves = _fixed_splits(search, state, group, members, sides)
        best = max(moves, key=lambda move: move.score, default=None)
        if best is not None:
            return best, True
    return state, False


def _try_clone_merge_moves(search: _TreeSearch, state: _TreeState):
    """Evaluate pairwise clone merges in parallel and accept the best improving merge."""
    cur_score, z, counts = state.score, state.z, state.counts
    edges, n_nodes, pooled = state.edges, state.n_nodes, state.pooled
    mu_log_w, lp = search.offset_weights, search.log_prior
    a, b = search.alpha, search.beta
    conc, size_w = search.concentration, search.size_weight
    k = int(z.max()) + 1
    if k == 2:
        zt = np.zeros_like(z)
        p_m = pooled[:, :, :1, :] + pooled[:, :, 1:2, :]
        sc = score_tree_pool(p_m, zt, [], 1, mu_log_w, lp, a, b, conc, size_w)
        if sc > cur_score + 1e-4:
            return _TreeState(
                sc, zt, np.array([len(z)], dtype=np.int64), [], 1, p_m
            ), True
        return state, False

    if k < 2:
        return state, False
    candidates = (
        (c1, c2, _merge_tree_topology(edges, k, c2))
        for c1, c2 in combinations(range(k), 2)
    )
    winner = best_merge(
        candidates,
        pooled,
        counts,
        cur_score,
        mu_log_w,
        lp,
        alpha=a,
        beta=b,
        concentration=conc,
        size_weight=size_w,
        chunk_size=_TOPOLOGY_CHUNK_SIZE,
    )
    if winner is None:
        return state, False
    score, c1, c2, (edges, n_nodes) = winner
    merged = z.copy()
    merged[merged == c2] = c1
    merged[merged > c2] -= 1
    pooled_new = np.delete(pooled, c2, axis=2)
    pooled_new[:, :, c1, :] += pooled[:, :, c2, :]
    counts = np.bincount(merged, minlength=k - 1).astype(np.int64)
    return _TreeState(score, merged, counts, edges, n_nodes, pooled_new), True


def _initial_tree(search, z):
    """Compare optimized star and neighbor-joining seeds on the same partition."""
    k = int(z.max()) + 1
    edges, n_nodes = make_star_tree(k)
    state = _TreeState(
        -np.inf,
        z.copy(),
        np.bincount(z, minlength=k).astype(np.int64),
        edges,
        n_nodes,
        build_pooled_rqks(search.by_barcode, z, k),
    )
    best, elbo = search.optimize(state, edges, n_nodes)
    if k >= 4:
        nj_edges, nj_n = _make_nj_tree(
            state.pooled, search.offset_weights, search.log_prior
        )
        if nj_edges != edges:
            candidate, nj_elbo = search.optimize(state, nj_edges, nj_n)
            if nj_elbo > elbo + 1e-4:
                return candidate
    return best


MAX_TREE_ROUNDS = 8


def _refine_tree(search, state):
    for _ in range(MAX_TREE_ROUNDS):
        state, moved = _try_single_barcode_tree_moves(search, state)
        state, split = _try_clone_split_moves(search, state)
        state, merged = _try_clone_merge_moves(search, state)
        if not (moved or split or merged):
            break
        candidate, _ = search.optimize(state, state.edges, state.n_nodes)
        if candidate.score > state.score + 1e-4:
            state = candidate
    return state


def _fixed_span_pass(search, current, chromosomes, prior):
    """Compare all parents before restarting from the best improving split."""
    proposals = span_proposals(
        current.z,
        chromosomes,
        search.by_barcode.__getitem__,
        search.offset_weights,
        search.log_prior,
        prior,
    )
    moves = (
        move
        for group, members, sides in proposals
        for move in _fixed_splits(search, current, group, members, sides)
    )
    best = max(moves, key=lambda move: move.score, default=None)
    if best is None:
        return current
    # The barcode sweep mutates these arrays. Preserve the unpolished split.
    seed = replace(
        best, z=best.z.copy(), counts=best.counts.copy(), pooled=best.pooled.copy()
    )
    refined = _refine_tree(search, seed)
    return max((current, best, refined), key=lambda state: state.score)


def make_search(ll_grid, mu_log_w, prior, options):
    prior_opts = options.prior
    return _TreeSearch(
        grid=ll_grid,
        by_barcode=np.ascontiguousarray(ll_grid.transpose(1, 2, 0, 3)),
        offset_weights=mu_log_w,
        log_prior=np.log(prior),
        alpha=float(prior_opts.edge_prior_alpha),
        beta=float(prior_opts.edge_prior_beta),
        concentration=float(prior_opts.concentration),
        size_weight=float(prior_opts.size_prior_weight),
        threads=int(getattr(options, "threads", 1)),
    )


def fit_f81_clone_tree(
    ll_grid: np.ndarray,
    mu_log_w: np.ndarray,
    prior: np.ndarray,
    options,
    *,
    init_z: np.ndarray | None = None,
    chromosomes: tuple[str, ...] = (),
):
    """Jointly optimize clone partition ``z`` and unrooted F81 clone tree ``T``."""
    search = make_search(ll_grid, mu_log_w, prior, options)
    starts = [np.zeros(ll_grid.shape[1], dtype=np.int64)]
    if init_z is not None and int(np.max(init_z)) > 0:
        starts.append(np.asarray(init_z, dtype=np.int64))

    with numba_threads(search.threads):
        fits = (_refine_tree(search, _initial_tree(search, z)) for z in starts)
        best = max(fits, key=lambda state: state.score)
        if chromosomes:
            best = _fixed_span_pass(search, best, chromosomes, options.prior)
    return _summarize_tree(search, best.z, best.edges, best.n_nodes)


def _summarize_tree(search, z, edges, n_nodes):
    z_final, edges_final, n_final = _reorder_partition_and_tree(z, edges, n_nodes)
    elbo, eps, m_hat, seg_l0, seg_ltree, seg_sub_prob, bp = score_tree_vb(
        search.grid,
        search.offset_weights,
        search.log_prior,
        z_final,
        edges_final,
        n_final,
        alpha_prior=search.alpha,
        beta_prior=search.beta,
    )
    score_final = elbo + tree_partition_prior(
        z_final, search.concentration, search.size_weight
    )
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
    scores_bk=None,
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

    tree_clades = _tree_bipartition_clades(fit["edges"], k, fit["n_nodes"])
    counts = np.bincount(z, minlength=k).astype(np.int64)
    if scores_bk is None:
        lp = np.log(prior)
        n_nodes = fit["n_nodes"]
        e_p, e_c, root = fit["bp"][0], fit["bp"][1], fit["bp"][2]
        eps_fit = np.clip(fit["eps"], 1e-12, 1.0 - 1e-12)
        log_eps = np.log(eps_fit)
        log_1m = np.log1p(-eps_fit)

        ll_brqs = np.ascontiguousarray(ll_grid.transpose(1, 2, 0, 3))
        pooled_rqks = build_pooled_rqks(ll_brqs, z, k)
        with numba_threads(threads):
            scores_bk = score_clade_placements_par(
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
