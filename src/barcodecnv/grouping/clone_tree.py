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
    screen_barcode_tree_move,
)
from ..core.numerics.quadrature_rules import (
    as_kernel_offset_log_weights,
    broadcast_offset_log_weights_qr,
)
from ..core.numerics.tree_scoring import (
    MIN_MOVE_GAIN,
    MIN_SEGMENT_DAUGHTER,
    PRUNE_GAP,
    VB_MAX_ITERATIONS,
    VB_TOLERANCE,
    PartitionPrior,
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
    _resolve_barcode_clade_placement,
    _tree_bipartition_clades,
    single_clone_placements,
    tree_edge_component,
)
from .partition_fit import TreeFit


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
    prune_gap: float = PRUNE_GAP,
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
        thresh = (best_elbo + MIN_MOVE_GAIN) if best_hit is None else best_score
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
        return edges, n_nodes, res.elbo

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
                VB_MAX_ITERATIONS,
                VB_TOLERANCE,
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
                float(best_elbo - PRUNE_GAP) if math.isfinite(best_elbo) else -np.inf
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
                                (best_elbo + MIN_MOVE_GAIN)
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
                thresh = (
                    (best_elbo + MIN_MOVE_GAIN) if best_spr is None else best_spr_elbo
                )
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
    return best_edges, best_n, best_res.elbo


def reorder_partition_and_tree(z, edges, n_nodes):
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
class TreeCandidate:
    """Zero-based partition and topology independent of the offset grid."""

    z: np.ndarray
    edges: list[tuple[int, int]]
    n_nodes: int

    def reordered(self) -> TreeCandidate:
        return TreeCandidate(
            *reorder_partition_and_tree(self.z, self.edges, self.n_nodes)
        )

    def splits(self, pooled, group, members, sides, sum_members):
        """Offer daughters in ranking order without modifying the parent pool."""
        k = pooled.shape[2]
        edges, nodes = _attach_new_leaf(self.edges, k, group)
        for side in unique_split_sides(sides, k):
            z = self.z.copy()
            z[members[side]] = k
            extra = sum_members(members[side])
            values = np.concatenate([pooled, extra[:, :, None, :]], axis=2)
            if np.isfinite(extra).all():
                values[:, :, group] -= extra
            else:
                # An impossible daughter state cannot be subtracted from -inf.
                values[:, :, group] = sum_members(members[~side])
            yield TreeCandidate(z, edges, nodes), values

    def merge_topologies(self):
        """Enumerate topology changes without copying a pool for every pair."""
        k = int(self.z.max()) + 1
        for first, second in combinations(range(k), 2):
            yield first, second, _merge_tree_topology(self.edges, k, second)

    def merged_tree(self, first, second, topology):
        """Relabel a merge without materializing its likelihood tensor."""
        z = self.z.copy()
        z[z == second] = first
        z[z > second] -= 1
        return TreeCandidate(z, *topology)

    def merged(self, pooled, first, second, topology):
        """Materialize one merge, leaving the incumbent intact."""
        values = np.delete(pooled, second, axis=2)
        values[:, :, first] += pooled[:, :, second]
        return self.merged_tree(first, second, topology), values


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

    def state_for(self, tree: TreeCandidate, pooled: np.ndarray) -> _TreeState:
        """Score a projected pool on this grid and own a mutable membership copy."""
        score = score_tree_pool(
            pooled,
            tree.z,
            tree.edges,
            tree.n_nodes,
            self.offset_weights,
            self.log_prior,
            self.alpha,
            self.beta,
            self.concentration,
            self.size_weight,
        )
        return _TreeState(
            score, tree.z.copy(), np.bincount(tree.z), tree.edges, tree.n_nodes, pooled
        )

    def improve_topology(self, state: _TreeState) -> _TreeState:
        candidate, _ = self.optimize(state, state.edges, state.n_nodes)
        return candidate if candidate.score > state.score + MIN_MOVE_GAIN else state

    def optimize(self, state, edges, n_nodes):
        pooled = state.pooled.view()
        pooled.flags.writeable = False
        edges, n_nodes, elbo = optimize_topology(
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

    @property
    def tree(self) -> TreeCandidate:
        return TreeCandidate(self.z, self.edges, self.n_nodes)


# Recheck on the log path well inside the 1e-4 final acceptance tolerance.
_SCREEN_REPLAY_ATOL = 1e-8


def barcode_sweep(search: _TreeSearch, state: _TreeState, *, members=None):
    """Try reassignments, buds and singleton drops for the given source barcodes.

    Membership labels can change during the sweep. Source indices stay fixed.
    """
    cur_score, z, counts = state.score, state.z, state.counts
    edges, n_nodes, pooled = state.edges, state.n_nodes, state.pooled
    mu_log_w, lp = search.offset_weights, search.log_prior
    a, b = search.alpha, search.beta
    conc, size_w = search.concentration, search.size_weight
    ll_brqs = search.by_barcode
    prior = PartitionPrior(conc, size_w)
    changed = False
    b_count, r_count, q_count, s_count = ll_brqs.shape
    k = int(z.max()) + 1
    base_prior = prior.for_counts(counts)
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
            VB_MAX_ITERATIONS,
            VB_TOLERANCE,
        )
    else:
        e_p_cur = np.empty(0, dtype=np.int64)
        e_c_cur = np.empty(0, dtype=np.int64)
        root_cur = 0
        log_eps_cur = np.empty(0, dtype=np.float64)
        log_1m_cur = np.empty(0, dtype=np.float64)

    dummy_pool_old = np.empty((r_count, q_count, s_count), dtype=np.float64)

    sources = range(b_count) if members is None else members
    for bi in sources:
        old_c = int(z[bi])
        old_size = int(counts[old_c])
        ll_b = ll_brqs[bi]
        best_move = None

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

        screen_args = (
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

        # Singleton drops are ranked, including ties for the last shortlist
        # place. Keep their log arithmetic and replay borderline cutoffs too.
        parallel = search.threads > 1
        delta_ll, bud_upper_delta, screen_ok = screen_barcode_tree_move(
            *screen_args, old_size >= 2, parallel
        )
        if old_size >= 2:
            thr_reassign = -8.0 if old_size <= 2 else -4.0
            thr_bud = -6.0 if old_size <= 2 else -2.0
            bud_prior_delta = prior.move_delta(old_size, 0)
            delta_priors = {
                tgt: prior.move_delta(old_size, int(counts[tgt]))
                for tgt in range(k)
                if tgt != old_c
            }
            if screen_ok and (
                abs(bud_upper_delta + bud_prior_delta - thr_bud) < _SCREEN_REPLAY_ATOL
                or any(
                    abs(float(delta_ll[tgt]) + d_prior - thr_reassign)
                    < _SCREEN_REPLAY_ATOL
                    for tgt, d_prior in delta_priors.items()
                )
            ):
                delta_ll, bud_upper_delta, screen_ok = screen_barcode_tree_move(
                    *screen_args, False, parallel
                )
            if k >= 2:
                cand_tgts = [
                    tgt
                    for tgt, d_prior in delta_priors.items()
                    if not screen_ok or float(delta_ll[tgt]) + d_prior > thr_reassign
                ]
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
                        VB_MAX_ITERATIONS,
                        VB_TOLERANCE,
                    )
                    for tgt, elbo_t in zip(cand_tgts, elbos):
                        sc = float(elbo_t) + base_prior + delta_priors[tgt]
                        if sc > cur_score + MIN_MOVE_GAIN and (
                            best_move is None or sc > best_move[0]
                        ):
                            best_move = (sc, "reassign", tgt, edges, n_nodes)

            # Budding directly off own clone (screened by fixed-edge upper bound)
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
                        VB_MAX_ITERATIONS,
                        VB_TOLERANCE,
                    )
                )
                sc_b = elbo_b + base_prior + bud_prior_delta
                if sc_b > cur_score + MIN_MOVE_GAIN and (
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
                approx_gain = prior.apply_merge(float(delta_ll[tgt]), 1, cnt_t)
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
                if sc > cur_score + MIN_MOVE_GAIN and (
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
            base_prior = prior.for_counts(counts)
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
                    VB_MAX_ITERATIONS,
                    VB_TOLERANCE,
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

    def sum_members(indices):
        return search.by_barcode[indices].sum(axis=0)

    for tree, values in state.tree.splits(
        state.pooled, group, members, sides, sum_members
    ):
        candidate = search.state_for(tree, values)
        if candidate.score > state.score + MIN_MOVE_GAIN:
            yield candidate


def _try_clone_split_moves(search: _TreeSearch, state: _TreeState):
    """Accept the best improving segment split in the first qualifying parent."""
    mu_qr = broadcast_offset_log_weights_qr(search.offset_weights)
    for group in range(len(state.counts)):
        members = np.flatnonzero(state.z == group)
        if len(members) < 2 * MIN_SEGMENT_DAUGHTER:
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
    pooled = state.pooled
    mu_log_w, lp = search.offset_weights, search.log_prior
    a, b = search.alpha, search.beta
    conc, size_w = search.concentration, search.size_weight
    k = int(z.max()) + 1
    if k == 2:
        zt = np.zeros_like(z)
        p_m = pooled[:, :, :1, :] + pooled[:, :, 1:2, :]
        sc = score_tree_pool(p_m, zt, [], 1, mu_log_w, lp, a, b, conc, size_w)
        if sc > cur_score + MIN_MOVE_GAIN:
            return _TreeState(
                sc, zt, np.array([len(z)], dtype=np.int64), [], 1, p_m
            ), True
        return state, False

    if k < 2:
        return state, False
    tree = state.tree
    winner = best_merge(
        tree.merge_topologies(),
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
    score, first, second, topology = winner
    merged, values = tree.merged(pooled, first, second, topology)
    return _TreeState(
        score, merged.z, np.bincount(merged.z), merged.edges, merged.n_nodes, values
    ), True


def initial_tree(search: _TreeSearch, z: np.ndarray) -> _TreeState:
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
            if nj_elbo > elbo + MIN_MOVE_GAIN:
                return candidate
    return best


MAX_TREE_ROUNDS = 8


def _refine_tree(search, state):
    for _ in range(MAX_TREE_ROUNDS):
        state, moved = barcode_sweep(search, state)
        state, split = _try_clone_split_moves(search, state)
        state, merged = _try_clone_merge_moves(search, state)
        if not (moved or split or merged):
            break
        state = search.improve_topology(state)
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


def make_search(ll_grid, mu_log_w, prior, options) -> _TreeSearch:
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
        fits = (_refine_tree(search, initial_tree(search, z)) for z in starts)
        best = max(fits, key=lambda state: state.score)
        if chromosomes:
            best = _fixed_span_pass(search, best, chromosomes, options.prior)
    return summarize_tree(search, best.tree)


def summarize_tree(search: _TreeSearch, tree: TreeCandidate) -> TreeFit:
    final = tree.reordered()
    vb = score_tree_vb(
        search.grid,
        search.offset_weights,
        search.log_prior,
        final.z,
        final.edges,
        final.n_nodes,
        alpha_prior=search.alpha,
        beta_prior=search.beta,
    )
    return TreeFit.from_score(
        final.z,
        final.edges,
        final.n_nodes,
        vb,
        tree_partition_prior(final.z, search.concentration, search.size_weight),
    )


def tree_clade_placement(
    ll_grid: np.ndarray,
    mu_log_w: np.ndarray,
    prior: np.ndarray,
    fit: TreeFit,
    barcodes,
    *,
    scores_bk=None,
    placement_odds: float = 10.0,
    threads: int = 1,
) -> pd.DataFrame:
    """Prior-free leave-one-out predictive clone and clade placement on the F81 tree."""
    _, b_count, _, _ = ll_grid.shape
    z = np.asarray(fit.membership, dtype=np.int64)
    k = fit.n_groups
    log_odds = float(np.log(placement_odds))

    if k <= 1:
        return single_clone_placements(barcodes)

    tree_clades = _tree_bipartition_clades(fit.edges, k, fit.n_nodes)
    counts = np.bincount(z, minlength=k).astype(np.int64)
    if scores_bk is None:
        lp = np.log(prior)
        n_nodes = fit.n_nodes
        messages = fit.messages
        assert messages is not None
        e_p, e_c, root = messages.parents, messages.children, messages.root
        eps_fit = np.clip(fit.reset_probabilities, 1e-12, 1.0 - 1e-12)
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
