"""F81 variational inference for a fixed partition and topology."""

import math
from dataclasses import dataclass
from itertools import batched
from typing import NamedTuple

import numpy as np
from scipy.special import betaln, digamma, gammaln, logsumexp

from .clone_tree_kernels import (
    f81_bp_step,
    f81_vb_elbo_par,
    score_merge_candidates_par,
    score_topologies_batch_par,
)
from .quadrature_rules import (
    as_kernel_offset_log_weights,
    broadcast_offset_log_weights_qr,
)

# Convergence within one fit and acceptance between fits are independent.
VB_MAX_ITERATIONS = 15
VB_TOLERANCE = 1e-4
MIN_MOVE_GAIN = 1e-4
MIN_SEGMENT_DAUGHTER = 2
PRUNE_GAP = 15.0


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


@dataclass(frozen=True)
class PartitionPrior:
    """Log prior K log(concentration) + size_weight sum(log Gamma(n_k)).

    Keep the vectorized reduction for whole partitions and scalar arithmetic
    for incremental moves. Their rounding order matters for near ties.
    """

    concentration: float
    size_weight: float

    def for_membership(self, z: np.ndarray) -> float:
        counts = np.bincount(z)
        counts = counts[counts > 0]
        return float(
            len(counts) * np.log(self.concentration)
            + self.size_weight * gammaln(counts).sum()
        )

    def for_counts(self, counts: np.ndarray) -> float:
        """Score a dense vector of positive clone sizes in clone order."""
        return float(
            len(counts) * math.log(self.concentration)
            + self.size_weight * sum(math.lgamma(int(c)) for c in counts)
        )

    def move_delta(self, source: int, destination: int) -> float:
        """Move one barcode from a non-singleton. Zero denotes a new daughter."""
        shrink = math.lgamma(source - 1) - math.lgamma(source)
        if destination == 0:
            return math.log(self.concentration) + self.size_weight * shrink
        grow = math.lgamma(destination + 1) - math.lgamma(destination)
        return self.size_weight * (shrink + grow)

    def apply_merge(self, score: float, first: int, second: int) -> float:
        """Add the merge prior change to a prior score or likelihood gain."""
        return (
            score
            - math.log(self.concentration)
            + self.size_weight
            * (math.lgamma(first + second) - math.lgamma(first) - math.lgamma(second))
        )

    def split_deltas(self, parent: int) -> np.ndarray:
        """Prior changes for daughter sizes 1 through parent - 1."""
        size = np.arange(1, parent)
        return math.log(self.concentration) + self.size_weight * (
            gammaln(size) + gammaln(parent - size) - gammaln(parent)
        )


def tree_partition_prior(z, concentration: float, size_weight: float) -> float:
    return PartitionPrior(concentration, size_weight).for_membership(z)


@dataclass(frozen=True)
class TreeMessages:
    """Final VB messages with zero-based edges in bottom-up traversal order."""

    parents: np.ndarray
    children: np.ndarray
    root: int
    up: np.ndarray
    down: np.ndarray


class TreeScore(NamedTuple):
    """Edge estimates follow message postorder. A single clone has no messages."""

    elbo: float
    reset_probabilities: np.ndarray
    expected_events: np.ndarray
    log_clonal: np.ndarray
    log_subclonal: np.ndarray
    subclonal_probability: np.ndarray
    messages: TreeMessages | None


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
    max_iter: int = VB_MAX_ITERATIONS,
    tol: float = VB_TOLERANCE,
) -> TreeScore:
    """Keep final VB messages. Recompute segment probabilities at mean reset rates."""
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
        return TreeScore(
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
    messages = None

    mu_rq = as_kernel_offset_log_weights(mu_log_w, r_count)
    for _ in range(max_iter):
        psi_sum = digamma(alpha + beta)
        log_eps = digamma(alpha) - psi_sum
        log_1m = digamma(beta) - psi_sum
        seg_ltree, seg_l0, seg_sub_prob, m_hat, up, down, _ = f81_bp_step(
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
        messages = TreeMessages(e_p, e_c, root, up, down)
        if abs(elbo - prev) < tol:
            break
        prev = elbo

    eps = alpha / (alpha + beta)
    # Recompute exact per-segment posterior subclonal probability at posterior mean eps
    seg_ltree_e, seg_l0_e, seg_sub_prob_e, _, _, _, _ = f81_bp_step(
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
    return TreeScore(elbo, eps, m_hat, seg_l0_e, seg_ltree_e, seg_sub_prob_e, messages)


def neighbor_joining_edges(pooled_rqks, mu_log_w, log_prior):
    """Join four or more clones by average posterior state disagreement."""
    r_count, _, k, _ = pooled_rqks.shape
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
    return edges


def score_tree_pool(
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
        f81_vb_elbo_par(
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
            VB_MAX_ITERATIONS,
            VB_TOLERANCE,
        )
    )
    return elbo + tree_partition_prior(z_cur, conc, size_w)


def ranked_segment_splits(ll_grid, members, mu_qr, lp):
    """Yield positive-gain two-state proposals with at least two members per side."""
    m_cnt = len(members)
    r_idx = np.arange(ll_grid.shape[2])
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
        np.where(np.isfinite(ll0[:, :, None]), safe_sub - safe_ll0[:, :, None], 1.0),
        0.0,
    )
    gain_rs = pos_diff.sum(axis=0)
    n_pos = better.sum(axis=0)
    gain_rs[r_idx, s0_r] = -1.0
    smaller = np.minimum(n_pos, m_cnt - n_pos)
    gain_rs[smaller < MIN_SEGMENT_DAUGHTER] = -1.0
    best_s2 = np.argmax(gain_rs, axis=1)
    seg_gain = gain_rs[r_idx, best_s2]
    ranked_r = np.argsort(seg_gain)[::-1]
    for r in ranked_r:
        if seg_gain[r] <= 0:
            break
        yield better[:, r, int(best_s2[r])]


def ranked_span_splits(
    grid, chromosomes, log_weights, log_prior, concentration, size_weight
):
    """Propose a common alternative state across adjacent segments of one chromosome.

    Condition on the parent MAP state and offset per segment for ranking only.
    At each split size the best subset is a prefix in descending gain order.
    Return the best positive side per span for full tree scoring.
    """
    b, r, _, s = grid.shape
    if b < 2 or not r:
        return
    parent = grid.sum(axis=0) + log_prior + log_weights.T[:, :, None]
    offset, state = np.divmod(parent.reshape(r, -1).argmax(axis=1), s)
    delta = grid[:, np.arange(r), offset, :]
    delta -= delta[:, np.arange(r), state, None]
    penalty = PartitionPrior(concentration, size_weight).split_deltas(b)
    candidates = {}
    for start in range(r):
        total = np.zeros((b, s))
        for stop in range(start, r):
            if chromosomes[start] != chromosomes[stop]:
                break
            total += delta[:, stop]
            order = np.argsort(-total, axis=0)
            gains = (
                np.take_along_axis(total, order, axis=0).cumsum(axis=0)[:-1]
                + penalty[:, None]
            )
            i, j = np.unravel_index(gains.argmax(), gains.shape)
            gain = gains[i, j]
            if gain > 0:
                key = tuple(sorted(order[: i + 1, j]))
                candidates[key] = max(gain, candidates.get(key, 0.0))
    for key in sorted(candidates, key=candidates.get, reverse=True):
        side = np.zeros(b, dtype=bool)
        side[list(key)] = True
        yield side


def pack_topologies(cand_list):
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


def score_topology_chunk(
    cands,
    prune_below: float,
    pooled_rqks: np.ndarray,
    mu_log_w: np.ndarray,
    log_prior: np.ndarray,
    alpha_prior: float,
    beta_prior: float,
):
    """Score one fixed-size chunk of candidate topologies against a fixed prune bound."""
    ep_b, ec_b, ne_b, nn_b, r_b = pack_topologies(cands)
    elbos = score_topologies_batch_par(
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
        VB_MAX_ITERATIONS,
        VB_TOLERANCE,
        prune_below,
    )
    best_idx = int(np.argmax(elbos))
    ce, cn = cands[best_idx]
    return ce, cn, float(elbos[best_idx])


def best_merge(
    candidates,
    pooled,
    counts,
    current_score,
    weights,
    log_prior,
    *,
    alpha,
    beta,
    concentration,
    size_weight,
    chunk_size,
):
    """Score pairs in bounded batches. Stable ties preserve candidate order."""
    prior = PartitionPrior(concentration, size_weight)
    base = prior.for_counts(counts)
    offsets = as_kernel_offset_log_weights(weights, pooled.shape[0])
    best = None
    threshold = current_score + MIN_MOVE_GAIN
    for chunk in batched(candidates, chunk_size, strict=False):
        left, right, trees = zip(*chunk)
        priors = np.empty(len(chunk))
        for i, (c1, c2, _) in enumerate(chunk):
            n1, n2 = int(counts[c1]), int(counts[c2])
            priors[i] = prior.apply_merge(base, n1, n2)
        prune = (
            current_score - priors - PRUNE_GAP
            if math.isfinite(current_score)
            else np.full(len(chunk), -np.inf)
        )
        scores = (
            score_merge_candidates_par(
                pooled,
                np.asarray(left, dtype=np.int64),
                np.asarray(right, dtype=np.int64),
                *pack_topologies(trees),
                prune,
                offsets,
                log_prior,
                alpha,
                beta,
                VB_MAX_ITERATIONS,
                VB_TOLERANCE,
            )
            + priors
        )
        idx = int(np.argmax(scores))
        if scores[idx] > threshold:
            threshold = float(scores[idx])
            best = (threshold, *chunk[idx])
    return best
