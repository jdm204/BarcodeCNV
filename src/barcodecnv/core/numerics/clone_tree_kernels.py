"""Numba-compiled F81 belief-propagation and variational-Bayes kernels."""

from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np
from numba import config as numba_config
from numba import get_num_threads, njit, prange, set_num_threads

from .logmath import lae as _lae
from .logmath import lse1d_n as _lse1d_n
from .logmath import lse_add_n as _lse_add
from .logmath import offset_row as _offset_row


@contextmanager
def numba_threads(threads: int):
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


def build_pooled_rqks(ll_brqs: np.ndarray, z: np.ndarray, k: int) -> np.ndarray:
    _, r_count, q_count, s_count = ll_brqs.shape
    pooled = np.zeros((r_count, q_count, k, s_count), dtype=np.float64)
    for c in range(k):
        pooled[:, :, c, :] = ll_brqs[z == c].sum(axis=0)
    return pooled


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
def _lse_add3(a: np.ndarray, b: np.ndarray, c: np.ndarray, n: int) -> float:
    """Log triple inner product ``logsumexp(a[:n] + b[:n] + c[:n])``."""
    mx = -np.inf
    for i in range(n):
        v = a[i] + b[i] + c[i]
        if v > mx:
            mx = v
    if not math.isfinite(mx):
        return mx
    total = 0.0
    for i in range(n):
        d = a[i] + b[i] + c[i] - mx
        if d == 0.0:
            total += 1.0
        elif d > -45.0:
            total += math.exp(d)
    return mx + math.log(total)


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
def f81_bp_step(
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

        mu_r = _offset_row(mu_log_w, r)
        sl = _lse_add(ltree_q, mu_r, q_count)
        seg_ltree[r] = sl
        seg_l0[r] = _lse_add(l0_q, mu_r, q_count)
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
            if not math.isfinite(ltree_q[q]) or not math.isfinite(mu_r[q]):
                continue
            pq = math.exp(ltree_q[q] + mu_r[q] - sl)
            for ei in range(n_edges):
                m_hat[ei] += pq * m_q[q, ei]

    return seg_ltree, seg_l0, seg_sub_prob, m_hat, up, down, edge_msg


@njit(cache=True, nogil=True)
def _scale_observations(up, k_count):
    """Scale observed clone rows in place, preserving the log normaliser."""
    scale = 0.0
    for u in range(k_count):
        top = -np.inf
        for s in range(up.shape[1]):
            top = max(top, up[u, s])
        if not math.isfinite(top):
            return -np.inf
        scale += top
        for s in range(up.shape[1]):
            up[u, s] = math.exp(up[u, s] - top)
    return scale


@njit(cache=True, nogil=True, parallel=True)
def _scaled_pool(pooled_rqks):
    """Scale once across VB iterations or topologies, keeping logs for replay."""
    r_count, q_count, k_count, _ = pooled_rqks.shape
    scaled = np.empty(pooled_rqks.shape)
    scales = np.empty((r_count, q_count))
    for r in prange(r_count):
        for q in range(q_count):
            scaled[r, q] = pooled_rqks[r, q]
            scales[r, q] = _scale_observations(scaled[r, q], k_count)
    return scaled, scales


@njit(cache=True, nogil=True)
def _f81_scaled_q(
    up,
    down,
    msg,
    reset,
    cp,
    prior,
    parents,
    children,
    root,
    eps,
    keep,
    k_count,
    m,
    scale,
):
    """Score one slice and return posterior edge resets without exporting messages.

    Rescale small products only. A common factor cancels in the downward
    pass and contributes its log to the upward likelihood.
    A nonfinite return asks the caller to replay this slice in log space.
    """
    if not math.isfinite(scale):
        return -np.inf
    n, states = up.shape
    for u in range(n):
        # Use the downward scratch space to bound incoming message products.
        down[u, 0] = 1.0
        if u >= k_count:
            for s in range(states):
                up[u, s] = 1.0

    for e in range(len(parents)):
        p, c = parents[e], children[e]
        marginal = 0.0
        for s in range(states):
            marginal += prior[s] * up[c, s]
        z = eps[e] * marginal
        reset[e] = z
        if z < 1e-60:
            return -np.inf
        # Scaled observations are <= 1. By Jensen, exp(E log reset)
        # + exp(E log keep) <= 1, so every message lies in [z, 1].
        # The product of z bounds min/max from below even after rescaling.
        # Replay in log space before conflicting children risk underflow.
        down[p, 0] *= z
        if down[p, 0] < math.exp(-450.0):
            return -np.inf
        norm = 0.0
        for s in range(states):
            msg[e, s] = z + keep[e] * up[c, s]
            up[p, s] *= msg[e, s]
            norm += up[p, s]
        if norm < 1e-20:
            scale += math.log(norm)
            inv = 1.0 / norm
            for s in range(states):
                up[p, s] *= inv

    total = 0.0
    for s in range(states):
        down[root, s] = prior[s]
        total += prior[s] * up[root, s]
    if total < 1e-60:
        return -np.inf

    for e in range(len(parents) - 1, -1, -1):
        p, c = parents[e], children[e]
        norm = 0.0
        den = 0.0
        for s in range(states):
            joint = down[p, s] * up[p, s]
            den += joint
            cp[s] = joint / msg[e, s]
            norm += cp[s]
        if den < 1e-60 or norm < 1e-60:
            return -np.inf
        m[e] = min(1.0, reset[e] * norm / den)
        fac = keep[e] / norm
        for s in range(states):
            down[c, s] = fac * cp[s] + eps[e] * prior[s]
    return scale + math.log(total)


# A fresh fit evaluates every offset. Later iterations may omit at most
# Q * exp(-30) total probability per segment at the current edge weights.
_LOG_MASS_FLOOR = -30.0


@njit(cache=True)
def _update_rates(alpha, beta, log_eps, log_1m, previous_odds, iteration):
    """Bound log posterior mass changes for a fixed candidate tree.

    Each latent edge either resets or keeps. The range of changes in log
    weight over all histories is bounded by the sum of the per-edge ranges.
    Log normalization moves within those same extrema. Carry the bound
    forward even for skipped nodes so they can re-enter on later iterations.
    """
    span = 0.0
    for e in range(len(alpha)):
        ps = _digamma_scalar(alpha[e] + beta[e])
        log_eps[e] = _digamma_scalar(alpha[e]) - ps
        log_1m[e] = _digamma_scalar(beta[e]) - ps
        odds = log_eps[e] - log_1m[e]
        if iteration:
            span += abs(odds - previous_odds[e])
        previous_odds[e] = odds
    return span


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
    upper,
    span,
    scaled_pool=None,
    r=0,
):
    """Fused L1-cache upward+downward F81 BP pass for one segment r across all q."""
    q_count, k_count, s_count = pooled_r.shape
    prior = np.exp(log_prior)
    eps = np.exp(log_eps)
    keep = np.exp(log_1m)
    for q in range(q_count):
        upper[q] += span
        if upper[q] < _LOG_MASS_FLOOR:
            ltree_q[q] = -np.inf
            continue
        for attempt in range(2):
            for u in range(k_count):
                if scaled_pool is not None and attempt == 0:
                    for s in range(s_count):
                        up[u, s] = scaled_pool[0][r, q, u, s]
                elif u == delta_old_c:
                    for s in range(s_count):
                        up[u, s] = pool_old_r[q, s]
                elif u == delta_tgt_c:
                    for s in range(s_count):
                        up[u, s] = pooled_r[q, u, s] + ll_b_r[q, s]
                else:
                    for s in range(s_count):
                        up[u, s] = pooled_r[q, u, s]
            if attempt == 0:
                value = _f81_scaled_q(
                    up,
                    down,
                    edge_msg,
                    zv_arr,
                    cp_arr,
                    prior,
                    e_p,
                    e_c,
                    root,
                    eps,
                    keep,
                    k_count,
                    m_q[q],
                    _scale_observations(up, k_count)
                    if scaled_pool is None
                    else scaled_pool[1][r, q],
                )
                if math.isfinite(value):
                    ltree_q[q] = value
                    break
            else:
                for u in range(k_count, n_nodes):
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
            if upper[q] < _LOG_MASS_FLOOR:
                continue
            # Normalizing over retained nodes gives an upper bound.
            upper[q] = ltree_q[q] + mu_log_w[q] - sl
            pq = math.exp(upper[q])
            for ei in range(n_edges):
                m_local[ei] += pq * m_q[q, ei]
    return sl


@njit(cache=True, nogil=True)
def _f81_vb_elbo_serial_pruned(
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
    prune_below,
    scaled_pool=None,
):
    """Exact coordinate-ascent F81 VB ELBO in L1-cache with optional futility exit."""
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
            total += _lse_add(l0_q, _offset_row(mu_log_w, r), q_count)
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
    upper = np.zeros((r_count, q_count))
    old = np.zeros(n_edges)
    for it in range(max_iter):
        span = _update_rates(alpha, beta, log_eps, log_1m, old, it)
        m_hat.fill(0.0)

        seg_sum = 0.0
        for r in range(r_count):
            seg_sum += _f81_bp_iter_r(
                pooled_rqks[r],
                _offset_row(mu_log_w, r),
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
                upper[r],
                span,
                scaled_pool,
                r,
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
        if (
            it >= 2
            and math.isfinite(prev)
            and elbo < prune_below
            and (elbo - prev) < 3.0
        ):
            break
        prev = elbo
    return elbo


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
    return _f81_vb_elbo_serial_pruned(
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
        delta_old_c,
        delta_tgt_c,
        pool_old_rqs,
        ll_b_rqs,
        -np.inf,
    )


@njit(cache=True, nogil=True, parallel=True)
def f81_vb_fit_rates(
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
    scaled_pool=None,
):
    """Parallel F81 VB ELBO returning ``(elbo, log_eps, log_1m)``."""
    r_count, q_count, k_count, s_count = pooled_rqks.shape
    dummy = np.empty((r_count, q_count, s_count))
    if k_count <= 1 or n_edges == 0:
        elbo = _f81_vb_elbo_serial_pruned(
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
            -np.inf,
        )
        return elbo, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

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

    upper = np.zeros((r_count, q_count))
    old = np.zeros(n_edges)
    for it in range(max_iter):
        span = _update_rates(alpha, beta, log_eps, log_1m, old, it)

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
                _offset_row(mu_log_w, r),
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
                upper[r],
                span,
                scaled_pool,
                r,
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

    for ei in range(n_edges):
        ps = _digamma_scalar(alpha[ei] + beta[ei])
        log_eps[ei] = _digamma_scalar(alpha[ei]) - ps
        log_1m[ei] = _digamma_scalar(beta[ei]) - ps
    return elbo, log_eps, log_1m


@njit(cache=True, nogil=True, parallel=True)
def f81_vb_elbo_par(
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

    scaled_pool = _scaled_pool(pooled_rqks)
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

    upper = np.zeros((r_count, q_count))
    old = np.zeros(n_edges)
    for it in range(max_iter):
        span = _update_rates(alpha, beta, log_eps, log_1m, old, it)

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
                _offset_row(mu_log_w, r),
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
                upper[r],
                span,
                scaled_pool,
                r,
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


@njit(cache=True, nogil=True)
def _scaled_insertions(up, down, prior, barcode, rest, weights, scores, q):
    """Fill destination scores and return the independent log likelihood.

    The two scaled messages have arbitrary normalisers. Dividing their
    product by its sum gives the state posterior without this barcode.
    A tiny overlap requests log-space replay of the entire offset.
    """
    top = np.max(barcode)
    if not math.isfinite(top):
        return -np.inf
    independent = 0.0
    for s in range(len(prior)):
        weights[s] = math.exp(barcode[s] - top)
        independent += weights[s] * prior[s]
    if not independent > 1e-100:
        return -np.inf

    for tgt in range(scores.shape[0]):
        num = 0.0
        den = 0.0
        for s in range(len(prior)):
            joint = down[tgt, s] * up[tgt, s]
            num += joint * weights[s]
            den += joint
        if not (num > 1e-100 and den > 1e-60):
            return -np.inf
        scores[tgt, q] = rest + top + math.log(num / den)
    return rest + top + math.log(independent)


@njit(cache=True, nogil=True)
def _screen_barcode_segment(
    r,
    delta,
    pooled,
    remaining,
    barcode,
    old_c,
    old_size,
    mu_log_w,
    parents,
    children,
    n_nodes,
    root,
    log_prior,
    log_eps,
    log_1m,
    prior,
    eps,
    keep,
    scaled,
):
    """Write move deltas and return the bud bound, or NaN for an invalid stay."""
    _, q_count, k_count, s_count = pooled.shape
    n_edges = len(parents)
    up = np.empty((n_nodes, s_count))
    down = np.empty_like(up)
    edge_msg = np.empty((n_edges, s_count))
    reset = np.empty(n_edges)
    cp = np.empty(s_count)
    m = np.empty(n_edges)
    scores = np.empty((k_count, q_count))
    bud = np.empty(q_count)

    for q in range(q_count):
        # Reload the leave-one-out observations if scaling was unsafe.
        for attempt in range(0 if scaled else 1, 2):
            for u in range(k_count):
                for s in range(s_count):
                    if u == old_c:
                        up[u, s] = remaining[r, q, s] if old_size >= 2 else 0.0
                    else:
                        up[u, s] = pooled[r, q, u, s]
            if attempt == 0:
                scale = _scale_observations(up, k_count)
                rest = _f81_scaled_q(
                    up,
                    down,
                    edge_msg,
                    reset,
                    cp,
                    prior,
                    parents,
                    children,
                    root,
                    eps,
                    keep,
                    k_count,
                    m,
                    scale,
                )
                if not math.isfinite(rest):
                    continue
                independent = _scaled_insertions(
                    up, down, prior, barcode[r, q], rest, cp, scores, q
                )
                if not math.isfinite(independent):
                    continue
            else:
                for u in range(k_count, n_nodes):
                    for s in range(s_count):
                        up[u, s] = 0.0
                rest = _f81_up_down_q(
                    up,
                    down,
                    edge_msg,
                    reset,
                    cp,
                    log_prior,
                    parents,
                    children,
                    n_edges,
                    root,
                    log_eps,
                    log_1m,
                    False,
                    m,
                )
                for tgt in range(k_count):
                    scores[tgt, q] = _lse_add3(
                        down[tgt], up[tgt], barcode[r, q], s_count
                    )
                independent = rest + _lse_add(barcode[r, q], log_prior, s_count)
            if old_size >= 2:
                bud[q] = max(scores[old_c, q], independent)
            break

    mu_r = _offset_row(mu_log_w, r)
    stay = _lse_add(scores[old_c], mu_r, q_count)
    if not math.isfinite(stay):
        return np.nan
    for tgt in range(k_count):
        if tgt == old_c:
            delta[tgt] = 0.0
        else:
            value = _lse_add(scores[tgt], mu_r, q_count)
            delta[tgt] = value - stay if math.isfinite(value) else -1e18
    if old_size >= 2:
        value = _lse_add(bud, mu_r, q_count)
        if math.isfinite(value):
            return value - stay
    return 0.0


@njit(cache=True, nogil=True)
def _screen_probabilities(log_prior, log_eps, log_1m):
    # Avoid launching parallel loops over the handful of states and edges.
    return np.exp(log_prior), np.exp(log_eps), np.exp(log_1m)


@njit(cache=True, nogil=True, parallel=True)
def screen_barcode_tree_move(
    pooled_rqks,
    pool_old_rqs,
    ll_b_rqs,
    old_c,
    old_size,
    mu_log_w,
    log_prior,
    e_p,
    e_c,
    n_edges,
    n_nodes,
    root,
    log_eps,
    log_1m,
    scaled=True,
    parallel=True,
):
    """Fixed-edge F81 screen across destinations and budding, in segment order."""
    r_count, _, k_count, _ = pooled_rqks.shape
    prior, eps, keep = _screen_probabilities(log_prior, log_eps, log_1m)
    inputs = (
        pooled_rqks,
        pool_old_rqs,
        ll_b_rqs,
        old_c,
        old_size,
        mu_log_w,
        e_p[:n_edges],
        e_c[:n_edges],
        n_nodes,
        root,
        log_prior,
        log_eps,
        log_1m,
        prior,
        eps,
        keep,
        scaled,
    )
    deltas = np.empty((r_count, k_count))
    buds = np.empty(r_count)
    if r_count < 16 or not parallel:
        for r in range(r_count):
            buds[r] = _screen_barcode_segment(r, deltas[r], *inputs)
    else:
        for r in prange(r_count):
            buds[r] = _screen_barcode_segment(r, deltas[r], *inputs)

    # Preserve the serial addition order and stop at the first invalid stay.
    delta_ll = np.empty(k_count)
    for tgt in range(k_count):
        delta_ll[tgt] = 0.0
    bud_upper_delta = 0.0
    for r in range(r_count):
        if math.isnan(buds[r]):
            return delta_ll, bud_upper_delta, False
        for tgt in range(k_count):
            delta_ll[tgt] += deltas[r, tgt]
        bud_upper_delta += buds[r]
    return delta_ll, bud_upper_delta, True


@njit(cache=True, nogil=True, parallel=True)
def score_barcode_move_candidates_par(
    pooled_rqks,
    pool_old_rqs,
    ll_b_rqs,
    old_c,
    cand_tgts,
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
    """Score a shortlisted set of same-topology barcode move targets in parallel."""
    m_count = len(cand_tgts)
    elbos = np.full(m_count, -np.inf)
    for i in prange(m_count):
        elbos[i] = _f81_vb_elbo_serial_pruned(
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
            cand_tgts[i],
            pool_old_rqs,
            ll_b_rqs,
            -np.inf,
        )
    return elbos


@njit(cache=True, nogil=True, parallel=True)
def score_merge_candidates_par(
    pooled_rqks,
    c1_arr,
    c2_arr,
    e_p_batch,
    e_c_batch,
    n_edges_batch,
    n_nodes_batch,
    root_batch,
    prune_batch,
    mu_log_w,
    log_prior,
    alpha_prior,
    beta_prior,
    max_iter,
    tol,
):
    """Score all pairwise clone merges in parallel with zero Python tensor copying."""
    m_count = len(c1_arr)
    r_count, q_count, k_count, s_count = pooled_rqks.shape
    dummy = np.empty((r_count, q_count, s_count))
    out = np.full(m_count, -np.inf)
    for m in prange(m_count):
        c1 = c1_arr[m]
        c2 = c2_arr[m]
        p_m = np.empty((r_count, q_count, k_count - 1, s_count))
        for r in range(r_count):
            for q in range(q_count):
                for c in range(k_count - 1):
                    src = c if c < c2 else c + 1
                    for s in range(s_count):
                        p_m[r, q, c, s] = pooled_rqks[r, q, src, s]
                for s in range(s_count):
                    p_m[r, q, c1, s] += pooled_rqks[r, q, c2, s]
        ne = n_edges_batch[m]
        out[m] = _f81_vb_elbo_serial_pruned(
            p_m,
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
            prune_batch[m],
        )
    return out


@njit(cache=True, nogil=True, parallel=True)
def score_topologies_batch_par(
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
    prune_below,
):
    """Score a batch of M candidate topologies on a fixed pooled tensor in parallel."""
    m_count = len(n_edges_batch)
    r_count, q_count, _, s_count = pooled_rqks.shape
    scaled_pool = _scaled_pool(pooled_rqks)
    dummy = np.empty((r_count, q_count, s_count))
    out = np.empty(m_count)
    for m in prange(m_count):
        ne = n_edges_batch[m]
        out[m] = _f81_vb_elbo_serial_pruned(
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
            prune_below,
            scaled_pool,
        )
    return out


@njit(cache=True, nogil=True, parallel=True)
def score_clade_placements_par(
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

            mu_r = _offset_row(mu_log_w, r)
            sl = _lse_add(ltree_q, mu_r, q_count)
            if math.isfinite(sl):
                for q in range(q_count):
                    log_post_q[q] = (ltree_q[q] + mu_r[q]) - sl
            else:
                for q in range(q_count):
                    log_post_q[q] = mu_r[q]
            for c in range(k_count):
                for q in range(q_count):
                    pred_c_q[q] = pred_qc[q, c]
                local_scores[c] += _lse_add(log_post_q, pred_c_q, q_count)

        for c in range(k_count):
            scores_bk[bi, c] = local_scores[c]
    return scores_bk
