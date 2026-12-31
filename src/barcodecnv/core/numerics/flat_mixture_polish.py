"""Numba-compiled coordinate-ascent polishing kernels for flat subclonal mixtures."""

import math

import numpy as np
from numba import njit, prange

from .flat_mixture_kernels import (
    _argsort_desc_stable,
    _score_single_segment_move_exact,
)
from .logmath import lae as _lae
from .logmath import lse1d as _lse1d
from .logmath import offset_row as _offset_row


# Inline the quadrature loops so the standard rule sizes are compile-time
# constants. The state shortlist and the order of products stay unchanged.
@njit(inline="always")
def _scaled_pairs(rows, k, prior, order, p2, one_m_p2, weights2, t2, nodes):
    v = 0.0
    for i in range(min(len(prior), 6)):
        a = order[i]
        for j in range(i + 1, min(len(prior), 6)):
            b = order[j]
            for h in range(nodes):
                t2[h] = weights2[h]
            for c in range(k):
                x, y = rows[c, a], rows[c, b]
                for h in range(nodes):
                    t2[h] *= one_m_p2[h] * x + p2[h] * y
            v += prior[a] * prior[b] * t2.sum()
    return v


@njit(inline="always")
def _scaled_triples(rows, k, prior, order, p3, weights3, t3, nodes):
    v = 0.0
    for i in range(min(len(prior), 5)):
        a = order[i]
        for j in range(i + 1, min(len(prior), 5)):
            b = order[j]
            for third in range(j + 1, min(len(prior), 5)):
                d = order[third]
                for h in range(nodes):
                    t3[h] = weights3[h]
                for c in range(k):
                    x, y, z = rows[c, a], rows[c, b], rows[c, d]
                    for h in range(nodes):
                        t3[h] *= p3[h, 0] * x + p3[h, 1] * y + p3[h, 2] * z
                v += prior[a] * prior[b] * prior[d] * t3.sum()
    return v


@njit(cache=True, nogil=True)
def _scaled_mixture(
    rows,
    k,
    prior,
    w2,
    w3,
    w_root,
    eta,
    inv2,
    inv3,
    p2,
    one_m_p2,
    p3,
    weights2,
    weights3,
    order,
    n_modes,
    t2,
    t3,
    root,
):
    """Integrate the same shortlisted mixtures on rows scaled to a maximum of one.

    Each quadrature component is a product of convex combinations. It
    cannot grow, so small terms can never become large in later rows.
    The caller replays tiny totals with the log-domain reference scorer.
    """
    n = len(prior)
    val = 0.0
    if w2 > 0.0:
        if len(p2) == 6:
            v = _scaled_pairs(rows, k, prior, order, p2, one_m_p2, weights2, t2, 6)
        else:
            v = _scaled_pairs(
                rows, k, prior, order, p2, one_m_p2, weights2, t2, len(p2)
            )
        val += w2 * inv2 * v
    if w3 > 0.0 and k >= 3 and n_modes >= 3:
        if len(t3) == 9:
            v = _scaled_triples(rows, k, prior, order, p3, weights3, t3, 9)
        else:
            v = _scaled_triples(rows, k, prior, order, p3, weights3, t3, len(t3))
        val += w3 * inv3 * v
    if w_root > 0.0:
        for j in range(n):
            root[j] = prior[j]
        for c in range(k):
            m = 0.0
            for j in range(n):
                m += prior[j] * rows[c, j]
            for j in range(n):
                root[j] *= (1 - eta) * rows[c, j] + eta * m
        val += w_root * root.sum()
    return val


@njit(cache=True, nogil=True)
def _compute_partition_invariant_l0(pool, k_c, mu_log_w, log_prior):
    """Compute partition-invariant clonal likelihood totals across (r, q)."""
    r_count, q_count, _, s_count = pool.shape
    mx_tot = np.empty((r_count, q_count))
    q_l0 = np.empty((r_count, q_count))
    l0_r_arr = np.empty(r_count)
    tot_tmp = np.empty(s_count)
    for r in range(r_count):
        mu_r = _offset_row(mu_log_w, r)
        for q in range(q_count):
            for s in range(s_count):
                tot_tmp[s] = 0.0
            for c in range(k_c):
                for s in range(s_count):
                    tot_tmp[s] += pool[r, q, c, s]
            mt = -np.inf
            ml0 = -np.inf
            for s in range(s_count):
                if tot_tmp[s] > mt:
                    mt = tot_tmp[s]
                v = tot_tmp[s] + log_prior[s]
                if v > ml0:
                    ml0 = v
            mx_tot[r, q] = mt
            if np.isfinite(ml0):
                ss = 0.0
                for s in range(s_count):
                    ss += math.exp(tot_tmp[s] + log_prior[s] - ml0)
                q_l0[r, q] = mu_r[q] + ml0 + math.log(ss)
            else:
                q_l0[r, q] = -np.inf
        l0_r_arr[r] = _lse1d(q_l0[r])
    return mx_tot, q_l0, l0_r_arr


@njit(cache=True, nogil=True)
def _refresh_rq_base_stats(
    pool,
    r,
    q,
    k_c,
    log_prior,
    clone_max,
    clone_arg,
    sum_max_rq,
):
    """Recompute per-clone maxima and modes for (r, q)."""
    s_count = len(log_prior)
    smax = 0.0
    for c in range(k_c):
        cm = -np.inf
        for s in range(s_count):
            v = pool[r, q, c, s]
            if v > cm:
                cm = v
        clone_max[r, q, c] = cm
        smax += cm
        bc = -np.inf
        ac = 0
        for s in range(s_count):
            val = pool[r, q, c, s] - cm + log_prior[s]
            if val > bc:
                bc = val
                ac = s
        clone_arg[r, q, c] = ac
    sum_max_rq[r, q] = smax


@njit(cache=True, nogil=True)
def _select_best_target(
    old_c,
    old_size,
    k_c,
    n_targets,
    sc,
    base_prior,
    conc_log,
    size_w,
    counts,
    lmix_totals,
):
    """Select the improving move target combining likelihood and CRP prior."""
    best_sc = sc
    best_g = -1
    lg_old = math.lgamma(float(old_size))
    lg_old_m1 = math.lgamma(float(old_size - 1)) if old_size > 1 else 0.0
    for g in range(n_targets):
        if g == old_c:
            continue
        if old_size == 1:
            cnt_g = float(counts[g])
            prior_g = (
                base_prior
                - conc_log
                + size_w * (math.lgamma(cnt_g + 1.0) - math.lgamma(cnt_g))
            )
        elif g < k_c:
            cnt_g = float(counts[g])
            prior_g = base_prior + size_w * (
                (lg_old_m1 - lg_old) + (math.lgamma(cnt_g + 1.0) - math.lgamma(cnt_g))
            )
        else:
            prior_g = base_prior + conc_log + size_w * (lg_old_m1 - lg_old)
        cand_sc = lmix_totals[g] + prior_g
        if cand_sc > best_sc + 1e-7:
            best_sc = cand_sc
            best_g = g
    return best_g, best_sc


@njit(cache=True, nogil=True)
def _apply_singleton_drop_move(
    ll_brqs,
    b,
    old_c,
    best_g,
    k_c,
    b_count,
    r_count,
    q_count,
    s_count,
    pool,
    counts,
    z,
    dirty_rq,
):
    """Move a singleton barcode into best_g and compact out its vacated clone slot."""
    for r in range(r_count):
        for q in range(q_count):
            for s in range(s_count):
                pool[r, q, best_g, s] += ll_brqs[b, r, q, s]
    counts[best_g] += 1
    z[b] = best_g
    if old_c < k_c - 1:
        for c in range(old_c, k_c - 1):
            counts[c] = counts[c + 1]
            for r in range(r_count):
                for q in range(q_count):
                    for s in range(s_count):
                        pool[r, q, c, s] = pool[r, q, c + 1, s]
        for b2 in range(b_count):
            if z[b2] > old_c:
                z[b2] -= 1
    counts[k_c - 1] = 0
    for r in range(r_count):
        for q in range(q_count):
            dirty_rq[r, q] = 1
    return k_c - 1


@njit(cache=True, nogil=True)
def polish_partition_numba(
    ll_brqs,  # (B, R, Q, S)
    z_init,  # (B,) int64 canonical
    perms,  # (max_sweeps, B) int64
    conc_log,
    size_w,
    mu_log_w,
    log_prior,
    prior,
    log_1m_rho,
    log_rho,
    w2,
    w3,
    w_root,
    log_w2,
    log_w3,
    log_wr,
    eta_root,
    log_z2,
    log_z3,
    p2,
    one_m_p2,
    log_p2,
    log_1m_p2,
    lw2,
    p3,
    log_p3,
    lw3,
    init_sc,
):
    """Compiled coordinate-ascent polish with cross-barcode cached clone sums."""
    b_count, r_count, q_count, s_count = ll_brqs.shape
    max_sweeps = perms.shape[0]
    z = z_init.copy()
    k_c = 0
    for b in range(b_count):
        if z[b] + 1 > k_c:
            k_c = z[b] + 1
    if b_count <= 1:
        return z, init_sc

    n_p2 = len(p2)
    n_p3 = len(lw3)
    cap_k = min(b_count, max(k_c + 12, 16))
    counts = np.zeros(cap_k, dtype=np.int64)
    pool = np.zeros((r_count, q_count, cap_k, s_count), dtype=np.float64)
    for b in range(b_count):
        c = z[b]
        counts[c] += 1
        for r in range(r_count):
            for q in range(q_count):
                for s in range(s_count):
                    pool[r, q, c, s] += ll_brqs[b, r, q, s]

    mx_tot, q_l0, l0_r_arr = _compute_partition_invariant_l0(
        pool, k_c, mu_log_w, log_prior
    )

    # Cached per-(r, q) base state across non-moving barcodes
    dirty_rq = np.ones((r_count, q_count), dtype=np.int8)
    clone_max = np.empty((r_count, q_count, cap_k))
    clone_arg = np.empty((r_count, q_count, cap_k), dtype=np.int64)
    sum_max_rq = np.empty((r_count, q_count))
    new_score = np.empty(s_count)
    new_order = np.empty(s_count, dtype=np.int64)
    distinct_modes = np.empty(s_count, dtype=np.int8)
    row_old = np.empty(s_count)
    row_tgt = np.empty(s_count)
    t2_tmp = np.empty(n_p2)
    t3_tmp = np.empty(n_p3)
    tr_tmp = np.empty(s_count)
    score_target = np.empty(cap_k + 1, dtype=np.bool_)
    q_l1 = np.empty((cap_k + 1, q_count))
    lmix_totals = np.empty(cap_k + 1)

    # Each offset mixes states with normalised weights, so the sum of
    # per-clone maxima bounds its log likelihood. Even all Q omitted terms
    # together must fall below the log-add cutoff relative to the clonal
    # contribution (which is independent of the move).
    log_budget = log_1m_rho - log_rho - 45.0 - math.log(q_count)

    rows = np.empty((cap_k + 1, s_count))
    scaled = np.empty((cap_k, s_count))
    weights2, weights3 = np.exp(lw2), np.exp(lw3)
    # Reserve exponent headroom for the prior normalisers. For an
    # exceptionally concentrated prior use the log-domain scorer below.
    inv2, inv3 = math.exp(-log_z2), math.exp(-log_z3)
    safe_prior = max(inv2, inv3) < 1e60
    sc = init_sc
    base_prior = k_c * conc_log
    for c in range(k_c):
        base_prior += size_w * math.lgamma(float(counts[c]))

    for sw in range(max_sweeps):
        moved = False
        for bi in range(b_count):
            b = perms[sw, bi]
            old_c = z[b]
            old_size = counts[old_c]
            n_targets = k_c if old_size == 1 else k_c + 1
            for g in range(n_targets):
                lmix_totals[g] = 0.0

            for r in range(r_count):
                mu_r = _offset_row(mu_log_w, r)
                floor = l0_r_arr[r] + log_budget
                for q in range(q_count):
                    if dirty_rq[r, q] != 0:
                        _refresh_rq_base_stats(
                            pool,
                            r,
                            q,
                            k_c,
                            log_prior,
                            clone_max,
                            clone_arg,
                            sum_max_rq,
                        )
                        dirty_rq[r, q] = 0
                    mtot = mx_tot[r, q]
                    ql0 = q_l0[r, q]

                    max_old = -np.inf
                    arg_old = 0
                    best_old_v = -np.inf
                    if old_size > 1:
                        for s in range(s_count):
                            ll_val = ll_brqs[b, r, q, s]
                            if math.isfinite(ll_val):
                                v = pool[r, q, old_c, s] - ll_val
                            else:
                                v = 0.0
                                for bj in range(b_count):
                                    if bj != b and z[bj] == old_c:
                                        v += ll_brqs[bj, r, q, s]
                            row_old[s] = v
                            if v > max_old:
                                max_old = v
                        for s in range(s_count):
                            val = (
                                row_old[s] - max_old + log_prior[s]
                                if math.isfinite(max_old)
                                else log_prior[s]
                            )
                            if val > best_old_v:
                                best_old_v = val
                                arg_old = s

                    any_sub = False
                    if math.isfinite(clone_max[r, q, old_c]):
                        base_max_less_old = (
                            sum_max_rq[r, q]
                            - clone_max[r, q, old_c]
                            + (0.0 if old_size == 1 else max_old)
                        )
                    else:
                        base_max_less_old = 0.0 if old_size == 1 else max_old
                        for ci in range(k_c):
                            if ci != old_c:
                                base_max_less_old += clone_max[r, q, ci]
                    for g in range(n_targets):
                        score_target[g] = False
                        if g == old_c:
                            q_l1[g, q] = ql0 - 2.0
                            continue
                        new_k = (
                            k_c - 1 if old_size == 1 else (k_c + 1 if g == k_c else k_c)
                        )
                        if new_k <= 1:
                            q_l1[g, q] = ql0 - 2.0
                            continue
                        mt = -np.inf
                        if g < k_c:
                            for s in range(s_count):
                                v = pool[r, q, g, s] + ll_brqs[b, r, q, s]
                                if v > mt:
                                    mt = v
                            nsm = base_max_less_old - clone_max[r, q, g] + mt
                        else:
                            for s in range(s_count):
                                v = ll_brqs[b, r, q, s]
                                if v > mt:
                                    mt = v
                            nsm = base_max_less_old + mt
                        if nsm - mtot >= 1.5:
                            if nsm + mu_r[q] < floor:
                                q_l1[g, q] = -np.inf
                            else:
                                score_target[g] = True
                                any_sub = True
                        else:
                            q_l1[g, q] = ql0 - 2.0

                    if not any_sub:
                        continue

                    # All targets share the pool with barcode b removed.
                    # A vacated singleton has no row in any proposed mixture.
                    for c in range(k_c):
                        if c == old_c:
                            if old_size > 1:
                                for h in range(s_count):
                                    scaled[c, h] = math.exp(row_old[h] - max_old)
                        else:
                            for h in range(s_count):
                                scaled[c, h] = math.exp(
                                    pool[r, q, c, h] - clone_max[r, q, c]
                                )

                    for g in range(n_targets):
                        if not score_target[g]:
                            continue
                        new_k = (
                            k_c - 1 if old_size == 1 else (k_c + 1 if g == k_c else k_c)
                        )
                        mt = -np.inf
                        if g < k_c:
                            for s in range(s_count):
                                v = pool[r, q, g, s] + ll_brqs[b, r, q, s]
                                row_tgt[s] = v
                                if v > mt:
                                    mt = v
                        else:
                            for s in range(s_count):
                                v = ll_brqs[b, r, q, s]
                                row_tgt[s] = v
                                if v > mt:
                                    mt = v

                        for s in range(s_count):
                            new_score[s] = -np.inf
                            distinct_modes[s] = 0
                        for c in range(k_c):
                            if c == old_c or c == g:
                                continue
                            mc = clone_max[r, q, c]
                            for s in range(s_count):
                                val = pool[r, q, c, s] - mc + log_prior[s]
                                if val > new_score[s]:
                                    new_score[s] = val
                            distinct_modes[clone_arg[r, q, c]] = 1
                        if old_size > 1:
                            for s in range(s_count):
                                val = row_old[s] - max_old + log_prior[s]
                                if val > new_score[s]:
                                    new_score[s] = val
                            distinct_modes[arg_old] = 1
                        bt = -np.inf
                        at = 0
                        for s in range(s_count):
                            val = row_tgt[s] - mt + log_prior[s]
                            if val > new_score[s]:
                                new_score[s] = val
                            if val > bt:
                                bt = val
                                at = s
                        distinct_modes[at] = 1
                        n_modes = 0
                        for s in range(s_count):
                            n_modes += distinct_modes[s]

                        _argsort_desc_stable(new_score, new_order)

                        # The state order is fixed above, so rows can be
                        # permuted freely. Put the destination last.
                        scale = 0.0
                        idx = 0
                        for c in range(k_c):
                            if c == g or (c == old_c and old_size == 1):
                                continue
                            for h in range(s_count):
                                rows[idx, h] = scaled[c, h]
                            scale += max_old if c == old_c else clone_max[r, q, c]
                            idx += 1
                        for h in range(s_count):
                            rows[idx, h] = math.exp(row_tgt[h] - mt)
                        scale += mt
                        v = _scaled_mixture(
                            rows,
                            new_k,
                            prior,
                            w2,
                            w3,
                            w_root,
                            eta_root,
                            inv2,
                            inv3,
                            p2,
                            one_m_p2,
                            p3,
                            weights2,
                            weights3,
                            new_order,
                            n_modes,
                            t2_tmp,
                            t3_tmp,
                            tr_tmp,
                        )
                        if (
                            safe_prior
                            and v > 1e-200
                            and math.isfinite(v)
                            and math.isfinite(scale)
                        ):
                            sub_val = scale + math.log(v)
                        else:
                            sub_val = _score_single_segment_move_exact(
                                pool[r, q, :k_c],
                                row_old,
                                row_tgt,
                                old_c,
                                g,
                                old_size,
                                k_c,
                                log_prior,
                                prior,
                                w2,
                                w3,
                                w_root,
                                log_w2,
                                log_w3,
                                log_wr,
                                eta_root,
                                log_z2,
                                log_z3,
                                p2,
                                one_m_p2,
                                log_p2,
                                log_1m_p2,
                                lw2,
                                p3,
                                log_p3,
                                lw3,
                                new_order,
                                n_modes,
                                new_k,
                            )
                        q_l1[g, q] = mu_r[q] + sub_val

                l0_r = l0_r_arr[r]
                for g in range(n_targets):
                    if g != old_c:
                        l1_r = _lse1d(q_l1[g])
                        lmix_totals[g] += _lae(log_1m_rho + l0_r, log_rho + l1_r)

            best_g, best_sc = _select_best_target(
                old_c,
                old_size,
                k_c,
                n_targets,
                sc,
                base_prior,
                conc_log,
                size_w,
                counts,
                lmix_totals,
            )

            if best_g != -1:
                if old_size == 1:
                    k_c = _apply_singleton_drop_move(
                        ll_brqs,
                        b,
                        old_c,
                        best_g,
                        k_c,
                        b_count,
                        r_count,
                        q_count,
                        s_count,
                        pool,
                        counts,
                        z,
                        dirty_rq,
                    )
                else:
                    if best_g == k_c and k_c >= cap_k:
                        new_cap = min(b_count, cap_k * 2)
                        new_counts = np.zeros(new_cap, dtype=np.int64)
                        new_counts[:cap_k] = counts
                        counts = new_counts
                        new_pool = np.zeros(
                            (r_count, q_count, new_cap, s_count), dtype=np.float64
                        )
                        new_pool[:, :, :cap_k, :] = pool
                        pool = new_pool
                        clone_max = np.empty((r_count, q_count, new_cap))
                        clone_arg = np.empty(
                            (r_count, q_count, new_cap), dtype=np.int64
                        )
                        score_target = np.empty(new_cap + 1, dtype=np.bool_)
                        q_l1 = np.empty((new_cap + 1, q_count))
                        lmix_totals = np.empty(new_cap + 1)
                        cap_k = new_cap
                        rows = np.empty((cap_k + 1, s_count))
                        scaled = np.empty((cap_k, s_count))
                    for r in range(r_count):
                        for q in range(q_count):
                            for s in range(s_count):
                                ll_val = ll_brqs[b, r, q, s]
                                if math.isfinite(ll_val):
                                    pool[r, q, old_c, s] -= ll_val
                                else:
                                    acc = 0.0
                                    for bj in range(b_count):
                                        if bj != b and z[bj] == old_c:
                                            acc += ll_brqs[bj, r, q, s]
                                    pool[r, q, old_c, s] = acc
                                if best_g == k_c:
                                    pool[r, q, best_g, s] = ll_val
                                else:
                                    pool[r, q, best_g, s] += ll_val
                    counts[old_c] -= 1
                    counts[best_g] += 1
                    z[b] = best_g
                    if best_g == k_c:
                        k_c += 1
                    dirty_rq.fill(1)
                sc = best_sc
                base_prior = k_c * conc_log
                for c in range(k_c):
                    base_prior += size_w * math.lgamma(float(counts[c]))
                moved = True
        if not moved:
            break
    return z, sc


@njit(cache=True, nogil=True, parallel=True)
def polish_batch_par(
    ll_brqs,
    z_batch,
    perms_batch,
    init_scores,
    conc_log,
    size_w,
    mu_log_w,
    log_prior,
    prior,
    log_1m_rho,
    log_rho,
    w2,
    w3,
    w_root,
    log_w2,
    log_w3,
    log_wr,
    eta_root,
    log_z2,
    log_z3,
    p2,
    one_m_p2,
    log_p2,
    log_1m_p2,
    lw2,
    p3,
    log_p3,
    lw3,
):
    """Polish multiple candidate partitions in parallel across threads."""
    m_count, b_count = z_batch.shape
    z_out = np.empty((m_count, b_count), dtype=np.int64)
    sc_out = np.empty(m_count, dtype=np.float64)
    for m in prange(m_count):
        zp, sp = polish_partition_numba(
            ll_brqs,
            z_batch[m],
            perms_batch[m],
            conc_log,
            size_w,
            mu_log_w,
            log_prior,
            prior,
            log_1m_rho,
            log_rho,
            w2,
            w3,
            w_root,
            log_w2,
            log_w3,
            log_wr,
            eta_root,
            log_z2,
            log_z3,
            p2,
            one_m_p2,
            log_p2,
            log_1m_p2,
            lw2,
            p3,
            log_p3,
            lw3,
            init_scores[m],
        )
        for b in range(b_count):
            z_out[m, b] = zp[b]
        sc_out[m] = sp
    return z_out, sc_out
