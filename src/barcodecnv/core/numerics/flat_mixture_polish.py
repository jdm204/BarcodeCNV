"""Numba-compiled coordinate-ascent polishing kernels for flat subclonal mixtures."""

import math

import numpy as np
from numba import njit, prange

from .flat_mixture_kernels import (
    _argsort_desc_stable,
    _pair_clone_terms,
    _root_clone_terms,
    _score_single_segment_move_exact,
    _triple_clone_terms,
)
from .logmath import lae as _lae
from .logmath import lse1d as _lse1d
from .logmath import offset_row as _offset_row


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
    m2,
    log_prior,
    clone_max,
    clone_arg,
    sum_max_rq,
    base_order_rq,
    base_mask2_rq,
    base_score,
):
    """Recompute per-clone maxima, argmax modes, and top-state order for (r, q)."""
    s_count = len(log_prior)
    smax = 0.0
    for s in range(s_count):
        base_score[s] = -np.inf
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
            if val > base_score[s]:
                base_score[s] = val
            if val > bc:
                bc = val
                ac = s
        clone_arg[r, q, c] = ac
    sum_max_rq[r, q] = smax
    _argsort_desc_stable(base_score, base_order_rq[r, q])
    bm2 = np.int64(0)
    for i in range(m2):
        bm2 |= np.int64(1) << base_order_rq[r, q, i]
    base_mask2_rq[r, q] = bm2


@njit(cache=True, nogil=True)
def _populate_rq_terms2_and_root(
    pool,
    r,
    q,
    k_c,
    m2,
    s_count,
    n_p2,
    w2,
    w_root,
    log_prior,
    prior,
    eta_root,
    log_z2,
    p2,
    one_m_p2,
    log_p2,
    log_1m_p2,
    lw2,
    base_order_rq,
    pair_a_rq,
    pair_b_rq,
    pair_lp_rq,
    term2_rq,
    sum2_rq,
    term_root_rq,
    sum_root_rq,
    has_base2_rq,
    has_root_rq,
    has_terms2_rq,
):
    """Lazily populate cross-barcode cached 2-state and root sums for (r, q)."""
    hb2 = 1 if (w2 > 0.0 and s_count >= 2) else 0
    if hb2 != 0:
        pi = 0
        for ia in range(m2):
            a = base_order_rq[r, q, ia]
            for ib in range(ia + 1, m2):
                b_st = base_order_rq[r, q, ib]
                pair_a_rq[r, q, pi] = a
                pair_b_rq[r, q, pi] = b_st
                pair_lp_rq[r, q, pi] = log_prior[a] + log_prior[b_st] - log_z2
                for j in range(n_p2):
                    sum2_rq[r, q, pi, j] = lw2[j]
                for c in range(k_c):
                    _pair_clone_terms(
                        pool[r, q, c, a],
                        pool[r, q, c, b_st],
                        p2,
                        one_m_p2,
                        log_p2,
                        log_1m_p2,
                        term2_rq[r, q, c, pi],
                    )
                    for j in range(n_p2):
                        sum2_rq[r, q, pi, j] += term2_rq[r, q, c, pi, j]
                if not np.isfinite(sum2_rq[r, q, pi, 0]):
                    hb2 = 0
                pi += 1
    has_base2_rq[r, q] = hb2

    hbr = 1 if w_root > 0.0 else 0
    if hbr != 0:
        for s in range(s_count):
            sum_root_rq[r, q, s] = log_prior[s]
        for c in range(k_c):
            _root_clone_terms(
                pool[r, q, c],
                prior,
                eta_root,
                term_root_rq[r, q, c],
            )
            for s in range(s_count):
                sum_root_rq[r, q, s] += term_root_rq[r, q, c, s]
        if not np.isfinite(sum_root_rq[r, q, 0]):
            hbr = 0
    has_root_rq[r, q] = hbr
    has_terms2_rq[r, q] = 1


@njit(cache=True, nogil=True)
def _adjust_rq_sums_remove_old(
    r,
    q,
    old_c,
    old_size,
    s_count,
    n_pairs,
    n_p2,
    row_old,
    prior,
    eta_root,
    p2,
    one_m_p2,
    log_p2,
    log_1m_p2,
    pair_a_rq,
    pair_b_rq,
    term2_rq,
    sum2_rq,
    term_root_rq,
    sum_root_rq,
    has_base2_rq,
    has_root_rq,
    sum2_adj,
    t2_tmp,
    sum_root_adj,
    tr_tmp,
):
    """Adjust cached 2-state and root sums after removing barcode b from old_c."""
    hb2 = has_base2_rq[r, q] != 0
    if hb2:
        for pi in range(n_pairs):
            if old_size > 1:
                _pair_clone_terms(
                    row_old[pair_a_rq[r, q, pi]],
                    row_old[pair_b_rq[r, q, pi]],
                    p2,
                    one_m_p2,
                    log_p2,
                    log_1m_p2,
                    t2_tmp,
                )
                for j in range(n_p2):
                    sum2_adj[pi, j] = (
                        sum2_rq[r, q, pi, j] - term2_rq[r, q, old_c, pi, j] + t2_tmp[j]
                    )
            else:
                for j in range(n_p2):
                    sum2_adj[pi, j] = (
                        sum2_rq[r, q, pi, j] - term2_rq[r, q, old_c, pi, j]
                    )
            if not np.isfinite(sum2_adj[pi, 0]):
                hb2 = False

    hbr = has_root_rq[r, q] != 0
    if hbr:
        if old_size > 1:
            _root_clone_terms(row_old, prior, eta_root, tr_tmp)
            for s in range(s_count):
                sum_root_adj[s] = (
                    sum_root_rq[r, q, s] - term_root_rq[r, q, old_c, s] + tr_tmp[s]
                )
        else:
            for s in range(s_count):
                sum_root_adj[s] = sum_root_rq[r, q, s] - term_root_rq[r, q, old_c, s]
        if not np.isfinite(sum_root_adj[0]):
            hbr = False

    return hb2, hbr


@njit(cache=True, nogil=True)
def _populate_rq_terms3(
    pool,
    r,
    q,
    k_c,
    m3,
    n_p3,
    log_prior,
    log_z3,
    p3,
    log_p3,
    lw3,
    base_order_rq,
    trip_a_rq,
    trip_b_rq,
    trip_d_rq,
    trip_lp_rq,
    term3_rq,
    sum3_rq,
    has_base3_rq,
    has_terms3_rq,
):
    """Lazily populate cached 3-state Duffy sums for (r, q)."""
    hb3_init = 1
    ti = 0
    for ia in range(m3):
        a = base_order_rq[r, q, ia]
        for ib in range(ia + 1, m3):
            b_st = base_order_rq[r, q, ib]
            for ic in range(ib + 1, m3):
                d_st = base_order_rq[r, q, ic]
                trip_a_rq[r, q, ti] = a
                trip_b_rq[r, q, ti] = b_st
                trip_d_rq[r, q, ti] = d_st
                trip_lp_rq[r, q, ti] = (
                    log_prior[a] + log_prior[b_st] + log_prior[d_st] - log_z3
                )
                for j in range(n_p3):
                    sum3_rq[r, q, ti, j] = lw3[j]
                for c in range(k_c):
                    _triple_clone_terms(
                        pool[r, q, c, a],
                        pool[r, q, c, b_st],
                        pool[r, q, c, d_st],
                        p3,
                        log_p3,
                        term3_rq[r, q, c, ti],
                    )
                    for j in range(n_p3):
                        sum3_rq[r, q, ti, j] += term3_rq[r, q, c, ti, j]
                if not np.isfinite(sum3_rq[r, q, ti, 0]):
                    hb3_init = 0
                ti += 1
    has_base3_rq[r, q] = hb3_init
    has_terms3_rq[r, q] = 1


@njit(cache=True, nogil=True)
def _adjust_rq_sum3_remove_old(
    r,
    q,
    old_c,
    old_size,
    n_triples,
    n_p3,
    row_old,
    p3,
    log_p3,
    trip_a_rq,
    trip_b_rq,
    trip_d_rq,
    term3_rq,
    sum3_rq,
    has_base3_rq,
    sum3_adj,
    t3_tmp,
):
    """Adjust cached 3-state Duffy sums after removing barcode b from old_c."""
    hb3 = has_base3_rq[r, q] != 0
    if hb3:
        for ti in range(n_triples):
            if old_size > 1:
                _triple_clone_terms(
                    row_old[trip_a_rq[r, q, ti]],
                    row_old[trip_b_rq[r, q, ti]],
                    row_old[trip_d_rq[r, q, ti]],
                    p3,
                    log_p3,
                    t3_tmp,
                )
                for j in range(n_p3):
                    sum3_adj[ti, j] = (
                        sum3_rq[r, q, ti, j] - term3_rq[r, q, old_c, ti, j] + t3_tmp[j]
                    )
            else:
                for j in range(n_p3):
                    sum3_adj[ti, j] = (
                        sum3_rq[r, q, ti, j] - term3_rq[r, q, old_c, ti, j]
                    )
            if not np.isfinite(sum3_adj[ti, 0]):
                hb3 = False
    return hb3


@njit(cache=True, nogil=True)
def _score_target_move_cached(
    r,
    q,
    g,
    k_c,
    s_count,
    n_pairs,
    n_p2,
    n_triples,
    n_p3,
    w2,
    need_3,
    w_root,
    log_w2,
    log_w3,
    log_wr,
    prior,
    eta_root,
    p2,
    one_m_p2,
    log_p2,
    log_1m_p2,
    p3,
    log_p3,
    row_tgt,
    pair_a_rq,
    pair_b_rq,
    pair_lp_rq,
    term2_rq,
    sum2_adj,
    t2_tmp,
    trip_a_rq,
    trip_b_rq,
    trip_d_rq,
    trip_lp_rq,
    term3_rq,
    sum3_adj,
    t3_tmp,
    term_root_rq,
    sum_root_adj,
    tr_tmp,
):
    """Evaluate cached 2-state, 3-state, and root subclonal branches for target g."""
    sub_val = -np.inf
    if w2 > 0.0 and s_count >= 2:
        acc2 = -np.inf
        for pi in range(n_pairs):
            xa = row_tgt[pair_a_rq[r, q, pi]]
            xb = row_tgt[pair_b_rq[r, q, pi]]
            top = max(xa, xb)
            if top == -np.inf:
                continue
            ea, eb = math.exp(xa - top), math.exp(xb - top)
            peak = -np.inf
            for j in range(n_p2):
                base = sum2_adj[pi, j]
                if g < k_c:
                    base -= term2_rq[r, q, g, pi, j]
                t2_tmp[j] = base
                peak = max(peak, base)
            if peak != -np.inf:
                v = 0.0
                for j in range(n_p2):
                    v += math.exp(t2_tmp[j] - peak) * (one_m_p2[j] * ea + p2[j] * eb)
                acc2 = _lae(acc2, pair_lp_rq[r, q, pi] + peak + top + math.log(v))
        sub_val = _lae(sub_val, log_w2 + acc2)

    if need_3:
        acc3 = -np.inf
        for ti in range(n_triples):
            xa = row_tgt[trip_a_rq[r, q, ti]]
            xb = row_tgt[trip_b_rq[r, q, ti]]
            xd = row_tgt[trip_d_rq[r, q, ti]]
            top = max(xa, xb, xd)
            if top == -np.inf:
                continue
            ea, eb, ed = math.exp(xa - top), math.exp(xb - top), math.exp(xd - top)
            peak = -np.inf
            for j in range(n_p3):
                base = sum3_adj[ti, j]
                if g < k_c:
                    base -= term3_rq[r, q, g, ti, j]
                t3_tmp[j] = base
                peak = max(peak, base)
            if peak != -np.inf:
                v = 0.0
                for j in range(n_p3):
                    v += math.exp(t3_tmp[j] - peak) * (
                        p3[j, 0] * ea + p3[j, 1] * eb + p3[j, 2] * ed
                    )
                acc3 = _lae(acc3, trip_lp_rq[r, q, ti] + peak + top + math.log(v))
        sub_val = _lae(sub_val, log_w3 + acc3)

    if w_root > 0.0:
        _root_clone_terms(row_tgt, prior, eta_root, tr_tmp)
        if g < k_c:
            for s in range(s_count):
                tr_tmp[s] = sum_root_adj[s] - term_root_rq[r, q, g, s] + tr_tmp[s]
        else:
            for s in range(s_count):
                tr_tmp[s] = sum_root_adj[s] + tr_tmp[s]
        sub_val = _lae(sub_val, log_wr + _lse1d(tr_tmp))
    return sub_val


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
def _apply_reassign_move_and_caches(
    ll_brqs,
    b,
    old_c,
    best_g,
    k_c,
    b_count,
    r_count,
    q_count,
    s_count,
    m2,
    m3,
    n_pairs,
    n_p2,
    n_triples,
    n_p3,
    log_prior,
    prior,
    eta_root,
    p2,
    one_m_p2,
    log_p2,
    log_1m_p2,
    p3,
    log_p3,
    pool,
    counts,
    z,
    dirty_rq,
    has_terms2_rq,
    has_terms3_rq,
    has_base2_rq,
    has_base3_rq,
    has_root_rq,
    clone_max,
    clone_arg,
    sum_max_rq,
    base_order_rq,
    base_mask2_rq,
    pair_a_rq,
    pair_b_rq,
    term2_rq,
    sum2_rq,
    trip_a_rq,
    trip_b_rq,
    trip_d_rq,
    term3_rq,
    sum3_rq,
    term_root_rq,
    sum_root_rq,
    base_score,
    new_order,
    t2_tmp,
    t3_tmp,
    tr_tmp,
):
    """Move barcode b between existing multi-member clones and update caches in O(1) clones."""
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
                pool[r, q, best_g, s] += ll_val
            if dirty_rq[r, q] == 0:
                cm_o = -np.inf
                cm_g = -np.inf
                for s in range(s_count):
                    vo = pool[r, q, old_c, s]
                    if vo > cm_o:
                        cm_o = vo
                    vg = pool[r, q, best_g, s]
                    if vg > cm_g:
                        cm_g = vg
                if math.isfinite(clone_max[r, q, old_c]) and math.isfinite(
                    clone_max[r, q, best_g]
                ):
                    sum_max_rq[r, q] += (cm_o - clone_max[r, q, old_c]) + (
                        cm_g - clone_max[r, q, best_g]
                    )
                else:
                    clone_max[r, q, old_c] = cm_o
                    clone_max[r, q, best_g] = cm_g
                    sm_tot = 0.0
                    for ci in range(k_c):
                        sm_tot += clone_max[r, q, ci]
                    sum_max_rq[r, q] = sm_tot
                clone_max[r, q, old_c] = cm_o
                clone_max[r, q, best_g] = cm_g
                bo = -np.inf
                ao = 0
                bg = -np.inf
                ag = 0
                for s in range(s_count):
                    vo = pool[r, q, old_c, s] - cm_o + log_prior[s]
                    if vo > bo:
                        bo = vo
                        ao = s
                    vg = pool[r, q, best_g, s] - cm_g + log_prior[s]
                    if vg > bg:
                        bg = vg
                        ag = s
                clone_arg[r, q, old_c] = ao
                clone_arg[r, q, best_g] = ag

                for s in range(s_count):
                    base_score[s] = -np.inf
                for c in range(k_c):
                    mc = clone_max[r, q, c]
                    for s in range(s_count):
                        val = pool[r, q, c, s] - mc + log_prior[s]
                        if val > base_score[s]:
                            base_score[s] = val
                _argsort_desc_stable(base_score, new_order)
                same_order3 = True
                for i in range(m3):
                    if new_order[i] != base_order_rq[r, q, i]:
                        same_order3 = False
                        break
                for s in range(s_count):
                    base_order_rq[r, q, s] = new_order[s]
                bm2 = np.int64(0)
                for i in range(m2):
                    bm2 |= np.int64(1) << base_order_rq[r, q, i]

                if (
                    has_terms2_rq[r, q] != 0
                    and s_count <= 62
                    and bm2 == base_mask2_rq[r, q]
                ):
                    if has_base2_rq[r, q] != 0:
                        ok2 = 1
                        for pi in range(n_pairs):
                            a = pair_a_rq[r, q, pi]
                            b_st = pair_b_rq[r, q, pi]
                            _pair_clone_terms(
                                pool[r, q, old_c, a],
                                pool[r, q, old_c, b_st],
                                p2,
                                one_m_p2,
                                log_p2,
                                log_1m_p2,
                                t2_tmp,
                            )
                            for j in range(n_p2):
                                sum2_rq[r, q, pi, j] += (
                                    t2_tmp[j] - term2_rq[r, q, old_c, pi, j]
                                )
                                term2_rq[r, q, old_c, pi, j] = t2_tmp[j]
                            _pair_clone_terms(
                                pool[r, q, best_g, a],
                                pool[r, q, best_g, b_st],
                                p2,
                                one_m_p2,
                                log_p2,
                                log_1m_p2,
                                t2_tmp,
                            )
                            for j in range(n_p2):
                                sum2_rq[r, q, pi, j] += (
                                    t2_tmp[j] - term2_rq[r, q, best_g, pi, j]
                                )
                                term2_rq[r, q, best_g, pi, j] = t2_tmp[j]
                            if not np.isfinite(sum2_rq[r, q, pi, 0]):
                                ok2 = 0
                        has_base2_rq[r, q] = ok2
                    if has_root_rq[r, q] != 0:
                        _root_clone_terms(pool[r, q, old_c], prior, eta_root, tr_tmp)
                        for s in range(s_count):
                            sum_root_rq[r, q, s] += (
                                tr_tmp[s] - term_root_rq[r, q, old_c, s]
                            )
                            term_root_rq[r, q, old_c, s] = tr_tmp[s]
                        _root_clone_terms(pool[r, q, best_g], prior, eta_root, tr_tmp)
                        for s in range(s_count):
                            sum_root_rq[r, q, s] += (
                                tr_tmp[s] - term_root_rq[r, q, best_g, s]
                            )
                            term_root_rq[r, q, best_g, s] = tr_tmp[s]
                        if not np.isfinite(sum_root_rq[r, q, 0]):
                            has_root_rq[r, q] = 0
                else:
                    has_terms2_rq[r, q] = 0

                if has_terms3_rq[r, q] != 0 and same_order3:
                    if has_base3_rq[r, q] != 0:
                        ok3 = 1
                        for ti in range(n_triples):
                            a = trip_a_rq[r, q, ti]
                            b_st = trip_b_rq[r, q, ti]
                            d_st = trip_d_rq[r, q, ti]
                            _triple_clone_terms(
                                pool[r, q, old_c, a],
                                pool[r, q, old_c, b_st],
                                pool[r, q, old_c, d_st],
                                p3,
                                log_p3,
                                t3_tmp,
                            )
                            for j in range(n_p3):
                                sum3_rq[r, q, ti, j] += (
                                    t3_tmp[j] - term3_rq[r, q, old_c, ti, j]
                                )
                                term3_rq[r, q, old_c, ti, j] = t3_tmp[j]
                            _triple_clone_terms(
                                pool[r, q, best_g, a],
                                pool[r, q, best_g, b_st],
                                pool[r, q, best_g, d_st],
                                p3,
                                log_p3,
                                t3_tmp,
                            )
                            for j in range(n_p3):
                                sum3_rq[r, q, ti, j] += (
                                    t3_tmp[j] - term3_rq[r, q, best_g, ti, j]
                                )
                                term3_rq[r, q, best_g, ti, j] = t3_tmp[j]
                            if not np.isfinite(sum3_rq[r, q, ti, 0]):
                                ok3 = 0
                        has_base3_rq[r, q] = ok3
                else:
                    has_terms3_rq[r, q] = 0

                base_mask2_rq[r, q] = bm2
    counts[old_c] -= 1
    counts[best_g] += 1
    z[b] = best_g


@njit(cache=True, nogil=True)
def _polish_partition_numba(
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
    m2 = min(s_count, 6)
    n_pairs = max(1, (m2 * (m2 - 1)) // 2)
    m3 = min(s_count, 5)
    n_triples = max(1, (m3 * (m3 - 1) * (m3 - 2)) // 6)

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
    has_terms2_rq = np.zeros((r_count, q_count), dtype=np.int8)
    has_terms3_rq = np.zeros((r_count, q_count), dtype=np.int8)
    has_base2_rq = np.zeros((r_count, q_count), dtype=np.int8)
    has_base3_rq = np.zeros((r_count, q_count), dtype=np.int8)
    has_root_rq = np.zeros((r_count, q_count), dtype=np.int8)

    clone_max = np.empty((r_count, q_count, cap_k))
    clone_arg = np.empty((r_count, q_count, cap_k), dtype=np.int64)
    sum_max_rq = np.empty((r_count, q_count))
    base_order_rq = np.empty((r_count, q_count, s_count), dtype=np.int64)
    base_mask2_rq = np.zeros((r_count, q_count), dtype=np.int64)

    pair_a_rq = np.empty((r_count, q_count, n_pairs), dtype=np.int64)
    pair_b_rq = np.empty((r_count, q_count, n_pairs), dtype=np.int64)
    pair_lp_rq = np.empty((r_count, q_count, n_pairs))
    if w2 > 0.0:
        term2_rq = np.empty((r_count, q_count, cap_k, n_pairs, n_p2))
        sum2_rq = np.empty((r_count, q_count, n_pairs, n_p2))
    else:
        term2_rq = np.empty((1, 1, 1, 1, 1))
        sum2_rq = np.empty((1, 1, 1, 1))

    trip_a_rq = np.empty((r_count, q_count, n_triples), dtype=np.int64)
    trip_b_rq = np.empty((r_count, q_count, n_triples), dtype=np.int64)
    trip_d_rq = np.empty((r_count, q_count, n_triples), dtype=np.int64)
    trip_lp_rq = np.empty((r_count, q_count, n_triples))
    if w3 > 0.0:
        term3_rq = np.empty((r_count, q_count, cap_k, n_triples, n_p3))
        sum3_rq = np.empty((r_count, q_count, n_triples, n_p3))
    else:
        term3_rq = np.empty((1, 1, 1, 1, 1))
        sum3_rq = np.empty((1, 1, 1, 1))

    if w_root > 0.0:
        term_root_rq = np.empty((r_count, q_count, cap_k, s_count))
        sum_root_rq = np.empty((r_count, q_count, s_count))
    else:
        term_root_rq = np.empty((1, 1, 1, 1))
        sum_root_rq = np.empty((1, 1, 1))

    # Tiny reusable scratch buffers (allocated ONCE per polish!)
    base_score = np.empty(s_count)
    new_score = np.empty(s_count)
    new_order = np.empty(s_count, dtype=np.int64)
    distinct_modes = np.empty(s_count, dtype=np.int8)
    row_old = np.empty(s_count)
    row_tgt = np.empty(s_count)
    sum2_adj = np.empty((n_pairs, n_p2))
    t2_tmp = np.empty(n_p2)
    sum3_adj = np.empty((n_triples, n_p3))
    t3_tmp = np.empty(n_p3)
    sum_root_adj = np.empty(s_count)
    tr_tmp = np.empty(s_count)
    score_target = np.empty(cap_k + 1, dtype=np.bool_)
    q_l1 = np.empty((cap_k + 1, q_count))
    lmix_totals = np.empty(cap_k + 1)

    # Each offset mixes states with normalised weights, so the sum of
    # per-clone maxima bounds its log likelihood. Even all Q omitted terms
    # together must fall below the log-add cutoff relative to the clonal
    # contribution (which is independent of the move).
    log_budget = log_1m_rho - log_rho - 45.0 - math.log(q_count)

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
                            m2,
                            log_prior,
                            clone_max,
                            clone_arg,
                            sum_max_rq,
                            base_order_rq,
                            base_mask2_rq,
                            base_score,
                        )
                        dirty_rq[r, q] = 0
                        has_terms2_rq[r, q] = 0
                        has_terms3_rq[r, q] = 0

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

                    if has_terms2_rq[r, q] == 0:
                        _populate_rq_terms2_and_root(
                            pool,
                            r,
                            q,
                            k_c,
                            m2,
                            s_count,
                            n_p2,
                            w2,
                            w_root,
                            log_prior,
                            prior,
                            eta_root,
                            log_z2,
                            p2,
                            one_m_p2,
                            log_p2,
                            log_1m_p2,
                            lw2,
                            base_order_rq,
                            pair_a_rq,
                            pair_b_rq,
                            pair_lp_rq,
                            term2_rq,
                            sum2_rq,
                            term_root_rq,
                            sum_root_rq,
                            has_base2_rq,
                            has_root_rq,
                            has_terms2_rq,
                        )

                    hb2, hbr = _adjust_rq_sums_remove_old(
                        r,
                        q,
                        old_c,
                        old_size,
                        s_count,
                        n_pairs,
                        n_p2,
                        row_old,
                        prior,
                        eta_root,
                        p2,
                        one_m_p2,
                        log_p2,
                        log_1m_p2,
                        pair_a_rq,
                        pair_b_rq,
                        term2_rq,
                        sum2_rq,
                        term_root_rq,
                        sum_root_rq,
                        has_base2_rq,
                        has_root_rq,
                        sum2_adj,
                        t2_tmp,
                        sum_root_adj,
                        tr_tmp,
                    )

                    sum3_adj_ready = False
                    hb3 = False
                    bm2_base = base_mask2_rq[r, q]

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

                        # 2-state Gauss-Legendre quadrature is symmetric in (a, b), so
                        # unordered set equality via bitmask preserves exact 2-state scores.
                        if s_count <= 62:
                            m2_new = np.int64(0)
                            for i in range(m2):
                                m2_new |= np.int64(1) << new_order[i]
                            same_m2 = hb2 and (m2_new == bm2_base)
                        else:
                            same_m2 = hb2
                            if same_m2:
                                for i in range(m2):
                                    if new_order[i] != base_order_rq[r, q, i]:
                                        same_m2 = False
                                        break

                        need_3 = (
                            w3 > 0.0 and s_count >= 3 and new_k >= 3 and n_modes >= 3
                        )
                        same_m3 = False
                        if need_3:
                            # 3-state Duffy quadrature is asymmetric across (a, b, d), so
                            # cached 3-state terms are valid only when shortlist order matches.
                            match3 = True
                            for i in range(m3):
                                if new_order[i] != base_order_rq[r, q, i]:
                                    match3 = False
                                    break
                            if match3:
                                if has_terms3_rq[r, q] == 0:
                                    _populate_rq_terms3(
                                        pool,
                                        r,
                                        q,
                                        k_c,
                                        m3,
                                        n_p3,
                                        log_prior,
                                        log_z3,
                                        p3,
                                        log_p3,
                                        lw3,
                                        base_order_rq,
                                        trip_a_rq,
                                        trip_b_rq,
                                        trip_d_rq,
                                        trip_lp_rq,
                                        term3_rq,
                                        sum3_rq,
                                        has_base3_rq,
                                        has_terms3_rq,
                                    )
                                if not sum3_adj_ready:
                                    hb3 = _adjust_rq_sum3_remove_old(
                                        r,
                                        q,
                                        old_c,
                                        old_size,
                                        n_triples,
                                        n_p3,
                                        row_old,
                                        p3,
                                        log_p3,
                                        trip_a_rq,
                                        trip_b_rq,
                                        trip_d_rq,
                                        term3_rq,
                                        sum3_rq,
                                        has_base3_rq,
                                        sum3_adj,
                                        t3_tmp,
                                    )
                                    sum3_adj_ready = True
                                same_m3 = hb3

                        if (
                            (not (w2 > 0.0 and s_count >= 2) or same_m2)
                            and (not need_3 or same_m3)
                            and (not (w_root > 0.0) or hbr)
                        ):
                            sub_val = _score_target_move_cached(
                                r,
                                q,
                                g,
                                k_c,
                                s_count,
                                n_pairs,
                                n_p2,
                                n_triples,
                                n_p3,
                                w2,
                                need_3,
                                w_root,
                                log_w2,
                                log_w3,
                                log_wr,
                                prior,
                                eta_root,
                                p2,
                                one_m_p2,
                                log_p2,
                                log_1m_p2,
                                p3,
                                log_p3,
                                row_tgt,
                                pair_a_rq,
                                pair_b_rq,
                                pair_lp_rq,
                                term2_rq,
                                sum2_adj,
                                t2_tmp,
                                trip_a_rq,
                                trip_b_rq,
                                trip_d_rq,
                                trip_lp_rq,
                                term3_rq,
                                sum3_adj,
                                t3_tmp,
                                term_root_rq,
                                sum_root_adj,
                                tr_tmp,
                            )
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
                elif best_g == k_c:
                    if k_c >= cap_k:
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
                        if w2 > 0.0:
                            term2_rq = np.empty(
                                (r_count, q_count, new_cap, n_pairs, n_p2)
                            )
                        if w3 > 0.0:
                            term3_rq = np.empty(
                                (r_count, q_count, new_cap, n_triples, n_p3)
                            )
                        if w_root > 0.0:
                            term_root_rq = np.empty(
                                (r_count, q_count, new_cap, s_count)
                            )
                        score_target = np.empty(new_cap + 1, dtype=np.bool_)
                        q_l1 = np.empty((new_cap + 1, q_count))
                        lmix_totals = np.empty(new_cap + 1)
                        cap_k = new_cap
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
                                pool[r, q, k_c, s] = ll_val
                    counts[old_c] -= 1
                    counts[k_c] = 1
                    z[b] = k_c
                    k_c += 1
                    for r in range(r_count):
                        for q in range(q_count):
                            dirty_rq[r, q] = 1
                else:
                    _apply_reassign_move_and_caches(
                        ll_brqs,
                        b,
                        old_c,
                        best_g,
                        k_c,
                        b_count,
                        r_count,
                        q_count,
                        s_count,
                        m2,
                        m3,
                        n_pairs,
                        n_p2,
                        n_triples,
                        n_p3,
                        log_prior,
                        prior,
                        eta_root,
                        p2,
                        one_m_p2,
                        log_p2,
                        log_1m_p2,
                        p3,
                        log_p3,
                        pool,
                        counts,
                        z,
                        dirty_rq,
                        has_terms2_rq,
                        has_terms3_rq,
                        has_base2_rq,
                        has_base3_rq,
                        has_root_rq,
                        clone_max,
                        clone_arg,
                        sum_max_rq,
                        base_order_rq,
                        base_mask2_rq,
                        pair_a_rq,
                        pair_b_rq,
                        term2_rq,
                        sum2_rq,
                        trip_a_rq,
                        trip_b_rq,
                        trip_d_rq,
                        term3_rq,
                        sum3_rq,
                        term_root_rq,
                        sum_root_rq,
                        base_score,
                        new_order,
                        t2_tmp,
                        t3_tmp,
                        tr_tmp,
                    )
                sc = best_sc
                base_prior = k_c * conc_log
                for c in range(k_c):
                    base_prior += size_w * math.lgamma(float(counts[c]))
                moved = True
        if not moved:
            break
    return z, sc


@njit(cache=True, nogil=True, parallel=True)
def _polish_batch_par(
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
        zp, sp = _polish_partition_numba(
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
