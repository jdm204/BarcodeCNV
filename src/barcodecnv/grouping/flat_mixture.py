"""Flat clonal-vs-subclonal state-sharing mixture kernels and prior-free abstention.

Numba-accelerated partition scoring, local-move polishing, and leave-one-out
predictive placement for ``SubclonalMixtureOptions(structure="flat")`` and for
seeding the unrooted F81 clone tree search.
"""

import hashlib
import math

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.special import logsumexp

from .clone_tree import (
    _lae,
    _numba_threads,
    single_clone_placements,
)
from .clone_tree import (
    _tree_partition_prior as _partition_prior,
)
from .segment_evidence import (
    _LW2,
    _LW3,
    _P2,
    _P3,
)


@njit(cache=True, nogil=True)
def _lse1d(a):
    m = -np.inf
    for i in range(len(a)):
        if a[i] > m:
            m = a[i]
    if not np.isfinite(m):
        return -np.inf
    s = 0.0
    for i in range(len(a)):
        s += math.exp(a[i] - m)
    return m + math.log(s)


@njit(cache=True, nogil=True)
def _argsort_desc_stable(scores, order):
    n = len(scores)
    for i in range(n):
        order[i] = i
    for i in range(1, n):
        key_idx = order[i]
        key_val = scores[key_idx]
        j = i - 1
        while j >= 0 and scores[order[j]] < key_val:
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = key_idx


@njit(cache=True, nogil=True)
def _pair_clone_terms(xa, xb, p2, one_m_p2, log_p2, log_1m_p2, out):
    n_p2 = len(p2)
    if xa >= xb:
        if xa == -np.inf:
            for j in range(n_p2):
                out[j] = -np.inf
            return
        d = xb - xa
        if d < -45.0:
            for j in range(n_p2):
                out[j] = xa + log_1m_p2[j]
        else:
            ed = math.exp(d)
            for j in range(n_p2):
                out[j] = xa + math.log(one_m_p2[j] + p2[j] * ed)
    else:
        d = xa - xb
        if d < -45.0:
            for j in range(n_p2):
                out[j] = xb + log_p2[j]
        else:
            ed = math.exp(d)
            for j in range(n_p2):
                out[j] = xb + math.log(p2[j] + one_m_p2[j] * ed)


@njit(cache=True, nogil=True)
def _triple_clone_terms(xa, xb, xd, p3, log_p3, out):
    n_p3 = len(p3)
    mx = xa if xa >= xb else xb
    if xd > mx:
        mx = xd
    if mx == -np.inf:
        for j in range(n_p3):
            out[j] = -np.inf
        return
    da = xa - mx
    db = xb - mx
    dd = xd - mx
    if da == 0.0 and db < -45.0 and dd < -45.0:
        for j in range(n_p3):
            out[j] = mx + log_p3[j, 0]
    elif db == 0.0 and da < -45.0 and dd < -45.0:
        for j in range(n_p3):
            out[j] = mx + log_p3[j, 1]
    elif dd == 0.0 and da < -45.0 and db < -45.0:
        for j in range(n_p3):
            out[j] = mx + log_p3[j, 2]
    else:
        ea = 1.0 if da == 0.0 else (0.0 if da < -45.0 else math.exp(da))
        eb = 1.0 if db == 0.0 else (0.0 if db < -45.0 else math.exp(db))
        ed = 1.0 if dd == 0.0 else (0.0 if dd < -45.0 else math.exp(dd))
        for j in range(n_p3):
            out[j] = mx + math.log(p3[j, 0] * ea + p3[j, 1] * eb + p3[j, 2] * ed)


@njit(cache=True, nogil=True)
def _root_clone_terms(row, prior, eta_root, out):
    s_count = len(row)
    top = -np.inf
    for s in range(s_count):
        if row[s] > top:
            top = row[s]
    if top == -np.inf:
        for s in range(s_count):
            out[s] = -np.inf
        return
    marg = 0.0
    for s in range(s_count):
        d = row[s] - top
        if d > -700.0:
            marg += math.exp(d) * prior[s]
    one_m_eta = 1.0 - eta_root
    eta_marg = eta_root * marg
    for s in range(s_count):
        d = row[s] - top
        val = (one_m_eta * math.exp(d) if d > -700.0 else 0.0) + eta_marg
        out[s] = top + math.log(val)


@njit(cache=True, nogil=True)
def _score_subclonal_branches(
    rows,  # (n_rows, S)
    n_rows,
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
    order,
    n_modes,
    s_sum2,
    s_sum3,
    root,
    root_c,
):
    """Exact 3-branch subclonal mixture score (2-state, 3-state, cohort-root)."""
    s_count = len(log_prior)
    n_p2 = len(p2)
    n_p3 = len(lw3)
    sub_val = -np.inf

    # Branch 1: exact 2-state sharing over top states
    if w2 > 0.0 and s_count >= 2:
        m2 = min(s_count, 6)
        acc2 = -np.inf
        for ia in range(m2):
            a = order[ia]
            for ib in range(ia + 1, m2):
                b = order[ib]
                lp_pair = log_prior[a] + log_prior[b] - log_z2
                for j in range(n_p2):
                    s_sum2[j] = lw2[j]
                sum_hi = 0.0
                n_a = 0
                n_b = 0
                for c in range(n_rows):
                    xa = rows[c, a]
                    xb = rows[c, b]
                    if xa >= xb:
                        if xa == -np.inf:
                            sum_hi = -np.inf
                            break
                        d = xb - xa
                        sum_hi += xa
                        if d < -45.0:
                            n_a += 1
                        else:
                            ed = math.exp(d)
                            for j in range(n_p2):
                                s_sum2[j] += math.log(one_m_p2[j] + p2[j] * ed)
                    else:
                        d = xa - xb
                        sum_hi += xb
                        if d < -45.0:
                            n_b += 1
                        else:
                            ed = math.exp(d)
                            for j in range(n_p2):
                                s_sum2[j] += math.log(p2[j] + one_m_p2[j] * ed)
                if sum_hi != -np.inf:
                    for j in range(n_p2):
                        s_sum2[j] += sum_hi + n_a * log_1m_p2[j] + n_b * log_p2[j]
                    acc2 = _lae(acc2, lp_pair + _lse1d(s_sum2))
        sub_val = _lae(sub_val, log_w2 + acc2)

    # Branch 2: exact 3-state sharing when >= 3 distinct clone modes exist
    if w3 > 0.0 and s_count >= 3 and n_rows >= 3 and n_modes >= 3:
        m3 = min(s_count, 5)
        acc3 = -np.inf
        for ia in range(m3):
            a = order[ia]
            for ib in range(ia + 1, m3):
                b = order[ib]
                for ic in range(ib + 1, m3):
                    d_st = order[ic]
                    lp_trip = log_prior[a] + log_prior[b] + log_prior[d_st] - log_z3
                    for j in range(n_p3):
                        s_sum3[j] = lw3[j]
                    sum_hi = 0.0
                    n0 = 0
                    n1 = 0
                    n2 = 0
                    for c in range(n_rows):
                        xa = rows[c, a]
                        xb = rows[c, b]
                        xd = rows[c, d_st]
                        mx = xa if xa >= xb else xb
                        if xd > mx:
                            mx = xd
                        if mx == -np.inf:
                            sum_hi = -np.inf
                            break
                        sum_hi += mx
                        da = xa - mx
                        db = xb - mx
                        dd = xd - mx
                        if da == 0.0 and db < -45.0 and dd < -45.0:
                            n0 += 1
                        elif db == 0.0 and da < -45.0 and dd < -45.0:
                            n1 += 1
                        elif dd == 0.0 and da < -45.0 and db < -45.0:
                            n2 += 1
                        else:
                            ea = (
                                1.0
                                if da == 0.0
                                else (0.0 if da < -45.0 else math.exp(da))
                            )
                            eb = (
                                1.0
                                if db == 0.0
                                else (0.0 if db < -45.0 else math.exp(db))
                            )
                            ed = (
                                1.0
                                if dd == 0.0
                                else (0.0 if dd < -45.0 else math.exp(dd))
                            )
                            for j in range(n_p3):
                                s_sum3[j] += math.log(
                                    p3[j, 0] * ea + p3[j, 1] * eb + p3[j, 2] * ed
                                )
                    if sum_hi != -np.inf:
                        for j in range(n_p3):
                            s_sum3[j] += (
                                sum_hi
                                + n0 * log_p3[j, 0]
                                + n1 * log_p3[j, 1]
                                + n2 * log_p3[j, 2]
                            )
                        acc3 = _lae(acc3, lp_trip + _lse1d(s_sum3))
        sub_val = _lae(sub_val, log_w3 + acc3)

    # Branch 3: unrestricted cohort-root fallback (supports 4+ genotypes cleanly)
    if w_root > 0.0:
        for s in range(s_count):
            root[s] = log_prior[s]
        for c in range(n_rows):
            _root_clone_terms(rows[c], prior, eta_root, root_c)
            for s in range(s_count):
                root[s] += root_c[s]
        sub_val = _lae(sub_val, log_wr + _lse1d(root))

    return sub_val


@njit(cache=True, nogil=True)
def _score_one_seg_from_pool(
    pool_r,  # (Q, K, S)
    mu_log_w,
    log_prior,
    prior,
    k_clones,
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
    q_count, _, s_count = pool_r.shape
    n_p2 = len(p2)
    n_p3 = len(lw3)
    q_l0 = np.empty(q_count)
    q_l1 = np.empty(q_count)
    tot = np.empty(s_count)
    best_state_score = np.empty(s_count)
    distinct_modes = np.empty(s_count, np.int8)
    order = np.empty(s_count, np.int64)
    s_sum2 = np.empty(n_p2)
    s_sum3 = np.empty(n_p3)
    root = np.empty(s_count)
    root_c = np.empty(s_count)

    for q in range(q_count):
        for s in range(s_count):
            tot[s] = 0.0
        sum_max = 0.0
        for c in range(k_clones):
            cm = -np.inf
            for s in range(s_count):
                v = pool_r[q, c, s]
                tot[s] += v
                if v > cm:
                    cm = v
            sum_max += cm
        mx_tot = -np.inf
        mx_l0 = -np.inf
        for s in range(s_count):
            if tot[s] > mx_tot:
                mx_tot = tot[s]
            v = tot[s] + log_prior[s]
            if v > mx_l0:
                mx_l0 = v
        if np.isfinite(mx_l0):
            ss = 0.0
            for s in range(s_count):
                ss += math.exp(tot[s] + log_prior[s] - mx_l0)
            q_l0[q] = mu_log_w[q] + mx_l0 + math.log(ss)
        else:
            q_l0[q] = -np.inf

        if k_clones == 1 or (sum_max - mx_tot < 1.5):
            q_l1[q] = q_l0[q] - 2.0
            continue

        for s in range(s_count):
            best_state_score[s] = -np.inf
            distinct_modes[s] = 0
        for c in range(k_clones):
            m_c = -np.inf
            for s in range(s_count):
                v = pool_r[q, c, s]
                if v > m_c:
                    m_c = v
            arg_c = 0
            best_c = -np.inf
            for s in range(s_count):
                val = pool_r[q, c, s] - m_c + log_prior[s]
                if val > best_state_score[s]:
                    best_state_score[s] = val
                if val > best_c:
                    best_c = val
                    arg_c = s
            distinct_modes[arg_c] = 1

        _argsort_desc_stable(best_state_score, order)
        n_modes = 0
        for s in range(s_count):
            n_modes += distinct_modes[s]
        sub_val = _score_subclonal_branches(
            pool_r[q],
            k_clones,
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
            order,
            n_modes,
            s_sum2,
            s_sum3,
            root,
            root_c,
        )
        q_l1[q] = mu_log_w[q] + sub_val

    l0_r = _lse1d(q_l0)
    l1_r = _lse1d(q_l1)
    lmix_r = _lae(log_1m_rho + l0_r, log_rho + l1_r)
    return l0_r, l1_r, lmix_r


@njit(cache=True, nogil=True)
def _segment_scores(
    ll_grid,
    mu_log_w,
    log_prior,
    prior,
    z,
    k_clones,
    rho,
    w2,
    w3,
    w_root,
    eta_root,
    p2,
    lw2,
    p3,
    lw3,
):
    """Exact clonal L0 and 3-branch state-sharing subclonal L1 (2-state, 3-state, root)."""
    q_count, b_count, r_count, s_count = ll_grid.shape
    l0 = np.empty(r_count)
    l1 = np.empty(r_count)
    lmix = np.empty(r_count)
    log_1m_rho = math.log1p(-rho)
    log_rho = math.log(rho)
    log_w2 = math.log(w2) if w2 > 0 else -np.inf
    log_w3 = math.log(w3) if w3 > 0 else -np.inf
    log_wr = math.log(w_root) if w_root > 0 else -np.inf

    z2 = 0.0
    for a in range(s_count):
        for b in range(a + 1, s_count):
            z2 += prior[a] * prior[b]
    log_z2 = math.log(z2) if z2 > 0 else 0.0

    z3 = 0.0
    if s_count >= 3:
        for a in range(s_count):
            for b in range(a + 1, s_count):
                for c in range(b + 1, s_count):
                    z3 += prior[a] * prior[b] * prior[c]
    log_z3 = math.log(z3) if z3 > 0 else 0.0

    pool = np.zeros((r_count, q_count, k_clones, s_count))
    for b in range(b_count):
        c = z[b]
        for q in range(q_count):
            for r in range(r_count):
                for s in range(s_count):
                    pool[r, q, c, s] += ll_grid[q, b, r, s]

    one_m_p2 = 1.0 - p2
    log_p2 = np.log(p2)
    log_1m_p2 = np.log1p(-p2)
    log_p3 = np.log(p3)

    for r in range(r_count):
        a_r, b_r, c_r = _score_one_seg_from_pool(
            pool[r],
            mu_log_w,
            log_prior,
            prior,
            k_clones,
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
        )
        l0[r] = a_r
        l1[r] = b_r
        lmix[r] = c_r
    return l0, l1, lmix


@njit(cache=True, nogil=True)
def _score_single_segment_move_exact(
    pool_rq,  # (K, S)
    row_old,  # (S,)
    row_tgt,  # (S,)
    old_c,
    tgt_g,
    old_size,
    k_clones,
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
    order,
    n_modes,
    new_k,
):
    """Exact fallback scorer for a single (r, q, tgt_g) when top-state order changes."""
    s_count = len(log_prior)
    n_p2 = len(p2)
    n_p3 = len(lw3)
    s_sum2 = np.empty(n_p2)
    s_sum3 = np.empty(n_p3)
    root = np.empty(s_count)
    root_c = np.empty(s_count)

    # Assemble modified rows in a tiny (new_k, S) stack buffer
    mod = np.empty((new_k, s_count))
    idx = 0
    for c in range(k_clones):
        if c == old_c:
            if old_size == 1:
                continue
            for s in range(s_count):
                mod[idx, s] = row_old[s]
            idx += 1
        elif c == tgt_g:
            for s in range(s_count):
                mod[idx, s] = row_tgt[s]
            idx += 1
        else:
            for s in range(s_count):
                mod[idx, s] = pool_rq[c, s]
            idx += 1
    if tgt_g == k_clones:
        for s in range(s_count):
            mod[idx, s] = row_tgt[s]

    return _score_subclonal_branches(
        mod,
        new_k,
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
        order,
        n_modes,
        s_sum2,
        s_sum3,
        root,
        root_c,
    )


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

    # Partition-invariant totals (tot, mx_tot, q_l0, l0_r) computed ONCE
    mx_tot = np.empty((r_count, q_count))
    q_l0 = np.empty((r_count, q_count))
    l0_r_arr = np.empty(r_count)
    tot_tmp = np.empty(s_count)
    for r in range(r_count):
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
                q_l0[r, q] = mu_log_w[q] + ml0 + math.log(ss)
            else:
                q_l0[r, q] = -np.inf
        l0_r_arr[r] = _lse1d(q_l0[r])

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
    new_sum_max = np.empty(cap_k + 1)
    q_l1 = np.empty((cap_k + 1, q_count))
    lmix_totals = np.empty(cap_k + 1)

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
                for q in range(q_count):
                    if dirty_rq[r, q] != 0:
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
                        if g == old_c:
                            new_sum_max[g] = -np.inf
                            q_l1[g, q] = ql0 - 2.0
                            continue
                        new_k = (
                            k_c - 1 if old_size == 1 else (k_c + 1 if g == k_c else k_c)
                        )
                        if new_k <= 1:
                            new_sum_max[g] = mtot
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
                        new_sum_max[g] = nsm
                        if nsm - mtot >= 1.5:
                            any_sub = True
                        else:
                            q_l1[g, q] = ql0 - 2.0

                    if not any_sub:
                        continue

                    # Lazily populate cross-barcode cached 2-state + root sums for (r, q)
                    if has_terms2_rq[r, q] == 0:
                        hb2 = 1 if (w2 > 0.0 and s_count >= 2) else 0
                        if hb2 != 0:
                            pi = 0
                            for ia in range(m2):
                                a = base_order_rq[r, q, ia]
                                for ib in range(ia + 1, m2):
                                    b_st = base_order_rq[r, q, ib]
                                    pair_a_rq[r, q, pi] = a
                                    pair_b_rq[r, q, pi] = b_st
                                    pair_lp_rq[r, q, pi] = (
                                        log_prior[a] + log_prior[b_st] - log_z2
                                    )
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
                                            sum2_rq[r, q, pi, j] += term2_rq[
                                                r, q, c, pi, j
                                            ]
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

                    # Adjust cached 2-state + root sums for removing barcode b from old_c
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
                                        sum2_rq[r, q, pi, j]
                                        - term2_rq[r, q, old_c, pi, j]
                                        + t2_tmp[j]
                                    )
                            else:
                                for j in range(n_p2):
                                    sum2_adj[pi, j] = (
                                        sum2_rq[r, q, pi, j]
                                        - term2_rq[r, q, old_c, pi, j]
                                    )
                            if not np.isfinite(sum2_adj[pi, 0]):
                                hb2 = False

                    hbr = has_root_rq[r, q] != 0
                    if hbr:
                        if old_size > 1:
                            _root_clone_terms(row_old, prior, eta_root, tr_tmp)
                            for s in range(s_count):
                                sum_root_adj[s] = (
                                    sum_root_rq[r, q, s]
                                    - term_root_rq[r, q, old_c, s]
                                    + tr_tmp[s]
                                )
                        else:
                            for s in range(s_count):
                                sum_root_adj[s] = (
                                    sum_root_rq[r, q, s] - term_root_rq[r, q, old_c, s]
                                )
                        if not np.isfinite(sum_root_adj[0]):
                            hbr = False

                    sum3_adj_ready = False
                    hb3 = False
                    bm2_base = base_mask2_rq[r, q]

                    for g in range(n_targets):
                        if g == old_c or new_sum_max[g] - mtot < 1.5:
                            continue
                        new_k = (
                            k_c - 1 if old_size == 1 else (k_c + 1 if g == k_c else k_c)
                        )
                        if new_k <= 1:
                            continue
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
                                # Lazily build 3-state cache only if a target actually needs it
                                if has_terms3_rq[r, q] == 0:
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
                                                    log_prior[a]
                                                    + log_prior[b_st]
                                                    + log_prior[d_st]
                                                    - log_z3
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
                                                        sum3_rq[r, q, ti, j] += (
                                                            term3_rq[r, q, c, ti, j]
                                                        )
                                                if not np.isfinite(
                                                    sum3_rq[r, q, ti, 0]
                                                ):
                                                    hb3_init = 0
                                                ti += 1
                                    has_base3_rq[r, q] = hb3_init
                                    has_terms3_rq[r, q] = 1
                                if not sum3_adj_ready:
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
                                                        sum3_rq[r, q, ti, j]
                                                        - term3_rq[r, q, old_c, ti, j]
                                                        + t3_tmp[j]
                                                    )
                                            else:
                                                for j in range(n_p3):
                                                    sum3_adj[ti, j] = (
                                                        sum3_rq[r, q, ti, j]
                                                        - term3_rq[r, q, old_c, ti, j]
                                                    )
                                            if not np.isfinite(sum3_adj[ti, 0]):
                                                hb3 = False
                                    sum3_adj_ready = True
                                same_m3 = hb3

                        if (
                            (not (w2 > 0.0 and s_count >= 2) or same_m2)
                            and (not need_3 or same_m3)
                            and (not (w_root > 0.0) or hbr)
                        ):
                            sub_val = -np.inf
                            if w2 > 0.0 and s_count >= 2:
                                acc2 = -np.inf
                                for pi in range(n_pairs):
                                    _pair_clone_terms(
                                        row_tgt[pair_a_rq[r, q, pi]],
                                        row_tgt[pair_b_rq[r, q, pi]],
                                        p2,
                                        one_m_p2,
                                        log_p2,
                                        log_1m_p2,
                                        t2_tmp,
                                    )
                                    if g < k_c:
                                        for j in range(n_p2):
                                            t2_tmp[j] = (
                                                sum2_adj[pi, j]
                                                - term2_rq[r, q, g, pi, j]
                                                + t2_tmp[j]
                                            )
                                    else:
                                        for j in range(n_p2):
                                            t2_tmp[j] = sum2_adj[pi, j] + t2_tmp[j]
                                    acc2 = _lae(
                                        acc2, pair_lp_rq[r, q, pi] + _lse1d(t2_tmp)
                                    )
                                sub_val = _lae(sub_val, log_w2 + acc2)

                            if need_3:
                                acc3 = -np.inf
                                for ti in range(n_triples):
                                    _triple_clone_terms(
                                        row_tgt[trip_a_rq[r, q, ti]],
                                        row_tgt[trip_b_rq[r, q, ti]],
                                        row_tgt[trip_d_rq[r, q, ti]],
                                        p3,
                                        log_p3,
                                        t3_tmp,
                                    )
                                    if g < k_c:
                                        for j in range(n_p3):
                                            t3_tmp[j] = (
                                                sum3_adj[ti, j]
                                                - term3_rq[r, q, g, ti, j]
                                                + t3_tmp[j]
                                            )
                                    else:
                                        for j in range(n_p3):
                                            t3_tmp[j] = sum3_adj[ti, j] + t3_tmp[j]
                                    acc3 = _lae(
                                        acc3, trip_lp_rq[r, q, ti] + _lse1d(t3_tmp)
                                    )
                                sub_val = _lae(sub_val, log_w3 + acc3)

                            if w_root > 0.0:
                                _root_clone_terms(row_tgt, prior, eta_root, tr_tmp)
                                if g < k_c:
                                    for s in range(s_count):
                                        tr_tmp[s] = (
                                            sum_root_adj[s]
                                            - term_root_rq[r, q, g, s]
                                            + tr_tmp[s]
                                        )
                                else:
                                    for s in range(s_count):
                                        tr_tmp[s] = sum_root_adj[s] + tr_tmp[s]
                                sub_val = _lae(sub_val, log_wr + _lse1d(tr_tmp))
                            q_l1[g, q] = mu_log_w[q] + sub_val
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
                            q_l1[g, q] = mu_log_w[q] + sub_val

                l0_r = l0_r_arr[r]
                for g in range(n_targets):
                    if g != old_c:
                        l1_r = _lse1d(q_l1[g])
                        lmix_totals[g] += _lae(log_1m_rho + l0_r, log_rho + l1_r)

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
                        (lg_old_m1 - lg_old)
                        + (math.lgamma(cnt_g + 1.0) - math.lgamma(cnt_g))
                    )
                else:
                    prior_g = base_prior + conc_log + size_w * (lg_old_m1 - lg_old)
                cand_sc = lmix_totals[g] + prior_g
                if cand_sc > best_sc + 1e-7:
                    best_sc = cand_sc
                    best_g = g

            if best_g != -1:
                if old_size == 1:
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
                    k_c -= 1
                    for r in range(r_count):
                        for q in range(q_count):
                            dirty_rq[r, q] = 1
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
                        new_sum_max = np.empty(new_cap + 1)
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
                                # Update only old_c and best_g in place (O(1) clones!)
                                cm_o = -np.inf
                                cm_g = -np.inf
                                for s in range(s_count):
                                    vo = pool[r, q, old_c, s]
                                    if vo > cm_o:
                                        cm_o = vo
                                    vg = pool[r, q, best_g, s]
                                    if vg > cm_g:
                                        cm_g = vg
                                if math.isfinite(
                                    clone_max[r, q, old_c]
                                ) and math.isfinite(clone_max[r, q, best_g]):
                                    sum_max_rq[r, q] += (
                                        cm_o - clone_max[r, q, old_c]
                                    ) + (cm_g - clone_max[r, q, best_g])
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
                                # Recompute base_order_rq and check 2-state set / 3-state order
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
                                                    t2_tmp[j]
                                                    - term2_rq[r, q, old_c, pi, j]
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
                                                    t2_tmp[j]
                                                    - term2_rq[r, q, best_g, pi, j]
                                                )
                                                term2_rq[r, q, best_g, pi, j] = t2_tmp[
                                                    j
                                                ]
                                            if not np.isfinite(sum2_rq[r, q, pi, 0]):
                                                ok2 = 0
                                        has_base2_rq[r, q] = ok2
                                    if has_root_rq[r, q] != 0:
                                        _root_clone_terms(
                                            pool[r, q, old_c], prior, eta_root, tr_tmp
                                        )
                                        for s in range(s_count):
                                            sum_root_rq[r, q, s] += (
                                                tr_tmp[s] - term_root_rq[r, q, old_c, s]
                                            )
                                            term_root_rq[r, q, old_c, s] = tr_tmp[s]
                                        _root_clone_terms(
                                            pool[r, q, best_g], prior, eta_root, tr_tmp
                                        )
                                        for s in range(s_count):
                                            sum_root_rq[r, q, s] += (
                                                tr_tmp[s]
                                                - term_root_rq[r, q, best_g, s]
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
                                                    t3_tmp[j]
                                                    - term3_rq[r, q, old_c, ti, j]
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
                                                    t3_tmp[j]
                                                    - term3_rq[r, q, best_g, ti, j]
                                                )
                                                term3_rq[r, q, best_g, ti, j] = t3_tmp[
                                                    j
                                                ]
                                            if not np.isfinite(sum3_rq[r, q, ti, 0]):
                                                ok3 = 0
                                        has_base3_rq[r, q] = ok3
                                else:
                                    has_terms3_rq[r, q] = 0

                                base_mask2_rq[r, q] = bm2
                    counts[old_c] -= 1
                    counts[best_g] += 1
                    z[b] = best_g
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


@njit(cache=True, nogil=True, parallel=True)
def _score_partitions_batch_par(
    ll_brqs,  # (B, R, Q, S)
    z_batch,  # (M, B)
    k_batch,  # (M,)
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
    """Score a batch of M candidate partitions in parallel."""
    m_count = z_batch.shape[0]
    b_count, r_count, q_count, s_count = ll_brqs.shape
    out = np.empty(m_count)
    if m_count >= 4:
        for m in prange(m_count):
            k_c = k_batch[m]
            z = z_batch[m]
            pool_r = np.empty((q_count, k_c, s_count))
            total = 0.0
            for r in range(r_count):
                for q in range(q_count):
                    for c in range(k_c):
                        for s in range(s_count):
                            pool_r[q, c, s] = 0.0
                for b in range(b_count):
                    c = z[b]
                    for q in range(q_count):
                        for s in range(s_count):
                            pool_r[q, c, s] += ll_brqs[b, r, q, s]
                _, _, lmix_r = _score_one_seg_from_pool(
                    pool_r,
                    mu_log_w,
                    log_prior,
                    prior,
                    k_c,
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
                )
                total += lmix_r
            out[m] = total
    else:
        for m in range(m_count):
            k_c = k_batch[m]
            z = z_batch[m]
            seg_lmix = np.empty(r_count)
            for r in prange(r_count):
                pool_r = np.zeros((q_count, k_c, s_count))
                for b in range(b_count):
                    c = z[b]
                    for q in range(q_count):
                        for s in range(s_count):
                            pool_r[q, c, s] += ll_brqs[b, r, q, s]
                _, _, seg_lmix[r] = _score_one_seg_from_pool(
                    pool_r,
                    mu_log_w,
                    log_prior,
                    prior,
                    k_c,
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
                )
            out[m] = seg_lmix.sum()
    return out


def _canonical(z):
    mapping = {}
    out = np.empty(len(z), dtype=np.int64)
    for i, v in enumerate(z):
        iv = int(v)
        if iv not in mapping:
            mapping[iv] = len(mapping)
        out[i] = mapping[iv]
    return out


def _partition_key(zc: np.ndarray) -> bytes:
    """Compact 16-byte canonical partition digest to bound cache memory."""
    arr = zc.astype(np.uint16, copy=False) if int(zc.max()) < 65535 else zc
    return hashlib.blake2b(arr.tobytes(), digest_size=16).digest()


def _fit_partition(ll_grid, mu_log_w, prior, options):
    q_count, b_count, r_count, s_count = ll_grid.shape
    log_prior = np.log(prior)
    w2 = float(options.two_state_weight)
    w3 = float(options.three_state_weight)
    w_root = max(0.0, 1.0 - w2 - w3)
    rho = float(options.subclonal_probability)
    eta_root = float(options.root_divergence)
    conc = float(options.concentration)
    log_conc = math.log(conc)
    size_w = float(options.size_prior_weight)

    log_1m_rho = math.log1p(-rho)
    log_rho = math.log(rho)
    log_w2 = math.log(w2) if w2 > 0 else -np.inf
    log_w3 = math.log(w3) if w3 > 0 else -np.inf
    log_wr = math.log(w_root) if w_root > 0 else -np.inf

    z2 = sum(
        float(prior[a] * prior[b])
        for a in range(s_count)
        for b in range(a + 1, s_count)
    )
    log_z2 = math.log(z2) if z2 > 0 else 0.0
    z3 = sum(
        float(prior[a] * prior[b] * prior[c])
        for a in range(s_count)
        for b in range(a + 1, s_count)
        for c in range(b + 1, s_count)
    )
    log_z3 = math.log(z3) if z3 > 0 else 0.0

    one_m_p2 = np.ascontiguousarray(1.0 - _P2)
    log_p2 = np.ascontiguousarray(np.log(_P2))
    log_1m_p2 = np.ascontiguousarray(np.log1p(-_P2))
    log_p3 = np.ascontiguousarray(np.log(_P3))

    ll_brqs = np.ascontiguousarray(ll_grid.transpose(1, 2, 0, 3))
    cache: dict[bytes, float] = {}
    max_cache = 50_000

    score_args = (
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
        _P2,
        one_m_p2,
        log_p2,
        log_1m_p2,
        _LW2,
        _P3,
        log_p3,
        _LW3,
    )

    def evaluate_batch(z_list):
        missing_idx = []
        missing_z = []
        missing_k = []
        keys = []
        results = [0.0] * len(z_list)
        for i, z in enumerate(z_list):
            zc = _canonical(z)
            key = _partition_key(zc)
            keys.append((key, zc))
            if key in cache:
                results[i] = cache[key]
            else:
                missing_idx.append(i)
                missing_z.append(zc)
                missing_k.append(int(zc.max()) + 1)
        if missing_z:
            z_arr = np.asarray(missing_z, dtype=np.int64)
            k_arr = np.asarray(missing_k, dtype=np.int64)
            lmix_sums = _score_partitions_batch_par(ll_brqs, z_arr, k_arr, *score_args)
            for idx, lmix_sum in zip(missing_idx, lmix_sums):
                key, zc = keys[idx]
                sc_val = float(lmix_sum) + _partition_prior(zc, conc, size_w)
                if len(cache) < max_cache:
                    cache[key] = sc_val
                results[idx] = sc_val
        return results

    q_mid = q_count // 2
    b_states = ll_grid[q_mid].argmax(axis=-1)
    rng = np.random.default_rng(options.seed)
    starts = [np.zeros(b_count, dtype=np.int64)]
    if 1 < b_count <= 30:
        starts.append(np.arange(b_count, dtype=np.int64))
    for _ in range(options.restarts):
        if b_count > 1:
            k0 = int(rng.integers(2, min(b_count, 8) + 1))
            starts.append(rng.integers(0, k0, size=b_count, dtype=np.int64))

    polished_cache: dict[bytes, tuple[np.ndarray, float]] = {}
    max_polish_cache = 5_000

    def polish_batch(z_list, init_sc_list=None):
        if not z_list:
            return []
        z_can = [_canonical(v) for v in z_list]
        keys = [_partition_key(zc) for zc in z_can]
        results: list[tuple[np.ndarray, float] | None] = [None] * len(z_can)
        miss_idx = []
        miss_z = []
        miss_sc = []
        if init_sc_list is None:
            init_sc_list = evaluate_batch(z_can)
        for i, (zc, key, sc0) in enumerate(zip(z_can, keys, init_sc_list)):
            if key in polished_cache:
                results[i] = polished_cache[key]
            else:
                miss_idx.append(i)
                miss_z.append(zc)
                miss_sc.append(float(sc0))
        if miss_z:
            z_arr = np.asarray(miss_z, dtype=np.int64)
            sc_arr = np.asarray(miss_sc, dtype=np.float64)
            m_cnt = len(miss_z)
            perms_batch = np.empty((m_cnt, 30, b_count), dtype=np.int64)
            for m in range(m_cnt):
                for sw in range(30):
                    perms_batch[m, sw] = rng.permutation(b_count)
            m2_est = min(s_count, 6)
            n_pairs_est = max(1, (m2_est * (m2_est - 1)) // 2)
            m3_est = min(s_count, 5)
            n_triples_est = max(1, (m3_est * (m3_est - 1) * (m3_est - 2)) // 6)
            max_k_start = int(max((int(v.max()) + 1 for v in miss_z), default=1))
            est_cap_k = min(b_count, max(max_k_start + 12, 16))
            floats_per_slot = (
                (n_pairs_est * len(_P2) if w2 > 0.0 else 0)
                + (n_triples_est * len(_LW3) if w3 > 0.0 else 0)
                + (s_count if w_root > 0.0 else 0)
                + s_count
            )
            bytes_per_worker = max(
                1, r_count * q_count * est_cap_k * floats_per_slot * 8
            )
            max_concurrent = max(1, min(m_cnt, 512_000_000 // bytes_per_worker))
            z_out_list = []
            sc_out_list = []
            for start_i in range(0, m_cnt, max_concurrent):
                stop_i = min(m_cnt, start_i + max_concurrent)
                if stop_i - start_i == 1:
                    zp, sp = _polish_partition_numba(
                        ll_brqs,
                        z_arr[start_i],
                        perms_batch[start_i],
                        log_conc,
                        size_w,
                        *score_args,
                        float(sc_arr[start_i]),
                    )
                    z_out_list.append(_canonical(zp))
                    sc_out_list.append(float(sp))
                else:
                    z_out, sc_out = _polish_batch_par(
                        ll_brqs,
                        z_arr[start_i:stop_i],
                        perms_batch[start_i:stop_i],
                        sc_arr[start_i:stop_i],
                        log_conc,
                        size_w,
                        *score_args,
                    )
                    for m_sub in range(stop_i - start_i):
                        z_out_list.append(_canonical(z_out[m_sub]))
                        sc_out_list.append(float(sc_out[m_sub]))
            for idx, zc_out, sp_out in zip(miss_idx, z_out_list, sc_out_list):
                out_pair = (zc_out, sp_out)
                results[idx] = out_pair
                k_in = keys[idx]
                if len(polished_cache) < max_polish_cache:
                    polished_cache[k_in] = out_pair
                k_out = _partition_key(zc_out)
                if len(cache) < max_cache:
                    cache[k_out] = sp_out
        return results

    best_z, best_sc = None, -np.inf
    visited_basins: set[bytes] = set()
    with _numba_threads(options.threads):
        init_polished = polish_batch(starts)
        for z, sc in init_polished:
            for _round in range(20):
                z_key = _partition_key(z)
                if z_key in visited_basins:
                    break
                visited_basins.add(z_key)
                k_c = int(z.max()) + 1
                proposals = []
                for a in range(k_c):
                    for b in range(a + 1, k_c):
                        v = z.copy()
                        v[v == b] = a
                        proposals.append(v)
                for a in range(k_c):
                    members = np.flatnonzero(z == a)
                    if len(members) < 2:
                        continue
                    if len(members) <= 25:
                        for m in members:
                            v = z.copy()
                            v[m] = k_c
                            proposals.append(v)
                    for r in range(r_count):
                        sts = b_states[members, r]
                        uniq = np.unique(sts)
                        if len(uniq) < 2:
                            continue
                        for s_val in uniq:
                            take = members[sts == s_val]
                            if 0 < len(take) < len(members):
                                v = z.copy()
                                v[take] = k_c
                                proposals.append(v)
                    for _ in range(3):
                        take = rng.choice(
                            members,
                            size=int(rng.integers(1, len(members))),
                            replace=False,
                        )
                        v = z.copy()
                        v[take] = k_c
                        proposals.append(v)
                uniq_props = {}
                for v in proposals:
                    vc = _canonical(v)
                    k = _partition_key(vc)
                    if k not in uniq_props:
                        uniq_props[k] = vc
                prop_list = list(uniq_props.values())
                prop_scores = evaluate_batch(prop_list)
                scored = sorted(
                    zip(prop_scores, prop_list), key=lambda t: t[0], reverse=True
                )
                top = scored[:8]
                improved = (sc, z)
                if top:
                    top_polished = polish_batch(
                        [v for _, v in top], [s0 for s0, _ in top]
                    )
                    for vp, sp in top_polished:
                        if sp > improved[0] + 1e-7:
                            improved = (sp, vp)
                if improved[0] > sc + 1e-7:
                    sc, z = improved
                else:
                    break
            if best_z is None or sc > best_sc:
                best_sc, best_z = sc, z.copy()

    # Order clone labels by descending member count (deterministic tie-break)
    counts = np.bincount(best_z)
    order = sorted(range(len(counts)), key=lambda g: (-int(counts[g]), g))
    remap = {old: new for new, old in enumerate(order)}
    z_final = np.array([remap[int(g)] for g in best_z], dtype=np.int64)
    k_final = len(order)
    l0, l1, lmix = _segment_scores(
        ll_grid,
        mu_log_w,
        log_prior,
        prior,
        z_final,
        k_final,
        options.subclonal_probability,
        w2,
        w3,
        w_root,
        options.root_divergence,
        _P2,
        _LW2,
        _P3,
        _LW3,
    )
    w = np.exp(np.log(options.subclonal_probability) + l1 - lmix)
    return dict(z=z_final, k=k_final, score=best_sc, l0=l0, l1=l1, lmix=lmix, w=w)


@njit(cache=True, nogil=True, parallel=True)
def _predictive_abstention_scores_par(
    pool_rqks,  # (R, Q, K, S)
    ll_brqs,  # (B, R, Q, S)
    z,  # (B,)
    counts,  # (K,)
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
    """Exact O(B * K * R * Q * S) leave-one-out predictive scoring on pre-pooled clones."""
    b_count, r_count, q_count, s_count = ll_brqs.shape
    k_clones = pool_rqks.shape[2]
    pred_bk = np.zeros((b_count, k_clones), dtype=np.float64)

    for b in prange(b_count):
        old_c = z[b]
        is_singleton = counts[old_c] == 1
        k_m = k_clones - 1 if is_singleton else k_clones
        work_pool = np.empty((q_count, k_clones, s_count), dtype=np.float64)
        saved_g = np.empty((q_count, s_count), dtype=np.float64)
        local_scores = np.zeros(k_clones, dtype=np.float64)

        for r in range(r_count):
            # Build pool excluding barcode b (compactly removing old_c when singleton)
            slot = 0
            for c in range(k_clones):
                if c == old_c:
                    if is_singleton:
                        continue
                    for q in range(q_count):
                        for s in range(s_count):
                            ll_val = ll_brqs[b, r, q, s]
                            if math.isfinite(ll_val):
                                work_pool[q, slot, s] = pool_rqks[r, q, c, s] - ll_val
                            else:
                                acc = 0.0
                                for bj in range(b_count):
                                    if bj != b and z[bj] == old_c:
                                        acc += ll_brqs[bj, r, q, s]
                                work_pool[q, slot, s] = acc
                else:
                    for q in range(q_count):
                        for s in range(s_count):
                            work_pool[q, slot, s] = pool_rqks[r, q, c, s]
                slot += 1

            _, _, lmix_m = _score_one_seg_from_pool(
                work_pool,
                mu_log_w,
                log_prior,
                prior,
                k_m,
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
            )

            # Evaluate adding barcode b into each existing clone g (and own singleton slot)
            slot = 0
            for g in range(k_clones):
                if is_singleton and g == old_c:
                    for q in range(q_count):
                        for s in range(s_count):
                            work_pool[q, k_m, s] = ll_brqs[b, r, q, s]
                    _, _, lmix_try = _score_one_seg_from_pool(
                        work_pool,
                        mu_log_w,
                        log_prior,
                        prior,
                        k_clones,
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
                    )
                    local_scores[g] += lmix_try - lmix_m
                    continue

                for q in range(q_count):
                    for s in range(s_count):
                        saved_g[q, s] = work_pool[q, slot, s]
                        work_pool[q, slot, s] = saved_g[q, s] + ll_brqs[b, r, q, s]
                _, _, lmix_try = _score_one_seg_from_pool(
                    work_pool,
                    mu_log_w,
                    log_prior,
                    prior,
                    k_m,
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
                )
                for q in range(q_count):
                    for s in range(s_count):
                        work_pool[q, slot, s] = saved_g[q, s]
                local_scores[g] += lmix_try - lmix_m
                slot += 1

        for g in range(k_clones):
            pred_bk[b, g] = local_scores[g]

    return pred_bk


def _predictive_abstention(ll_grid, mu_log_w, prior, z, barcodes, options):
    """Prior-free leave-one-out predictive clone scoring and abstention."""
    _, b_count, _, _ = ll_grid.shape
    z_arr = np.asarray(z, dtype=np.int64)
    k_clones = int(z_arr.max()) + 1
    if k_clones == 1:
        return single_clone_placements(barcodes)

    log_prior = np.log(prior)
    log_odds = np.log(options.placement_odds)
    rho = float(options.subclonal_probability)
    w2 = float(options.two_state_weight)
    w3 = float(options.three_state_weight)
    w_root = max(0.0, 1.0 - w2 - w3)
    log_1m_rho = math.log1p(-rho)
    log_rho = math.log(rho)
    log_w2 = math.log(w2) if w2 > 0.0 else -np.inf
    log_w3 = math.log(w3) if w3 > 0.0 else -np.inf
    log_wr = math.log(w_root) if w_root > 0.0 else -np.inf
    eta_root = float(options.root_divergence)
    s_count_p = len(prior)
    z2 = sum(
        float(prior[a] * prior[b])
        for a in range(s_count_p)
        for b in range(a + 1, s_count_p)
    )
    log_z2 = math.log(z2) if z2 > 0 else 0.0
    z3 = sum(
        float(prior[a] * prior[b] * prior[c])
        for a in range(s_count_p)
        for b in range(a + 1, s_count_p)
        for c in range(b + 1, s_count_p)
    )
    log_z3 = math.log(z3) if z3 > 0 else 0.0

    ll_brqs = np.ascontiguousarray(ll_grid.transpose(1, 2, 0, 3), dtype=np.float64)
    r_count, q_count, s_count = ll_brqs.shape[1], ll_brqs.shape[2], ll_brqs.shape[3]
    pool_rqks = np.zeros((r_count, q_count, k_clones, s_count), dtype=np.float64)
    counts = np.zeros(k_clones, dtype=np.int64)
    for b in range(b_count):
        c = int(z_arr[b])
        counts[c] += 1
        pool_rqks[:, :, c, :] += ll_brqs[b]

    with _numba_threads(options.threads):
        pred_bk = _predictive_abstention_scores_par(
            pool_rqks,
            ll_brqs,
            z_arr,
            counts,
            np.asarray(mu_log_w, dtype=np.float64),
            np.asarray(log_prior, dtype=np.float64),
            np.asarray(prior, dtype=np.float64),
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
            _P2,
            1.0 - _P2,
            np.log(_P2),
            np.log1p(-_P2),
            _LW2,
            _P3,
            np.log(_P3),
            _LW3,
        )

    rows = []
    for b in range(b_count):
        is_singleton = bool(counts[int(z_arr[b])] == 1)
        pred_scores = {g: float(pred_bk[b, g]) for g in range(k_clones)}
        ordered = sorted(pred_scores.items(), key=lambda kv: kv[1], reverse=True)
        best_g, best_s = ordered[0]
        other_scores = np.array([s for _, s in ordered[1:]], dtype=float)
        margin = best_s - ordered[1][1]
        leaf_mass_margin = float(best_s - logsumexp(other_scores))
        credible = tuple(
            sorted(g + 1 for g, s in pred_scores.items() if best_s - s <= log_odds)
        )
        assigned = leaf_mass_margin >= log_odds
        rows.append(
            dict(
                barcode=barcodes[b],
                fit_group=int(z_arr[b]) + 1,
                group=(best_g + 1) if assigned else pd.NA,
                credible_groups=credible,
                clade=(best_g + 1,) if assigned else credible,
                log_margin=float(margin),
                clade_log_margin=float(leaf_mass_margin),
                status="assigned" if assigned else "abstained",
                is_singleton=is_singleton,
            )
        )

    df = pd.DataFrame(rows)
    df["group"] = pd.array(df["group"], dtype="Int64")
    return df
