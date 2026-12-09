"""Numba-compiled leaf scoring primitives for flat subclonal mixture models."""

import math

import numpy as np
from numba import njit, prange

from .logmath import lae as _lae
from .logmath import lse1d as _lse1d
from .logmath import offset_row as _offset_row
from .quadrature_rules import LW3 as _LW3
from .quadrature_rules import P2 as _P2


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
            _offset_row(mu_log_w, r),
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


def compute_polish_max_concurrent(
    m_cnt: int,
    b_count: int,
    r_count: int,
    q_count: int,
    s_count: int,
    max_k_start: int,
    w2: float,
    w3: float,
    w_root: float,
) -> int:
    """Bound concurrent polish workers by an ~512 MB scratch budget."""
    m2_est = min(s_count, 6)
    n_pairs_est = max(1, (m2_est * (m2_est - 1)) // 2)
    m3_est = min(s_count, 5)
    n_triples_est = max(1, (m3_est * (m3_est - 1) * (m3_est - 2)) // 6)
    est_cap_k = min(b_count, max(max_k_start + 12, 16))
    floats_per_slot = (
        (n_pairs_est * len(_P2) if w2 > 0.0 else 0)
        + (n_triples_est * len(_LW3) if w3 > 0.0 else 0)
        + (s_count if w_root > 0.0 else 0)
        + s_count
    )
    bytes_per_worker = max(1, r_count * q_count * est_cap_k * floats_per_slot * 8)
    return max(1, min(m_cnt, 512_000_000 // bytes_per_worker))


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
                    _offset_row(mu_log_w, r),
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
                    _offset_row(mu_log_w, r),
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

            mu_r = _offset_row(mu_log_w, r)
            _, _, lmix_m = _score_one_seg_from_pool(
                work_pool,
                mu_r,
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
                        mu_r,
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
                    mu_r,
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
