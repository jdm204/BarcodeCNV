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

from ..core.numerics.flat_mixture_kernels import (
    _argsort_desc_stable as _argsort_desc_stable,
)
from ..core.numerics.flat_mixture_kernels import (
    _pair_clone_terms as _pair_clone_terms,
)
from ..core.numerics.flat_mixture_kernels import (
    _root_clone_terms as _root_clone_terms,
)
from ..core.numerics.flat_mixture_kernels import (
    _score_one_seg_from_pool as _score_one_seg_from_pool,
)
from ..core.numerics.flat_mixture_kernels import (
    _score_single_segment_move_exact as _score_single_segment_move_exact,
)
from ..core.numerics.flat_mixture_kernels import (
    _score_subclonal_branches as _score_subclonal_branches,
)
from ..core.numerics.flat_mixture_kernels import (
    _segment_scores as _segment_scores,
)
from ..core.numerics.flat_mixture_kernels import (
    _triple_clone_terms as _triple_clone_terms,
)
from ..core.numerics.flat_mixture_polish import (
    _polish_batch_par as _polish_batch_par,
)
from ..core.numerics.flat_mixture_polish import (
    _polish_partition_numba as _polish_partition_numba,
)
from ..core.numerics.logmath import offset_row as _offset_row
from ..core.numerics.quadrature_rules import (
    LW2 as _LW2,
)
from ..core.numerics.quadrature_rules import (
    LW3 as _LW3,
)
from ..core.numerics.quadrature_rules import (
    P2 as _P2,
)
from ..core.numerics.quadrature_rules import (
    P3 as _P3,
)
from ..core.numerics.quadrature_rules import (
    as_kernel_offset_log_weights,
)
from .clone_tree import (
    _numba_threads,
    single_clone_placements,
)
from .clone_tree import (
    _tree_partition_prior as _partition_prior,
)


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


def _compute_polish_max_concurrent(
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


def _propose_basin_neighbors(
    z: np.ndarray,
    b_states: np.ndarray,
    r_count: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Generate deduplicated canonical merge and split proposals around partition z."""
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
    return list(uniq_props.values())


def _fit_partition(ll_grid, mu_log_w, prior, options):
    q_count, b_count, r_count, s_count = ll_grid.shape
    log_prior = np.log(prior)
    prior_opts = options.prior
    w2 = float(prior_opts.two_state_weight)
    w3 = float(prior_opts.three_state_weight)
    w_root = max(0.0, 1.0 - w2 - w3)
    rho = float(prior_opts.subclonal_probability)
    eta_root = float(prior_opts.root_divergence)
    conc = float(prior_opts.concentration)
    log_conc = math.log(conc)
    size_w = float(prior_opts.size_prior_weight)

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
    mu_rq = as_kernel_offset_log_weights(mu_log_w, r_count)
    cache: dict[bytes, float] = {}
    max_cache = 50_000

    score_args = (
        mu_rq,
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
            max_k_start = int(max((int(v.max()) + 1 for v in miss_z), default=1))
            max_concurrent = _compute_polish_max_concurrent(
                m_cnt, b_count, r_count, q_count, s_count, max_k_start, w2, w3, w_root
            )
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
                prop_list = _propose_basin_neighbors(z, b_states, r_count, rng)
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
        mu_rq,
        log_prior,
        prior,
        z_final,
        k_final,
        rho,
        w2,
        w3,
        w_root,
        eta_root,
        _P2,
        _LW2,
        _P3,
        _LW3,
    )
    w = np.exp(log_rho + l1 - lmix)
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


def _predictive_abstention(ll_grid, mu_log_w, prior, z, barcodes, options):
    """Prior-free leave-one-out predictive clone scoring and abstention."""
    _, b_count, _, _ = ll_grid.shape
    z_arr = np.asarray(z, dtype=np.int64)
    k_clones = int(z_arr.max()) + 1
    if k_clones == 1:
        return single_clone_placements(barcodes)

    log_prior = np.log(prior)
    prior_opts = options.prior
    log_odds = np.log(options.placement_odds)
    rho = float(prior_opts.subclonal_probability)
    w2 = float(prior_opts.two_state_weight)
    w3 = float(prior_opts.three_state_weight)
    w_root = max(0.0, 1.0 - w2 - w3)
    log_1m_rho = math.log1p(-rho)
    log_rho = math.log(rho)
    log_w2 = math.log(w2) if w2 > 0.0 else -np.inf
    log_w3 = math.log(w3) if w3 > 0.0 else -np.inf
    log_wr = math.log(w_root) if w_root > 0.0 else -np.inf
    eta_root = float(prior_opts.root_divergence)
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
            as_kernel_offset_log_weights(mu_log_w, r_count),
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
