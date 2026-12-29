"""Numba kernels, spline evaluators, and chunk helpers for Stage-2 segment evidence.

Pure numerical computation kernels (no Stage-2 domain objects):
- 2x2 log-semiring transfer-matrix kernels for locus-unit ASE outlier marginalisation
  and O(B * U * K) leave-one-island-out (LOIO) allele log-likelihoods.
- Fused cubic-table and exact-PMF accumulators for barcode-segment RNA log-likelihood
  profiles over ``xi_grid``.
- Cubic spline construction, zero-copy segment slicing, and drift-marginalised offset
  node evaluation.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange
from scipy.interpolate import CubicSpline

from .clone_tree_kernels import numba_threads
from .depth import numba_thread_scope, poilog_cubic_table, poilog_logpmf
from .logmath import lae as _lae
from .quadrature import _horner_table_lookup

# ---------------------------------------------------------------------------
# Locus-unit ASE outlier transfer-matrix kernels
# ---------------------------------------------------------------------------


@njit(cache=True)
def _unit_transfer(emissions, phase):
    """Exact 2x2 log-semiring transfer matrix across a locus unit."""
    n, k, _ = emissions.shape
    mat = np.full((k, 2, 2), -np.inf)
    for s in range(k):
        mat[s, 0, 0] = 0.0
        mat[s, 1, 1] = 0.0
    for i in range(n):
        p00, p01 = phase[i, 0, 0], phase[i, 0, 1]
        p10, p11 = phase[i, 1, 0], phase[i, 1, 1]
        for s in range(k):
            e0, e1 = emissions[i, s, 0], emissions[i, s, 1]
            for a in range(2):
                u, v = mat[s, a, 0], mat[s, a, 1]
                mat[s, a, 0] = np.logaddexp(u + p00, v + p10) + e0
                mat[s, a, 1] = np.logaddexp(u + p01, v + p11) + e1
    return mat


@njit(cache=True)
def _build_unit_bridges(phase, u_starts, u_ends):
    """Exact 2x2 log-semiring phase-only bridge matrix across each locus unit."""
    u_count = len(u_starts)
    bridges = np.empty((u_count, 2, 2))
    for u in range(u_count):
        lo, hi = u_starts[u], u_ends[u]
        bmat = np.full((2, 2), -np.inf)
        bmat[0, 0] = 0.0
        bmat[1, 1] = 0.0
        for i in range(lo, hi):
            p00, p01 = phase[i, 0, 0], phase[i, 0, 1]
            p10, p11 = phase[i, 1, 0], phase[i, 1, 1]
            for a in range(2):
                x0, x1 = bmat[a, 0], bmat[a, 1]
                bmat[a, 0] = np.logaddexp(x0 + p00, x1 + p10)
                bmat[a, 1] = np.logaddexp(x0 + p01, x1 + p11)
        bridges[u] = bmat
    return bridges


@njit(cache=True)
def _unit_ase_outlier_ll(ase_em_b, ase_log_w, phase, lo, hi):
    """Exact log-marginal ASE outlier emission for one locus unit [lo, hi)."""
    q_count = len(ase_log_w)
    c_vals = np.empty(q_count)
    for q in range(q_count):
        m00, m01 = 0.0, -np.inf
        m10, m11 = -np.inf, 0.0
        for i in range(lo, hi):
            if i == lo:
                p00, p01, p10, p11 = 0.0, -np.inf, -np.inf, 0.0
            else:
                p00, p01 = phase[i, 0, 0], phase[i, 0, 1]
                p10, p11 = phase[i, 1, 0], phase[i, 1, 1]
            e0, e1 = ase_em_b[i, q, 0], ase_em_b[i, q, 1]
            n00 = np.logaddexp(m00 + p00, m01 + p10) + e0
            n01 = np.logaddexp(m00 + p01, m01 + p11) + e1
            n10 = np.logaddexp(m10 + p00, m11 + p10) + e0
            n11 = np.logaddexp(m10 + p01, m11 + p11) + e1
            m00, m01, m10, m11 = n00, n01, n10, n11
        t0 = np.logaddexp(m00, m01)
        t1 = np.logaddexp(m10, m11)
        c_vals[q] = ase_log_w[q] + np.logaddexp(t0, t1) - np.log(2.0)
    mx = np.max(c_vals)
    return mx + np.log(np.sum(np.exp(c_vals - mx)))


@njit(cache=True)
def _fill_unit_step(
    step_mat,
    allele_em_b,
    ase_em_b,
    ase_log_w,
    phase,
    lo,
    hi,
    bmat,
    use_out,
    log_in,
    log_out,
):
    """Populate per-state 2x2 log-semiring transfer matrix for one locus unit."""
    k_count = step_mat.shape[0]
    has_obs = False
    for i in range(lo, hi):
        for s in range(k_count):
            if allele_em_b[i, s, 0] != 0.0 or allele_em_b[i, s, 1] != 0.0:
                has_obs = True
                break
        if has_obs:
            break
    if not has_obs:
        for s in range(k_count):
            step_mat[s, 0, 0] = bmat[0, 0]
            step_mat[s, 0, 1] = bmat[0, 1]
            step_mat[s, 1, 0] = bmat[1, 0]
            step_mat[s, 1, 1] = bmat[1, 1]
        return

    in_mat = _unit_transfer(allele_em_b[lo:hi], phase[lo:hi])
    if use_out:
        c_out = _unit_ase_outlier_ll(ase_em_b, ase_log_w, phase, lo, hi)
        for s in range(k_count):
            step_mat[s, 0, 0] = np.logaddexp(
                log_in + in_mat[s, 0, 0], log_out + c_out + bmat[0, 0]
            )
            step_mat[s, 0, 1] = np.logaddexp(
                log_in + in_mat[s, 0, 1], log_out + c_out + bmat[0, 1]
            )
            step_mat[s, 1, 0] = np.logaddexp(
                log_in + in_mat[s, 1, 0], log_out + c_out + bmat[1, 0]
            )
            step_mat[s, 1, 1] = np.logaddexp(
                log_in + in_mat[s, 1, 1], log_out + c_out + bmat[1, 1]
            )
    else:
        for s in range(k_count):
            step_mat[s, 0, 0] = in_mat[s, 0, 0]
            step_mat[s, 0, 1] = in_mat[s, 0, 1]
            step_mat[s, 1, 0] = in_mat[s, 1, 0]
            step_mat[s, 1, 1] = in_mat[s, 1, 1]


@njit(cache=True)
def _advance_phase_fwd(fwd, step_mat):
    """Advance forward phase vector by one unit's (K, 2, 2) log-semiring transfer."""
    for s in range(fwd.shape[0]):
        f0, f1 = fwd[s, 0], fwd[s, 1]
        fwd[s, 0] = np.logaddexp(f0 + step_mat[s, 0, 0], f1 + step_mat[s, 1, 0])
        fwd[s, 1] = np.logaddexp(f0 + step_mat[s, 0, 1], f1 + step_mat[s, 1, 1])


@njit(cache=True)
def robust_allele_segment(
    allele_em, ase_em, ase_log_w, phase, phase_init, u_starts, u_ends, eps_af
):
    """Exact marginalization over all 2^L locus-unit ASE outlier subsets with phase continuity."""
    b_count, _, k_count, _ = allele_em.shape
    u_count = len(u_starts)
    out = np.empty((b_count, k_count))
    use_out = eps_af > 0.0
    log_in = np.log1p(-eps_af) if use_out else 0.0
    log_out = np.log(eps_af) if use_out else -np.inf
    bridges = _build_unit_bridges(phase, u_starts, u_ends)
    step_mat = np.empty((k_count, 2, 2))
    fwd = np.empty((k_count, 2))

    for b in range(b_count):
        for s in range(k_count):
            fwd[s, 0] = phase_init[0]
            fwd[s, 1] = phase_init[1]
        for u in range(u_count):
            _fill_unit_step(
                step_mat,
                allele_em[b],
                ase_em[b],
                ase_log_w,
                phase,
                u_starts[u],
                u_ends[u],
                bridges[u],
                use_out,
                log_in,
                log_out,
            )
            _advance_phase_fwd(fwd, step_mat)
        for s in range(k_count):
            out[b, s] = np.logaddexp(fwd[s, 0], fwd[s, 1])
    return out


@njit(cache=True)
def robust_allele_segment_loio(
    allele_em, ase_em, ase_log_w, phase, phase_init, u_starts, u_ends, eps_af
):
    """Exact O(B * U * K) full + leave-one-island-out allele log-likelihoods."""
    b_count, _, k_count, _ = allele_em.shape
    u_count = len(u_starts)
    out = np.empty((b_count, k_count))
    loio = np.empty((b_count, u_count, k_count))
    use_out = eps_af > 0.0
    log_in = np.log1p(-eps_af) if use_out else 0.0
    log_out = np.log(eps_af) if use_out else -np.inf
    bridges = _build_unit_bridges(phase, u_starts, u_ends)

    prefix = np.empty((u_count, k_count, 2))
    mats = np.empty((u_count, k_count, 2, 2))
    fwd = np.empty((k_count, 2))
    bwd = np.empty((k_count, 2))

    for b in range(b_count):
        for s in range(k_count):
            fwd[s, 0] = phase_init[0]
            fwd[s, 1] = phase_init[1]
        for u in range(u_count):
            for s in range(k_count):
                prefix[u, s, 0] = fwd[s, 0]
                prefix[u, s, 1] = fwd[s, 1]
            _fill_unit_step(
                mats[u],
                allele_em[b],
                ase_em[b],
                ase_log_w,
                phase,
                u_starts[u],
                u_ends[u],
                bridges[u],
                use_out,
                log_in,
                log_out,
            )
            _advance_phase_fwd(fwd, mats[u])

        for s in range(k_count):
            out[b, s] = np.logaddexp(fwd[s, 0], fwd[s, 1])
            bwd[s, 0] = 0.0
            bwd[s, 1] = 0.0

        for u in range(u_count - 1, -1, -1):
            bmat = bridges[u]
            for s in range(k_count):
                p0, p1 = prefix[u, s, 0], prefix[u, s, 1]
                q0 = np.logaddexp(p0 + bmat[0, 0], p1 + bmat[1, 0])
                q1 = np.logaddexp(p0 + bmat[0, 1], p1 + bmat[1, 1])
                loio[b, u, s] = np.logaddexp(q0 + bwd[s, 0], q1 + bwd[s, 1])
                bw0, bw1 = bwd[s, 0], bwd[s, 1]
                bwd[s, 0] = np.logaddexp(mats[u, s, 0, 0] + bw0, mats[u, s, 0, 1] + bw1)
                bwd[s, 1] = np.logaddexp(mats[u, s, 1, 0] + bw0, mats[u, s, 1, 1] + bw1)
    return out, loio


def allele_batch_chunk_size(
    b_count: int,
    m_len: int,
    n_channels: int,
    *,
    budget_bytes: int = 128 * 1024 * 1024,
) -> int:
    """Choose barcode chunk size bounding dense ``(chunk, m_len, n_channels, 2)`` scratch."""
    bytes_per_bc = max(1, int(m_len) * int(n_channels) * 2 * 8)
    return max(1, min(int(b_count), int(budget_bytes) // bytes_per_bc))


# ---------------------------------------------------------------------------
# Fused RNA xi_grid accumulators & cubic spline evaluators
# ---------------------------------------------------------------------------


@njit(cache=True, inline="always")
def _accumulate_rna_xi_barcode(
    b,
    start,
    stop,
    g_count,
    adj_expected,
    g_weight,
    g_seg,
    xi_grid,
    xi_min,
    xi_max,
    mu_shift,
    sig_coeffs,
    out_coeffs,
    u_min,
    u_max,
    du,
    inv_du,
    use_out,
    log_1m_pout,
    log_pout,
    rna_seg_xi,
    miss,
):
    """Accumulate fused table-based RNA ``xi_grid`` totals for one barcode ``b``."""
    k_cap = sig_coeffs.shape[0]
    n_int = sig_coeffs.shape[1]
    n_xi = len(xi_grid)
    for i in range(start, stop):
        yi = g_count[i]
        exp_i = adj_expected[i]
        if yi < k_cap and exp_i > 0.0:
            u0 = math.log(exp_i)
            u_lo = u0 + mu_shift + xi_min
            u_hi = u0 + mu_shift + xi_max
            if (
                u_lo >= u_min
                and u_hi < u_max
                and ((not use_out) or (u_min <= u0 < u_max))
            ):
                ki = int(yi)
                w_i = g_weight[i]
                seg_i = g_seg[i]
                out_val = 0.0
                if use_out:
                    out_val = _horner_table_lookup(
                        ki, u0, out_coeffs, u_min, du, inv_du, n_int
                    )
                for k_xi in range(n_xi):
                    val = _horner_table_lookup(
                        ki,
                        u0 + mu_shift + xi_grid[k_xi],
                        sig_coeffs,
                        u_min,
                        du,
                        inv_du,
                        n_int,
                    )
                    if use_out:
                        val = _lae(log_1m_pout + val, log_pout + out_val)
                    rna_seg_xi[b, seg_i, k_xi] += w_i * val
                continue
        miss[i] = 1


@njit(cache=True, nogil=True)
def _accumulate_rna_xi_table_serial(
    g_count,
    adj_expected,
    g_weight,
    g_seg,
    bc_bounds,
    xi_grid,
    mu_shift,
    sig_coeffs,
    out_coeffs,
    u_min,
    u_max,
    du,
    inv_du,
    use_out,
    log_1m_pout,
    log_pout,
    rna_seg_xi,
):
    """Fused serial accumulation of table-based RNA log-likelihoods over ``xi_grid``."""
    b_count = len(bc_bounds) - 1
    miss = np.zeros(len(g_count), dtype=np.uint8)
    xi_min = float(np.min(xi_grid))
    xi_max = float(np.max(xi_grid))
    for b in range(b_count):
        _accumulate_rna_xi_barcode(
            b,
            bc_bounds[b],
            bc_bounds[b + 1],
            g_count,
            adj_expected,
            g_weight,
            g_seg,
            xi_grid,
            xi_min,
            xi_max,
            mu_shift,
            sig_coeffs,
            out_coeffs,
            u_min,
            u_max,
            du,
            inv_du,
            use_out,
            log_1m_pout,
            log_pout,
            rna_seg_xi,
            miss,
        )
    return miss


@njit(cache=True, nogil=True, parallel=True)
def _accumulate_rna_xi_table_par(
    g_count,
    adj_expected,
    g_weight,
    g_seg,
    bc_bounds,
    xi_grid,
    mu_shift,
    sig_coeffs,
    out_coeffs,
    u_min,
    u_max,
    du,
    inv_du,
    use_out,
    log_1m_pout,
    log_pout,
    rna_seg_xi,
):
    """Fused parallel accumulation of table-based RNA log-likelihoods over ``xi_grid``."""
    b_count = len(bc_bounds) - 1
    miss = np.zeros(len(g_count), dtype=np.uint8)
    xi_min = float(np.min(xi_grid))
    xi_max = float(np.max(xi_grid))
    for b in prange(b_count):
        _accumulate_rna_xi_barcode(
            b,
            bc_bounds[b],
            bc_bounds[b + 1],
            g_count,
            adj_expected,
            g_weight,
            g_seg,
            xi_grid,
            xi_min,
            xi_max,
            mu_shift,
            sig_coeffs,
            out_coeffs,
            u_min,
            u_max,
            du,
            inv_du,
            use_out,
            log_1m_pout,
            log_pout,
            rna_seg_xi,
            miss,
        )
    return miss


def _accumulate_rna_xi_exact_loop(
    g_count,
    adj_expected,
    g_weight,
    g_group,
    g_seg,
    xi_grid,
    mu_shift,
    depth_family,
    sigma,
    alpha,
    p_out,
    out_sd,
    threads,
    rna_seg_xi,
    nb_logpmf_fn=None,
):
    """Accumulate ``rna_seg_xi`` directly across ``xi_grid`` using exact PMFs."""
    out_ll = (
        poilog_logpmf(g_count, adj_expected, out_sd, threads=threads)
        if p_out > 0
        else None
    )
    for k_xi, xi in enumerate(xi_grid):
        rate = adj_expected * np.exp(mu_shift + xi)
        if depth_family == "pln":
            ll = poilog_logpmf(g_count, rate, sigma, threads=threads)
        else:
            ll = nb_logpmf_fn(g_count, rate, alpha)
        if p_out > 0:
            ll = np.logaddexp(np.log1p(-p_out) + ll, np.log(p_out) + out_ll)
        np.add.at(rna_seg_xi[:, :, k_xi], (g_group, g_seg), g_weight * ll)


def accumulate_rna_xi_grid(
    g_count: np.ndarray,
    adj_expected: np.ndarray,
    g_weight: np.ndarray,
    g_group: np.ndarray,
    g_seg: np.ndarray,
    b_count: int,
    xi_grid: np.ndarray,
    mu_shift: float,
    depth_family: str,
    sigma: float,
    alpha: float,
    p_out: float,
    out_sd: float,
    threads: int,
    rna_seg_xi: np.ndarray,
    nb_logpmf_fn,
) -> None:
    """Populate ``rna_seg_xi`` using fused cubic-table Numba lookup or exact PMFs."""
    if len(g_count) == 0:
        return
    use_fused = (
        len(g_count) >= 4096
        and depth_family == "pln"
        and sigma >= 0.10
        and (p_out <= 0.0 or out_sd >= 0.10)
    )
    if use_fused:
        if bool(np.all(g_group[:-1] <= g_group[1:])):
            g_count_s = g_count
            adj_s = adj_expected
            g_weight_s = g_weight
            g_group_s = g_group
            g_seg_s = g_seg
        else:
            order_g = np.argsort(g_group, kind="mergesort")
            g_count_s = g_count[order_g]
            adj_s = adj_expected[order_g]
            g_weight_s = g_weight[order_g]
            g_group_s = g_group[order_g]
            g_seg_s = g_seg[order_g]
        bc_bounds = np.searchsorted(g_group_s, np.arange(b_count + 1))
        sig_coeffs, u_min, u_max, du = poilog_cubic_table(sigma, threads=threads)
        use_out = p_out > 0.0
        if use_out:
            out_coeffs, _, _, _ = poilog_cubic_table(float(out_sd), threads=threads)
            log_1m_pout = math.log1p(-p_out)
            log_pout = math.log(p_out)
        else:
            out_coeffs = sig_coeffs
            log_1m_pout = 0.0
            log_pout = -np.inf
        inv_du = 1.0 / du
        table_args = (
            g_count_s,
            adj_s,
            g_weight_s,
            g_seg_s,
            bc_bounds,
            xi_grid,
            float(mu_shift),
            sig_coeffs,
            out_coeffs,
            u_min,
            u_max,
            du,
            inv_du,
            use_out,
            log_1m_pout,
            log_pout,
            rna_seg_xi,
        )
        if threads > 1:
            with numba_thread_scope(threads) as workers:
                acc_fn = (
                    _accumulate_rna_xi_table_par
                    if workers > 1
                    else _accumulate_rna_xi_table_serial
                )
                miss = acc_fn(*table_args)
        else:
            miss = _accumulate_rna_xi_table_serial(*table_args)
        miss_idx = np.flatnonzero(miss)
        if len(miss_idx):
            _accumulate_rna_xi_exact_loop(
                g_count_s[miss_idx],
                adj_s[miss_idx],
                g_weight_s[miss_idx],
                g_group_s[miss_idx],
                g_seg_s[miss_idx],
                xi_grid,
                float(mu_shift),
                depth_family,
                sigma,
                alpha,
                p_out,
                out_sd,
                threads,
                rna_seg_xi,
                nb_logpmf_fn,
            )
    else:
        _accumulate_rna_xi_exact_loop(
            g_count,
            adj_expected,
            g_weight,
            g_group,
            g_seg,
            xi_grid,
            float(mu_shift),
            depth_family,
            sigma,
            alpha,
            p_out,
            out_sd,
            threads,
            rna_seg_xi,
            nb_logpmf_fn,
        )


def build_rna_spline(xi_grid: np.ndarray, rna_seg_xi: np.ndarray) -> CubicSpline:
    """Build a cubic spline interpolating ``rna_seg_xi`` along its trailing ``xi_grid`` axis."""
    return CubicSpline(xi_grid, rna_seg_xi, axis=-1)


def slice_rna_spline(spline: CubicSpline, seg_selector) -> CubicSpline:
    """Construct a zero-fit cubic spline view restricted to a segment slice or index array."""
    return CubicSpline.construct_fast(
        spline.c[:, :, :, seg_selector], spline.x, axis=spline.axis
    )


@njit(parallel=True, cache=True)
def _integrate_drift(C, idx, dx, lw):
    B, R = C.shape[:2]
    N, D = dx.shape
    out = np.empty((B, R, N))
    for b0 in prange(B * R):
        b = b0 // R
        r = b0 % R
        buf = np.empty(D)
        for i in range(N):
            high = -np.inf
            for j in range(D):
                k = idx[i, j]
                t = dx[i, j]
                u = (
                    ((C[b, r, k, 0] * t + C[b, r, k, 1]) * t + C[b, r, k, 2]) * t
                    + C[b, r, k, 3]
                ) + lw[b, r, j]
                high = max(high, u)
                buf[j] = u
            total = 0.0
            for j in range(D):
                total += math.exp(buf[j] - high)
            out[b, r, i] = high + math.log(total)
    return out


def packed_rna(spline, nodes, folds, shift, drift, weights, lo, hi, zero_cn, threads):
    """Return (barcode, region, target) values and an (offset, fold) lookup.

    A zero-copy ambient floor is constant across reference offsets. Store
    each such fold once, including when the catalogue contains several.
    """
    zero = (
        np.zeros(len(folds), dtype=bool)
        if zero_cn is None
        else np.asarray(zero_cn, bool)
    )
    base = np.asarray(folds) + shift
    targets = np.concatenate((base[zero], (nodes[:, None] + base[~zero]).ravel()))
    index = np.empty((len(nodes), len(base)), dtype=np.int64)
    index[:, zero] = np.arange(zero.sum())
    index[:, ~zero] = np.arange(zero.sum(), len(targets)).reshape(
        len(nodes), int((~zero).sum())
    )
    t = np.clip(targets[:, None] + drift, lo, hi)
    ix = np.clip(spline.x.searchsorted(t, side="right") - 1, 0, len(spline.x) - 2)
    coeff = np.ascontiguousarray(spline.c.transpose(2, 3, 1, 0))
    with numba_threads(threads):
        weights = np.broadcast_to(weights, (*coeff.shape[:2], len(drift)))
        values = _integrate_drift(coeff, ix, t - spline.x[ix], weights)
    return values, index


def eval_spline_rna_on_nodes(
    spline_obj: CubicSpline,
    nodes: np.ndarray,
    log_folds: np.ndarray,
    p_shift: float,
    delta_nodes: np.ndarray,
    delta_log_w: np.ndarray,
    xi_lo: float,
    xi_hi: float,
    b_count: int,
    n_segs: int,
    zero_cn_mask: np.ndarray | None = None,
    threads: int = 1,
) -> np.ndarray:
    """Evaluate drift-marginalised spline RNA log-likelihoods on offset ``nodes``."""
    values, index = packed_rna(
        spline_obj,
        nodes,
        log_folds,
        p_shift,
        delta_nodes,
        delta_log_w,
        xi_lo,
        xi_hi,
        zero_cn_mask,
        threads,
    )
    return values[:, :, index].transpose(2, 0, 1, 3)


# ---------------------------------------------------------------------------
# Per-barcode nuclear RNA baseline centering (Stage-2 RNA + expressed weights)
# ---------------------------------------------------------------------------


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute weighted median of 1D finite ``values``."""
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    total = float(w.sum())
    if total <= 0.0 or not np.isfinite(total):
        return float(np.median(v))
    cdf = np.cumsum(w)
    idx = min(int(np.searchsorted(cdf, 0.5 * total)), len(v) - 1)
    return float(v[idx])


def _parabolic_grid_mode(curve: np.ndarray, grid: np.ndarray, step: float) -> float:
    """Return sub-grid parabolic mode of a 1D log-likelihood curve on uniform ``grid``."""
    idx = int(np.argmax(curve))
    val = float(grid[idx])
    if 0 < idx < len(grid) - 1:
        y0, y1, y2 = float(curve[idx - 1]), float(curve[idx]), float(curve[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if denom < -1e-12:
            val += float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) * step
    return val


def estimate_barcode_nuclear_offsets(
    g_count: np.ndarray,
    g_expected: np.ndarray,
    g_weight: np.ndarray,
    g_group: np.ndarray,
    g_seg: np.ndarray,
    b_count: int,
    r_count: int,
    *,
    depth_family: str,
    sigma: float,
    alpha: float,
    nb_logpmf_fn,
    variance=None,
    mu_shift: float = 0.0,
    p_out: float = 0.05,
    out_sd: float = 1.0,
    threads: int = 8,
) -> np.ndarray:
    """Estimate per-barcode log nuclear offsets via Stage-2 fixed-outlier RNA scoring."""
    if depth_family != "pln" and nb_logpmf_fn is None:
        raise ValueError("nb_logpmf_fn is required when depth_family != 'pln'")
    if len(g_count) == 0 or b_count == 0 or r_count == 0:
        return np.zeros(b_count, dtype=np.float64)

    g_count_f = np.asarray(g_count, dtype=np.float64)
    g_exp_f = np.asarray(g_expected, dtype=np.float64)
    g_w_f = np.asarray(g_weight, dtype=np.float64)
    g_grp_i = np.asarray(g_group, dtype=np.int64)
    g_seg_i = np.asarray(g_seg, dtype=np.int64)

    seg_exp = np.zeros((b_count, r_count), dtype=np.float64)
    np.add.at(seg_exp, (g_grp_i, g_seg_i), g_exp_f)
    good_seg = seg_exp.mean(axis=0) > 20.0
    if int(good_seg.sum()) < 5:
        return np.zeros(b_count, dtype=np.float64)

    gene_w = g_w_f * (g_exp_f / (1.0 + g_exp_f))
    seg_w = np.zeros((b_count, r_count), dtype=np.float64)
    np.add.at(seg_w, (g_grp_i, g_seg_i), gene_w)

    deltas = np.linspace(-1.2, 1.2, 49)
    step = float(deltas[1] - deltas[0])
    seg_ll = np.zeros((b_count, r_count, len(deltas)), dtype=np.float64)
    from .gene_variance import dispersion_batches

    batches = (
        dispersion_batches(depth_family, mu_shift, alpha, variance)
        if variance is not None
        else [(slice(None), mu_shift, sigma, alpha)]
    )
    for rows, shift, sd, dispersion in batches:
        accumulate_rna_xi_grid(
            g_count_f[rows],
            g_exp_f[rows],
            g_w_f[rows],
            g_grp_i[rows],
            g_seg_i[rows],
            b_count,
            deltas,
            shift,
            depth_family,
            sd,
            dispersion,
            p_out,
            out_sd,
            threads,
            seg_ll,
            nb_logpmf_fn,
        )

    good_ix = np.flatnonzero(good_seg)
    lr = np.full((b_count, len(good_ix)), np.nan, dtype=np.float64)
    for ri_loc, ri in enumerate(good_ix):
        for bi in range(b_count):
            if seg_exp[bi, ri] < 20.0 or seg_w[bi, ri] <= 0.0:
                continue
            lr[bi, ri_loc] = _parabolic_grid_mode(seg_ll[bi, ri], deltas, step)

    seg_med = np.zeros(len(good_ix), dtype=np.float64)
    for ri_loc, ri in enumerate(good_ix):
        fin = np.isfinite(lr[:, ri_loc])
        if np.any(fin):
            seg_med[ri_loc] = _weighted_median(lr[fin, ri_loc], seg_w[fin, ri])

    bc_offset = np.zeros(b_count, dtype=np.float64)
    for bi in range(b_count):
        strong = np.isfinite(lr[bi])
        vals = lr[bi, strong] - seg_med[strong]
        wts = seg_w[bi, good_ix[strong]]
        weak = (~strong) & (seg_w[bi, good_ix] > 0.0)
        if np.any(weak) and float(seg_exp[bi, good_ix[weak]].sum()) >= 20.0:
            pooled = np.zeros(len(deltas), dtype=np.float64)
            for ri_loc in np.flatnonzero(weak):
                ri = good_ix[ri_loc]
                pooled += np.interp(deltas + seg_med[ri_loc], deltas, seg_ll[bi, ri])
            weak_mode = _parabolic_grid_mode(pooled, deltas, step)
            weak_w = float(seg_w[bi, good_ix[weak]].sum())
            vals = np.append(vals, weak_mode)
            wts = np.append(wts, weak_w)
        if len(vals) > 0:
            bc_offset[bi] = _weighted_median(vals, wts)
    bc_offset -= float(np.median(bc_offset))
    return bc_offset
