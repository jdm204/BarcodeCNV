"""Pure state tables, likelihood kernels, and exact phase-marginalized HMM decoder."""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.optimize import minimize, minimize_scalar
from scipy.special import betaln, gammaln, log_ndtr

from ..core.cn_states import is_loh_label, parse_cn_state, parse_haplotype_pair
from ..core.genome import HG38_CENTROMERE_MAP
from ..core.numerics.logmath import lae as _lse2
from ..core.numerics.logmath import lse1d as _lse_1d
from .region_states import _phase_scores

_CENTROMERES = HG38_CENTROMERE_MAP


def _build_clonal_state_table(
    specs: tuple[tuple[str, float], ...],
    *,
    baseline_ploidy: int = 2,
    loh_theta: float = 0.96,
) -> tuple[tuple[str, float, float, bool, float], ...]:
    """Derive ``(label, copy_number, theta_major, is_loh, init_weight)`` from canonical CN labels."""
    rows = []
    for label, weight in specs:
        pair = parse_haplotype_pair(label)
        if pair is not None:
            major, minor = pair
            total = major + minor
            is_loh = is_loh_label(label)
            theta = loh_theta if is_loh else (0.5 if total == 0 else major / total)
            rows.append((label, float(total), float(theta), is_loh, float(weight)))
        else:
            total, is_loh = parse_cn_state(
                label, baseline_ploidy=baseline_ploidy, is_dual=False
            )
            rows.append((label, float(total), 0.50, is_loh, float(weight)))
    return tuple(rows)


# (label, copy_number, theta_major, is_loh, init_weight)
_STATES_2N = _build_clonal_state_table(
    (
        ("1+0", 0.04),
        ("2+0", 0.04),
        ("1+1", 0.72),
        ("2+1", 0.12),
        ("2+2", 0.04),
        ("3+1", 0.04),
    ),
    baseline_ploidy=2,
)
_STATES_3N = _build_clonal_state_table(
    (
        ("1+0", 0.05),
        ("2+0", 0.10),
        ("3+0", 0.15),
        ("1+1", 0.10),
        ("2+1", 0.40),
        ("2+2", 0.08),
        ("3+1", 0.07),
        ("4+1", 0.05),
    ),
    baseline_ploidy=3,
)
_STATES_COUNTS = _build_clonal_state_table(
    (("loss", 0.08), ("neutral", 0.84), ("gain", 0.08)),
    baseline_ploidy=2,
)
_STATES_COUNTS_3N = _build_clonal_state_table(
    (("loss", 0.15), ("neutral", 0.70), ("gain", 0.15)),
    baseline_ploidy=3,
)


def _map_positions_to_genes(
    s_pos: np.ndarray,
    g_starts: np.ndarray,
    g_ends: np.ndarray,
    flank_bp: int,
) -> np.ndarray:
    """Map genomic positions to the exact nearest gene interval within ``flank_bp``.

    Handles unsorted, overlapping, and nested gene intervals exactly via sorted
    interval lookup with prefix-maximum end bounds.

    Deterministic tie-breaking rule (in priority order):
    1. Minimum distance ``max(0, start - pos, pos - end)`` (containment ``0`` wins).
    2. Shortest gene span ``end - start``.
    3. Smallest gene ``start``.
    4. Smallest original index in ``g_starts``.
    """
    n_s = len(s_pos)
    n_g = len(g_starts)
    assigned = np.full(n_s, -1, dtype=np.int64)
    if n_s == 0 or n_g == 0:
        return assigned

    lo = np.minimum(g_starts, g_ends).astype(np.int64, copy=False)
    hi = np.maximum(g_starts, g_ends).astype(np.int64, copy=False)
    spans = hi - lo
    orig = np.arange(n_g, dtype=np.int64)
    order = np.lexsort((orig, spans, lo))

    s_lo = lo[order]
    s_hi = hi[order]
    s_len = spans[order]
    s_orig = orig[order]
    pref_max_end = np.maximum.accumulate(s_hi)

    r_idx = np.searchsorted(s_lo, s_pos, side="right")
    flank = int(flank_bp)

    for j in range(n_s):
        p = int(s_pos[j])
        rk = int(r_idx[j])
        best_orig = -1
        best_d = flank + 1
        best_len = 0
        best_s = 0

        if rk < n_g:
            d_r = int(s_lo[rk]) - p
            if d_r <= flank:
                best_orig = int(s_orig[rk])
                best_d = d_r
                best_len = int(s_len[rk])
                best_s = int(s_lo[rk])

        k = rk - 1
        while k >= 0:
            limit_d = best_d if best_orig != -1 else flank
            if int(pref_max_end[k]) < p - limit_d:
                break
            hi_k = int(s_hi[k])
            d = 0 if p <= hi_k else p - hi_k
            if d <= limit_d:
                len_k = int(s_len[k])
                lo_k = int(s_lo[k])
                orig_k = int(s_orig[k])
                if best_orig == -1 or (d, len_k, lo_k, orig_k) < (
                    best_d,
                    best_len,
                    best_s,
                    best_orig,
                ):
                    best_orig = orig_k
                    best_d = d
                    best_len = len_k
                    best_s = lo_k
            k -= 1

        assigned[j] = best_orig
    return assigned


def _fit_nb_dispersion(mean_x: np.ndarray, frac_cells: np.ndarray) -> float:
    """Fit global NB dispersion r from p_g = 1 - (1 + mean_x / r)^(-r)."""
    if len(mean_x) < 10:
        return 2.0

    def loss(log_r: float) -> float:
        r = float(np.exp(log_r))
        pred = 1.0 - (1.0 + mean_x / r) ** (-r)
        return float(np.median((frac_cells - pred) ** 2))

    opt = minimize_scalar(loss, bounds=(-3.0, 4.0), method="bounded")
    return float(np.exp(opt.x))


_LTN_T_BOUNDS: tuple[float, float] = (-2.0, 2.0)
_LTN_SIG_BOUNDS: tuple[float, float] = (0.2, 4.0)
_LTN_BOUND_TOL: float = 1e-3
_LTN_RELAX_T: float = 0.25
_LTN_RELAX_SIG_FACTOR: float = 1.25


def _fit_left_truncated_normal_detailed(
    u: np.ndarray,
    u_min: float,
    *,
    t_bounds: tuple[float, float] = _LTN_T_BOUNDS,
    sig_bounds: tuple[float, float] = _LTN_SIG_BOUNDS,
) -> tuple[float, float, float, tuple[str, ...]]:
    """Bounded MLE of (mu, sigma) for X ~ N(mu, sigma^2) left-truncated at u_min.

    Parameterises in ``(t, log_sig)`` with ``t = (u_min - mu) / sig`` bounded to
    ``t_bounds`` (default ``[-2.0, 2.0]``) and ``sig`` bounded to ``sig_bounds``
    (default ``[0.2, 4.0]``). Returns ``(mu, sigma, t, active_bounds)``, where
    ``active_bounds`` lists every box constraint reached at the optimum.
    """
    if len(u) < 2:
        return float(u_min), 1.0, 0.0, ()

    t_lo, t_hi = float(t_bounds[0]), float(t_bounds[1])
    s_lo, s_hi = float(sig_bounds[0]), float(sig_bounds[1])
    ls_lo, ls_hi = float(np.log(s_lo)), float(np.log(s_hi))

    def nll(theta: np.ndarray) -> float:
        t = float(theta[0])
        log_sig = float(theta[1])
        sig = float(np.exp(log_sig))
        mu = u_min - t * sig
        log_pdf = -0.5 * np.log(2.0 * np.pi) - log_sig - 0.5 * ((u - mu) / sig) ** 2
        log_surv = float(log_ndtr(-t))
        return -float(np.sum(log_pdf - log_surv))

    s_init = float(np.clip(np.std(u), max(0.4, s_lo), min(3.0, s_hi)))
    t_init = float(
        np.clip(
            (u_min - (float(np.median(u)) - 0.3)) / s_init,
            max(t_lo + 0.1, -1.5),
            min(t_hi - 0.1, 1.5),
        )
    )
    res = minimize(
        nll,
        np.array([t_init, np.log(s_init)], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(t_lo, t_hi), (ls_lo, ls_hi)],
    )
    t = float(res.x[0])
    log_sig = float(res.x[1])
    sig = float(np.exp(log_sig))
    mu = float(u_min - t * sig)

    active: list[str] = []
    if t <= t_lo + _LTN_BOUND_TOL:
        active.append("t_lower")
    if t >= t_hi - _LTN_BOUND_TOL:
        active.append("t_upper")
    if log_sig <= ls_lo + _LTN_BOUND_TOL:
        active.append("sigma_lower")
    if log_sig >= ls_hi - _LTN_BOUND_TOL:
        active.append("sigma_upper")
    return mu, sig, t, tuple(active)


def _fit_left_truncated_normal(u: np.ndarray, u_min: float) -> tuple[float, float]:
    """Bounded MLE of (mu, sigma) for X ~ N(mu, sigma^2) left-truncated at u_min."""
    mu, sig, _, _ = _fit_left_truncated_normal_detailed(u, u_min)
    return mu, sig


def _trunc_norm_ll(
    u: np.ndarray, mu: float, sig: float, u_min: float, log_fold: float
) -> np.ndarray:
    m = mu + log_fold
    log_pdf = -0.5 * np.log(2.0 * np.pi) - np.log(sig) - 0.5 * ((u - m) / sig) ** 2
    log_surv = float(log_ndtr((m - u_min) / sig))
    return log_pdf - log_surv


def _fit_shrunk_ref_student_t(
    x_ref: np.ndarray, y_u: np.ndarray, *, df: float = 4.0
) -> tuple[float, float, float]:
    """Fit robust Student-t(df) regression y_u ~ beta0 + beta1 * x_ref, beta1 in [0, 1]."""

    def nll(theta: np.ndarray) -> float:
        b0 = float(theta[0])
        b1 = float(theta[1])
        ls = float(np.clip(theta[2], -3.0, 3.0))
        s = float(np.exp(ls))
        z = (y_u - (b0 + b1 * x_ref)) / s
        return float(np.sum(ls + 0.5 * (df + 1.0) * np.log1p((z * z) / df)))

    init = np.array(
        [float(np.median(y_u)), 0.5, np.log(max(float(np.std(y_u)) * 0.5, 0.3))]
    )
    res = minimize(
        nll,
        init,
        method="L-BFGS-B",
        bounds=[(None, None), (0.0, 1.0), (-3.0, 3.0)],
    )
    return float(res.x[0]), float(res.x[1]), float(np.exp(res.x[2]))


def _student_t_ll(res: np.ndarray, scale: float, *, df: float = 4.0) -> np.ndarray:
    c = (
        gammaln(0.5 * (df + 1.0))
        - gammaln(0.5 * df)
        - 0.5 * np.log(df * np.pi)
        - np.log(scale)
    )
    return c - 0.5 * (df + 1.0) * np.log1p((res / scale) ** 2 / df)


def _fit_callable_site_het_rate(c_eff: np.ndarray, has_het: np.ndarray) -> float:
    """Exact 1D MLE of per-site heterozygosity q under P(y=1|c) = 1 - (1 - q)^c."""
    if len(c_eff) < 5 or has_het.sum() == 0:
        return 0.25
    if has_het.sum() == len(has_het):
        return 0.85

    def nll(q: float) -> float:
        log1mq = np.log1p(-q)
        p_hom = np.exp(c_eff * log1mq)
        p_het = np.maximum(1.0 - p_hom, 1e-12)
        return -float(
            np.sum(has_het * np.log(p_het) + (1.0 - has_het) * c_eff * log1mq)
        )

    opt = minimize_scalar(nll, bounds=(0.02, 0.90), method="bounded")
    return float(np.clip(opt.x, 0.02, 0.90))


def _callable_loh_loglik(
    c_eff: np.ndarray, has_het: np.ndarray, q_site: float
) -> np.ndarray:
    """Per-gene log-likelihood of observing >=1 callable het site given c_eff sites.

    Genes with ``c_eff == 0`` (unassayed) receive strictly ``0.0`` log-likelihood.
    """
    out = np.zeros(len(c_eff), dtype=np.float64)
    pos = c_eff > 0
    if not np.any(pos):
        return out
    c = c_eff[pos]
    y = has_het[pos]
    log1mq = float(np.log1p(-np.clip(q_site, 1e-6, 1.0 - 1e-6)))
    p_hom = np.exp(c * log1mq)
    p_het = np.maximum(1.0 - p_hom, 1e-12)
    out[pos] = y * np.log(p_het) + (1.0 - y) * c * log1mq
    return out


def _nb_invert_detection(frac: np.ndarray, r_hat: float, n_cells: int):
    """Invert NB detection rate p = 1 - (1 + lam/r)^(-r) to (lam, log_lam)."""
    p_clip = np.clip(
        np.asarray(frac, dtype=np.float64), 0.0, 1.0 - 0.5 / float(n_cells)
    )
    r_safe = max(float(r_hat), 1e-6)
    # Compute (-1 / r) * log(1 - p) in log-space and cap lam at 1e6 UMI/cell so
    # tiny NB dispersion on ubiquitous genes never overflows to inf or extreme u.
    log_cap = float(np.log1p(1e6 / r_safe))
    log_term = np.minimum((-1.0 / r_safe) * np.log1p(-p_clip), log_cap)
    lam = r_safe * np.expm1(log_term)
    return lam, np.log(np.maximum(lam, 1e-12))


def _bb_logpmf(k: np.ndarray, n: np.ndarray, p: float, conc: float) -> np.ndarray:
    a = p * conc
    b = (1.0 - p) * conc
    c_bin = -np.log(n + 1.0) - betaln(n - k + 1.0, k + 1.0)
    return c_bin + betaln(k + a, n - k + b) - betaln(a, b)


def _bb_ase_logpmf(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    return _bb_logpmf(k, n, 0.5, 1.0)


def _bb_phased_pair_ll(
    k0, k1, n, theta: float, conc: float, p_ase: float, lin: float, lout: float, ll_ase
):
    """Compute (phase_0, phase_1) allele log-likelihoods with optional ASE outlier mixture."""
    l0 = _bb_logpmf(k0, n, theta, conc)
    l1 = _bb_logpmf(k1, n, theta, conc)
    if p_ase > 0:
        l0 = np.logaddexp(lin + l0, lout + ll_ase)
        l1 = np.logaddexp(lin + l1, lout + ll_ase)
    return l0, l1


def _segment_caveat(
    chrom: str,
    start: int,
    end: int,
    *,
    counts_only_ref_free: bool = False,
    counts_only_3n: bool = False,
) -> str:
    notes: list[str] = []
    if chrom in ("chrX", "X"):
        notes.append("sex-chromosome ploidy depends on donor sex and X-inactivation")
    if chrom == "chr19" and end >= 40_000_000 and start <= 59_000_000:
        notes.append(
            "overlaps chr19q KRAB-ZNF cluster (expression baseline can shift without CNA)"
        )
    if counts_only_ref_free and chrom in ("chr22", "22"):
        notes.append(
            "chr22 is gene/housekeeping-rich (reference-free expression detection can inflate apparent dosage without CNA)"
        )
    if counts_only_3n:
        notes.append(
            "counts-only 3N: assumed 3N baseline without allelic verification (CN-LOH and absolute ploidy unverified)"
        )
    return "; ".join(notes)


def _build_gene_phase_transitions(
    pos_c: np.ndarray,
    cm_c: np.ndarray,
    has_r_c: np.ndarray,
    snp_idx_c: np.ndarray | None,
    *,
    chrom: str,
    physical_transitions: np.ndarray | None = None,
) -> np.ndarray:
    """Build per-step 2x2 log phase transition matrices along an active-gene track.

    When ``physical_transitions`` (shape ``(L - 1, 2, 2)`` in log space) is
    supplied on the prepared loci chain, composes exact 2x2 Chapman-Kolmogorov
    products between consecutive retained allele-bearing genes so molecule-backed
    same-phase and opposite-phase links govern both HMM discovery and regional
    reference-offset scoring. Falls back to genetic-distance recombination when
    physical transitions are unavailable, and resets to 50/50 across centromeres.
    """
    t_len = len(pos_c)
    ph_log_tr = np.empty((max(0, t_len - 1), 2, 2), dtype=np.float64)
    if t_len <= 1:
        return ph_log_tr

    cent = _CENTROMERES.get(chrom)
    cmid = 0.5 * (cent[0] + cent[1]) if cent else -1.0
    log_half = float(np.log(0.5))
    ident = np.array([[0.0, -np.inf], [-np.inf, 0.0]], dtype=np.float64)
    unif = np.full((2, 2), log_half, dtype=np.float64)

    use_phys = physical_transitions is not None and snp_idx_c is not None
    phys_prob = np.exp(physical_transitions) if use_phys else None

    last_cm = float(cm_c[0]) if has_r_c[0] else None
    last_snp = (
        int(snp_idx_c[0])
        if (use_phys and has_r_c[0] and int(snp_idx_c[0]) >= 0)
        else None
    )

    for t in range(1, t_len):
        cross_cent = (cmid > 0) and (pos_c[t - 1] < cmid <= pos_c[t])
        if cross_cent:
            ph_log_tr[t - 1] = unif
        elif not has_r_c[t]:
            ph_log_tr[t - 1] = ident
        elif use_phys and last_snp is not None and int(snp_idx_c[t]) >= 0:
            cur_snp = int(snp_idx_c[t])
            if cur_snp == last_snp:
                ph_log_tr[t - 1] = ident
            else:
                lo, hi = (
                    (last_snp, cur_snp) if last_snp < cur_snp else (cur_snp, last_snp)
                )
                mat = np.eye(2, dtype=np.float64)
                for j in range(lo, hi):
                    mat = mat @ phys_prob[j]
                if last_snp > cur_snp:
                    mat = mat.T
                row_sums = mat.sum(axis=1, keepdims=True)
                mat = np.where(row_sums > 0.0, mat / np.maximum(row_sums, 1e-300), 0.5)
                with np.errstate(divide="ignore"):
                    ph_log_tr[t - 1] = np.log(mat)
        elif last_cm is not None:
            dcm = max(0.0, float(cm_c[t]) - last_cm)
            p_ph = float(
                np.clip(0.5 * (1.0 - np.exp(-0.04 * dcm)) + 0.005, 0.005, 0.45)
            )
            ls = float(np.log1p(-p_ph))
            lf = float(np.log(p_ph))
            ph_log_tr[t - 1, 0, 0] = ls
            ph_log_tr[t - 1, 1, 1] = ls
            ph_log_tr[t - 1, 0, 1] = lf
            ph_log_tr[t - 1, 1, 0] = lf
        else:
            ph_log_tr[t - 1] = unif

        if has_r_c[t]:
            last_cm = float(cm_c[t])
            if use_phys and int(snp_idx_c[t]) >= 0:
                last_snp = int(snp_idx_c[t])

    return ph_log_tr


def _phase_integrated_seg_ll(
    em_seg: np.ndarray,
    pos_seg: np.ndarray,
    cm_seg: np.ndarray,
    has_r_seg: np.ndarray,
    *,
    chrom: str,
    snp_idx_seg: np.ndarray | None = None,
    physical_transitions: np.ndarray | None = None,
) -> float:
    """Exact phase-integrated log-likelihood for one constant state on a segment."""
    if len(em_seg) == 0:
        return 0.0
    ph_log_tr = _build_gene_phase_transitions(
        pos_seg,
        cm_seg,
        has_r_seg,
        snp_idx_seg,
        chrom=chrom,
        physical_transitions=physical_transitions,
    )
    return float(_phase_scores(em_seg[:, None, :], ph_log_tr)[0])


@njit(cache=True)
def _fb_and_exact_semimarkov_map(
    em_c: np.ndarray,
    ph_log_tr: np.ndarray,
    log_init: np.ndarray,
    sw_step: np.ndarray,
    is_sym: np.ndarray,
):
    """Exact 2*K Forward-Backward + exact phase-marginalised semi-Markov MAP DP.

    In the 2*K (state, phase) HMM, switching copy-number state resets phase to
    50:50. Therefore the phase-marginalised joint log-probability of any copy-state
    sequence factors exactly over its maximal constant-state runs [a, b], with
    phase initialised at 50:50 at each run boundary a. This O(K * T^2) DP finds
    the exact global MAP copy-state sequence over all K^T paths in milliseconds.
    """
    t_len = em_c.shape[0]
    k_states = em_c.shape[1]
    m_states = 2 * k_states
    log_half = -np.log(2.0)

    # 1. Exact 2*K Forward-Backward for log-evidence and state marginals
    alpha = np.empty((t_len, m_states), dtype=np.float64)
    beta = np.zeros((t_len, m_states), dtype=np.float64)
    post_state = np.empty((t_len, k_states), dtype=np.float64)
    st_path = np.zeros(t_len, dtype=np.int32)
    ph_path = np.zeros(t_len, dtype=np.int32)
    if t_len == 0:
        return 0.0, st_path, ph_path, post_state

    for k in range(k_states):
        li = log_init[k] + log_half
        alpha[0, 2 * k] = li + em_c[0, k, 0]
        alpha[0, 2 * k + 1] = li + em_c[0, k, 1]

    tmp_in = np.empty(m_states, dtype=np.float64)
    for t in range(1, t_len):
        sw_diff = sw_step[t - 1] + log_half
        p00 = ph_log_tr[t - 1, 0, 0]
        p01 = ph_log_tr[t - 1, 0, 1]
        p10 = ph_log_tr[t - 1, 1, 0]
        p11 = ph_log_tr[t - 1, 1, 1]
        for k in range(k_states):
            i0 = 2 * k
            i1 = i0 + 1
            # Switch mass from all k' != k
            other_m = -np.inf
            for j in range(m_states):
                if j != i0 and j != i1:
                    other_m = _lse2(other_m, alpha[t - 1, j])
            sw_in = other_m + sw_diff
            stay0 = _lse2(alpha[t - 1, i0] + p00, alpha[t - 1, i1] + p10)
            stay1 = _lse2(alpha[t - 1, i0] + p01, alpha[t - 1, i1] + p11)
            alpha[t, i0] = _lse2(stay0, sw_in) + em_c[t, k, 0]
            alpha[t, i1] = _lse2(stay1, sw_in) + em_c[t, k, 1]

    log_ev = _lse_1d(alpha[t_len - 1])

    for t in range(t_len - 2, -1, -1):
        sw_diff = sw_step[t] + log_half
        p00 = ph_log_tr[t, 0, 0]
        p01 = ph_log_tr[t, 0, 1]
        p10 = ph_log_tr[t, 1, 0]
        p11 = ph_log_tr[t, 1, 1]
        for j in range(k_states):
            tmp_in[2 * j] = em_c[t + 1, j, 0] + beta[t + 1, 2 * j]
            tmp_in[2 * j + 1] = em_c[t + 1, j, 1] + beta[t + 1, 2 * j + 1]
        for k in range(k_states):
            i0 = 2 * k
            i1 = i0 + 1
            other_m = -np.inf
            for j in range(m_states):
                if j != i0 and j != i1:
                    other_m = _lse2(other_m, tmp_in[j])
            sw_out = other_m + sw_diff
            b0 = _lse2(p00 + tmp_in[i0], p01 + tmp_in[i1])
            b1 = _lse2(p10 + tmp_in[i0], p11 + tmp_in[i1])
            beta[t, i0] = _lse2(b0, sw_out)
            beta[t, i1] = _lse2(b1, sw_out)

    for t in range(t_len):
        for k in range(k_states):
            lp0 = alpha[t, 2 * k] + beta[t, 2 * k] - log_ev
            lp1 = alpha[t, 2 * k + 1] + beta[t, 2 * k + 1] - log_ev
            post_state[t, k] = np.exp(_lse2(lp0, lp1))

    # 2. Exact phase-marginalised semi-Markov MAP DP over all K^T state paths
    dp = np.full((t_len, k_states), -np.inf, dtype=np.float64)
    bp_start = np.zeros((t_len, k_states), dtype=np.int32)
    bp_prev = np.full((t_len, k_states), -1, dtype=np.int32)
    enter = np.empty(k_states, dtype=np.float64)
    enter_prev = np.empty(k_states, dtype=np.int32)

    for a in range(t_len):
        if a == 0:
            for k in range(k_states):
                enter[k] = log_init[k]
                enter_prev[k] = -1
        elif k_states == 1:
            break
        else:
            sw = sw_step[a - 1]
            # Find top-1 and top-2 previous states in O(K)
            best1_k = -1
            best1_v = -np.inf
            best2_k = -1
            best2_v = -np.inf
            for j in range(k_states):
                v = dp[a - 1, j]
                if v > best1_v:
                    best2_v = best1_v
                    best2_k = best1_k
                    best1_v = v
                    best1_k = j
                elif v > best2_v:
                    best2_v = v
                    best2_k = j
            for k in range(k_states):
                if k == best1_k:
                    enter[k] = best2_v + sw
                    enter_prev[k] = best2_k
                else:
                    enter[k] = best1_v + sw
                    enter_prev[k] = best1_k

        for k in range(k_states):
            ent = enter[k]
            if ent == -np.inf:
                continue
            ep = enter_prev[k]
            if is_sym[k]:
                seg_ll = 0.0
                for b in range(a, t_len):
                    seg_ll += em_c[b, k, 0]
                    cand = ent + seg_ll
                    if cand > dp[b, k]:
                        dp[b, k] = cand
                        bp_start[b, k] = a
                        bp_prev[b, k] = ep
            else:
                f0 = log_half + em_c[a, k, 0]
                f1 = log_half + em_c[a, k, 1]
                cand = ent + _lse2(f0, f1)
                if cand > dp[a, k]:
                    dp[a, k] = cand
                    bp_start[a, k] = a
                    bp_prev[a, k] = ep
                for b in range(a + 1, t_len):
                    p00 = ph_log_tr[b - 1, 0, 0]
                    p01 = ph_log_tr[b - 1, 0, 1]
                    p10 = ph_log_tr[b - 1, 1, 0]
                    p11 = ph_log_tr[b - 1, 1, 1]
                    nf0 = _lse2(f0 + p00, f1 + p10) + em_c[b, k, 0]
                    nf1 = _lse2(f0 + p01, f1 + p11) + em_c[b, k, 1]
                    f0 = nf0
                    f1 = nf1
                    cand = ent + _lse2(f0, f1)
                    if cand > dp[b, k]:
                        dp[b, k] = cand
                        bp_start[b, k] = a
                        bp_prev[b, k] = ep

    best_k = 0
    best_v = dp[t_len - 1, 0]
    for k in range(1, k_states):
        if dp[t_len - 1, k] > best_v:
            best_v = dp[t_len - 1, k]
            best_k = k

    cur_b = t_len - 1
    cur_k = best_k
    while cur_b >= 0:
        seg_a = bp_start[cur_b, cur_k]
        for idx in range(seg_a, cur_b + 1):
            st_path[idx] = cur_k
        next_k = bp_prev[cur_b, cur_k]
        cur_b = seg_a - 1
        cur_k = next_k

    # 3. Exact 2-state phase Viterbi conditioned on decoded st_path
    vit0 = em_c[0, st_path[0], 0] + log_half
    vit1 = em_c[0, st_path[0], 1] + log_half
    bp_p = np.zeros((t_len, 2), dtype=np.int32)
    for t in range(1, t_len):
        sk = st_path[t]
        if sk != st_path[t - 1]:
            c00 = vit0 + log_half
            c10 = vit1 + log_half
            c01 = c00
            c11 = c10
        else:
            p00 = ph_log_tr[t - 1, 0, 0]
            p01 = ph_log_tr[t - 1, 0, 1]
            p10 = ph_log_tr[t - 1, 1, 0]
            p11 = ph_log_tr[t - 1, 1, 1]
            c00 = vit0 + p00
            c10 = vit1 + p10
            c01 = vit0 + p01
            c11 = vit1 + p11
        if c00 >= c10:
            bp_p[t, 0] = 0
            nv0 = c00 + em_c[t, sk, 0]
        else:
            bp_p[t, 0] = 1
            nv0 = c10 + em_c[t, sk, 0]
        if c01 >= c11:
            bp_p[t, 1] = 0
            nv1 = c01 + em_c[t, sk, 1]
        else:
            bp_p[t, 1] = 1
            nv1 = c11 + em_c[t, sk, 1]
        vit0 = nv0
        vit1 = nv1

    ph_path[t_len - 1] = 0 if vit0 >= vit1 else 1
    for t in range(t_len - 2, -1, -1):
        ph_path[t] = bp_p[t + 1, ph_path[t + 1]]

    return log_ev, st_path, ph_path, post_state


def _forward_backward_viterbi(
    em_c: np.ndarray,
    pos_c: np.ndarray,
    cm_c: np.ndarray,
    has_r_c: np.ndarray,
    log_init: np.ndarray,
    *,
    chrom: str,
    switch_penalty: float,
    centromere_penalty_scale: float,
    snp_idx_c: np.ndarray | None = None,
    physical_transitions: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Run exact Forward-Backward over 2*K (state, phase) HMM states and exact
    phase-marginalised semi-Markov MAP decoding over all K^T copy-state paths.
    """
    t_len, k_states, _ = em_c.shape
    cent = _CENTROMERES.get(chrom)
    cmid = 0.5 * (cent[0] + cent[1]) if cent else -1.0
    ph_log_tr = _build_gene_phase_transitions(
        pos_c,
        cm_c,
        has_r_c,
        snp_idx_c,
        chrom=chrom,
        physical_transitions=physical_transitions,
    )
    ph_tr_clean = np.where(np.isfinite(ph_log_tr), ph_log_tr, -1e9).astype(
        np.float64, copy=False
    )
    l_norm = float(np.log(max(1, k_states - 1)))
    sw_step = np.empty(max(0, t_len - 1), dtype=np.float64)
    for t in range(1, t_len):
        cross_cent = (cmid > 0) and (pos_c[t - 1] < cmid <= pos_c[t])
        sw = (
            -centromere_penalty_scale * switch_penalty
            if cross_cent
            else -switch_penalty
        )
        sw_step[t - 1] = sw - l_norm

    is_sym = np.array(
        [
            bool(t_len == 0 or np.all(em_c[:, k, 0] == em_c[:, k, 1]))
            for k in range(k_states)
        ],
        dtype=np.bool_,
    )
    log_ev, st_path, ph_path, post_state = _fb_and_exact_semimarkov_map(
        np.ascontiguousarray(em_c, dtype=np.float64),
        np.ascontiguousarray(ph_tr_clean, dtype=np.float64),
        np.ascontiguousarray(log_init, dtype=np.float64),
        sw_step,
        is_sym,
    )
    return float(log_ev), st_path, ph_path, post_state
