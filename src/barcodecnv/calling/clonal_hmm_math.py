"""Pure state tables, likelihood kernels, and exact phase-marginalized HMM decoder."""

from __future__ import annotations

import numpy as np

from ..core.cn_states import is_loh_label, parse_cn_state, parse_haplotype_pair
from ..core.genome import DEFAULT_GENOME, GenomeSpec, get_genome
from ..core.numerics import distributions as _distributions
from ..core.numerics.hmm import (
    _fb_and_exact_semimarkov_map as _fb_and_exact_semimarkov_map,
)
from ..core.numerics.hmm import (
    _phase_scores as _phase_scores,
)

# Backwards-compatible aliases for generic distribution/MLE solvers in core.numerics.
_LTN_BOUND_TOL = _distributions.LTN_BOUND_TOL
_LTN_RELAX_SIG_FACTOR = _distributions.LTN_RELAX_SIG_FACTOR
_LTN_RELAX_T = _distributions.LTN_RELAX_T
_LTN_SIG_BOUNDS = _distributions.LTN_SIG_BOUNDS
_LTN_T_BOUNDS = _distributions.LTN_T_BOUNDS
_bb_ase_logpmf = _distributions.bb_ase_logpmf
_bb_logpmf = _distributions.bb_logpmf
_bb_phased_pair_ll = _distributions.bb_phased_pair_ll
_callable_loh_loglik = _distributions.callable_loh_loglik
_fit_callable_site_het_rate = _distributions.fit_callable_site_het_rate
_fit_left_truncated_normal = _distributions.fit_left_truncated_normal
_fit_left_truncated_normal_detailed = _distributions.fit_left_truncated_normal_detailed
_fit_nb_dispersion = _distributions.fit_nb_dispersion
_fit_shrunk_ref_student_t = _distributions.fit_shrunk_ref_student_t
_nb_invert_detection = _distributions.nb_invert_detection
_student_t_ll = _distributions.student_t_ll
_trunc_norm_ll = _distributions.trunc_norm_ll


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
_STATES_COUNTS_SHRUNK = _build_clonal_state_table(
    (("loss", 0.08), ("neutral", 0.83), ("gain", 0.07), ("amp", 0.02)),
    baseline_ploidy=2,
)
_STATES_COUNTS_3N = _build_clonal_state_table(
    (("loss", 0.15), ("neutral", 0.70), ("gain", 0.15)),
    baseline_ploidy=3,
)
_STATES_COUNTS_3N_SHRUNK = _build_clonal_state_table(
    (("loss", 0.15), ("neutral", 0.68), ("gain", 0.14), ("amp", 0.03)),
    baseline_ploidy=3,
)

_AUTO_MCF_REF_UMIS = 10_000.0
_AUTO_MCF_MIN_POS_CELLS = 100.0
_AUTO_MCF_FLOOR = 0.03
_AUTO_MCF_CEIL = 0.10


def _resolve_min_cell_fraction(
    n_cells: int,
    median_library_size: float | None,
    min_cell_fraction: float | None,
) -> float:
    """Resolve active-gene detection floor for clonal HMM.

    When ``min_cell_fraction`` is ``None`` (auto), scales the ``0.10`` ceiling
    proportionally to per-cell UMI depth relative to ``10,000`` UMIs/cell
    (a constant ``10 CPM`` / ``1e-5`` transcript-fraction tier) so shallower
    large cohorts retain the same biological expression tier while keeping at
    least ``100`` positive cells per gene (binomial SE ``<= 0.10``) and
    clamping to ``[0.03, 0.10]``.
    """
    if min_cell_fraction is not None:
        return float(min_cell_fraction)
    n_c = max(1, int(n_cells))
    p_cells = _AUTO_MCF_MIN_POS_CELLS / float(n_c)
    if (
        median_library_size is not None
        and np.isfinite(float(median_library_size))
        and float(median_library_size) > 0.0
    ):
        p_depth = _AUTO_MCF_CEIL * (float(median_library_size) / _AUTO_MCF_REF_UMIS)
    else:
        p_depth = _AUTO_MCF_CEIL
    return float(np.clip(max(p_depth, p_cells), _AUTO_MCF_FLOOR, _AUTO_MCF_CEIL))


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


def _segment_caveat(
    chrom: str,
    start: int,
    end: int,
    *,
    counts_only_ref_free: bool = False,
    counts_only_3n: bool = False,
    genome: str | GenomeSpec = DEFAULT_GENOME,
) -> str:
    spec = get_genome(genome)
    notes: list[str] = []
    if chrom in ("chrX", "X"):
        notes.append("sex-chromosome ploidy depends on donor sex and X-inactivation")
    notes.extend(
        spec.segment_caveats(
            chrom, start, end, counts_only_ref_free=counts_only_ref_free
        )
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
    genome: str | GenomeSpec = DEFAULT_GENOME,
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

    cent = get_genome(genome).centromere_map.get(chrom)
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
    genome: str | GenomeSpec = DEFAULT_GENOME,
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
        genome=genome,
    )
    return float(_phase_scores(em_seg[:, None, :], ph_log_tr)[0])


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
    genome: str | GenomeSpec = DEFAULT_GENOME,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Run exact Forward-Backward over 2*K (state, phase) HMM states and exact
    phase-marginalised semi-Markov MAP decoding over all K^T copy-state paths.
    """
    t_len, k_states, _ = em_c.shape
    cent = get_genome(genome).centromere_map.get(chrom)
    cmid = 0.5 * (cent[0] + cent[1]) if cent else -1.0
    ph_log_tr = _build_gene_phase_transitions(
        pos_c,
        cm_c,
        has_r_c,
        snp_idx_c,
        chrom=chrom,
        physical_transitions=physical_transitions,
        genome=genome,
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
