"""Layer 1: Nuisance-marginalised segment log-likelihoods for clone grouping.

Builds ``(Q_mu, B, R, S)`` segment log-likelihood tensors by marginalizing:
- Gene-level CN-independent allelic imbalance (exact 2x2 log-semiring transfer
  matrices over locus-unit gene islands),
- Per-barcode nuclear RNA baseline centering,
- Per-barcode heavy-tailed Student-t (or Gaussian) regional RNA drift,
- Bounded cohort-shared segment reference offsets,
- Optional automatic cohort self-reference fallback under severe external
  reference mismatch.
"""

import hashlib
import logging
import math
from dataclasses import replace

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit, logsumexp
from scipy.stats import betabinom

from ..calling.depth_controls import DepthOptions
from ..calling.joint import JointWorkspace
from ..calling.model import allele_terms, nb_logpmf
from ..calling.phase_paths import compress_phase
from ..calling.region_states import _state_configuration_groups
from ..core.cn_states import minor_allele_fraction as minor_allele_fraction
from ..core.genome import (
    locus_unit_spans as _locus_unit_spans,
)
from ..core.genome import (
    normalize_chromosome,
)
from ..core.numerics import quadrature_rules as _quadrature_rules
from ..core.numerics.depth import numba_thread_scope, poilog_cubic_table, poilog_logpmf
from ..core.numerics.logmath import lae as _lae
from ..core.numerics.quadrature import _horner_table_lookup
from ..core.numerics.quadrature_rules import (
    leave_one_clone_out_offset_weights as leave_one_clone_out_offset_weights,
)
from ..core.numerics.quadrature_rules import (
    marginalize_offset_grid as marginalize_offset_grid,
)
from ..core.numerics.quadrature_rules import (
    normalize_offset_log_weights as normalize_offset_log_weights,
)
from ..io.loading import normalize_gene_annotation, validate_gene_resource_genome
from ..io.prepared_io import (
    verified_provenance_genes_path as verified_provenance_genes_path,
)
from ..prep.evidence import (
    is_self_referenced_prepared as _is_self_referenced_prepared,
)
from ..prep.evidence import with_self_reference
from ..prep.reference import cohort_self_reference

LOG = logging.getLogger("barcodecnv")

ALLELE_SUPPORT_LOG_BF_THRESHOLD = 2.0

# Backwards-compatible aliases for Stage-2 quadrature rules (implemented in core.numerics).
_ase_quadrature = _quadrature_rules.ase_quadrature
_reference_quadrature = _quadrature_rules.reference_quadrature
_drift_quadrature = _quadrature_rules.drift_quadrature
_quad_2state = _quadrature_rules.quad_2state
_quad_3state = _quadrature_rules.quad_3state
_P2 = _quadrature_rules.P2
_LW2 = _quadrature_rules.LW2
_P3 = _quadrature_rules.P3
_LW3 = _quadrature_rules.LW3


def pack_offset_log_weights(
    mu_log_w,
    included_indices,
    n_total_segments: int,
) -> np.ndarray:
    """Pack 1D ``(Q,)`` or 2D ``(Q, R_inc)`` offset log-weights to match ``n_total_segments``."""
    arr = np.asarray(mu_log_w, dtype=np.float64)
    if arr.ndim == 1:
        return arr.copy()
    if arr.ndim != 2:
        raise ValueError(f"mu_log_w must be 1D or 2D, got shape {arr.shape}")
    q_count = arr.shape[0]
    full = np.full(
        (q_count, int(n_total_segments)),
        -math.log(max(q_count, 1)),
        dtype=np.float64,
    )
    full[:, included_indices] = arr
    return full


def offset_grid_fingerprint(seg_off_full, off_w_full) -> str:
    """Return a compact content digest for a packed ``(offset_ll, offset_w)`` pair."""
    h = hashlib.blake2b(digest_size=16)
    off_arr = np.ascontiguousarray(seg_off_full, dtype=np.float64)
    w_arr = np.ascontiguousarray(off_w_full, dtype=np.float64)
    h.update(repr(off_arr.shape).encode("ascii"))
    h.update(off_arr.tobytes())
    h.update(repr(w_arr.shape).encode("ascii"))
    h.update(w_arr.tobytes())
    return h.hexdigest()


def pack_normalized_segment_ll_grids(
    ll_grid: np.ndarray,
    mu_log_w,
    included_indices,
    n_total_segments: int,
    *,
    segment_ll_marginal: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Marginalise and max-normalise ``(Q, B, R_inc, S)`` into full ``(B, R, S)`` & ``(Q, B, R, S)`` arrays.

    When ``segment_ll_marginal`` (computed over the full unpruned reference-offset
    prior before cohort-level node compression) is supplied, it is stored directly
    as the individual-barcode ``segment_log_likelihoods`` so individual-barcode
    reporting is never biased toward cohort-selected offset peaks.
    """
    q_count, b_count, _, s_count = ll_grid.shape
    marg_inc = (
        np.asarray(segment_ll_marginal, dtype=np.float64)
        if segment_ll_marginal is not None
        else marginalize_offset_grid(ll_grid, mu_log_w)
    )
    marg_inc = marg_inc - np.max(marg_inc, axis=-1, keepdims=True)
    seg_ll_full = np.full(
        (b_count, n_total_segments, s_count), np.nan, dtype=np.float64
    )
    seg_ll_full[:, included_indices, :] = marg_inc
    off_inc = ll_grid - np.max(ll_grid, axis=(0, 3), keepdims=True)
    seg_off_full = np.full(
        (q_count, b_count, n_total_segments, s_count), np.nan, dtype=np.float64
    )
    seg_off_full[:, :, included_indices, :] = off_inc
    return seg_ll_full, seg_off_full


def pack_stage2_segment_evidence(
    ll_grid: np.ndarray,
    mu_log_w,
    included_indices,
    n_total_segments: int,
    *,
    channels: dict | None = None,
    metadata: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack Stage-2 segment marginals, offset grids, offset weights, and grid digest.

    Single evidence-packing boundary for Stage-2 grouping stages so callers do
    not need to know about selective-refinement dimensionality, pre-compression
    marginals, or offset-grid integrity digests.
    """
    seg_ll_full, seg_off_full = pack_normalized_segment_ll_grids(
        ll_grid,
        mu_log_w,
        included_indices,
        n_total_segments,
        segment_ll_marginal=(
            channels.get("segment_ll_marginal") if channels is not None else None
        ),
    )
    off_w_full = pack_offset_log_weights(mu_log_w, included_indices, n_total_segments)
    if metadata is not None:
        if off_w_full.ndim == 2:
            metadata["segment_offset_grid_digest"] = offset_grid_fingerprint(
                seg_off_full, off_w_full
            )
        else:
            metadata.pop("segment_offset_grid_digest", None)
    return seg_ll_full, seg_off_full, off_w_full


def clear_stage2_segment_evidence_metadata(metadata: dict) -> None:
    """Remove internal Stage-2 offset-grid tracking keys when grids are cleared."""
    metadata.pop("segment_offset_grid_digest", None)


def classify_allele_log_bf(
    allele_lbf: float,
    *,
    threshold: float = ALLELE_SUPPORT_LOG_BF_THRESHOLD,
    loio_ok: bool = True,
) -> str:
    """Classify an allele-only log Bayes factor into ``allele_supported``, ``allele_opposed``, or ``rna_only``."""
    if allele_lbf >= threshold and loio_ok:
        return "allele_supported"
    if allele_lbf <= -threshold:
        return "allele_opposed"
    return "rna_only"


def compute_state_allele_support(
    *,
    kind: str,
    region_assessed: bool,
    region_haploid: bool,
    state_label: str | None,
    baseline_label: str,
    af_ll,
    af_loio_min,
    af_idx: dict[str, int],
    ix: np.ndarray,
    group_loio_idx: int | None,
    r_idx: int,
    threshold: float = ALLELE_SUPPORT_LOG_BF_THRESHOLD,
) -> tuple[float, str]:
    """Compute per-clone-segment ``(allele_log_bf, allele_support)`` against ``baseline_label``."""
    if kind != "dual":
        return float("nan"), "counts_only"
    if not region_assessed or state_label is None:
        return float("nan"), "unassessed"
    if region_haploid:
        return float("nan"), "haploid_region"
    if state_label == baseline_label:
        return 0.0, "baseline"
    if af_ll is None or state_label not in af_idx or baseline_label not in af_idx:
        return float("nan"), "unavailable"
    st_af = minor_allele_fraction(state_label)
    base_af = minor_allele_fraction(baseline_label)
    if st_af is not None and base_af is not None and abs(st_af - base_af) < 1e-6:
        return 0.0, "balanced_state"
    s_u = af_idx[state_label]
    allele_lbf = float(
        af_ll[ix, r_idx, s_u].sum() - af_ll[ix, r_idx, af_idx[baseline_label]].sum()
    )
    loio_ok = True
    if af_loio_min is not None and group_loio_idx is not None:
        loio_ok = float(af_loio_min[group_loio_idx, r_idx, s_u]) > 1e-6
    return allele_lbf, classify_allele_log_bf(
        allele_lbf, threshold=threshold, loio_ok=loio_ok
    )


def compute_edge_segment_allele_log_bf(
    af_ll: np.ndarray,
    b_u: np.ndarray,
    b_v: np.ndarray,
    r: int,
    s_u: int,
    s_v: int,
) -> float:
    """Allele-only log-BF favouring split states ``(s_u, s_v)`` over best shared state."""
    both = b_u | b_v
    af_split = float(af_ll[b_u, r, s_u].sum() + af_ll[b_v, r, s_v].sum())
    af_common = float(max(af_ll[both, r, s_u].sum(), af_ll[both, r, s_v].sum()))
    return af_split - af_common


# ---------------------------------------------------------------------------
# Locus-unit gene islands
# ---------------------------------------------------------------------------


def _calls_genome(calls) -> str | None:
    prepared = getattr(calls, "prepared", None)
    if prepared is not None and getattr(prepared, "genome", None):
        return str(prepared.genome)
    g = getattr(calls, "genome", None)
    return str(g) if g else None


def _load_gene_islands(genes, *, require_spans=False, genome: str | None = None):
    if genes is None:
        return None
    table = normalize_gene_annotation(
        genes, require_gene=False, require_spans=require_spans, genome=genome
    )
    if not {"start", "end"}.issubset(table.columns):
        return None
    islands = {}
    for chrom, grp in table[["chromosome", "start", "end"]].groupby(
        "chromosome", sort=False
    ):
        starts, ends = [], []
        for a, z in (
            grp[["start", "end"]]
            .drop_duplicates()
            .sort_values(["start", "end"])
            .itertuples(index=False, name=None)
        ):
            a, z = int(a), int(z)
            if ends and a <= ends[-1]:
                ends[-1] = max(ends[-1], z)
            else:
                starts.append(a)
                ends.append(z)
        islands[str(chrom)] = (
            np.asarray(starts, dtype=np.int64),
            np.asarray(ends, dtype=np.int64),
        )
    return islands or None


def _bundle_gene_islands(bundle):
    """Build merged per-chromosome gene intervals directly from bundle gene spans."""
    if bundle.gene_starts is None or bundle.gene_ends is None:
        return None
    chroms = [normalize_chromosome(bundle.grid.chrom[i]) for i in bundle.gene_markers]
    table = pd.DataFrame(
        {
            "chromosome": chroms,
            "start": bundle.gene_starts,
            "end": bundle.gene_ends,
        }
    )
    return _load_gene_islands(table)


def _provenance_genes_path(calls):
    return verified_provenance_genes_path(getattr(calls, "prepared", None))


def _resolve_gene_islands(calls, genes=None):
    """Resolve gene-island spans for dual calls from explicit path, verified provenance, or bundle."""
    genome = _calls_genome(calls)
    validate_gene_resource_genome(genes, genome)
    if calls.kind != "dual":
        return None
    if genes is not None:
        explicit = _load_gene_islands(genes, require_spans=False, genome=genome)
        if explicit is not None:
            return explicit
    prepared = getattr(calls, "prepared", None)
    if prepared is None:
        return None
    genes_path = _provenance_genes_path(calls)
    if genes_path is not None:
        islands = _load_gene_islands(genes_path, require_spans=False, genome=genome)
        if islands:
            return islands
    islands = _bundle_gene_islands(prepared.bundle)
    if islands:
        return islands
    return None


# ---------------------------------------------------------------------------
# Layer 1: Exact locus-unit ASE marginalization + RNA drift & ref offset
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
def _robust_allele_segment(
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
def _robust_allele_segment_loio(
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


def _build_ase_terms(alleles, p_grid, concentration, allele_logit_bias):
    frac = np.clip(expit(logit(p_grid) + allele_logit_bias), 1e-6, 1.0 - 1e-6)
    aa = frac * concentration
    bb = (1.0 - frac) * concentration
    tot = alleles.h1 + alleles.h2
    terms = np.empty((len(tot), len(p_grid), 2), dtype=np.float64)
    terms[:, :, 0] = alleles.het[:, None] * betabinom.logpmf(
        alleles.h1[:, None], tot[:, None], aa, bb
    )
    terms[:, :, 1] = alleles.het[:, None] * betabinom.logpmf(
        alleles.h2[:, None], tot[:, None], aa, bb
    )
    return terms


DEFAULT_STAGE1_OUTLIER_PROBABILITY = 0.30
DEFAULT_LAYER1_OUTLIER_PROBABILITY = 0.05


def _depth_options_from_calls(calls, threads):
    meta = calls.metadata.get("depth_options", {})
    layer1_p_out = calls.metadata.get("layer1_depth_outlier_probability")
    if layer1_p_out is None:
        layer1_p_out = meta.get(
            "outlier_probability",
            calls.metadata.get(
                "depth_outlier_probability", DEFAULT_LAYER1_OUTLIER_PROBABILITY
            ),
        )
    return DepthOptions(
        outlier_probability=float(layer1_p_out),
        outlier_log_sd=meta.get(
            "outlier_log_sd",
            calls.metadata.get("depth_outlier_log_sd", 3.0),
        ),
        likelihood_threads=threads,
    )


def _estimate_reference_alpha(
    bundle, model, profile, *, depth_opts, center_offset: bool = False
) -> float:
    """Fast 1D MLE of per-gene depth dispersion alpha under a reference profile."""
    if profile is None:
        ref_bundle = bundle
    else:
        values = [profile.get(g, 0.0) for g in bundle.gene_ids]
        ref_bundle = replace(bundle, reference_fractions=values)
    g = ref_bundle.prepared().genes
    keep = (g.expected > 0) & (g.weight > 0)
    if not np.any(keep):
        return 0.08
    cnt = g.count[keep]
    exp = g.expected[keep]
    wt = g.weight[keep]
    if len(cnt) > 40_000:
        step = len(cnt) // 40_000
        cnt, exp, wt = cnt[::step], exp[::step], wt[::step]

    if center_offset:
        pos = cnt > 0
        if np.any(pos):
            log_ratio = np.log(cnt[pos] / exp[pos])
            mu_hat = float(np.clip(np.median(log_ratio), -2.0, 2.0))
            exp = exp * float(np.exp(mu_hat))

    p_out = depth_opts.outlier_probability
    out_ll = (
        poilog_logpmf(
            cnt, exp, depth_opts.outlier_log_sd, threads=depth_opts.likelihood_threads
        )
        if p_out > 0
        else None
    )

    def nll(log_sigma: float) -> float:
        sigma = float(np.exp(log_sigma))
        if model.depth_family == "pln":
            ll = poilog_logpmf(cnt, exp, sigma, threads=depth_opts.likelihood_threads)
        else:
            ll = nb_logpmf(cnt, exp, float(np.expm1(sigma * sigma)))
        if p_out > 0:
            ll = np.logaddexp(np.log1p(-p_out) + ll, np.log(p_out) + out_ll)
        return -float(np.dot(wt, ll))

    opt = minimize_scalar(
        nll,
        bounds=(float(np.log(0.05)), float(np.log(1.8))),
        method="bounded",
        options={"xatol": 1e-2, "maxiter": 16},
    )
    sigma_hat = float(np.exp(opt.x))
    return float(np.expm1(sigma_hat * sigma_hat))


def _ref_diag(
    mode_used: str,
    *,
    external_alpha: float | None = None,
    self_reference_alpha: float | None = None,
    mismatch: bool = False,
    **extra,
) -> dict:
    return {
        "reference_mode_used": mode_used,
        "external_alpha": external_alpha,
        "self_reference_alpha": self_reference_alpha,
        "reference_mismatch_detected": mismatch,
        **extra,
    }


def _check_external_mismatch(
    bundle,
    model,
    *,
    alpha_ext: float,
    depth_opts,
    sex_info,
    mismatch_alpha_ratio: float,
    warn_context: str,
) -> tuple[bool, float | None]:
    """Compare external vs cohort self-reference dispersion; return (is_mismatch, alpha_self)."""
    try:
        self_profile = cohort_self_reference(bundle, sex_info=sex_info)
    except ValueError:
        return False, None
    alpha_self = _estimate_reference_alpha(
        bundle, model, self_profile, depth_opts=depth_opts
    )
    ratio = alpha_ext / max(alpha_self, 0.02)
    if ratio >= mismatch_alpha_ratio:
        LOG.warning(
            "External reference dispersion (alpha=%.3f) exceeds cohort "
            "self-reference (alpha=%.3f) by %.1fx; falling back to cohort "
            "self-reference %s.",
            alpha_ext,
            alpha_self,
            ratio,
            warn_context,
        )
        return True, alpha_self
    return False, alpha_self


def _override_calls_with_self_reference(
    calls,
    sex_info,
    *,
    mode_used: str,
    alpha_self: float,
    alpha_ext: float,
    has_ext_ref: bool,
    min_alpha: float,
    mismatch: bool,
):
    """Replace ``calls`` expression reference with a cohort self-reference override."""
    discovery_ref = _extract_discovery_reference(calls)
    self_prep = with_self_reference(calls.prepared, sex_info=sex_info)
    alpha_use = max(alpha_self, min_alpha)
    working = replace(
        calls,
        prepared=self_prep,
        parameters=replace(calls.parameters, alpha=alpha_use, mu=0.0),
        state_evidence=None,
        metadata={
            **calls.metadata,
            "discovery_reference": discovery_ref,
            "grouping_reference_override": {
                "reference_mode_used": mode_used,
                "alpha": float(alpha_use),
                "mu": 0.0,
            },
            "self_reference_clonal_debiased": False,
            "self_reference_clonal_anchors": [],
            "self_reference_clonal_mu_shift": 0.0,
        },
    )
    diag = _ref_diag(
        mode_used,
        external_alpha=alpha_ext if has_ext_ref else None,
        self_reference_alpha=alpha_self,
        mismatch=mismatch,
        discovery_reference=discovery_ref,
    )
    return working, True, diag


def _reference_input_status(prepared) -> tuple[bool, bool]:
    """Return ``(is_self_input, has_external_reference)`` for prepared evidence."""
    is_self_input = _is_self_referenced_prepared(prepared)
    has_ext_ref = (not is_self_input) and (
        float(prepared.bundle.reference_fractions.sum()) > 0
    )
    return is_self_input, has_ext_ref


def _evaluate_auto_external_mismatch(
    bundle,
    model,
    *,
    alpha_ext: float,
    depth_opts,
    sex_info,
    b_count: int,
    threshold: float,
    ratio: float,
    warn_context: str,
) -> tuple[bool, float | None]:
    """Decide whether an external reference fails the auto dispersion-ratio check."""
    if b_count < 3 or alpha_ext <= threshold:
        return False, None
    return _check_external_mismatch(
        bundle,
        model,
        alpha_ext=alpha_ext,
        depth_opts=depth_opts,
        sex_info=sex_info,
        mismatch_alpha_ratio=ratio,
        warn_context=warn_context,
    )


def resolve_inference_reference(
    prepared,
    model,
    *,
    depth_outlier_probability: float | None,
    joint_depth_calibration: str,
    likelihood_threads: int,
    grouping_options,
):
    """Resolve reference, Stage-1/Layer-1 outlier rates, calibration mode, and alpha floor.

    Runs identically for counts-only and dual evidence before Stage-1 boundary
    calling so that:
    1. Cohort self-references lock calibration to ``noise_only`` (preventing
       CN-offset aliasing such as 2N->4N at ``mu = -log(2)``) and apply the
       Stage-1 ``self_reference_min_alpha`` floor.
    2. External references whose gene-level dispersion exceeds the cohort
       self-reference by at least ``mismatch_alpha_ratio`` (and exceeds
       ``mismatch_alpha_threshold``) fall back to cohort self-reference before
       Stage 1 for both counts and dual evidence.
    3. When ``depth_outlier_probability`` is ``None`` (auto), Stage-1 boundary
       search uses ``DEFAULT_STAGE1_OUTLIER_PROBABILITY`` (0.30) to cap
       single-gene DE leverage below the breakpoint penalty, while Layer-1
       segment evidence uses ``0.05`` alongside its segment-level Student-t RNA
       drift and gene-island ASE marginalisation.

    Returns ``(resolved_prepared, stage1_depth_opts, calibration_mode, stage1_min_alpha, ref_diag)``.
    """
    from ..prep.sex_chromosomes import (
        anchor_external_chry_reference,
        resolve_sex_info,
    )

    sex_info = resolve_sex_info(prepared)
    bundle = prepared.bundle
    b_count = len(bundle.barcodes)
    cal_self = (
        "noise_only" if joint_depth_calibration == "auto" else joint_depth_calibration
    )
    cal_ext = (
        "offset_and_noise"
        if joint_depth_calibration == "auto"
        else joint_depth_calibration
    )
    p_stage1_self = (
        DEFAULT_STAGE1_OUTLIER_PROBABILITY
        if depth_outlier_probability is None
        else float(depth_outlier_probability)
    )
    p_check = (
        DEFAULT_LAYER1_OUTLIER_PROBABILITY
        if depth_outlier_probability is None
        else float(depth_outlier_probability)
    )
    stage1_self_opts = DepthOptions(
        p_stage1_self, likelihood_threads=likelihood_threads
    )
    stage1_ext_opts = DepthOptions(p_check, likelihood_threads=likelihood_threads)
    self_floor = float(grouping_options.nuisance.self_reference_min_alpha)

    mode = grouping_options.reference_mode
    is_self_input, has_ext_ref = _reference_input_status(prepared)

    def _finish_external(prep, diag):
        if sex_info.y_present:
            prep, patched = anchor_external_chry_reference(prep, sex_info)
            if patched and isinstance(diag, dict):
                diag = {**diag, "external_chry_anchored": True}
        return prep, stage1_ext_opts, cal_ext, 0.0, diag

    def _finish_self(prep, diag):
        return prep, stage1_self_opts, cal_self, self_floor, diag

    if mode == "external":
        if not has_ext_ref:
            raise ValueError(
                "reference_mode='external' requires an external expression reference, "
                "but the prepared input has no external reference or uses a cohort "
                "self-reference. Pass reference=... to infer() (or --reference / "
                "--reference-panel during preprocess/run), or use "
                "reference_mode='auto' or 'self'."
            )
        return _finish_external(prepared, _ref_diag("external"))

    if is_self_input:
        return _finish_self(prepared, _ref_diag("self_input"))

    if mode == "self":
        return _finish_self(
            with_self_reference(prepared, sex_info=sex_info), _ref_diag("self")
        )

    # mode == "auto"
    if not has_ext_ref:
        return _finish_self(
            with_self_reference(prepared, sex_info=sex_info),
            _ref_diag("self_fallback", mismatch=True),
        )

    if b_count < 3:
        return _finish_external(prepared, _ref_diag("external"))

    alpha_ext = _estimate_reference_alpha(
        bundle, model, None, depth_opts=stage1_ext_opts, center_offset=True
    )
    is_mismatch, alpha_self = _evaluate_auto_external_mismatch(
        bundle,
        model,
        alpha_ext=alpha_ext,
        depth_opts=stage1_ext_opts,
        sex_info=sex_info,
        b_count=b_count,
        threshold=grouping_options.nuisance.mismatch_alpha_threshold,
        ratio=grouping_options.nuisance.mismatch_alpha_ratio,
        warn_context="before boundary calling and clone grouping",
    )
    if is_mismatch:
        return _finish_self(
            with_self_reference(prepared, sex_info=sex_info),
            _ref_diag(
                "self_fallback",
                external_alpha=alpha_ext,
                self_reference_alpha=alpha_self,
                mismatch=True,
            ),
        )
    return _finish_external(
        prepared,
        _ref_diag(
            "external",
            external_alpha=alpha_ext,
            self_reference_alpha=alpha_self,
        ),
    )


def _extract_discovery_reference(calls) -> dict:
    """Summarize the reference and depth parameters used during Stage-1 discovery."""
    existing = calls.metadata.get("discovery_reference")
    if isinstance(existing, dict):
        return dict(existing)
    counts = calls.prepared.counts_evidence
    ref_prov = counts.reference_provenance
    is_self = _is_self_referenced_prepared(calls.prepared)
    has_ref = float(calls.prepared.bundle.reference_fractions.sum()) > 0
    mode = "self" if is_self else ("external" if has_ref else "none")
    info = {
        "mode": mode,
        "source": ref_prov.source if ref_prov is not None else None,
        "kind": ref_prov.kind if ref_prov is not None else None,
        "alpha": (
            float(calls.parameters.alpha) if calls.parameters is not None else None
        ),
        "mu": (
            float(getattr(calls.parameters, "mu", 0.0))
            if calls.parameters is not None
            else None
        ),
    }
    if getattr(counts, "reference_fit", None) is not None:
        fit_meta = getattr(counts.reference_fit, "metadata", None)
        if isinstance(fit_meta, dict) and fit_meta.get("panel"):
            info["panel"] = fit_meta["panel"]
    return info


def _resolve_grouping_calls(calls, options):
    """Select external or cohort self-reference for Layer-1/Layer-2 grouping."""
    alpha_ext = float(calls.parameters.alpha)
    b_count = len(calls.barcodes)
    pre_diag = calls.metadata.get("reference_resolution")
    is_self_input, has_ext_ref = _reference_input_status(calls.prepared)

    if options.reference_mode == "external":
        if not has_ext_ref:
            raise ValueError(
                "reference_mode='external' requires an external expression reference, "
                "but these calls have no external reference or use a cohort "
                "self-reference. Refit with an external reference or use "
                "reference_mode='auto' or 'self'."
            )
        return calls, False, _ref_diag("external", external_alpha=alpha_ext)

    if is_self_input:
        alpha_use = max(alpha_ext, options.nuisance.self_reference_min_alpha)
        working = (
            replace(
                calls,
                parameters=replace(calls.parameters, alpha=alpha_use),
                state_evidence=None,
            )
            if abs(alpha_use - alpha_ext) > 1e-12
            else calls
        )
        if isinstance(pre_diag, dict):
            diag = dict(pre_diag)
            if diag.get("self_reference_alpha") is None:
                diag["self_reference_alpha"] = alpha_ext
            return working, True, diag
        return working, True, _ref_diag("self_input", self_reference_alpha=alpha_ext)

    if (
        isinstance(pre_diag, dict)
        and options.reference_mode == "auto"
        and pre_diag.get("reference_mode_used") == "external"
    ):
        diag = dict(pre_diag)
        if diag.get("external_alpha") is None:
            diag["external_alpha"] = alpha_ext
        return calls, False, diag

    if (
        options.reference_mode == "auto"
        and has_ext_ref
        and (b_count < 3 or alpha_ext <= options.nuisance.mismatch_alpha_threshold)
    ):
        return calls, False, _ref_diag("external", external_alpha=alpha_ext)

    # Either reference_mode == "self", missing external reference, or alpha_ext > threshold
    from ..prep.sex_chromosomes import resolve_sex_info

    sex_info = resolve_sex_info(calls.prepared)
    depth_opts = _depth_options_from_calls(calls, options.threads)

    if options.reference_mode == "self" or not has_ext_ref:
        mode_used = "self" if options.reference_mode == "self" else "self_fallback"
        try:
            self_profile = cohort_self_reference(
                calls.prepared.bundle, sex_info=sex_info
            )
        except ValueError:
            if options.reference_mode == "self":
                raise
            return calls, False, _ref_diag("external", external_alpha=alpha_ext)
        alpha_self = _estimate_reference_alpha(
            calls.prepared.bundle, calls.model, self_profile, depth_opts=depth_opts
        )
        return _override_calls_with_self_reference(
            calls,
            sex_info,
            mode_used=mode_used,
            alpha_self=alpha_self,
            alpha_ext=alpha_ext,
            has_ext_ref=has_ext_ref,
            min_alpha=options.nuisance.self_reference_min_alpha,
            mismatch=False,
        )

    is_mismatch, alpha_self = _evaluate_auto_external_mismatch(
        calls.prepared.bundle,
        calls.model,
        alpha_ext=alpha_ext,
        depth_opts=depth_opts,
        sex_info=sex_info,
        b_count=b_count,
        threshold=options.nuisance.mismatch_alpha_threshold,
        ratio=options.nuisance.mismatch_alpha_ratio,
        warn_context="for clone grouping",
    )
    if is_mismatch:
        return _override_calls_with_self_reference(
            calls,
            sex_info,
            mode_used="self_fallback",
            alpha_self=alpha_self,
            alpha_ext=alpha_ext,
            has_ext_ref=True,
            min_alpha=options.nuisance.self_reference_min_alpha,
            mismatch=True,
        )
    return (
        calls,
        False,
        _ref_diag(
            "external", external_alpha=alpha_ext, self_reference_alpha=alpha_self
        ),
    )


def _ploidy_shifted_prior(
    state_prior, folds_un, state_groups, model, dual, baseline_ploidy
):
    """Center the baseline state prior mass on ``baseline_ploidy`` preserving entropy."""
    prior = np.asarray(state_prior, dtype=np.float64).copy()
    model_ploidy = float(model.baseline_ploidy)
    if abs(float(baseline_ploidy) - model_ploidy) < 1e-6:
        return prior
    target_fold = float(baseline_ploidy) / model_ploidy
    matches = [k for k, f in enumerate(folds_un) if abs(float(f) - target_fold) < 1e-6]
    if not matches:
        return prior
    if dual and len(matches) > 1:
        # Prefer the most balanced haplotype state (smallest |h1 - h2|) at target ploidy
        def imbalance(k_u):
            st = model.states[state_groups[k_u][0]]
            return abs(int(st.h1) - int(st.h2))

        target_idx = min(matches, key=imbalance)
    else:
        target_idx = matches[0]
    base_idx = int(np.argmax(prior))
    if target_idx != base_idx:
        prior[base_idx], prior[target_idx] = prior[target_idx], prior[base_idx]
    return prior


_UNSET = object()


def compute_allele_channel(
    calls,
    included_indices,
    islands=_UNSET,
    *,
    genes=None,
    ase_nodes: int = 9,
    ase_outlier_probability: float = 0.05,
    gene_island_pad_bp: int = 25_000,
    threads: int = 8,
    data=None,
    depth_opts=None,
    state_groups=None,
    orient_prior=None,
    marker_to_seg=None,
    marker_to_local=None,
    loio_groups=None,
    loio_baseline: str | None = None,
):
    """Compute gene-island-robust allele-only log-likelihoods ``(B, R, K_un)``.

    When ``loio_groups`` (list of member-barcode index arrays per clone) and
    ``loio_baseline`` (baseline state label) are supplied, also returns
    ``af_loio_min`` of shape ``(G, R, K_un)`` holding the exact minimum pooled
    allele log-BF against ``loio_baseline`` after dropping any single active
    gene island for each clone.
    """
    bundle = calls.prepared.bundle
    model = calls.model
    params = calls.parameters
    dual = calls.kind == "dual"
    b_count = len(bundle.barcodes)
    r_count = len(included_indices)
    if state_groups is None:
        state_labels, state_groups = _state_configuration_groups(model, dual)
    else:
        state_labels, _ = _state_configuration_groups(model, dual)
    k_un = len(state_labels)
    af_ll = np.zeros((b_count, r_count, k_un), dtype=np.float64)
    want_loio = loio_groups is not None
    if want_loio:
        g_count = len(loio_groups)
        af_loio_min = np.zeros((g_count, r_count, k_un), dtype=np.float64)
        base_u = (
            state_labels.index(loio_baseline)
            if (loio_baseline is not None and loio_baseline in state_labels)
            else 0
        )
    if not dual or r_count == 0:
        return (
            (state_labels, af_ll, af_loio_min) if want_loio else (state_labels, af_ll)
        )

    if data is None:
        from ..core.provenance import resolve_calls_sex_karyotype

        data = bundle.prepared(sex_karyotype=resolve_calls_sex_karyotype(calls))
    if depth_opts is None:
        depth_opts = _depth_options_from_calls(calls, threads)
    if orient_prior is None:
        orient_prior = np.asarray(model.initial, dtype=np.float64)
    if islands is _UNSET:
        islands = _resolve_gene_islands(calls, genes=genes)

    pos = bundle.grid.start
    seg_rows = [calls.segments.iloc[i] for i in included_indices]
    seg_markers = [np.asarray(row.marker_indices, dtype=int) for row in seg_rows]
    if marker_to_seg is None or marker_to_local is None:
        marker_to_seg = np.full(len(pos), -1, dtype=int)
        marker_to_local = np.full(len(pos), -1, dtype=int)
        for r, ix in enumerate(seg_markers):
            marker_to_seg[ix] = r
            marker_to_local[ix] = np.arange(len(ix), dtype=int)

    work = JointWorkspace(
        data,
        model,
        params,
        depth_options=depth_opts,
        shared_phase=calls.shared_phase,
        phase_paths=calls.phase_paths,
    )
    a_terms = allele_terms(data, model, params)
    p_ase, ase_log_w = _ase_quadrature(ase_nodes)
    ase_t = _build_ase_terms(
        data.alleles,
        p_ase,
        model.allele_concentration,
        params.allele_logit_bias,
    )
    obs_markers = data.loci.marker[data.alleles.locus]
    obs_groups = data.alleles.group
    obs_seg = marker_to_seg[obs_markers]
    valid_obs = obs_seg >= 0
    obs_idx = np.flatnonzero(valid_obs)
    order = obs_idx[np.argsort(obs_seg[obs_idx], kind="stable")]
    seg_sorted = obs_seg[order]
    seg_starts = np.searchsorted(seg_sorted, np.arange(r_count), side="left")
    seg_ends = np.searchsorted(seg_sorted, np.arange(r_count), side="right")

    shared_markers = data.loci.marker[work.shared_loci]
    has_shared_pot = bool(np.any(work.shared_potential != 0))
    if has_shared_pot:
        shared_seg = marker_to_seg[shared_markers]

    k_or = len(model.states)
    ident = np.array([[[0.0, -np.inf], [-np.inf, 0.0]]])

    flank_bp = int(gene_island_pad_bp)
    for r, (row, ix) in enumerate(zip(seg_rows, seg_markers)):
        m_len = len(ix)
        if m_len == 0:
            continue
        chrom = normalize_chromosome(row.chromosome)
        u_starts, u_ends = _locus_unit_spans(pos[ix], chrom, islands, flank_bp=flank_bp)
        seg_ph = compress_phase(work.phase_transitions, ix)
        ph = np.concatenate([ident, seg_ph], axis=0)
        seg_obs = order[seg_starts[r] : seg_ends[r]]
        sp_idx = (
            np.flatnonzero(shared_seg == r)
            if has_shared_pot
            else np.empty(0, dtype=np.int64)
        )
        lm_sp = (
            marker_to_local[shared_markers[sp_idx]]
            if len(sp_idx)
            else np.empty(0, dtype=np.int64)
        )

        # Group segment observations by barcode once so barcode chunking is O(nnz).
        if len(seg_obs):
            gb_all = obs_groups[seg_obs]
            bc_order = np.argsort(gb_all, kind="mergesort")
            seg_obs_sorted = seg_obs[bc_order]
            gb_sorted = gb_all[bc_order]
            bc_bounds = np.searchsorted(gb_sorted, np.arange(b_count + 1))
        else:
            seg_obs_sorted = seg_obs
            gb_sorted = np.empty(0, dtype=np.int64)
            bc_bounds = np.zeros(b_count + 1, dtype=np.int64)

        # Bound dense (chunk, m_len, k_or + q_ase, 2) scratch to ~128 MB peak RAM.
        bytes_per_bc = max(1, m_len * (k_or + len(p_ase)) * 2 * 8)
        chunk_size = max(1, min(b_count, (128 * 1024 * 1024) // bytes_per_bc))

        af_or = np.empty((b_count, k_or), dtype=np.float64)
        u_count = len(u_starts)
        loio_or = (
            np.empty((b_count, u_count, k_or), dtype=np.float64) if want_loio else None
        )

        for b0 in range(0, b_count, chunk_size):
            b1 = min(b_count, b0 + chunk_size)
            c_len = b1 - b0
            al_em = np.zeros((c_len, m_len, k_or, 2), dtype=np.float64)
            as_em = np.zeros((c_len, m_len, len(p_ase), 2), dtype=np.float64)
            o0, o1 = int(bc_bounds[b0]), int(bc_bounds[b1])
            if o1 > o0:
                chunk_obs = seg_obs_sorted[o0:o1]
                gb_local = gb_sorted[o0:o1] - b0
                lm = marker_to_local[obs_markers[chunk_obs]]
                np.add.at(al_em, (gb_local, lm), a_terms[chunk_obs])
                np.add.at(as_em, (gb_local, lm), ase_t[chunk_obs])
            if len(sp_idx):
                al_em[:, lm_sp] += work.shared_potential[sp_idx][None, :, None, :]
            if want_loio:
                af_c, loio_c = _robust_allele_segment_loio(
                    al_em,
                    as_em,
                    ase_log_w,
                    ph,
                    work.phase_initial[ix[0]],
                    u_starts,
                    u_ends,
                    ase_outlier_probability,
                )
                af_or[b0:b1] = af_c
                loio_or[b0:b1] = loio_c
            else:
                af_or[b0:b1] = _robust_allele_segment(
                    al_em,
                    as_em,
                    ase_log_w,
                    ph,
                    work.phase_initial[ix[0]],
                    u_starts,
                    u_ends,
                    ase_outlier_probability,
                )

        if want_loio:
            loio_un = np.empty((b_count, u_count, k_un), dtype=np.float64)
            for k_u, ids in enumerate(state_groups):
                w = orient_prior[ids]
                w = w / w.sum() if w.sum() else np.ones(len(ids)) / len(ids)
                lw = np.log(w)
                af_ll[:, r, k_u] = logsumexp(af_or[:, ids] + lw, axis=1)
                loio_un[:, :, k_u] = logsumexp(loio_or[:, :, ids] + lw, axis=2)

            # Active gene islands per barcode from actual allele observations
            obs_u = np.zeros((b_count, u_count), dtype=bool)
            if len(seg_obs):
                gb = obs_groups[seg_obs]
                lm = marker_to_local[obs_markers[seg_obs]]
                u_ids = np.searchsorted(u_ends, lm, side="right")
                valid_u = u_ids < u_count
                if np.any(valid_u):
                    obs_u[gb[valid_u], u_ids[valid_u]] = True

            for gi, g_ix in enumerate(loio_groups):
                if len(g_ix) == 0:
                    continue
                act_u = np.flatnonzero(obs_u[g_ix].any(axis=0))
                if len(act_u) <= 1:
                    af_loio_min[gi, r, :] = 0.0
                else:
                    # Exact pooled LOIO log-BF against loio_baseline for each active island
                    pooled_drop = loio_un[g_ix][:, act_u, :].sum(
                        axis=0
                    )  # (U_act, K_un)
                    bf_drop = pooled_drop - pooled_drop[:, base_u : base_u + 1]
                    af_loio_min[gi, r, :] = np.min(bf_drop, axis=0)
        else:
            for k_u, ids in enumerate(state_groups):
                w = orient_prior[ids]
                w = w / w.sum() if w.sum() else np.ones(len(ids)) / len(ids)
                af_ll[:, r, k_u] = logsumexp(af_or[:, ids] + np.log(w), axis=1)

    return (state_labels, af_ll, af_loio_min) if want_loio else (state_labels, af_ll)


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
            ll = nb_logpmf(g_count, rate, alpha)
        if p_out > 0:
            ll = np.logaddexp(np.log1p(-p_out) + ll, np.log(p_out) + out_ll)
        np.add.at(rna_seg_xi[:, :, k_xi], (g_group, g_seg), g_weight * ll)


def _build_evidence_channels(
    calls,
    included_indices,
    islands,
    options,
    *,
    ploidy_grid=None,
    bc_offset_override=None,
):
    """Precompute RNA spline + allele segment log-likelihoods once across ploidies."""
    from ..core.haploid import haploid_depth_folds, is_haploid_sex_region
    from ..core.provenance import resolve_calls_sex_karyotype

    bundle = calls.prepared.bundle
    sex_karyotype = resolve_calls_sex_karyotype(calls)
    data = bundle.prepared(sex_karyotype=sex_karyotype)
    model = calls.model
    params = calls.parameters
    dual = calls.kind == "dual"
    b_count = len(bundle.barcodes)
    r_count = len(included_indices)
    pos = bundle.grid.start

    state_labels, state_groups = _state_configuration_groups(model, dual)
    orient_prior = np.asarray(model.initial, dtype=np.float64)
    state_prior = np.array([orient_prior[ids].sum() for ids in state_groups])
    folds_un = np.array([model.depth_folds[ids[0]] for ids in state_groups])
    unique_folds, fold_inv = np.unique(folds_un, return_inverse=True)
    log_unique_folds = np.log(unique_folds)

    nuisance = options.nuisance
    mu_nodes, mu_log_w = _reference_quadrature(
        nuisance.reference_bias_sd,
        nuisance.reference_bias_bound,
        nuisance.reference_nodes,
    )
    delta_nodes, delta_log_w = _drift_quadrature(
        nuisance.rna_drift_sd,
        nuisance.rna_drift_df,
        nuisance.rna_drift_bound,
        nuisance.drift_nodes,
    )

    seg_rows = [calls.segments.iloc[i] for i in included_indices]
    seg_is_hap = np.array(
        [
            is_haploid_sex_region(
                str(row.chromosome),
                float(row.start),
                float(row.end),
                sex_karyotype
                if sex_karyotype is not None
                else ("XY" if str(row.chromosome) in ("chrY", "Y") else None),
                baseline_ploidy=int(model.baseline_ploidy),
            )
            for row in seg_rows
        ],
        dtype=bool,
    )
    use_hap_chry = bool(np.any(seg_is_hap) and int(model.baseline_ploidy) == 2)
    if use_hap_chry:
        hap_folds_un = haploid_depth_folds(
            folds_un, baseline_ploidy=int(model.baseline_ploidy)
        )
        hap_unique, hap_fold_inv = np.unique(hap_folds_un, return_inverse=True)
        log_hap_unique = np.log(hap_unique)
    else:
        hap_fold_inv = None
        log_hap_unique = None
    seg_markers = [np.asarray(row.marker_indices, dtype=int) for row in seg_rows]
    marker_to_seg = np.full(len(pos), -1, dtype=int)
    marker_to_local = np.full(len(pos), -1, dtype=int)
    for r, ix in enumerate(seg_markers):
        marker_to_seg[ix] = r
        marker_to_local[ix] = np.arange(len(ix), dtype=int)

    # --- RNA channel ---
    g = data.genes
    keep = (g.expected > 0) & (g.weight > 0) & (marker_to_seg[g.marker] >= 0)
    g_count = g.count[keep]
    g_expected = g.expected[keep]
    g_weight = g.weight[keep]
    g_group = g.group[keep]
    g_seg = marker_to_seg[g.marker[keep]]

    if bc_offset_override is not None:
        bc_offset = np.asarray(bc_offset_override, dtype=np.float64).copy()
    else:
        bc_offset = np.zeros(b_count, dtype=np.float64)
        if options.center_barcodes and len(g_count):
            seg_obs = np.zeros((b_count, r_count), dtype=np.float64)
            seg_exp = np.zeros((b_count, r_count), dtype=np.float64)
            np.add.at(seg_obs, (g_group, g_seg), g_count)
            np.add.at(seg_exp, (g_group, g_seg), g_expected)
            good_seg = seg_exp.mean(axis=0) > 20.0
            if good_seg.sum() >= 5:
                lr = np.log((seg_obs[:, good_seg] + 1.0) / (seg_exp[:, good_seg] + 1.0))
                seg_med = np.median(lr, axis=0)
                bc_offset = np.median(lr - seg_med[None, :], axis=1)
                bc_offset -= np.median(bc_offset)

    depth_opts = _depth_options_from_calls(calls, options.threads)
    p_out = depth_opts.outlier_probability
    out_sd = depth_opts.outlier_log_sd
    adj_expected = g_expected * np.exp(bc_offset[g_group])

    model_ploidy = float(model.baseline_ploidy)
    ploidies = (
        (model_ploidy,) if not ploidy_grid else tuple(float(v) for v in ploidy_grid)
    )
    ploidy_shifts = [float(np.log(model_ploidy / b0)) for b0 in ploidies]

    exact_rna = nuisance.rna_drift_sd == 0.0 and nuisance.reference_bias_sd == 0.0
    if exact_rna:
        exact_pts = [log_unique_folds + sh for sh in ploidy_shifts]
        if use_hap_chry:
            exact_pts.extend(log_hap_unique + sh for sh in ploidy_shifts)
        xi_grid = np.unique(np.concatenate(exact_pts))
    else:
        min_lf = (
            min(float(log_unique_folds.min()), float(log_hap_unique.min()))
            if use_hap_chry
            else float(log_unique_folds.min())
        )
        max_lf = (
            max(float(log_unique_folds.max()), float(log_hap_unique.max()))
            if use_hap_chry
            else float(log_unique_folds.max())
        )
        mu_lo = (
            -float(nuisance.reference_bias_bound)
            if (
                nuisance.reference_bias_sd > 0
                and nuisance.reference_nodes > 1
                and nuisance.reference_bias_bound is not None
            )
            else float(mu_nodes.min())
        )
        mu_hi = (
            float(nuisance.reference_bias_bound)
            if (
                nuisance.reference_bias_sd > 0
                and nuisance.reference_nodes > 1
                and nuisance.reference_bias_bound is not None
            )
            else float(mu_nodes.max())
        )
        xi_lo = float(min_lf + min(ploidy_shifts) + mu_lo + delta_nodes.min() - 0.1)
        xi_hi = float(max_lf + max(ploidy_shifts) + mu_hi + delta_nodes.max() + 0.1)
        n_xi = max(12, int(np.ceil((xi_hi - xi_lo) / 0.18)) + 1)
        xi_grid = np.linspace(xi_lo, xi_hi, n_xi)

    rna_seg_xi = np.zeros((b_count, r_count, len(xi_grid)), dtype=np.float64)
    if len(g_count):
        sigma = float(np.sqrt(np.log1p(params.alpha)))
        use_fused = (
            len(g_count) >= 4096
            and model.depth_family == "pln"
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
            sig_coeffs, u_min, u_max, du = poilog_cubic_table(
                sigma, threads=options.threads
            )
            use_out = p_out > 0.0
            if use_out:
                out_coeffs, _, _, _ = poilog_cubic_table(
                    float(out_sd), threads=options.threads
                )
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
                float(params.mu),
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
            if options.threads > 1:
                with numba_thread_scope(options.threads) as workers:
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
                    float(params.mu),
                    model.depth_family,
                    sigma,
                    params.alpha,
                    p_out,
                    out_sd,
                    options.threads,
                    rna_seg_xi,
                )
        else:
            _accumulate_rna_xi_exact_loop(
                g_count,
                adj_expected,
                g_weight,
                g_group,
                g_seg,
                xi_grid,
                float(params.mu),
                model.depth_family,
                sigma,
                params.alpha,
                p_out,
                out_sd,
                options.threads,
                rna_seg_xi,
            )

    spline = None if exact_rna else CubicSpline(xi_grid, rna_seg_xi, axis=-1)

    # --- Allele channel (dual mode) ---
    _, af_ll = compute_allele_channel(
        calls,
        included_indices,
        islands=islands,
        ase_nodes=nuisance.ase_nodes,
        ase_outlier_probability=nuisance.ase_outlier_probability,
        gene_island_pad_bp=int(nuisance.gene_island_pad_bp),
        threads=options.threads,
        data=data,
        depth_opts=depth_opts,
        state_groups=state_groups,
        orient_prior=orient_prior,
        marker_to_seg=marker_to_seg,
        marker_to_local=marker_to_local,
    )

    return dict(
        exact_rna=exact_rna,
        rna_seg_xi=rna_seg_xi,
        spline=spline,
        xi_grid=xi_grid,
        af_ll=af_ll,
        mu_nodes=mu_nodes,
        mu_log_w=mu_log_w,
        reference_bias_sd=float(nuisance.reference_bias_sd),
        reference_bias_bound=(
            None
            if nuisance.reference_bias_bound is None
            else float(nuisance.reference_bias_bound)
        ),
        reference_nodes=int(nuisance.reference_nodes),
        delta_nodes=delta_nodes,
        delta_log_w=delta_log_w,
        log_unique_folds=log_unique_folds,
        folds_un=folds_un,
        fold_inv=fold_inv,
        seg_is_chry=seg_is_hap,
        use_hap_chry=use_hap_chry,
        log_hap_unique=log_hap_unique,
        hap_fold_inv=hap_fold_inv,
        state_labels=state_labels,
        state_groups=state_groups,
        state_prior=state_prior,
        bc_offset=bc_offset,
        model=model,
        dual=dual,
    )


def _eval_spline_rna_on_nodes(
    spline_obj,
    nodes: np.ndarray,
    log_folds: np.ndarray,
    p_shift: float,
    delta_nodes: np.ndarray,
    delta_log_w: np.ndarray,
    xi_lo: float,
    xi_hi: float,
    b_count: int,
    n_segs: int,
    seg_indices=None,
) -> np.ndarray:
    """Evaluate drift-marginalised spline RNA log-likelihoods on offset ``nodes``."""
    out = np.empty((len(nodes), b_count, n_segs, len(log_folds)), dtype=np.float64)
    for q_idx, mu_q in enumerate(nodes):
        for f_idx, lf in enumerate(log_folds):
            targets = np.clip(lf + p_shift + mu_q + delta_nodes, xi_lo, xi_hi)
            vals = spline_obj(targets)
            if seg_indices is not None:
                vals = vals[:, seg_indices, :]
            out[q_idx, :, :, f_idx] = logsumexp(
                vals + delta_log_w[None, None, :], axis=-1
            )
    return out


def iter_fine_reference_offset_chunks(
    channels: dict,
    *,
    baseline_ploidy: float | None = None,
    chunk_size: int = 16,
):
    """Yield ``(r0, r1, raw_c, mu_fine, lw_fine)`` chunks on the fine uniform offset grid.

    Returns an empty iterator when selective reference-offset refinement is inactive
    (e.g. exact RNA, ``reference_bias_sd <= 0``, or ``reference_nodes <= 1``).
    """
    model_ploidy = float(channels["model"].baseline_ploidy)
    if baseline_ploidy is None:
        baseline_ploidy = model_ploidy
    af_ll = channels["af_ll"]
    b_count, r_count, _ = af_ll.shape
    exact_match = bool(channels["exact_rna"])
    ref_sd = float(channels.get("reference_bias_sd", 0.0))
    ref_bound = channels.get("reference_bias_bound")
    ref_nodes = int(channels.get("reference_nodes", len(channels["mu_nodes"])))
    n_fine = _quadrature_rules.fine_reference_node_count(ref_nodes)
    if (
        exact_match
        or channels.get("spline") is None
        or ref_sd <= 0.0
        or ref_bound is None
        or ref_nodes <= 1
        or n_fine <= ref_nodes
        or r_count == 0
    ):
        return

    mu_fine, lw_fine = _quadrature_rules.uniform_reference_grid(
        ref_sd, float(ref_bound), n_fine
    )
    spline_full = channels["spline"]
    xi_grid = channels["xi_grid"]
    xi_lo, xi_hi = float(xi_grid[0]), float(xi_grid[-1])
    p_shift = float(np.log(model_ploidy / float(baseline_ploidy)))
    delta_nodes = channels["delta_nodes"]
    delta_log_w = channels["delta_log_w"]
    log_unique_folds = channels["log_unique_folds"]
    fold_inv = channels["fold_inv"]
    use_hap = (
        bool(channels.get("use_hap_chry")) and abs(float(baseline_ploidy) - 2.0) < 1e-12
    )
    seg_is_chry = channels.get("seg_is_chry")
    hap_fold_inv = channels.get("hap_fold_inv")
    log_hap_unique = channels.get("log_hap_unique")

    for r0 in range(0, r_count, int(chunk_size)):
        r1 = min(r_count, r0 + int(chunk_size))
        seg_slice = slice(r0, r1)
        sp_chunk = CubicSpline.construct_fast(
            spline_full.c[:, :, :, seg_slice],
            spline_full.x,
            axis=spline_full.axis,
        )
        rna_c = _eval_spline_rna_on_nodes(
            sp_chunk,
            mu_fine,
            log_unique_folds,
            p_shift,
            delta_nodes,
            delta_log_w,
            xi_lo,
            xi_hi,
            b_count,
            r1 - r0,
        )
        raw_c = rna_c[:, :, :, fold_inv] + af_ll[None, :, seg_slice, :]
        if use_hap and seg_is_chry is not None:
            hap_local = np.flatnonzero(seg_is_chry[seg_slice])
            if len(hap_local):
                sp_hap = CubicSpline.construct_fast(
                    spline_full.c[:, :, :, r0 + hap_local],
                    spline_full.x,
                    axis=spline_full.axis,
                )
                hap_rna = _eval_spline_rna_on_nodes(
                    sp_hap,
                    mu_fine,
                    log_hap_unique,
                    p_shift,
                    delta_nodes,
                    delta_log_w,
                    xi_lo,
                    xi_hi,
                    b_count,
                    len(hap_local),
                )
                raw_c[:, :, hap_local, :] = (
                    hap_rna[:, :, :, hap_fold_inv] + af_ll[None, :, r0 + hap_local, :]
                )
        yield r0, r1, raw_c, mu_fine, lw_fine


def _assemble_ll_grid(channels, *, baseline_ploidy: float | None = None):
    """Assemble ``(ll_grid, ll_shift, state_prior)`` for a candidate baseline ploidy.

    When bounded cohort-shared reference bias is active (``reference_bias_sd > 0``,
    ``reference_bias_bound is not None``, ``reference_nodes > 1``), performs
    chunked multi-stride selective refinement over a fine uniform midpoint grid
    per segment (keeping the refined grid shared across all barcodes and
    competing states within each segment) and records the resulting 2D
    ``(Q, R)`` log-weights in ``channels["mu_log_w"]``.
    """
    model_ploidy = float(channels["model"].baseline_ploidy)
    if baseline_ploidy is None:
        baseline_ploidy = model_ploidy
    mu_nodes = channels["mu_nodes"]
    delta_nodes = channels["delta_nodes"]
    delta_log_w = channels["delta_log_w"]
    log_unique_folds = channels["log_unique_folds"]
    af_ll = channels["af_ll"]
    q_mu = len(mu_nodes)
    b_count, r_count, k_un = af_ll.shape
    use_hap = (
        bool(channels.get("use_hap_chry")) and abs(float(baseline_ploidy) - 2.0) < 1e-12
    )
    seg_is_chry = channels.get("seg_is_chry")

    exact_match = bool(channels["exact_rna"])
    xi_grid = channels["xi_grid"]
    xi_lo, xi_hi = xi_grid[0], xi_grid[-1]
    p_shift = float(np.log(model_ploidy / float(baseline_ploidy)))
    state_prior = _ploidy_shifted_prior(
        channels["state_prior"],
        channels["folds_un"],
        channels["state_groups"],
        channels["model"],
        channels["dual"],
        baseline_ploidy,
    )

    ref_sd = float(channels.get("reference_bias_sd", 0.0))
    ref_bound = channels.get("reference_bias_bound")
    ref_nodes = int(channels.get("reference_nodes", q_mu))
    n_fine = _quadrature_rules.fine_reference_node_count(ref_nodes)
    use_selective = (
        not exact_match
        and channels.get("spline") is not None
        and ref_sd > 0.0
        and ref_bound is not None
        and ref_nodes > 1
        and n_fine > ref_nodes
        and r_count > 0
    )

    def _eval_rna_on_nodes(nodes, log_folds, seg_indices=None):
        n_segs = r_count if seg_indices is None else len(seg_indices)
        if exact_match:
            out = np.empty(
                (len(nodes), b_count, n_segs, len(log_folds)), dtype=np.float64
            )
            src = (
                channels["rna_seg_xi"]
                if seg_indices is None
                else channels["rna_seg_xi"][:, seg_indices]
            )
            targets = log_folds + p_shift
            idx = np.clip(np.searchsorted(xi_grid, targets), 0, len(xi_grid) - 1)
            prev = np.maximum(idx - 1, 0)
            idx = np.where(
                np.abs(xi_grid[prev] - targets) < np.abs(xi_grid[idx] - targets),
                prev,
                idx,
            )
            out[0] = src[:, :, idx]
            return out
        return _eval_spline_rna_on_nodes(
            channels["spline"],
            nodes,
            log_folds,
            p_shift,
            delta_nodes,
            delta_log_w,
            xi_lo,
            xi_hi,
            b_count,
            n_segs,
            seg_indices=seg_indices,
        )

    if use_selective:
        raw_ll = np.empty((ref_nodes, b_count, r_count, k_un), dtype=np.float64)
        mu_lw_qr = np.empty((ref_nodes, r_count), dtype=np.float64)
        mu_nodes_qr = np.empty((ref_nodes, r_count), dtype=np.float64)
        seg_ll_marg = np.empty((b_count, r_count, k_un), dtype=np.float64)
        for r0, r1, raw_c, mu_fine, lw_fine in iter_fine_reference_offset_chunks(
            channels, baseline_ploidy=baseline_ploidy, chunk_size=16
        ):
            seg_slice = slice(r0, r1)
            # Full-prior individual-barcode marginal before cohort-level compression
            marg_c = logsumexp(raw_c + lw_fine[:, None, None, None], axis=0)
            marg_c = marg_c - np.max(marg_c, axis=-1, keepdims=True)
            seg_ll_marg[:, seg_slice, :] = marg_c
            sel_ll, sel_lw, sel_mu = _quadrature_rules.select_segment_reference_nodes(
                raw_c,
                mu_fine,
                lw_fine,
                ref_sd,
                float(ref_bound),
                state_prior,
                ref_nodes,
            )
            raw_ll[:, :, seg_slice, :] = sel_ll
            mu_lw_qr[:, seg_slice] = sel_lw
            mu_nodes_qr[:, seg_slice] = sel_mu
        channels["mu_log_w"] = mu_lw_qr
        channels["mu_nodes_qr"] = mu_nodes_qr
        channels["segment_ll_marginal"] = seg_ll_marg
    else:
        rna_ll = _eval_rna_on_nodes(mu_nodes, log_unique_folds)
        raw_ll = rna_ll[:, :, :, channels["fold_inv"]] + af_ll[None, :, :, :]

        if use_hap and seg_is_chry is not None and np.any(seg_is_chry):
            y_segs = np.flatnonzero(seg_is_chry)
            hap_rna = _eval_rna_on_nodes(mu_nodes, channels["log_hap_unique"], y_segs)
            raw_ll[:, :, y_segs, :] = (
                hap_rna[:, :, :, channels["hap_fold_inv"]] + af_ll[None, :, y_segs, :]
            )
        channels.pop("segment_ll_marginal", None)
    ll_shift = raw_ll.max(axis=(0, 3), keepdims=True)
    ll_grid = raw_ll - ll_shift
    return ll_grid, ll_shift.squeeze(axis=(0, 3)), state_prior


def _has_unmodified_selective_offset_grid(grouping, n_regions: int) -> bool:
    """Return True when ``grouping`` carries an unmodified selective-refinement grid."""
    if grouping.calls.prepared is None:
        return False
    off_ll = grouping.segment_offset_log_likelihoods
    off_w = grouping.segment_offset_log_weights
    if off_ll is None or off_w is None or np.asarray(off_w).ndim != 2:
        return False
    if len(grouping.calls.segments) != int(n_regions):
        return False
    expected_digest = grouping.metadata.get("segment_offset_grid_digest")
    if not isinstance(expected_digest, str) or not expected_digest:
        return False
    return expected_digest == offset_grid_fingerprint(off_ll, off_w)


def align_evidence_channels_to_labels(channels: dict, target_labels: tuple[str, ...]):
    """Align all state-indexed channel arrays to ``target_labels`` (or return ``None``)."""
    ch_labels = tuple(str(lbl) for lbl in channels["state_labels"])
    if set(ch_labels) != set(target_labels):
        return None
    if ch_labels == target_labels:
        return channels
    idx_map = [ch_labels.index(lbl) for lbl in target_labels]
    aligned = dict(channels)
    aligned["state_labels"] = list(target_labels)
    aligned["af_ll"] = np.asarray(channels["af_ll"])[:, :, idx_map]
    if "folds_un" in channels:
        aligned["folds_un"] = np.asarray(channels["folds_un"])[idx_map]
    if "state_groups" in channels:
        aligned["state_groups"] = [channels["state_groups"][i] for i in idx_map]
    if "state_prior" in channels:
        aligned["state_prior"] = np.asarray(channels["state_prior"], dtype=np.float64)[
            idx_map
        ]
    if "fold_inv" in channels:
        aligned["fold_inv"] = np.asarray(channels["fold_inv"])[idx_map]
    if "hap_fold_inv" in channels and channels["hap_fold_inv"] is not None:
        aligned["hap_fold_inv"] = np.asarray(channels["hap_fold_inv"])[idx_map]
    if (
        "segment_ll_marginal" in channels
        and channels["segment_ll_marginal"] is not None
    ):
        aligned["segment_ll_marginal"] = np.asarray(
            channels["segment_ll_marginal"], dtype=np.float64
        )[:, :, idx_map]
    return aligned


def iter_grouping_scoring_chunks(
    grouping,
    labels,
    grid_ll: np.ndarray,
    mu_w: np.ndarray,
    spec,
    *,
    chunk_size: int = 16,
):
    """Yield ``(seg_ids, ll_chunk, mu_w_chunk, used_fine)`` for Stage-2 state scoring.

    Streams the uncompressed fine uniform offset scan in bounded segment chunks
    whenever ``grouping`` has prepared evidence and an unmodified selective
    offset grid, and yields stored ``(grid_ll, mu_w)`` for any excluded,
    detached, or manually supplied segments.
    """
    n_regions = grid_ll.shape[2]
    if n_regions == 0:
        return
    scored_mask = np.zeros(n_regions, dtype=bool)
    if _has_unmodified_selective_offset_grid(grouping, n_regions):
        off_ll = np.asarray(grouping.segment_offset_log_likelihoods, dtype=np.float64)
        fine_idx = np.flatnonzero(np.all(np.isfinite(off_ll), axis=(0, 1, 3)))
        if len(fine_idx):
            channels = _build_evidence_channels(
                grouping.calls,
                fine_idx,
                spec.gene_islands,
                spec.options,
                ploidy_grid=spec.ploidy_grid,
                bc_offset_override=spec.barcode_nuclear_offsets,
            )
            aligned = align_evidence_channels_to_labels(
                channels, tuple(str(lbl) for lbl in labels)
            )
            if aligned is not None:
                for r0, r1, raw_c, _, lw_fine in iter_fine_reference_offset_chunks(
                    aligned,
                    baseline_ploidy=spec.baseline_ploidy,
                    chunk_size=chunk_size,
                ):
                    seg_ids = fine_idx[r0:r1]
                    scored_mask[seg_ids] = True
                    yield seg_ids, raw_c, lw_fine, True

    rem_idx = np.flatnonzero(~scored_mask)
    if len(rem_idx):
        rem_mu_w = _quadrature_rules.slice_offset_log_weights(mu_w, rem_idx)
        yield rem_idx, grid_ll[:, :, rem_idx, :], rem_mu_w, False


def iter_subinterval_scoring_chunks(
    ch_sub: dict | None,
    spec_sub,
    ll_g: np.ndarray,
    mu_w: np.ndarray,
    n_active: int,
    *,
    chunk_size: int = 16,
):
    """Yield ``(seg_slice, ll_chunk, mu_w_chunk)`` for rescored subintervals."""
    if n_active == 0:
        return
    yielded = False
    if ch_sub is not None and spec_sub is not None:
        for r0, r1, raw_c, _, lw_fine in iter_fine_reference_offset_chunks(
            ch_sub, baseline_ploidy=spec_sub.baseline_ploidy, chunk_size=chunk_size
        ):
            yielded = True
            yield slice(r0, r1), raw_c, lw_fine
    if not yielded:
        yield slice(0, n_active), ll_g, mu_w
