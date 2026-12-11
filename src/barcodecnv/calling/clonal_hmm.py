"""Reference-free and shrunk-reference clonal HMM with clonal+subclonal composition.

Infers large clonal (cohort-shared) copy-number segments directly from a
pure-tumour cohort by combining:

1. **Left-truncated Negative-Binomial detection emission (reference-free):**
   Fits a dataset-specific NB dispersion ``r`` linking per-gene detection rate
   ``p_g = P(X_gc > 0)`` to mean counts ``E[X_gc]`` across autosomal active
   genes (``p_g >= min_cell_fraction``), inverts ``p_g = 1 - (1 + lam/r)^(-r)``
   to obtain the burst-immune log capture rate ``u_g = log(r * ((1 - p_g)^(-1/r) - 1))``,
   and scores each copy-number fold ``f_s = CN_s / B_0`` via exact left-truncated
   Gaussian log-density.
2. **Empirical-Bayes shrunk external-reference fusion with regional offset check:**
   Fits a heavy-tailed ``Student-t(df=4)`` regression
   ``u_g ~ beta_0 + beta_1 * log(r_ext_g)`` with ``beta_1 in [0, 1]`` on
   autosomal active genes, with a residual-scale floor preventing synthetic or
   over-confident references from overriding balanced alleles. For every altered
   segment, compares the CNA hypothesis against a shared regional
   reference-offset null hypothesis using the exact truncated joint likelihood
   ``p(a_u | a_u >= u_min, Delta) * p(u_pred | a_u, Delta + delta_ref)`` and
   exposes ``obs_dosage_ref_free``, ``ref_free_state``,
   ``log_bf_cna_vs_ref_offset``, and ``ref_dependent_call``.
3. **Callable-homozygosity LOH emission + phased gene-unit Beta-Binomial allele
   emission (dual mode):**
   Uses pre-filter ``measured_alleles`` catalogue sites with pooled depth
   ``>= min_callable_site_depth`` mapped via an exact interval lookup (handling
   unsorted and nested gene spans) to distinguish callable homozygosity from
   missing SNP coverage. Genes with zero callable sites emit zero LOH evidence;
   when ``measured_alleles`` is unavailable, density-based LOH is disabled and
   unassayed regions are marked ``allelic_status = "unresolved"``.
4. **Per-barcode ancestral corroboration:**
   Scores every altered clonal segment independently per barcode across all
   states and computes the exact shared-versus-heterogeneous Bayes factor
   (``ancestral_log_bf``) together with informative/supporting/conflicting
   barcode counts so pooled dominant-clone artefacts are distinguished from
   ancestral events.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp

from ..core.genome import (
    DEFAULT_GENOME,
    canonical_gene,
    is_chrx_nonpar_position,
    mask_sex_nonpar_het,
    normalize_chromosome,
)
from .clonal_corroboration import (
    _ancestral_bayes_factor as _ancestral_bayes_factor,
)
from .clonal_corroboration import (
    _corroborate_segments_across_entities as _corroborate_segments_across_entities,
)
from .clonal_hmm_math import (
    _LTN_BOUND_TOL as _LTN_BOUND_TOL,
)
from .clonal_hmm_math import (
    _LTN_RELAX_SIG_FACTOR as _LTN_RELAX_SIG_FACTOR,
)
from .clonal_hmm_math import (
    _LTN_RELAX_T as _LTN_RELAX_T,
)
from .clonal_hmm_math import (
    _LTN_SIG_BOUNDS as _LTN_SIG_BOUNDS,
)
from .clonal_hmm_math import (
    _LTN_T_BOUNDS as _LTN_T_BOUNDS,
)
from .clonal_hmm_math import (
    _STATES_2N as _STATES_2N,
)
from .clonal_hmm_math import (
    _STATES_3N as _STATES_3N,
)
from .clonal_hmm_math import (
    _STATES_COUNTS as _STATES_COUNTS,
)
from .clonal_hmm_math import (
    _STATES_COUNTS_3N as _STATES_COUNTS_3N,
)
from .clonal_hmm_math import (
    _STATES_COUNTS_3N_SHRUNK as _STATES_COUNTS_3N_SHRUNK,
)
from .clonal_hmm_math import (
    _STATES_COUNTS_SHRUNK as _STATES_COUNTS_SHRUNK,
)
from .clonal_hmm_math import (
    _bb_ase_logpmf as _bb_ase_logpmf,
)
from .clonal_hmm_math import (
    _bb_logpmf as _bb_logpmf,
)
from .clonal_hmm_math import (
    _bb_phased_pair_ll as _bb_phased_pair_ll,
)
from .clonal_hmm_math import (
    _build_clonal_state_table as _build_clonal_state_table,
)
from .clonal_hmm_math import (
    _build_gene_phase_transitions as _build_gene_phase_transitions,
)
from .clonal_hmm_math import (
    _callable_loh_loglik as _callable_loh_loglik,
)
from .clonal_hmm_math import (
    _fb_and_exact_semimarkov_map as _fb_and_exact_semimarkov_map,
)
from .clonal_hmm_math import (
    _fit_callable_site_het_rate as _fit_callable_site_het_rate,
)
from .clonal_hmm_math import (
    _fit_left_truncated_normal as _fit_left_truncated_normal,
)
from .clonal_hmm_math import (
    _fit_left_truncated_normal_detailed as _fit_left_truncated_normal_detailed,
)
from .clonal_hmm_math import (
    _fit_nb_dispersion as _fit_nb_dispersion,
)
from .clonal_hmm_math import (
    _fit_shrunk_ref_student_t as _fit_shrunk_ref_student_t,
)
from .clonal_hmm_math import (
    _forward_backward_viterbi as _forward_backward_viterbi,
)
from .clonal_hmm_math import (
    _map_positions_to_genes as _map_positions_to_genes,
)
from .clonal_hmm_math import (
    _nb_invert_detection as _nb_invert_detection,
)
from .clonal_hmm_math import (
    _phase_integrated_seg_ll as _phase_integrated_seg_ll,
)
from .clonal_hmm_math import (
    _resolve_min_cell_fraction as _resolve_min_cell_fraction,
)
from .clonal_hmm_math import (
    _segment_caveat as _segment_caveat,
)
from .clonal_hmm_math import (
    _student_t_ll as _student_t_ll,
)
from .clonal_hmm_math import (
    _trunc_norm_ll as _trunc_norm_ll,
)


@dataclass(frozen=True)
class ClonalHMMOptions:
    """Configuration for reference-free / shrunk-reference clonal HMM inference."""

    min_cell_fraction: float | None = None
    baseline_ploidy: float | None = None
    switch_penalty: float | None = None
    centromere_penalty_scale: float = 0.35
    allele_concentration: float = 25.0
    ase_outlier_probability: float = 0.05
    loh_snp_rate_ratio: float = 0.12
    min_snp_depth: int = 10
    min_callable_site_depth: int = 15
    max_callable_sites_per_gene: int = 4
    gene_flank_bp: int = 25_000
    nb_dispersion: float | None = None
    ref_expression_weight: float = 0.5
    ref_student_df: float = 4.0
    min_ref_residual_scale: float = 0.25
    regional_ref_offset_sd: float = 0.5
    regional_ref_offset_prior: float = 0.05

    def __post_init__(self):
        if (
            self.min_cell_fraction is not None
            and not 0.0 < self.min_cell_fraction < 1.0
        ):
            raise ValueError("min_cell_fraction must lie in (0, 1) or be None")
        if self.baseline_ploidy is not None and self.baseline_ploidy not in (2.0, 3.0):
            raise ValueError("baseline_ploidy must be 2.0, 3.0, or None")
        if self.switch_penalty is not None and self.switch_penalty <= 0:
            raise ValueError("switch_penalty must be positive or None")
        if not 0.0 < self.centromere_penalty_scale <= 1.0:
            raise ValueError("centromere_penalty_scale must lie in (0, 1]")
        if self.allele_concentration <= 0:
            raise ValueError("allele_concentration must be positive")
        if not 0.0 <= self.ase_outlier_probability < 1.0:
            raise ValueError("ase_outlier_probability must lie in [0, 1)")
        if not 0.0 < self.loh_snp_rate_ratio < 1.0:
            raise ValueError("loh_snp_rate_ratio must lie in (0, 1)")
        if self.min_snp_depth < 1:
            raise ValueError("min_snp_depth must be >= 1")
        if self.min_callable_site_depth < 1:
            raise ValueError("min_callable_site_depth must be >= 1")
        if self.max_callable_sites_per_gene < 1:
            raise ValueError("max_callable_sites_per_gene must be >= 1")
        if self.gene_flank_bp < 0:
            raise ValueError("gene_flank_bp must be >= 0")
        if self.nb_dispersion is not None and self.nb_dispersion <= 0:
            raise ValueError("nb_dispersion must be positive or None")
        if not 0.0 < self.ref_expression_weight <= 1.0:
            raise ValueError("ref_expression_weight must lie in (0, 1]")
        if self.ref_student_df <= 1.0:
            raise ValueError("ref_student_df must be > 1")
        if self.min_ref_residual_scale <= 0.0:
            raise ValueError("min_ref_residual_scale must be positive")
        if self.regional_ref_offset_sd <= 0.0:
            raise ValueError("regional_ref_offset_sd must be positive")
        if not 0.0 < self.regional_ref_offset_prior < 1.0:
            raise ValueError("regional_ref_offset_prior must lie in (0, 1)")


@dataclass(frozen=True)
class ClonalProfileResult:
    """Clonal HMM segmentation and baseline-ploidy evidence."""

    segments: pd.DataFrame
    ploidy: float
    ploidy_log_evidence: dict[float, float]
    kind: str
    metadata: dict

    def table(self) -> pd.DataFrame:
        return self.segments.copy(deep=True)

    def events(self, *, include_sex: bool = False) -> pd.DataFrame:
        df = self.segments
        if df.empty:
            return df.copy(deep=True)
        mask = ~df["is_baseline"]
        if not include_sex:
            mask &= ~df["chromosome"].isin(["chrX", "X"])
        return df[mask].reset_index(drop=True).copy(deep=True)

    def plot(self):
        """Plot genome-wide clonal HMM segments (dosage and dual het-site track)."""
        from ..plotting.clonal_plotting import plot_clonal_profile

        return plot_clonal_profile(self)


def _extract_prepared(source):
    from ..calling.shared_boundary_result import SharedBoundaryResult
    from ..prep.evidence import PreparedEvidence

    calls = getattr(source, "calls", None)
    if isinstance(calls, SharedBoundaryResult):
        return calls._require_prepared("infer_clonal_profile")
    if isinstance(source, SharedBoundaryResult):
        return source._require_prepared("infer_clonal_profile")
    if isinstance(source, PreparedEvidence):
        return source
    raise TypeError(
        "infer_clonal_profile requires PreparedEvidence, SharedBoundaryResult, "
        "or CloneGroupingResult"
    )


def _is_explicit_self_reference_source(source) -> bool:
    """True when ``source`` explicitly requested ``reference_mode='self'``."""
    meta = getattr(source, "metadata", None)
    if not isinstance(meta, dict):
        return False
    resolved = meta.get("resolved")
    ref_mode_used = (
        resolved.get("reference_mode_used") if isinstance(resolved, dict) else None
    ) or meta.get("reference_mode_used")
    if ref_mode_used == "self":
        return True
    opts = meta.get("options")
    if isinstance(opts, dict) and opts.get("reference_mode") == "self":
        return True
    ref_res = meta.get("reference_resolution")
    if isinstance(ref_res, dict) and ref_res.get("reference_mode_used") == "self":
        return True
    return False


def _resolve_external_reference_map(source, reference) -> dict[str, float] | None:
    """Resolve an external (non-self) reference profile map, or None for ref-free."""
    from ..calling.shared_boundary_result import SharedBoundaryResult
    from ..io.bundle import CellBundle
    from ..prep.evidence import (
        PreparedEvidence,
        is_self_referenced_prepared,
        project_reference_fractions,
    )
    from ..prep.reference import FittedReference

    if isinstance(reference, str) and reference.lower() in ("none", "off", "free"):
        return None

    prep = _extract_prepared(source)
    counts = prep.counts if hasattr(prep, "counts") else prep

    def _project(raw: Mapping[str, float]) -> dict[str, float] | None:
        projected = project_reference_fractions(
            raw, counts.bundle.gene_ids, counts.provenance
        )
        return projected or None

    if reference is not None:
        if isinstance(reference, Mapping):
            raw = {str(k): float(v) for k, v in reference.items()}
            return _project(raw) if raw else None
        if isinstance(reference, FittedReference):
            raw = {str(k): float(v) for k, v in reference.profile.items()}
            return _project(raw) if raw else None
        if isinstance(reference, CellBundle):
            raw = {
                str(g): float(v)
                for g, v in zip(reference.gene_ids, reference.reference_fractions)
            }
            return _project(raw) if raw else None
        if isinstance(
            reference, (PreparedEvidence, SharedBoundaryResult)
        ) or isinstance(getattr(reference, "calls", None), SharedBoundaryResult):
            ref_prep = _extract_prepared(reference)
            if is_self_referenced_prepared(ref_prep):
                raise ValueError(
                    "reference must be an external reference, not a cohort self-reference"
                )
            ref_counts = ref_prep.counts if hasattr(ref_prep, "counts") else ref_prep
            # Prefer the original uncollapsed per-gene external profile when preserved
            # so any target paralog grouping receives exact per-gene fractions.
            ref_prov_obj = getattr(ref_counts, "reference_provenance", None)
            if ref_prov_obj is not None and ref_prov_obj.profile:
                raw = {
                    str(k): float(v)
                    for k, v in ref_prov_obj.profile.items()
                    if float(v) > 0
                }
                if raw:
                    return _project(raw)
            ref_fit = getattr(ref_counts, "reference_fit", None)
            if ref_fit is not None and isinstance(
                getattr(ref_fit, "profile", None), Mapping
            ):
                raw = {
                    str(k): float(v) for k, v in ref_fit.profile.items() if float(v) > 0
                }
                if raw:
                    return _project(raw)

            # Otherwise project from the reference bundle's fractions, rejecting any
            # pre-collapsed reference cluster that would need to be split for the target.
            ref_par = getattr(ref_counts, "paralog_provenance", None)
            ref_clusters = ref_par.clusters if ref_par is not None else {}
            if ref_clusters:
                target_par = getattr(counts, "paralog_provenance", None)
                target_clusters = target_par.clusters if target_par is not None else {}
                target_sets = [
                    (
                        tg,
                        {canonical_gene(m) for m in target_clusters.get(tg, (tg,))},
                    )
                    for tg in counts.bundle.gene_ids
                ]
                for ref_rep, ref_members in ref_clusters.items():
                    if len(ref_members) < 2:
                        continue
                    ref_set = {canonical_gene(m) for m in ref_members}
                    hits = [(tg, t_set) for tg, t_set in target_sets if t_set & ref_set]
                    if hits and (len(hits) != 1 or not ref_set.issubset(hits[0][1])):
                        raise ValueError(
                            f"External prepared reference collapses paralog cluster "
                            f"{ref_rep!r} ({len(ref_members)} genes) incompatibly with "
                            f"the target and has no uncollapsed per-gene profile; pass "
                            f"the original reference profile or a compatibly grouped "
                            f"reference."
                        )
            b = ref_prep.bundle
            raw = {
                str(g): float(v)
                for g, v in zip(b.gene_ids, b.reference_fractions)
                if float(v) > 0
            }
            return _project(raw) if raw else None
        raise TypeError(
            "reference must be None, 'none', a Mapping[str, float], FittedReference, "
            "CellBundle, or PreparedEvidence/stage result"
        )

    # Auto-detect from source: respect an explicit grouping/stage choice of
    # reference_mode="self" by suppressing any preserved external panel;
    # otherwise prefer active external reference or recover original_external_reference
    # preserved prior to automatic self-reference fallback.
    if _is_explicit_self_reference_source(source):
        return None
    if not is_self_referenced_prepared(prep):
        b = prep.bundle
        if float(b.reference_fractions.sum()) > 0:
            raw = {
                str(g): float(v)
                for g, v in zip(b.gene_ids, b.reference_fractions)
                if float(v) > 0
            }
            return _project(raw) if raw else None

    orig_ref = getattr(prep, "original_external_reference", None)
    if orig_ref is not None and orig_ref.profile:
        raw = {str(k): float(v) for k, v in orig_ref.profile.items() if float(v) > 0}
        if raw:
            return _project(raw)
    return None


@dataclass(frozen=True)
class _ShrunkReferenceFit:
    use_shrunk_ref: bool
    has_ref: np.ndarray
    u_pred: np.ndarray
    beta1: float
    sig_res: float
    sig_res_eff: float
    info_gain: float
    ref_mode: str


@dataclass(frozen=True)
class _PhasedGeneAlleles:
    has_het: np.ndarray
    rep_h1: np.ndarray
    rep_h2: np.ndarray
    rep_cm: np.ndarray
    rep_snp_idx: np.ndarray
    has_rep: np.ndarray
    physical_transitions: np.ndarray | None


@dataclass(frozen=True)
class _CallableLohTrack:
    measured_alleles: object
    snp_mask_spans: dict
    n_ma_sites_masked: int
    n_callable_sites: np.ndarray
    n_callable_het: np.ndarray
    has_callable_het: np.ndarray
    ll_callable_het: np.ndarray
    ll_callable_loh: np.ndarray
    q_site_het: float
    q_site_loh: float
    gene_ma_rows: list[np.ndarray] | None
    loh_density_mode: str


@dataclass(frozen=True)
class _ClonalTrackContext:
    prep: object
    bundle: object
    dual: bool
    expr: object
    n_cells: int
    min_cell_fraction: float
    act_idx: np.ndarray
    a_chrom: np.ndarray
    a_pos: np.ndarray
    a_span_start: np.ndarray
    a_span_end: np.ndarray
    a_auto: np.ndarray
    r_hat: float
    a_lam: np.ndarray
    a_u: np.ndarray
    u_min: float
    mu0: float
    sig0: float
    t0: float
    ltn_active_bounds: tuple[str, ...]
    med_lam_auto: float
    shrunk_ref: _ShrunkReferenceFit
    alleles: _PhasedGeneAlleles
    loh: _CallableLohTrack


def _fit_shrunk_external_reference(
    bundle,
    act_idx: np.ndarray,
    a_auto: np.ndarray,
    a_u: np.ndarray,
    ref_map: dict[str, float] | None,
    options: ClonalHMMOptions,
) -> _ShrunkReferenceFit:
    """Fit Empirical-Bayes Student-t shrinkage against an optional external reference."""
    n_act = len(act_idx)
    has_ref = np.zeros(n_act, dtype=bool)
    u_pred = np.zeros(n_act, dtype=np.float64)
    if ref_map is None:
        return _ShrunkReferenceFit(
            use_shrunk_ref=False,
            has_ref=has_ref,
            u_pred=u_pred,
            beta1=0.0,
            sig_res=float("nan"),
            sig_res_eff=float("nan"),
            info_gain=1.0,
            ref_mode="reference_free",
        )

    r_ext_all = np.array(
        [ref_map.get(bundle.gene_ids[i], 0.0) for i in act_idx], dtype=np.float64
    )
    has_ref = r_ext_all > 0
    fit_r = a_auto & has_ref
    if fit_r.sum() >= 25:
        x_fit = np.log(r_ext_all[fit_r])
        y_fit = a_u[fit_r]
        b0_t, b1_t, s_t = _fit_shrunk_ref_student_t(
            x_fit, y_fit, df=float(options.ref_student_df)
        )
        mad_free = float(1.4826 * np.median(np.abs(y_fit - np.median(y_fit))))
        res_shrunk = y_fit - (b0_t + b1_t * x_fit)
        mad_shrunk = float(1.4826 * np.median(np.abs(res_shrunk)))
        if b1_t > 0.05 and mad_shrunk < 0.98 * max(mad_free, 1e-6):
            u_pred[has_ref] = b0_t + b1_t * np.log(r_ext_all[has_ref])
            return _ShrunkReferenceFit(
                use_shrunk_ref=True,
                has_ref=has_ref,
                u_pred=u_pred,
                beta1=b1_t,
                sig_res=s_t,
                sig_res_eff=max(s_t, float(options.min_ref_residual_scale)),
                info_gain=(mad_free / max(mad_shrunk, 1e-6)) ** 2,
                ref_mode="shrunk_external",
            )
    return _ShrunkReferenceFit(
        use_shrunk_ref=False,
        has_ref=has_ref,
        u_pred=u_pred,
        beta1=0.0,
        sig_res=float("nan"),
        sig_res_eff=float("nan"),
        info_gain=1.0,
        ref_mode="reference_free",
    )


def _map_phased_snps_to_active_genes(
    bundle,
    a_chrom: np.ndarray,
    a_span_start: np.ndarray,
    a_span_end: np.ndarray,
    dual: bool,
    options: ClonalHMMOptions,
    *,
    genome: str = DEFAULT_GENOME,
) -> _PhasedGeneAlleles:
    """Map retained phased SNPs to exact nearest active genes within ``gene_flank_bp``."""
    n_act = len(a_chrom)
    has_het = np.zeros(n_act, dtype=np.float64)
    rep_h1 = np.zeros(n_act, dtype=np.float64)
    rep_h2 = np.zeros(n_act, dtype=np.float64)
    rep_cm = np.zeros(n_act, dtype=np.float64)
    rep_snp_idx = np.full(n_act, -1, dtype=np.int64)
    has_rep = np.zeros(n_act, dtype=bool)
    physical_transitions = (
        bundle.loci.physical_transitions if (dual and len(bundle.loci)) else None
    )
    if not (dual and len(bundle.loci)):
        return _PhasedGeneAlleles(
            has_het=has_het,
            rep_h1=rep_h1,
            rep_h2=rep_h2,
            rep_cm=rep_cm,
            rep_snp_idx=rep_snp_idx,
            has_rep=has_rep,
            physical_transitions=physical_transitions,
        )

    flank = int(options.gene_flank_bp)
    s_chrom = np.array(
        [
            normalize_chromosome(str(c))
            for c in np.asarray(bundle.grid.chrom)[bundle.loci.marker]
        ]
    )
    s_pos = np.asarray(bundle.loci.position, dtype=np.int64)
    s_cm = np.asarray(bundle.loci.genetic_cm, dtype=np.float64)
    s_eligible = (
        mask_sex_nonpar_het(bundle.het, bundle.grid.chrom, bundle.loci, genome=genome)
        > 0.0
    )
    h1_t = np.asarray(bundle.h1.sum(axis=1), dtype=np.float64).ravel()
    h2_t = np.asarray(bundle.h2.sum(axis=1), dtype=np.float64).ravel()
    at_t = h1_t + h2_t

    for ch in dict.fromkeys(a_chrom):
        gi = np.flatnonzero(a_chrom == ch)
        si = np.flatnonzero((s_chrom == ch) & s_eligible)
        if not len(si):
            continue
        mapped = _map_positions_to_genes(
            s_pos[si], a_span_start[gi], a_span_end[gi], flank
        )
        best_depth: dict[int, float] = {}
        for j in range(len(si)):
            m_local = int(mapped[j])
            if m_local < 0:
                continue
            g_local = int(gi[m_local])
            snp_i = int(si[j])
            d = float(at_t[snp_i])
            if d > 0.0:
                has_het[g_local] = 1.0
            if d >= options.min_snp_depth and d > best_depth.get(g_local, 0.0):
                best_depth[g_local] = d
                rep_h1[g_local] = h1_t[snp_i]
                rep_h2[g_local] = h2_t[snp_i]
                rep_cm[g_local] = s_cm[snp_i]
                rep_snp_idx[g_local] = snp_i
                has_rep[g_local] = True

    return _PhasedGeneAlleles(
        has_het=has_het,
        rep_h1=rep_h1,
        rep_h2=rep_h2,
        rep_cm=rep_cm,
        rep_snp_idx=rep_snp_idx,
        has_rep=has_rep,
        physical_transitions=physical_transitions,
    )


def _build_callable_loh_track(
    prep,
    a_chrom: np.ndarray,
    a_span_start: np.ndarray,
    a_span_end: np.ndarray,
    a_auto: np.ndarray,
    dual: bool,
    options: ClonalHMMOptions,
) -> _CallableLohTrack:
    """Build per-gene callable homozygosity/heterozygosity log-likelihood tracks."""
    from ..prep.paralogs import paralog_snp_mask_spans, positions_in_paralog_mask

    n_act = len(a_chrom)
    measured_alleles = getattr(prep, "measured_alleles", None) if dual else None
    snp_mask_spans = (
        paralog_snp_mask_spans(
            prep,
            require_persisted_when_masked=(
                measured_alleles is not None and len(measured_alleles.records) > 0
            ),
        )
        if dual
        else {}
    )
    n_ma_sites_masked = 0
    n_callable_sites = np.zeros(n_act, dtype=np.int64)
    n_callable_het = np.zeros(n_act, dtype=np.int64)
    has_callable_het = np.zeros(n_act, dtype=np.float64)
    ll_callable_het = np.zeros(n_act, dtype=np.float64)
    ll_callable_loh = np.zeros(n_act, dtype=np.float64)
    q_site_het = float("nan")
    q_site_loh = float("nan")
    gene_ma_rows: list[np.ndarray] | None = None

    def _finish(mode: str) -> _CallableLohTrack:
        return _CallableLohTrack(
            measured_alleles=measured_alleles,
            snp_mask_spans=snp_mask_spans,
            n_ma_sites_masked=n_ma_sites_masked,
            n_callable_sites=n_callable_sites,
            n_callable_het=n_callable_het,
            has_callable_het=has_callable_het,
            ll_callable_het=ll_callable_het,
            ll_callable_loh=ll_callable_loh,
            q_site_het=q_site_het,
            q_site_loh=q_site_loh,
            gene_ma_rows=gene_ma_rows,
            loh_density_mode=mode,
        )

    if not dual:
        return _finish("unavailable_counts")
    if measured_alleles is None or len(measured_alleles.records) == 0:
        return _finish("unavailable_no_measured_alleles")

    ma_ref_t = np.asarray(measured_alleles.ref.sum(axis=1), dtype=np.int64).ravel()
    ma_alt_t = np.asarray(measured_alleles.alt.sum(axis=1), dtype=np.int64).ravel()
    ma_dp_t = ma_ref_t + ma_alt_t
    keep_ma = np.flatnonzero(ma_dp_t >= int(options.min_callable_site_depth))
    recs = measured_alleles.records
    if len(keep_ma) > 0:
        prep_genome = getattr(prep, "genome", DEFAULT_GENOME)
        sex_masked = np.array(
            [
                is_chrx_nonpar_position(
                    str(recs[i][0]), int(recs[i][1]), genome=prep_genome
                )
                for i in keep_ma
            ],
            dtype=bool,
        )
        if np.any(sex_masked):
            keep_ma = keep_ma[~sex_masked]
    if len(keep_ma) > 0 and snp_mask_spans:
        cand_chrom = [str(recs[i][0]) for i in keep_ma]
        cand_pos = np.array([int(recs[i][1]) for i in keep_ma], dtype=np.int64)
        is_masked = positions_in_paralog_mask(cand_chrom, cand_pos, snp_mask_spans)
        n_ma_sites_masked = int(is_masked.sum())
        if n_ma_sites_masked > 0:
            keep_ma = keep_ma[~is_masked]
    if len(keep_ma) == 0:
        return _finish("unavailable_no_callable_sites")

    c_chrom = np.array([normalize_chromosome(str(recs[i][0])) for i in keep_ma])
    c_pos = np.array([int(recs[i][1]) for i in keep_ma], dtype=np.int64)
    c_minor = np.minimum(ma_ref_t[keep_ma], ma_alt_t[keep_ma])
    c_is_het = (c_minor >= 2) & (c_minor >= 0.05 * ma_dp_t[keep_ma])
    flank = int(options.gene_flank_bp)

    gene_ma_lists: list[list[int]] = [[] for _ in range(n_act)]
    for ch in dict.fromkeys(a_chrom):
        gi = np.flatnonzero(a_chrom == ch)
        ci = np.flatnonzero(c_chrom == ch)
        if not len(ci):
            continue
        mapped = _map_positions_to_genes(
            c_pos[ci], a_span_start[gi], a_span_end[gi], flank
        )
        for j in range(len(ci)):
            m_local = int(mapped[j])
            if m_local < 0:
                continue
            g_local = int(gi[m_local])
            n_callable_sites[g_local] += 1
            if c_is_het[ci[j]]:
                n_callable_het[g_local] += 1
            gene_ma_lists[g_local].append(int(keep_ma[ci[j]]))

    if int(n_callable_sites.sum()) == 0:
        return _finish("unavailable_no_callable_sites")

    gene_ma_rows = [np.asarray(lst, dtype=np.int64) for lst in gene_ma_lists]
    has_callable_het = (n_callable_het > 0).astype(np.float64)
    c_eff = np.minimum(
        n_callable_sites, int(options.max_callable_sites_per_gene)
    ).astype(np.float64)
    callable_auto = a_auto & (n_callable_sites > 0)
    ch_rates = {}
    for ch in dict.fromkeys(a_chrom[callable_auto]):
        m_ch = callable_auto & (a_chrom == ch)
        ch_rates[ch] = float(
            n_callable_het[m_ch].sum() / max(int(n_callable_sites[m_ch].sum()), 1)
        )
    if ch_rates:
        med_rate = float(np.median(list(ch_rates.values())))
        fit_c = callable_auto & np.array(
            [ch_rates.get(c, 0.0) >= 0.7 * med_rate for c in a_chrom]
        )
        if int(fit_c.sum()) < 15:
            fit_c = callable_auto
    else:
        fit_c = callable_auto
    q_site_het = _fit_callable_site_het_rate(c_eff[fit_c], has_callable_het[fit_c])
    q_site_loh = float(np.clip(options.loh_snp_rate_ratio * q_site_het, 0.003, 0.08))
    ll_callable_het = _callable_loh_loglik(c_eff, has_callable_het, q_site_het)
    ll_callable_loh = _callable_loh_loglik(c_eff, has_callable_het, q_site_loh)
    return _finish("measured_alleles")


def _prepare_clonal_context(
    prep,
    ref_map: dict[str, float] | None,
    options: ClonalHMMOptions,
) -> _ClonalTrackContext | None:
    """Assemble NB-detection, shrunk-reference, phased-SNP, and callable-LOH tracks."""
    bundle = prep.bundle
    dual = prep.kind == "dual"
    expr = bundle.expression.tocsr()
    n_cells = int(expr.shape[1])
    if n_cells == 0:
        raise ValueError("bundle has no cells")

    mean_x = np.asarray(expr.mean(axis=1), dtype=np.float64).ravel()
    frac = np.asarray((expr > 0).sum(axis=1), dtype=np.float64).ravel() / n_cells

    g_chrom = np.array(
        [
            normalize_chromosome(str(c))
            for c in np.asarray(bundle.grid.chrom)[bundle.gene_markers]
        ]
    )
    g_start = np.asarray(bundle.grid.start, dtype=np.int64)[bundle.gene_markers]
    g_span_start = (
        np.asarray(bundle.gene_starts, dtype=np.int64)
        if bundle.gene_starts is not None
        else g_start
    )
    g_span_end = (
        np.asarray(bundle.gene_ends, dtype=np.int64)
        if bundle.gene_ends is not None
        else np.asarray(bundle.grid.end, dtype=np.int64)[bundle.gene_markers]
    )

    valid_chrom = ~np.isin(g_chrom, ["chrM", "MT", "chrMT", "chrY", "Y"])
    libs = getattr(bundle, "libraries", None)
    med_lib = float(np.median(libs)) if (libs is not None and len(libs) > 0) else None
    min_cell_frac = _resolve_min_cell_fraction(
        n_cells, med_lib, options.min_cell_fraction
    )
    act_idx = np.flatnonzero(valid_chrom & (frac >= min_cell_frac))
    if len(act_idx) < 20:
        return None

    a_chrom = g_chrom[act_idx]
    a_pos = g_start[act_idx]
    a_span_start = g_span_start[act_idx]
    a_span_end = g_span_end[act_idx]
    a_auto = ~np.isin(a_chrom, ["chrX", "X"])
    if not a_auto.any():
        a_auto = np.ones(len(act_idx), dtype=bool)

    if options.nb_dispersion is not None:
        r_hat = float(options.nb_dispersion)
    else:
        fit_nb = (
            valid_chrom
            & (~np.isin(g_chrom, ["chrX", "X"]))
            & (frac >= min_cell_frac)
            & (frac <= 0.98)
        )
        r_hat = _fit_nb_dispersion(mean_x[fit_nb], frac[fit_nb])

    lam_nb, u_all = _nb_invert_detection(frac, r_hat, n_cells)
    u_min = float(np.log(r_hat * ((1.0 - min_cell_frac) ** (-1.0 / r_hat) - 1.0)))
    a_lam = lam_nb[act_idx]
    a_u = u_all[act_idx]
    # Call via clonal_hmm module global so tests monkeypatching _fit_left_truncated_normal_detailed apply.
    mu0, sig0, t0, ltn_active_bounds = _fit_left_truncated_normal_detailed(
        a_u[a_auto], u_min
    )
    med_lam_auto = float(np.median(a_lam[a_auto]))

    shrunk_ref = _fit_shrunk_external_reference(
        bundle, act_idx, a_auto, a_u, ref_map, options
    )
    alleles = _map_phased_snps_to_active_genes(
        bundle,
        a_chrom,
        a_span_start,
        a_span_end,
        dual,
        options,
        genome=getattr(prep, "genome", DEFAULT_GENOME),
    )
    loh = _build_callable_loh_track(
        prep, a_chrom, a_span_start, a_span_end, a_auto, dual, options
    )
    return _ClonalTrackContext(
        prep=prep,
        bundle=bundle,
        dual=dual,
        expr=expr,
        n_cells=n_cells,
        min_cell_fraction=min_cell_frac,
        act_idx=act_idx,
        a_chrom=a_chrom,
        a_pos=a_pos,
        a_span_start=a_span_start,
        a_span_end=a_span_end,
        a_auto=a_auto,
        r_hat=r_hat,
        a_lam=a_lam,
        a_u=a_u,
        u_min=u_min,
        mu0=mu0,
        sig0=sig0,
        t0=t0,
        ltn_active_bounds=ltn_active_bounds,
        med_lam_auto=med_lam_auto,
        shrunk_ref=shrunk_ref,
        alleles=alleles,
        loh=loh,
    )


def _build_clonal_emissions(
    ctx: _ClonalTrackContext,
    states: tuple,
    base_ploidy: float,
    options: ClonalHMMOptions,
    *,
    force_ref_free: bool = False,
    mu_override: float | None = None,
    sig_override: float | None = None,
):
    n_act = len(ctx.act_idx)
    k_states = len(states)
    folds = np.array([s[1] / base_ploidy for s in states], dtype=np.float64)
    log_folds = np.log(folds)
    thetas = np.array([s[2] for s in states], dtype=np.float64)
    is_loh = np.array([s[3] for s in states], dtype=bool)
    log_init = np.log(np.array([s[4] for s in states], dtype=np.float64))
    log_init -= float(logsumexp(log_init))

    em_expr = np.zeros((n_act, k_states), dtype=np.float64)
    em_allele = np.zeros((n_act, k_states, 2), dtype=np.float64)
    w_ref = float(options.ref_expression_weight)
    df_t = float(options.ref_student_df)
    shrunk_active = ctx.shrunk_ref.use_shrunk_ref and not force_ref_free
    mu_use = ctx.mu0 if mu_override is None else float(mu_override)
    sig_use = ctx.sig0 if sig_override is None else float(sig_override)
    has_ref = ctx.shrunk_ref.has_ref
    u_pred = ctx.shrunk_ref.u_pred
    sig_res_eff = ctx.shrunk_ref.sig_res_eff

    for k in range(k_states):
        lf = float(log_folds[k])
        if shrunk_active:
            ll_e = np.empty(n_act, dtype=np.float64)
            ll_e[has_ref] = w_ref * _student_t_ll(
                ctx.a_u[has_ref] - (u_pred[has_ref] + lf), sig_res_eff, df=df_t
            )
            if np.any(~has_ref):
                ll_e[~has_ref] = _trunc_norm_ll(
                    ctx.a_u[~has_ref], mu_use, sig_use, ctx.u_min, lf
                )
            em_expr[:, k] = ll_e
        else:
            em_expr[:, k] = _trunc_norm_ll(ctx.a_u, mu_use, sig_use, ctx.u_min, lf)

    if ctx.dual:
        if ctx.loh.loh_density_mode == "measured_alleles":
            for k in range(k_states):
                em_allele[:, k, :] += (
                    ctx.loh.ll_callable_loh if is_loh[k] else ctx.loh.ll_callable_het
                )[:, None]

        idx_r = np.flatnonzero(ctx.alleles.has_rep)
        if len(idx_r):
            k_r = ctx.alleles.rep_h1[idx_r]
            n_r = ctx.alleles.rep_h1[idx_r] + ctx.alleles.rep_h2[idx_r]
            ll_ase = _bb_ase_logpmf(k_r, n_r)
            p_ase = float(options.ase_outlier_probability)
            conc = float(options.allele_concentration)
            lin = float(np.log1p(-p_ase)) if p_ase > 0 else 0.0
            lout = float(np.log(p_ase)) if p_ase > 0 else -np.inf
            for k in range(k_states):
                l0, l1 = _bb_phased_pair_ll(
                    k_r,
                    n_r - k_r,
                    n_r,
                    float(thetas[k]),
                    conc,
                    p_ase,
                    lin,
                    lout,
                    ll_ase,
                )
                em_allele[idx_r, k, 0] += l0
                em_allele[idx_r, k, 1] += l1

    em = em_expr[:, :, None] + em_allele
    return em, em_allele, folds, log_folds, log_init


def _score_regional_ref_offset(
    ctx: _ClonalTrackContext,
    sl: np.ndarray,
    k: int,
    base_k: int,
    em_allele: np.ndarray,
    log_folds: np.ndarray,
    chrom: str,
    mu_eff: float,
    sig_eff: float,
    delta_grid: np.ndarray,
    log_w_delta: np.ndarray,
    log_prior_cna_vs_ref: float,
    options: ClonalHMMOptions,
) -> tuple[float, float]:
    """Compare CNA hypothesis against a shared regional reference-offset null."""
    w_ref = float(options.ref_expression_weight)
    df_t = float(options.ref_student_df)
    sig_res_eff = ctx.shrunk_ref.sig_res_eff
    sl_r = sl[ctx.shrunk_ref.has_ref[sl]]
    ll_au_cna = float(
        np.sum(
            _trunc_norm_ll(ctx.a_u[sl], mu_eff, sig_eff, ctx.u_min, float(log_folds[k]))
        )
    )
    ll_au_base = float(
        np.sum(_trunc_norm_ll(ctx.a_u[sl], mu_eff, sig_eff, ctx.u_min, 0.0))
    )
    res_seg = ctx.a_u[sl_r] - ctx.shrunk_ref.u_pred[sl_r]
    ll_res_cna = float(
        w_ref
        * np.sum(_student_t_ll(res_seg - float(log_folds[k]), sig_res_eff, df=df_t))
    )
    ll_res_grid = np.array(
        [
            w_ref
            * float(np.sum(_student_t_ll(res_seg - float(d), sig_res_eff, df=df_t)))
            for d in delta_grid
        ],
        dtype=np.float64,
    )
    ll_res_offset = float(logsumexp(log_w_delta + ll_res_grid))
    if ctx.dual:
        ctx_genome = getattr(ctx.prep, "genome", DEFAULT_GENOME)
        ll_al_cna = _phase_integrated_seg_ll(
            em_allele[sl, k, :],
            ctx.a_pos[sl],
            ctx.alleles.rep_cm[sl],
            ctx.alleles.has_rep[sl],
            chrom=chrom,
            snp_idx_seg=ctx.alleles.rep_snp_idx[sl],
            physical_transitions=ctx.alleles.physical_transitions,
            genome=ctx_genome,
        )
        ll_al_base = _phase_integrated_seg_ll(
            em_allele[sl, base_k, :],
            ctx.a_pos[sl],
            ctx.alleles.rep_cm[sl],
            ctx.alleles.has_rep[sl],
            chrom=chrom,
            snp_idx_seg=ctx.alleles.rep_snp_idx[sl],
            physical_transitions=ctx.alleles.physical_transitions,
            genome=ctx_genome,
        )
    else:
        ll_al_cna = 0.0
        ll_al_base = 0.0

    log_bf_ref = (ll_au_cna + ll_res_cna + ll_al_cna) - (
        ll_au_base + ll_res_offset + ll_al_base
    )
    p_cna_vs_ref = float(expit(log_bf_ref + log_prior_cna_vs_ref))
    return log_bf_ref, p_cna_vs_ref


def _fit_relaxed_ltn(
    ctx: _ClonalTrackContext,
) -> tuple[float, float, float] | None:
    """Refit the left-truncated Normal baseline with active MLE bounds relaxed."""
    if not ctx.ltn_active_bounds:
        return None
    t_lo_r = (
        _LTN_T_BOUNDS[0] - _LTN_RELAX_T
        if "t_lower" in ctx.ltn_active_bounds
        else _LTN_T_BOUNDS[0]
    )
    t_hi_r = (
        _LTN_T_BOUNDS[1] + _LTN_RELAX_T
        if "t_upper" in ctx.ltn_active_bounds
        else _LTN_T_BOUNDS[1]
    )
    s_lo_r = (
        _LTN_SIG_BOUNDS[0] / _LTN_RELAX_SIG_FACTOR
        if "sigma_lower" in ctx.ltn_active_bounds
        else _LTN_SIG_BOUNDS[0]
    )
    s_hi_r = (
        _LTN_SIG_BOUNDS[1] * _LTN_RELAX_SIG_FACTOR
        if "sigma_upper" in ctx.ltn_active_bounds
        else _LTN_SIG_BOUNDS[1]
    )
    mu_rel, sig_rel, t_rel, _ = _fit_left_truncated_normal_detailed(
        ctx.a_u[ctx.a_auto],
        ctx.u_min,
        t_bounds=(t_lo_r, t_hi_r),
        sig_bounds=(s_lo_r, s_hi_r),
    )
    return float(mu_rel), float(sig_rel), float(t_rel)


def _should_downgrade_bound_sensitive_interval(
    rel_states: np.ndarray,
    rel_post: np.ndarray,
    orig_k: int,
    base_k: int,
) -> tuple[bool, float]:
    """Decide whether a counts-only ref-free altered segment downgrades under bound relaxation.

    Returns ``(should_downgrade, mean_relaxed_neutral_post)``. Downgrades when the
    relaxed fit decodes every assessed gene in the interval as ``base_k`` (neutral)
    or gives strictly greater mean per-gene posterior support to ``base_k`` than to
    ``orig_k`` (exact ties retain the flagged original call symmetrically).
    """
    valid_st = rel_states[rel_states >= 0]
    p_neutral = rel_post[:, base_k]
    p_orig = rel_post[:, orig_k]
    valid_p = np.isfinite(p_neutral) & np.isfinite(p_orig)
    mean_neutral = (
        float(np.mean(p_neutral[valid_p])) if np.any(valid_p) else float("nan")
    )
    if len(valid_st) == 0 or not np.any(valid_st != orig_k):
        return False, mean_neutral
    mean_orig = float(np.mean(p_orig[valid_p])) if np.any(valid_p) else float("nan")
    all_neutral = bool(np.all(valid_st == base_k))
    neutral_beats_orig = bool(np.any(valid_p) and mean_neutral > mean_orig)
    return (all_neutral or neutral_beats_orig), mean_neutral


def _decode_reference_free_comparison_states(
    ctx: _ClonalTrackContext,
    states: tuple,
    base_ploidy: float,
    sw_pen: float,
    options: ClonalHMMOptions,
    *,
    mu_override: float | None = None,
    sig_override: float | None = None,
    relaxed_ltn: tuple[float, float, float] | None = None,
) -> tuple[tuple, np.ndarray]:
    """Decode the reference-free comparison path using the reference-free state ladder."""
    rf_states = (
        states
        if ctx.dual
        else (_STATES_COUNTS_3N if abs(base_ploidy - 3.0) < 1e-6 else _STATES_COUNTS)
    )
    n_act = len(ctx.act_idx)
    rf_gene_states = np.empty(n_act, dtype=np.int32)
    em_rf, _, _, _, log_init_rf = _build_clonal_emissions(
        ctx,
        rf_states,
        base_ploidy,
        options,
        force_ref_free=True,
        mu_override=mu_override,
        sig_override=sig_override,
    )
    ctx_genome = getattr(ctx.prep, "genome", DEFAULT_GENOME)
    for ch in dict.fromkeys(ctx.a_chrom):
        gi = np.flatnonzero(ctx.a_chrom == ch)
        if not len(gi):
            continue
        _, st_rf, _, _ = _forward_backward_viterbi(
            em_rf[gi],
            ctx.a_pos[gi],
            ctx.alleles.rep_cm[gi],
            ctx.alleles.has_rep[gi],
            log_init_rf,
            chrom=str(ch),
            switch_penalty=sw_pen,
            centromere_penalty_scale=float(options.centromere_penalty_scale),
            snp_idx_c=ctx.alleles.rep_snp_idx[gi],
            physical_transitions=ctx.alleles.physical_transitions,
            genome=ctx_genome,
        )
        rf_gene_states[gi] = st_rf

    if (
        not ctx.dual
        and relaxed_ltn is not None
        and mu_override is None
        and sig_override is None
    ):
        mu_rel, sig_rel, _ = relaxed_ltn
        rf_base_k = [str(s[0]) for s in rf_states].index("neutral")
        em_rel, _, _, _, _ = _build_clonal_emissions(
            ctx,
            rf_states,
            base_ploidy,
            options,
            force_ref_free=True,
            mu_override=mu_rel,
            sig_override=sig_rel,
        )
        for ch in dict.fromkeys(ctx.a_chrom):
            gi = np.flatnonzero(ctx.a_chrom == ch)
            if not len(gi):
                continue
            _, st_rel, _, post_rel = _forward_backward_viterbi(
                em_rel[gi],
                ctx.a_pos[gi],
                ctx.alleles.rep_cm[gi],
                ctx.alleles.has_rep[gi],
                log_init_rf,
                chrom=str(ch),
                switch_penalty=sw_pen,
                centromere_penalty_scale=float(options.centromere_penalty_scale),
                snp_idx_c=ctx.alleles.rep_snp_idx[gi],
                physical_transitions=ctx.alleles.physical_transitions,
                genome=ctx_genome,
            )
            st_cur = rf_gene_states[gi]
            runs = np.r_[0, np.flatnonzero(np.diff(st_cur)) + 1, len(gi)]
            for r0, r1 in zip(runs[:-1], runs[1:]):
                orig_k = int(st_cur[r0])
                if orig_k != rf_base_k:
                    should_drop, _ = _should_downgrade_bound_sensitive_interval(
                        st_rel[r0:r1], post_rel[r0:r1], orig_k, rf_base_k
                    )
                    if should_drop:
                        rf_gene_states[gi[r0:r1]] = rf_base_k

    return rf_states, rf_gene_states


def _solve_clonal_ploidy(
    ctx: _ClonalTrackContext,
    states: tuple,
    base_ploidy: float,
    sw_pen: float,
    delta_grid: np.ndarray,
    log_w_delta: np.ndarray,
    log_prior_cna_vs_ref: float,
    options: ClonalHMMOptions,
    *,
    mu_override: float | None = None,
    sig_override: float | None = None,
    relaxed_ltn: tuple[float, float, float] | None = None,
):
    """Run genome-wide HMM decoding and post-process segments for one baseline ploidy."""
    base_label = (
        ("1+1" if abs(base_ploidy - 2.0) < 1e-6 else "2+1") if ctx.dual else "neutral"
    )
    base_k = [s[0] for s in states].index(base_label)
    em, em_allele, folds, log_folds, log_init = _build_clonal_emissions(
        ctx,
        states,
        base_ploidy,
        options,
        force_ref_free=False,
        mu_override=mu_override,
        sig_override=sig_override,
    )

    n_act = len(ctx.act_idx)
    rf_states = states
    rf_gene_states = np.empty(n_act, dtype=np.int32)
    if ctx.shrunk_ref.use_shrunk_ref:
        rf_states, rf_gene_states = _decode_reference_free_comparison_states(
            ctx,
            states,
            base_ploidy,
            sw_pen,
            options,
            mu_override=mu_override,
            sig_override=sig_override,
            relaxed_ltn=relaxed_ltn,
        )

    mu_eff = ctx.mu0 if mu_override is None else float(mu_override)
    sig_eff = ctx.sig0 if sig_override is None else float(sig_override)
    total_auto_ll = 0.0
    seg_rows: list[dict] = []
    seg_slices: list[np.ndarray] = []
    seg_phase_paths: list[np.ndarray] = []
    gene_post = np.full((n_act, len(states)), np.nan, dtype=np.float64)

    ctx_genome = getattr(ctx.prep, "genome", DEFAULT_GENOME)
    for ch in dict.fromkeys(ctx.a_chrom):
        gi = np.flatnonzero(ctx.a_chrom == ch)
        if not len(gi):
            continue
        log_ev, st_path, ph_path, post_st = _forward_backward_viterbi(
            em[gi],
            ctx.a_pos[gi],
            ctx.alleles.rep_cm[gi],
            ctx.alleles.has_rep[gi],
            log_init,
            chrom=str(ch),
            switch_penalty=sw_pen,
            centromere_penalty_scale=float(options.centromere_penalty_scale),
            snp_idx_c=ctx.alleles.rep_snp_idx[gi],
            physical_transitions=ctx.alleles.physical_transitions,
            genome=ctx_genome,
        )
        gene_post[gi] = post_st
        if ch not in ("chrX", "X"):
            total_auto_ll += log_ev

        runs = np.r_[0, np.flatnonzero(np.diff(st_path)) + 1, len(gi)]
        n_runs = len(runs) - 1
        # Single shared half-open breakpoint between adjacent clonal states
        # so overlapping/nested gene spans never assign one base to two states,
        # while intergenic/centromere gaps remain untouched.
        inner_bps = [
            (int(ctx.a_pos[gi[runs[m + 1] - 1]]) + int(ctx.a_pos[gi[runs[m + 1]]])) // 2
            for m in range(n_runs - 1)
        ]
        for run_i, (r0, r1) in enumerate(zip(runs[:-1], runs[1:])):
            k = int(st_path[r0])
            sl = gi[r0:r1]
            st_label = states[k][0]
            raw_s = max(0, int(np.min(ctx.a_span_start[sl])) - 1)
            raw_e = int(np.max(ctx.a_span_end[sl]))
            s_bp = max(raw_s, inner_bps[run_i - 1]) if run_i > 0 else raw_s
            e_bp = min(raw_e, inner_bps[run_i]) if run_i < n_runs - 1 else raw_e
            if e_bp < s_bp:
                e_bp = s_bp
            obs_dos_rf = float(np.median(ctx.a_lam[sl]) / max(ctx.med_lam_auto, 1e-12))
            if ctx.shrunk_ref.use_shrunk_ref and ctx.shrunk_ref.has_ref[sl].any():
                sl_r = sl[ctx.shrunk_ref.has_ref[sl]]
                obs_dos = float(
                    np.exp(np.median(ctx.a_u[sl_r] - ctx.shrunk_ref.u_pred[sl_r]))
                )
            else:
                obs_dos = obs_dos_rf

            n_al = int(ctx.alleles.has_rep[sl].sum()) if ctx.dual else 0
            n_cs = int(ctx.loh.n_callable_sites[sl].sum()) if ctx.dual else 0
            n_cg = int((ctx.loh.n_callable_sites[sl] > 0).sum()) if ctx.dual else 0
            c_het_rate = (
                float(ctx.loh.n_callable_het[sl].sum() / n_cs)
                if n_cs > 0
                else float("nan")
            )
            if not ctx.dual:
                al_status = "unavailable"
            elif n_al >= 3 or (
                ctx.loh.loh_density_mode == "measured_alleles" and n_cg >= 5
            ):
                al_status = "resolved"
            else:
                al_status = "unresolved"

            raw_post = float(np.mean(post_st[r0:r1, k]))
            cav = _segment_caveat(
                str(ch),
                s_bp,
                e_bp,
                counts_only_ref_free=(
                    not ctx.dual and not ctx.shrunk_ref.use_shrunk_ref
                ),
                counts_only_3n=(not ctx.dual and abs(base_ploidy - 3.0) < 1e-6),
                genome=ctx_genome,
            )
            log_bf_ref = float("nan")
            rf_state = st_label
            ref_dep = False
            final_k = k
            final_support = raw_post

            if ctx.shrunk_ref.use_shrunk_ref:
                vals, cnts = np.unique(rf_gene_states[sl], return_counts=True)
                rf_state = rf_states[int(vals[int(np.argmax(cnts))])][0]
                sl_r = sl[ctx.shrunk_ref.has_ref[sl]]
                if k != base_k and len(sl_r) >= 5:
                    log_bf_ref, p_cna_vs_ref = _score_regional_ref_offset(
                        ctx,
                        sl,
                        k,
                        base_k,
                        em_allele,
                        log_folds,
                        str(ch),
                        mu_eff,
                        sig_eff,
                        delta_grid,
                        log_w_delta,
                        log_prior_cna_vs_ref,
                        options,
                    )
                    if p_cna_vs_ref < 0.5:
                        final_k = base_k
                        final_support = float(1.0 - p_cna_vs_ref)
                        ref_dep = True
                        note_ref = (
                            "regional reference offset favoured over CNA "
                            f"(raw panel state {st_label})"
                        )
                        cav = f"{cav}; {note_ref}" if cav else note_ref
                    else:
                        final_support = float(raw_post * p_cna_vs_ref)
                        ref_dep = rf_state != st_label
                else:
                    ref_dep = (k != base_k) and (rf_state != st_label)

            final_label = states[final_k][0]
            seg_rows.append(
                dict(
                    chromosome=str(ch),
                    start=s_bp,
                    end=e_bp,
                    mb=(e_bp - s_bp) / 1e6,
                    n_active_genes=int(len(sl)),
                    state=final_label,
                    copy_number=float(states[final_k][1]),
                    expected_fold=float(folds[final_k]),
                    obs_dosage=obs_dos,
                    obs_dosage_ref_free=obs_dos_rf,
                    ref_free_state=rf_state,
                    log_bf_cna_vs_ref_offset=log_bf_ref,
                    ref_dependent_call=bool(ref_dep),
                    het_gene_fraction=(
                        float(ctx.alleles.has_het[sl].mean())
                        if ctx.dual
                        else float("nan")
                    ),
                    n_allele_genes=n_al,
                    n_callable_sites=n_cs,
                    n_callable_genes=n_cg,
                    callable_het_rate=c_het_rate,
                    allelic_status=al_status,
                    posterior_support=final_support,
                    is_baseline=(final_label == base_label),
                    caveat=cav,
                )
            )
            seg_slices.append(sl)
            seg_phase_paths.append(ph_path[r0:r1])

    return total_auto_ll, seg_rows, seg_slices, seg_phase_paths, gene_post


def _evaluate_bound_sensitivity(
    ctx: _ClonalTrackContext,
    best_states: tuple,
    best_ploidy: float,
    best_rows: list[dict],
    best_slices: list[np.ndarray],
    sw_pen: float,
    delta_grid: np.ndarray,
    log_w_delta: np.ndarray,
    log_prior_cna_vs_ref: float,
    options: ClonalHMMOptions,
    *,
    relaxed_ltn: tuple[float, float, float] | None = None,
) -> tuple[float | None, float | None, float | None, int, int]:
    """Flag bound-sensitive segments and downgrade bound-sensitive counts-only ref-free calls."""
    for rec in best_rows:
        rec["bound_sensitive"] = False
        rec["relaxed_bound_state"] = None

    if not ctx.ltn_active_bounds or not best_rows:
        return None, None, None, 0, 0

    if relaxed_ltn is None:
        relaxed_ltn = _fit_relaxed_ltn(ctx)
    if relaxed_ltn is None:
        return None, None, None, 0, 0
    mu_rel, sig_rel, t_rel = relaxed_ltn
    _, rel_rows, rel_slices, _, rel_gene_post = _solve_clonal_ploidy(
        ctx,
        best_states,
        best_ploidy,
        sw_pen,
        delta_grid,
        log_w_delta,
        log_prior_cna_vs_ref,
        options,
        mu_override=mu_rel,
        sig_override=sig_rel,
    )
    state_to_idx = {str(s[0]): idx for idx, s in enumerate(best_states)}
    rel_gene_states = np.full(len(ctx.act_idx), -1, dtype=np.int32)
    for rel_rec, rel_sl in zip(rel_rows, rel_slices):
        if len(rel_sl) > 0:
            rel_gene_states[rel_sl] = state_to_idx[str(rel_rec["state"])]

    downgrade_counts_rf = (not ctx.dual) and (not ctx.shrunk_ref.use_shrunk_ref)
    base_k = (
        next(
            (idx for idx, s in enumerate(best_states) if str(s[0]) == "neutral"),
            None,
        )
        if downgrade_counts_rf
        else None
    )
    base_label = str(best_states[base_k][0]) if base_k is not None else None
    n_downgraded = 0

    for rec, sl in zip(best_rows, best_slices):
        if len(sl) == 0:
            continue
        valid_rel = rel_gene_states[sl]
        valid_rel = valid_rel[valid_rel >= 0]
        if len(valid_rel) == 0:
            continue

        orig_k = state_to_idx[str(rec["state"])]
        rel_k = int(np.bincount(valid_rel, minlength=len(best_states)).argmax())
        rel_label = str(best_states[rel_k][0])
        rec["relaxed_bound_state"] = rel_label
        any_changed = bool(np.any(valid_rel != orig_k))
        rec["bound_sensitive"] = any_changed

        if downgrade_counts_rf and base_k is not None and not bool(rec["is_baseline"]):
            should_drop, mean_neutral = _should_downgrade_bound_sensitive_interval(
                rel_gene_states[sl], rel_gene_post[sl], orig_k, base_k
            )
            if should_drop:
                raw_st = str(rec["state"])
                new_post = (
                    mean_neutral
                    if np.isfinite(mean_neutral)
                    else float(np.clip(1.0 - float(rec["posterior_support"]), 0.0, 1.0))
                )
                note_bs = (
                    f"downgraded to {base_label}: LTN bound-sensitive counts-only "
                    f"reference-free call (raw state {raw_st})"
                )
                rec["state"] = base_label
                rec["copy_number"] = float(best_states[base_k][1])
                rec["expected_fold"] = 1.0
                rec["ref_free_state"] = base_label
                rec["posterior_support"] = new_post
                rec["is_baseline"] = True
                rec["caveat"] = (
                    f"{rec['caveat']}; {note_bs}" if rec["caveat"] else note_bs
                )
                n_downgraded += 1

    return (
        mu_rel,
        sig_rel,
        t_rel,
        int(sum(1 for r in best_rows if r["bound_sensitive"])),
        n_downgraded,
    )


def _build_clonal_offset_prior(
    ctx, options: ClonalHMMOptions
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Compute baseline switch penalty and regional reference-offset quadrature grid."""
    sw_pen = (
        float(options.switch_penalty)
        if options.switch_penalty is not None
        else (20.0 if ctx.dual else 7.0)
    )
    delta_grid = np.linspace(-2.0, 2.0, 41, dtype=np.float64)
    reg_sd = float(options.regional_ref_offset_sd)
    log_w_delta = -0.5 * (delta_grid / reg_sd) ** 2
    log_w_delta -= float(logsumexp(log_w_delta))
    log_prior_cna_vs_ref = float(
        np.log(
            (1.0 - options.regional_ref_offset_prior)
            / options.regional_ref_offset_prior
        )
    )
    return sw_pen, delta_grid, log_w_delta, log_prior_cna_vs_ref


def _select_clonal_ploidy(
    ctx,
    sw_pen: float,
    delta_grid: np.ndarray,
    log_w_delta: np.ndarray,
    log_prior_cna_vs_ref: float,
    options: ClonalHMMOptions,
    *,
    relaxed_ltn: tuple[float, float, float] | None = None,
):
    """Solve candidate ploidy ladder(s) and pick the highest-evidence clonal segmentation."""
    if ctx.dual:
        candidates = (
            [
                (
                    float(options.baseline_ploidy),
                    _STATES_2N if options.baseline_ploidy == 2.0 else _STATES_3N,
                )
            ]
            if options.baseline_ploidy is not None
            else [(2.0, _STATES_2N), (3.0, _STATES_3N)]
        )
        ev_map: dict[float, float] = {}
        sol_map = {}
        for pl, st_set in candidates:
            ll_p, rows_p, sl_p, ph_p, _ = _solve_clonal_ploidy(
                ctx,
                st_set,
                pl,
                sw_pen,
                delta_grid,
                log_w_delta,
                log_prior_cna_vs_ref,
                options,
                relaxed_ltn=relaxed_ltn,
            )
            ev_map[pl] = ll_p
            sol_map[pl] = (st_set, rows_p, sl_p, ph_p)
        best_ploidy = max(ev_map, key=lambda p: ev_map[p])
        best_states, best_rows, best_slices, best_phases = sol_map[best_ploidy]
        return best_ploidy, ev_map, best_states, best_rows, best_slices, best_phases

    best_ploidy = (
        3.0
        if options.baseline_ploidy is not None
        and np.isclose(float(options.baseline_ploidy), 3.0)
        else 2.0
    )
    if ctx.shrunk_ref.use_shrunk_ref:
        best_states = (
            _STATES_COUNTS_3N_SHRUNK if best_ploidy == 3.0 else _STATES_COUNTS_SHRUNK
        )
    else:
        best_states = _STATES_COUNTS_3N if best_ploidy == 3.0 else _STATES_COUNTS
    ll_c, best_rows, best_slices, best_phases, _ = _solve_clonal_ploidy(
        ctx,
        best_states,
        best_ploidy,
        sw_pen,
        delta_grid,
        log_w_delta,
        log_prior_cna_vs_ref,
        options,
        relaxed_ltn=relaxed_ltn,
    )
    return (
        best_ploidy,
        {best_ploidy: ll_c},
        best_states,
        best_rows,
        best_slices,
        best_phases,
    )


def _corroborate_clonal_segments(
    ctx,
    best_rows,
    best_slices,
    best_phases,
    best_states,
    best_ploidy: float,
    options: ClonalHMMOptions,
) -> None:
    """Attach cross-barcode corroboration and allelic LOH support onto clonal rows."""
    _corroborate_segments_across_entities(
        expr=ctx.expr,
        h1=ctx.bundle.h1,
        h2=ctx.bundle.h2,
        measured_alleles=ctx.loh.measured_alleles,
        entity_labels=np.asarray(ctx.bundle.barcode_labels),
        act_idx=ctx.act_idx,
        a_auto=ctx.a_auto,
        a_u=ctx.a_u,
        r_hat=ctx.r_hat,
        mu0=ctx.mu0,
        sig0=ctx.sig0,
        rep_snp_idx=ctx.alleles.rep_snp_idx,
        has_rep=ctx.alleles.has_rep,
        gene_ma_rows=ctx.loh.gene_ma_rows,
        loh_density_mode=ctx.loh.loh_density_mode,
        q_site_het=ctx.loh.q_site_het if np.isfinite(ctx.loh.q_site_het) else 0.25,
        q_site_loh=ctx.loh.q_site_loh if np.isfinite(ctx.loh.q_site_loh) else 0.03,
        use_shrunk_ref=ctx.shrunk_ref.use_shrunk_ref,
        u_pred=ctx.shrunk_ref.u_pred,
        has_ref=ctx.shrunk_ref.has_ref,
        sig_res_eff=ctx.shrunk_ref.sig_res_eff
        if np.isfinite(ctx.shrunk_ref.sig_res_eff)
        else float(options.min_ref_residual_scale),
        seg_records=best_rows,
        seg_slices=best_slices,
        seg_phase_paths=best_phases,
        states=best_states,
        base_ploidy=best_ploidy,
        dual=ctx.dual,
        options=options,
        min_cell_fraction=ctx.min_cell_fraction,
    )


def _build_clonal_profile_metadata(
    ctx,
    options: ClonalHMMOptions,
    *,
    sw_pen: float,
    best_ploidy: float,
    mu_rel: float,
    sig_rel: float,
    t_rel: float,
    n_bound_sensitive: int,
    n_bound_sensitive_downgraded: int = 0,
) -> dict:
    """Assemble clonal profile diagnostic metadata."""
    return dict(
        min_cell_fraction=float(ctx.min_cell_fraction),
        min_cell_fraction_source=(
            "auto" if options.min_cell_fraction is None else "user_specified"
        ),
        switch_penalty=sw_pen,
        centromere_penalty_scale=float(options.centromere_penalty_scale),
        nb_dispersion_r=ctx.r_hat,
        trunc_norm_mu=ctx.mu0,
        trunc_norm_sigma=ctx.sig0,
        trunc_norm_t=ctx.t0,
        trunc_norm_u_min=ctx.u_min,
        trunc_norm_active_bounds=list(ctx.ltn_active_bounds),
        trunc_norm_bound_active=bool(ctx.ltn_active_bounds),
        trunc_norm_relaxed_mu=mu_rel,
        trunc_norm_relaxed_sigma=sig_rel,
        trunc_norm_relaxed_t=t_rel,
        n_bound_sensitive_segments=n_bound_sensitive,
        n_bound_sensitive_downgraded=n_bound_sensitive_downgraded,
        reference_mode=ctx.shrunk_ref.ref_mode,
        reference_shrinkage_beta1=ctx.shrunk_ref.beta1,
        reference_residual_scale=ctx.shrunk_ref.sig_res,
        reference_residual_scale_effective=ctx.shrunk_ref.sig_res_eff,
        reference_info_gain=ctx.shrunk_ref.info_gain,
        loh_density_mode=ctx.loh.loh_density_mode,
        physical_phase_used=bool(
            ctx.dual and ctx.alleles.physical_transitions is not None
        ),
        paralog_snp_mask_applied=bool(ctx.loh.snp_mask_spans),
        measured_alleles_sites_masked=int(ctx.loh.n_ma_sites_masked),
        callable_site_het_rate=ctx.loh.q_site_het,
        callable_site_loh_rate=ctx.loh.q_site_loh,
        n_active_genes=int(len(ctx.act_idx)),
        ploidy_source=(
            "inferred_from_alleles"
            if (ctx.dual and options.baseline_ploidy is None)
            else (
                "user_specified"
                if options.baseline_ploidy is not None
                else "default_2n"
            )
        ),
        note=(
            "Exploratory counts-only 3N clonal HMM (3-state 2/3/4 ladder around user-assumed 3N baseline); "
            "absolute ploidy and CN-LOH are unverified without allele evidence."
            if (not ctx.dual and np.isclose(best_ploidy, 3.0))
            else "Exploratory clonal HMM; whole-genome doubling (2N vs 4N) is unidentifiable without an external reference."
        ),
    )


def infer_clonal_profile(
    source,
    *,
    reference=None,
    options: ClonalHMMOptions | None = None,
) -> ClonalProfileResult:
    """Infer large clonal CNA segments via NB-inverted detection + optional shrunk reference.

    Accepts ``PreparedEvidence``, ``SharedBoundaryResult``, or
    ``CloneGroupingResult``. When an external reference is attached (including
    one preserved prior to a Stage-1/Stage-2 self-reference fallback) or passed
    via ``reference=``, it is empirically shrunk into the NB-inverted detection
    rate with a robust ``Student-t`` regression and checked against a shared
    regional reference-offset null hypothesis. Pass ``reference="none"`` to
    force pure reference-free inference.
    """
    if options is None:
        options = ClonalHMMOptions()
    if not isinstance(options, ClonalHMMOptions):
        raise TypeError("options must be a ClonalHMMOptions instance")

    prep = _extract_prepared(source)
    ref_map = _resolve_external_reference_map(source, reference)
    ctx = _prepare_clonal_context(prep, ref_map, options)
    if ctx is None:
        return ClonalProfileResult(
            segments=pd.DataFrame(),
            ploidy=float(options.baseline_ploidy or 2.0),
            ploidy_log_evidence={},
            kind=prep.kind,
            metadata={"status": "insufficient_active_genes"},
        )

    sw_pen, delta_grid, log_w_delta, log_prior_cna_vs_ref = _build_clonal_offset_prior(
        ctx, options
    )
    relaxed_ltn = _fit_relaxed_ltn(ctx)
    best_ploidy, ev_map, best_states, best_rows, best_slices, best_phases = (
        _select_clonal_ploidy(
            ctx,
            sw_pen,
            delta_grid,
            log_w_delta,
            log_prior_cna_vs_ref,
            options,
            relaxed_ltn=relaxed_ltn,
        )
    )
    mu_rel, sig_rel, t_rel, n_bound_sensitive, n_bound_sensitive_downgraded = (
        _evaluate_bound_sensitivity(
            ctx,
            best_states,
            best_ploidy,
            best_rows,
            best_slices,
            sw_pen,
            delta_grid,
            log_w_delta,
            log_prior_cna_vs_ref,
            options,
            relaxed_ltn=relaxed_ltn,
        )
    )
    _corroborate_clonal_segments(
        ctx, best_rows, best_slices, best_phases, best_states, best_ploidy, options
    )
    return ClonalProfileResult(
        segments=pd.DataFrame(best_rows).reset_index(drop=True),
        ploidy=float(best_ploidy),
        ploidy_log_evidence=ev_map,
        kind="dual" if ctx.dual else "counts",
        metadata=_build_clonal_profile_metadata(
            ctx,
            options,
            sw_pen=sw_pen,
            best_ploidy=best_ploidy,
            mu_rel=mu_rel,
            sig_rel=sig_rel,
            t_rel=t_rel,
            n_bound_sensitive=n_bound_sensitive,
            n_bound_sensitive_downgraded=n_bound_sensitive_downgraded,
        ),
    )
