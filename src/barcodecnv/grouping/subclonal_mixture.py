"""Layer 2: Clone-tree and subclonal-mixture grouping on joint-cut segments.

Consumes Layer-1 nuisance-marginalised segment log-likelihoods from
``segment_evidence.py`` and fits either an unrooted reversible Felsenstein-1981
variational-Bayes clone tree (with hierarchical clade placement) or an optional
flat clonal-vs-subclonal state-sharing mixture.
"""

import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from types import MappingProxyType

import numpy as np
import pandas as pd

from ..calling.model import Parameters
from ..calling.shared_boundary_result import SharedBoundaryResult
from ..core.genome import (
    ALLELE_FLANK_BP,
    MITOCHONDRIAL_CHROMOSOMES,
    normalize_chromosome,
)
from ..core.numerics.quadrature_rules import normalize_offset_log_weights
from ..core.options import require_finite_real, require_int
from .adaptive_tree import fit_adaptive_tree, replay_reference_tree
from .clone_tree import (
    fit_f81_clone_tree,
    tree_clade_placement,
)
from .flat_mixture import (
    _fit_partition,
    _predictive_abstention,
)
from .grouping_result import (
    CloneGroupingResult,
    CountsCloneGroupingResult,
    DualCloneGroupingResult,
)
from .partition_fit import PartitionFit, TreeFit
from .segment_evidence import (
    AssembledEvidence,
    EvidenceChannels,
    _assemble_ll_grid,
    _build_evidence_channels,
    _resolve_gene_islands,
    _resolve_grouping_calls,
    pack_stage2_segment_evidence,
)
from .shared_phase import score_fixed_tree
from .tree_contraction import (
    _annotate_tree_edge_allele_support,
    _compute_cohort_diagnostics,
    _placement_metadata,
    _serialize_tree_edges,
)

LOG = logging.getLogger("barcodecnv")


@dataclass(frozen=True)
class SegmentNuisanceOptions:
    """Layer-1 segment evidence nuisance marginalization and reference fallback settings.

    Attributes:
      ase_outlier_probability: Per-locus-unit probability of CN-independent
          gene-level allelic imbalance (integrated over Beta(0.5, 0.5)).
          Empirical useful range: 0.03–0.10 (default 0.05). Setting 0 disables
          gene-level ASE protection and allows single-gene allelic spikes.
      gene_island_pad_bp: Flanking window (bp) attaching nearby UTR/intronic
          SNPs to their nearest gene island without merging distinct genes
          (default 25_000).
      adaptive_rna_drift: Learn a mixture of broader Student-t scales from other chromosomes.
      rna_drift_sd: Per-barcode, per-segment non-CNA log-expression drift scale.
          Empirical useful range: 0.05–0.08 (default 0.060). Smaller values risk
          splitting on clonal transcriptional drift; >= 0.12 suppresses real
          single-copy shifts at triploid/tetraploid baselines.
      rna_drift_df: Student-t degrees of freedom for per-barcode segment RNA
          drift (default 3.0). Heavy tails absorb focal transcriptional bursts
          (e.g. cell-cycle/histone clusters in small barcodes) without opening
          spurious clones. Set to ``None`` for thin-tailed Gaussian drift.
      rna_drift_bound: Half-width bound on truncated Student-t RNA drift
          ``|delta| <= bound`` in log-expression units (default 1.0).
      reference_bias_sd: Cohort-shared per-segment log reference-bias SD.
          Empirical useful range: 0.15–0.22 (default 0.20).
      reference_bias_bound: Half-width bound on the truncated-Gaussian
          cohort reference-bias prior ``|mu_ref| <= bound`` (default 2.0,
          matching Stage 1 ``offset_bounds=(-2.0, 2.0)`` and integrated on
          segment-specific grids for spline-based scoring). Prevents extreme
          tails from sliding diploid segments to higher-ploidy states (e.g.
          2+2 vs 3+2) in large haplotype catalogues while allowing focal
          amplicons to shift in self-reference mode.
          Set to ``None`` for unbounded Gauss-Hermite quadrature.
      mismatch_alpha_threshold / mismatch_alpha_ratio: Thresholds triggering
          ``reference_mode="auto"`` fallback when external dispersion ``alpha``
          exceeds both ``mismatch_alpha_threshold`` (default 0.25) and
          ``mismatch_alpha_ratio`` times the self-reference dispersion
          (default 5.0).
      self_reference_min_alpha: Minimum dispersion floor used with cohort
          self-reference (default 0.05) to guard against in-sample shrinkage.
      reference_nodes / drift_nodes / ase_nodes: Quadrature node counts for
          reference-bias, RNA-drift, and gene-level ASE integration.
          For bounded spline grids with multiple offsets, reference_nodes
          controls flat initialization and sets a minimum for tree sweeps
          (31 nodes) and structural comparisons and placement (51 nodes).
    """

    ase_outlier_probability: float = 0.05
    gene_island_pad_bp: int = ALLELE_FLANK_BP
    rna_drift_sd: float = 0.060
    rna_drift_df: float | None = 3.0
    rna_drift_bound: float = 1.0
    reference_bias_sd: float = 0.20
    reference_bias_bound: float | None = 2.0
    mismatch_alpha_threshold: float = 0.25
    mismatch_alpha_ratio: float = 5.0
    self_reference_min_alpha: float = 0.05
    reference_nodes: int = 11
    drift_nodes: int = 81
    ase_nodes: int = 9
    adaptive_rna_drift: bool = True

    def __post_init__(self):
        for name in (
            "ase_outlier_probability",
            "rna_drift_sd",
            "rna_drift_bound",
            "reference_bias_sd",
            "mismatch_alpha_threshold",
            "mismatch_alpha_ratio",
            "self_reference_min_alpha",
        ):
            require_finite_real(name, getattr(self, name))
        if not 0 <= self.ase_outlier_probability < 1:
            raise ValueError("ase_outlier_probability must be in [0, 1)")
        if not isinstance(self.adaptive_rna_drift, bool):
            raise ValueError("adaptive_rna_drift must be boolean")
        if self.rna_drift_sd < 0 or self.reference_bias_sd < 0:
            raise ValueError("rna_drift_sd and reference_bias_sd must be nonnegative")
        if self.rna_drift_df is not None:
            require_finite_real("rna_drift_df", self.rna_drift_df)
            if self.rna_drift_df <= 0:
                raise ValueError("rna_drift_df must be positive or None")
        if self.rna_drift_bound <= 0:
            raise ValueError("rna_drift_bound must be positive")
        if self.reference_bias_bound is not None:
            require_finite_real("reference_bias_bound", self.reference_bias_bound)
            if self.reference_bias_bound <= 0:
                raise ValueError("reference_bias_bound must be positive or None")
        if self.mismatch_alpha_threshold <= 0:
            raise ValueError("mismatch_alpha_threshold must be positive")
        if self.mismatch_alpha_ratio <= 1:
            raise ValueError("mismatch_alpha_ratio must be greater than 1")
        if self.self_reference_min_alpha < 0:
            raise ValueError("self_reference_min_alpha must be nonnegative")
        require_int("gene_island_pad_bp", self.gene_island_pad_bp, 0)
        require_int("reference_nodes", self.reference_nodes, 1)
        require_int("drift_nodes", self.drift_nodes, 1)
        require_int("ase_nodes", self.ase_nodes, 1)


@dataclass(frozen=True)
class GroupingPriorOptions:
    """Layer-2 clone partition, tree edge, and state-sharing prior parameters.

    Attributes:
      edge_prior_alpha / edge_prior_beta: Beta(alpha, beta) prior on each F81
          tree edge's per-segment state-reset probability (defaults 0.50, 50.0).
      subclonal_probability: Prior probability that a segment varies across
          clones in the flat state-sharing model (also used to warm-start tree
          search). Empirical useful range: 0.005–0.03 (default 0.01).
      concentration: CRP concentration parameter for opening additional clones.
          Empirical useful range: 0.1–0.5 (default 0.2). Higher values increase
          sensitivity to smaller subgroups at the cost of null specificity.
      size_prior_weight: Weight on log-Gamma(n_c) clone-size occupancy term.
      two_state_weight / three_state_weight: Mixture weights on exact 2-state
          and 3-state clone state sharing; remaining mass uses an unrestricted
          cohort-root fallback so 4+ genotypes in one segment remain supported.
      root_divergence: Divergence probability in the unrestricted root fallback.
    """

    edge_prior_alpha: float = 0.50
    edge_prior_beta: float = 50.0
    subclonal_probability: float = 0.01
    concentration: float = 0.2
    size_prior_weight: float = 1.0
    two_state_weight: float = 0.75
    three_state_weight: float = 0.20
    root_divergence: float = 0.10

    def __post_init__(self):
        for name in (
            "edge_prior_alpha",
            "edge_prior_beta",
            "subclonal_probability",
            "concentration",
            "size_prior_weight",
            "two_state_weight",
            "three_state_weight",
            "root_divergence",
        ):
            require_finite_real(name, getattr(self, name))
        if self.edge_prior_alpha <= 0 or self.edge_prior_beta <= 0:
            raise ValueError("edge_prior_alpha and edge_prior_beta must be positive")
        if not 0 < self.subclonal_probability < 1:
            raise ValueError("subclonal_probability must be in (0, 1)")
        if self.concentration <= 0 or self.size_prior_weight < 0:
            raise ValueError(
                "concentration must be positive and size_prior_weight >= 0"
            )
        if (
            self.two_state_weight < 0
            or self.three_state_weight < 0
            or self.two_state_weight + self.three_state_weight > 1.0 + 1e-12
            or (
                self.two_state_weight == 0
                and self.three_state_weight == 0
                and self.root_divergence <= 0
            )
        ):
            raise ValueError("invalid subclonal state-sharing weights")
        if not 0 < self.root_divergence <= 1:
            raise ValueError("root_divergence must be in (0, 1]")


@dataclass(frozen=True)
class SubclonalMixtureOptions:
    """Configuration for subclonal mixture and clone-tree grouping.

    Attributes:
      structure: Clone-relationship model: ``"tree"`` (default) fits an
          unrooted reversible Felsenstein-1981 (F81) variational-Bayes clone
          tree with hierarchical clade placement; ``"flat"`` fits the
          exchangeable clonal-vs-subclonal state-sharing mixture.
      reference_mode: Expression reference policy for grouping: ``"auto"``
          (default) uses the supplied external reference when healthy and
          automatically falls back to a barcode-balanced cohort self-reference
          when severe external-reference mismatch is detected; ``"external"``
          always keeps the supplied reference; ``"self"`` always uses the
          cohort self-reference for grouping.
      placement_odds: Minimum leave-one-out predictive odds ratio (prior-free)
          required to assign a barcode to a leaf clone (or strict tree clade)
          instead of abstaining. Empirical useful range: 5.0–20.0 (default 10.0).
      clonal_anchor: Anchor self-reference fractions to corroborated clonal HMM
          segments before Stage-2 grouping.
      baseline_ploidy_grid: Optional candidate global baseline ploidies (e.g.
          ``(3.0,)`` for a known triploid cohort, or ``(2.0, 3.0)``) scored in
          self-referenced mode. Defaults to ``None`` (fixed 2.0) because
          unpenalized likelihood on dense higher-ploidy catalogues (4N)
          structurally refines lower-ploidy grids and can over-split noisy
          diploid cohorts.
      center_barcodes: Remove each barcode's median nuclear segment log-ratio.
      exclude_chromosomes: Non-nuclear chromosomes omitted from grouping.
      restarts / seed / threads: Optimizer restart count, RNG seed, and Numba thread count.
      nuisance: Layer-1 ``SegmentNuisanceOptions`` (ASE outlier, RNA drift,
          reference bias, mismatch thresholds, and quadrature node counts).
      shared_phase: Integrate homolog orientation across clones on dual trees
          with symmetric prepared phase. Explicit phase inputs take precedence.
      regulatory_probability: Per-unit probability of regulatory
          imbalance given no ASE outlier, for shared-phase dual trees. Defaults to 0.05
          when eligible. Zero disables it.
      prior: Layer-2 ``GroupingPriorOptions`` (tree/partition and state-sharing priors).
    """

    structure: str = "tree"
    reference_mode: str = "auto"
    placement_odds: float = 10.0
    clonal_anchor: bool = True
    baseline_ploidy_grid: tuple[float, ...] | None = None
    center_barcodes: bool = True
    exclude_chromosomes: tuple[str, ...] = MITOCHONDRIAL_CHROMOSOMES
    restarts: int = 4
    seed: int = 7311
    threads: int = 8
    nuisance: SegmentNuisanceOptions = SegmentNuisanceOptions()
    prior: GroupingPriorOptions = GroupingPriorOptions()
    shared_phase: bool = True
    regulatory_probability: float | None = None

    def uses_shared_phase(self, calls):
        """Explicit orientation potentials break global homolog-flip symmetry."""
        return (
            calls.kind == "dual"
            and self.structure == "tree"
            and self.shared_phase
            and calls.shared_phase is None
            and calls.phase_paths is None
        )

    def __post_init__(self):
        if self.regulatory_probability is not None:
            require_finite_real("regulatory_probability", self.regulatory_probability)
            if not 0 <= self.regulatory_probability < 1:
                raise ValueError("regulatory_probability must be in [0, 1)")
            if self.regulatory_probability and (
                not self.shared_phase or self.structure != "tree"
            ):
                raise ValueError("regulatory_probability requires a shared-phase tree")
        if not isinstance(self.shared_phase, bool):
            raise ValueError("shared_phase must be boolean")
        require_finite_real("placement_odds", self.placement_odds)
        if self.placement_odds <= 1:
            raise ValueError("placement_odds must be greater than 1")
        if self.structure not in ("tree", "flat"):
            raise ValueError("structure must be 'tree' or 'flat'")
        if self.reference_mode not in ("auto", "external", "self"):
            raise ValueError("reference_mode must be 'auto', 'external', or 'self'")
        if not isinstance(self.clonal_anchor, bool):
            raise ValueError("clonal_anchor must be boolean")
        if self.baseline_ploidy_grid is not None:
            grid = tuple(float(v) for v in self.baseline_ploidy_grid)
            if not grid or any(not np.isfinite(v) or v <= 0 for v in grid):
                raise ValueError(
                    "baseline_ploidy_grid must contain positive finite numbers or None"
                )
            object.__setattr__(self, "baseline_ploidy_grid", grid)
        if not isinstance(self.center_barcodes, bool):
            raise ValueError("center_barcodes must be boolean")
        require_int("restarts", self.restarts, 0)
        require_int("seed", self.seed, 0)
        require_int("threads", self.threads, 1)
        if not isinstance(self.nuisance, SegmentNuisanceOptions):
            raise TypeError("nuisance must be SegmentNuisanceOptions")
        if not isinstance(self.prior, GroupingPriorOptions):
            raise TypeError("prior must be GroupingPriorOptions")
        object.__setattr__(
            self,
            "exclude_chromosomes",
            tuple(str(c) for c in self.exclude_chromosomes),
        )


@dataclass(frozen=True)
class SubclonalMixtureResult:
    """Subclonal clone grouping, tree edges, segment diagnostics, and placements.

    placements has one row per barcode: fit_group is the MAP partition label,
    group is nullable Int64 (NA means clade-placed or abstained under
    placement_odds), credible_groups lists all clones within placement_odds of
    the best clone, clade records the tightest supported tree clade (equal to
    ``(group,)`` when leaf-assigned), log_margin is the leave-one-out
    prior-free log Bayes factor vs. the strongest runner-up, and
    clade_log_margin is the log Bayes factor vs. the strongest clone outside
    the clade. tree_edges records the unrooted F81 clone tree edges when
    ``options.structure == "tree"`` (``None`` for ``"flat"``). grouping is a
    standard CloneGroupingResult (group 0 denotes non-leaf placement)
    compatible with clone calling, borrowing and saving.
    """

    placements: pd.DataFrame
    segments: pd.DataFrame
    grouping: CloneGroupingResult
    objective: float
    n_groups: int
    options: SubclonalMixtureOptions
    tree_edges: pd.DataFrame | None = None


def _empty_subclonal_mixture_result(
    calls: SharedBoundaryResult,
    all_segs: pd.DataFrame,
    included_mask: np.ndarray,
    cls,
    options: SubclonalMixtureOptions,
    out,
) -> SubclonalMixtureResult:
    """Build empty SubclonalMixtureResult when zero barcodes or segments are eligible."""
    barcodes = calls.barcodes
    b_count = len(barcodes)
    groups = np.zeros(b_count, dtype=int)
    placements = pd.DataFrame(
        dict(
            barcode=list(barcodes),
            fit_group=pd.array([pd.NA] * b_count, dtype="Int64"),
            group=pd.array([pd.NA] * b_count, dtype="Int64"),
            credible_groups=[() for _ in range(b_count)],
            clade=[() for _ in range(b_count)],
            log_margin=np.full(b_count, np.nan),
            clade_log_margin=np.full(b_count, np.nan),
            status=["abstained"] * b_count,
            is_singleton=[False] * b_count,
        )
    )
    seg_df = all_segs[["segment_id", "chromosome", "start", "end"]].copy()
    seg_df["included"] = included_mask
    seg_df["log_clonal"] = np.nan
    seg_df["log_subclonal"] = np.nan
    seg_df["log_bf_subclonal"] = np.nan
    seg_df["subclonal_probability"] = np.nan
    grouping = cls(
        calls=calls,
        groups=groups,
        method="subclonal_mixture",
        support=np.full(b_count, np.nan),
        metadata={
            "status": "no_eligible_segments" if b_count else "no_barcodes",
            "structure": options.structure,
            "options": asdict(options),
            "support_kind": "unavailable",
        },
    )
    if out is not None:
        grouping.save(out)
    return SubclonalMixtureResult(
        placements=placements,
        segments=seg_df,
        grouping=grouping,
        objective=float("nan"),
        n_groups=0,
        options=options,
        tree_edges=None,
    )


def _apply_stage2_clonal_anchoring(
    working_calls: SharedBoundaryResult,
    using_self_ref: bool,
    cand_ploidies: tuple[float, ...],
    ref_diag: dict,
    options: SubclonalMixtureOptions,
):
    """Optionally anchor self-reference fractions to corroborated clonal HMM segments."""
    ref_diag = dict(ref_diag)
    ref_diag["self_reference_clonal_debiased"] = False
    ref_diag["self_reference_clonal_anchors"] = []
    ref_diag["self_reference_clonal_mu_shift"] = 0.0
    stage2_clonal_profile = None
    if (
        options.clonal_anchor
        and using_self_ref
        and working_calls.kind == "dual"
        and len(cand_ploidies) == 1
        and cand_ploidies[0] in (2.0, 3.0)
    ):
        from ..calling.clonal_hmm import ClonalHMMOptions, infer_clonal_profile
        from .clonal_anchors import (
            apply_clonal_self_ref_anchors,
            extract_clonal_anchors,
        )

        anchor_ref = (
            "none"
            if (
                options.reference_mode == "self"
                or ref_diag.get("reference_mode_used") == "self"
            )
            else None
        )
        stage2_clonal_profile = infer_clonal_profile(
            working_calls,
            reference=anchor_ref,
            options=ClonalHMMOptions(baseline_ploidy=cand_ploidies[0]),
        )
        anchors = extract_clonal_anchors(stage2_clonal_profile)
        anchored_calls, mu_shift, changed = apply_clonal_self_ref_anchors(
            working_calls, anchors
        )
        if anchored_calls is not None:
            working_calls = anchored_calls
        if anchors and anchored_calls is not None:
            ref_diag["self_reference_clonal_debiased"] = True
            ref_diag["self_reference_clonal_anchors"] = [dict(a) for a in anchors]
            ref_diag["self_reference_clonal_mu_shift"] = float(mu_shift)
            if changed:
                LOG.info(
                    "Anchored self-reference to %d clonal HMM segment(s) before Stage-2 grouping",
                    len(anchors),
                )
    elif working_calls.metadata.get("self_reference_clonal_debiased"):
        from .clonal_anchors import apply_clonal_self_ref_anchors

        unanchored_calls, _, _ = apply_clonal_self_ref_anchors(working_calls, [])
        if unanchored_calls is not None:
            working_calls = unanchored_calls
    return working_calls, ref_diag, stage2_clonal_profile


@dataclass(frozen=True)
class _PloidyFit:
    evidence: AssembledEvidence
    fit: PartitionFit
    score: float


def _fit_for_ploidy(channels, ploidy, options):
    evidence = _assemble_ll_grid(channels, baseline_ploidy=ploidy)
    args = evidence.ll_grid, evidence.mu_log_w, evidence.state_prior, options
    fit = _fit_partition(*args)
    if options.structure == "tree":
        if channels.grid_for(ploidy).selective:
            evidence, fit = fit_adaptive_tree(evidence, options, fit.membership)
        else:
            fit = fit_f81_clone_tree(
                *args, init_z=fit.membership, chromosomes=channels.chromosomes
            )
    return _PloidyFit(evidence, fit, float(fit.score + float(evidence.shift.sum())))


def _fit_and_select_baseline_ploidy(
    channels: EvidenceChannels, cand_ploidies, model_ploidy, options
):
    """Keep the native baseline unless another improves the score by over two nats."""
    short_keys = [f"{p:g}" for p in cand_ploidies]
    use_repr = len(set(short_keys)) != len(short_keys)
    scores = {}
    best = native = None
    for ploidy in cand_ploidies:
        candidate = _fit_for_ploidy(channels, ploidy, options)
        scores[repr(float(ploidy)) if use_repr else f"{ploidy:g}"] = candidate.score
        if native is None and abs(ploidy - model_ploidy) < 1e-6:
            native = candidate
        if best is None or candidate.score > best.score:
            best = candidate
    if native is not None and best.score - native.score <= 2.0:
        best = native
    return best.evidence, best.fit, scores


def _build_subclonal_segments_df(
    all_segs: pd.DataFrame,
    included_mask: np.ndarray,
    included_indices: np.ndarray,
    fit: PartitionFit,
) -> pd.DataFrame:
    """Assemble per-segment clonal vs subclonal evidence table."""
    seg_df = all_segs[["segment_id", "chromosome", "start", "end"]].copy()
    seg_df["included"] = included_mask
    for col in (
        "log_clonal",
        "log_subclonal",
        "log_bf_subclonal",
        "subclonal_probability",
    ):
        seg_df[col] = np.nan
    seg_df.iloc[included_indices, seg_df.columns.get_loc("log_clonal")] = fit.log_clonal
    seg_df.iloc[included_indices, seg_df.columns.get_loc("log_subclonal")] = (
        fit.log_subclonal
    )
    seg_df.iloc[included_indices, seg_df.columns.get_loc("log_bf_subclonal")] = (
        fit.log_subclonal - fit.log_clonal
    )
    seg_df.iloc[included_indices, seg_df.columns.get_loc("subclonal_probability")] = (
        fit.subclonal_probability
    )
    return seg_df


def _resolve_candidate_ploidies(
    working_calls: SharedBoundaryResult,
    using_self_ref: bool,
    options: SubclonalMixtureOptions,
) -> tuple[float, tuple[float, ...]]:
    """Select eligible candidate baseline ploidies consistent with the model's depth ladder."""
    model_ploidy = float(working_calls.model.baseline_ploidy)
    max_fold = float(np.max(working_calls.model.depth_folds))
    if using_self_ref and options.baseline_ploidy_grid is not None:
        cand_ploidies = tuple(
            b0
            for b0 in options.baseline_ploidy_grid
            if abs(b0 - model_ploidy) < 1e-6 or max_fold >= b0 / model_ploidy - 1e-6
        )
        return model_ploidy, cand_ploidies or (model_ploidy,)
    return model_ploidy, (model_ploidy,)


def _build_subclonal_metadata(
    calls: SharedBoundaryResult,
    options: SubclonalMixtureOptions,
    ref_diag: dict,
    *,
    baseline_ploidy: float,
    cand_ploidies: tuple[float, ...],
    ploidy_scores: dict,
    islands,
    state_labels,
    state_prior: np.ndarray,
    bc_offset: np.ndarray,
    cohort_diag: dict,
    placements: pd.DataFrame,
    fit: PartitionFit,
    seg_df: pd.DataFrame,
    tree_edges: pd.DataFrame | None,
    tree_n_nodes: int,
) -> dict:
    """Assemble persisted metadata dictionary for a completed CloneGroupingResult."""
    metadata = {
        "status": "complete",
        "structure": options.structure,
        "options": asdict(options),
        **ref_diag,
        "baseline_ploidy": float(baseline_ploidy),
        "baseline_ploidy_grid_used": [float(b0) for b0 in cand_ploidies],
        "baseline_ploidy_scores": ploidy_scores,
        "locus_units": (
            "gene_islands"
            if (calls.kind == "dual" and islands is not None)
            else ("markers" if calls.kind == "dual" else "counts_only")
        ),
        "state_labels": list(state_labels),
        "state_prior": state_prior.tolist(),
        "barcode_nuclear_offsets": bc_offset.tolist(),
        "cohort_diagnostics": cohort_diag,
        **_placement_metadata(placements, fit, seg_df["subclonal_probability"]),
        "region_filter": "all",
        "support_kind": "unavailable",
    }
    if tree_edges is not None:
        metadata["tree_n_nodes"] = tree_n_nodes
        metadata["tree_edges"] = _serialize_tree_edges(tree_edges)
    return metadata


def group_subclonal_mixture(
    calls: SharedBoundaryResult,
    *,
    genes=None,
    options: SubclonalMixtureOptions | None = None,
    out=None,
) -> SubclonalMixtureResult:
    """Group joint-cut calls using robust segment evidence and a subclonal mixture.

    Parameters
    ----------
    calls:
        Shared-boundary calls (counts or dual) from ``api.fit_shared_boundaries``
        or ``api.load_result``.
    genes:
        Optional gene annotation (path accepted by ``read_gene_coordinates`` or
        a DataFrame with chromosome/start/end columns). In dual mode, supplies
        merged gene-island locus units for gene-level ASE marginalization. When
        omitted, falls back to any gene-span file recorded in prepared provenance,
        or per-marker locus units otherwise.
    options:
        Optional ``SubclonalMixtureOptions``.
    out:
        Optional new output directory to save the resulting ``CloneGroupingResult``.
    """
    if not isinstance(calls, SharedBoundaryResult):
        raise TypeError("group_subclonal_mixture requires a SharedBoundaryResult")
    if options is None:
        options = SubclonalMixtureOptions()
    if not isinstance(options, SubclonalMixtureOptions):
        raise TypeError("options must be a SubclonalMixtureOptions instance")

    if options.regulatory_probability is None:
        options = replace(
            options,
            regulatory_probability=0.05 if options.uses_shared_phase(calls) else 0.0,
        )

    from ..io.loading import validate_gene_resource_genome
    from .segment_evidence import _calls_genome

    validate_gene_resource_genome(genes, _calls_genome(calls))

    barcodes = calls.barcodes
    b_count = len(barcodes)
    excluded = {normalize_chromosome(c) for c in options.exclude_chromosomes}
    all_segs = calls.segments
    included_mask = np.array(
        [normalize_chromosome(c) not in excluded for c in all_segs.chromosome],
        dtype=bool,
    )
    included_indices = np.flatnonzero(included_mask)

    cls = (
        CountsCloneGroupingResult if calls.kind == "counts" else DualCloneGroupingResult
    )

    if b_count == 0 or len(included_indices) == 0:
        return _empty_subclonal_mixture_result(
            calls, all_segs, included_mask, cls, options, out
        )

    calls._require_prepared("group_subclonal_mixture")

    if calls.parameters is None:
        raise ValueError(
            "subclonal_mixture requires fitted parameters; use fit_shared_boundaries"
        )
    if calls.kind == "dual" and not isinstance(calls.parameters, Parameters):
        raise ValueError("dual subclonal_mixture requires Parameters")

    working_calls, using_self_ref, ref_diag = _resolve_grouping_calls(calls, options)
    islands = _resolve_gene_islands(working_calls, genes)
    model_ploidy, cand_ploidies = _resolve_candidate_ploidies(
        working_calls, using_self_ref, options
    )

    # Anchor self-reference fractions to corroborated reference-free clonal HMM
    # segments before Stage-2 grouping (dual mode only, where alleles corroborate
    # clonal states and protect gene-dense euploid chromosomes like chr19).
    working_calls, ref_diag, stage2_clonal_profile = _apply_stage2_clonal_anchoring(
        working_calls, using_self_ref, cand_ploidies, ref_diag, options
    )
    channels = _build_evidence_channels(
        working_calls,
        included_indices,
        islands,
        options,
        ploidy_grid=cand_ploidies,
        collect_proposals=bool(options.regulatory_probability),
    )
    state_labels, bc_offset = channels.state_labels, channels.bc_offset
    evidence, fit, ploidy_scores = _fit_and_select_baseline_ploidy(
        channels, cand_ploidies, model_ploidy, options
    )
    records = None
    comparisons = []
    if options.regulatory_probability and channels.phase_records:
        from .regulatory import refine_tree

        evidence, fit, records, comparisons = refine_tree(evidence, fit, options)
    baseline_ploidy = evidence.ploidy
    ll_grid, state_prior, mu_log_w = (
        evidence.ll_grid,
        evidence.state_prior,
        evidence.mu_log_w,
    )
    phase = None
    if isinstance(fit, TreeFit):
        phase = score_fixed_tree(evidence, fit, options, records=records)
        placements = tree_clade_placement(
            ll_grid,
            mu_log_w,
            state_prior,
            fit,
            barcodes,
            scores_bk=phase.placements if phase else None,
            placement_odds=options.placement_odds,
            threads=options.threads,
        )
        tree_edges = _annotate_tree_edge_allele_support(fit, evidence)
        if phase:
            tree_edges = phase.annotate(tree_edges)
        tree_n_nodes = int(fit.n_nodes)
    else:
        placements = _predictive_abstention(
            ll_grid, mu_log_w, state_prior, fit.membership, barcodes, options
        )
        tree_edges = None
        tree_n_nodes = int(fit.n_groups)

    seg_df = _build_subclonal_segments_df(
        all_segs, included_mask, included_indices, fit
    )
    groups = np.array(
        [0 if pd.isna(v) else int(v) for v in placements["group"]], dtype=int
    )
    cohort_diag = _compute_cohort_diagnostics(
        working_calls,
        evidence,
        ll_grid,
        state_prior,
        fit,
        bc_offset,
        using_self_ref=using_self_ref,
        threads=options.threads,
        tree_edges=tree_edges,
    )
    metadata = _build_subclonal_metadata(
        calls,
        options,
        ref_diag,
        baseline_ploidy=baseline_ploidy,
        cand_ploidies=cand_ploidies,
        ploidy_scores=ploidy_scores,
        islands=islands,
        state_labels=state_labels,
        state_prior=state_prior,
        bc_offset=bc_offset,
        cohort_diag=cohort_diag,
        placements=placements,
        fit=fit,
        seg_df=seg_df,
        tree_edges=tree_edges,
        tree_n_nodes=tree_n_nodes,
    )
    if comparisons:
        metadata["regulatory_comparisons"] = comparisons
    if phase:
        metadata["shared_phase"] = phase.metadata(included_indices)
    cached_clonal = (
        stage2_clonal_profile
        if (
            stage2_clonal_profile is not None
            and np.isclose(float(stage2_clonal_profile.ploidy), float(baseline_ploidy))
        )
        else None
    )
    if channels.drift_posterior:
        metadata["drift_posterior"] = channels.drift_posterior
    if isinstance(fit, TreeFit) and channels.grid_for(baseline_ploidy).selective:
        metadata["reference_tree"] = {
            "membership": fit.membership.tolist(),
            "edges": [[int(a), int(b)] for a, b in fit.edges],
        }
    seg_ll_full, seg_off_full, off_w_full = pack_stage2_segment_evidence(
        ll_grid,
        mu_log_w,
        included_indices,
        len(all_segs),
        channels=evidence,
        metadata=metadata,
    )
    grouping = cls(
        calls=working_calls,
        groups=groups,
        method="subclonal_mixture",
        support=np.full(b_count, np.nan),
        metadata=metadata,
        clonal_profile=cached_clonal,
        segment_log_likelihoods=seg_ll_full,
        segment_offset_log_likelihoods=seg_off_full,
        segment_offset_log_weights=off_w_full,
        gene_islands=islands,
    )
    if out is not None:
        grouping.save(out)
    return SubclonalMixtureResult(
        placements=placements,
        segments=seg_df,
        grouping=grouping,
        objective=float(fit.score),
        n_groups=int(fit.n_groups),
        options=options,
        tree_edges=tree_edges,
    )


def resolve_grouping_options(metadata) -> SubclonalMixtureOptions:
    """Resolve the fitted SubclonalMixtureOptions from grouping metadata.

    ``infer()`` overwrites top-level ``metadata["options"]`` with outer
    ``InferenceOptions`` while retaining the fitted grouping settings in
    ``metadata["method_options"]``. Prefer ``method_options`` first, then check
    top-level ``options`` (or nested ``options["grouping_options"]``). Supports
    both nested v0.9 dicts (``nuisance`` / ``prior``) and legacy flat v0.8 dicts.
    """
    if not isinstance(metadata, dict):
        return SubclonalMixtureOptions()
    valid_top = SubclonalMixtureOptions.__dataclass_fields__
    valid_nuisance = SegmentNuisanceOptions.__dataclass_fields__
    valid_prior = GroupingPriorOptions.__dataclass_fields__
    known_keys = set(valid_top) | set(valid_nuisance) | set(valid_prior)
    candidates = []
    method_opts = metadata.get("method_options")
    if isinstance(method_opts, dict) and method_opts:
        candidates.append(method_opts)
    outer_opts = metadata.get("options")
    if isinstance(outer_opts, dict) and outer_opts:
        if any(k in known_keys for k in outer_opts):
            candidates.append(outer_opts)
        nested = outer_opts.get("grouping_options")
        if isinstance(nested, dict) and nested:
            candidates.append(nested)
    if not candidates:
        return SubclonalMixtureOptions()
    opt_dict = candidates[0]
    top_kwargs: dict[str, object] = {}
    nuisance_kwargs: dict[str, object] = {}
    prior_kwargs: dict[str, object] = {}
    if isinstance(opt_dict.get("nuisance"), dict):
        for k, v in opt_dict["nuisance"].items():
            if k in valid_nuisance:
                nuisance_kwargs[k] = v
    if isinstance(opt_dict.get("prior"), dict):
        for k, v in opt_dict["prior"].items():
            if k in valid_prior:
                prior_kwargs[k] = v
    for k, v in opt_dict.items():
        if k in ("nuisance", "prior"):
            continue
        if k in valid_nuisance:
            nuisance_kwargs[k] = v
        elif k in valid_prior:
            prior_kwargs[k] = v
        elif k in valid_top:
            if k == "baseline_ploidy_grid" and v is not None:
                top_kwargs[k] = tuple(float(x) for x in v)
            elif k == "exclude_chromosomes" and v is not None:
                top_kwargs[k] = tuple(str(x) for x in v)
            elif isinstance(v, list):
                top_kwargs[k] = tuple(v)
            else:
                top_kwargs[k] = v
    if nuisance_kwargs:
        top_kwargs["nuisance"] = SegmentNuisanceOptions(**nuisance_kwargs)
    if prior_kwargs:
        top_kwargs["prior"] = GroupingPriorOptions(**prior_kwargs)
    return SubclonalMixtureOptions(**top_kwargs)


def resolve_grouping_gene_islands(grouping, calls, genes=None):
    """Return the exact gene-island spans used to generate ``grouping``'s likelihoods.

    An explicit ``genes`` annotation with full start/end spans overrides stored
    islands; a position-only ``genes`` table (no start/end spans) never silently
    discards fitted islands on an existing grouping.
    """
    from ..io.loading import validate_gene_resource_genome
    from .segment_evidence import _calls_genome, _load_gene_islands

    genome = _calls_genome(calls)
    validate_gene_resource_genome(genes, genome)
    if calls.kind != "dual":
        return None
    if genes is not None:
        explicit = _load_gene_islands(genes, require_spans=False, genome=genome)
        if explicit is not None:
            return explicit
    saved = getattr(grouping, "gene_islands", None)
    if saved is not None:
        return saved
    meta = getattr(grouping, "metadata", None)
    if isinstance(meta, dict) and (
        meta.get("locus_units") == "markers"
        or meta.get("status") in ("no_eligible_segments", "no_barcodes")
    ):
        return None
    return _resolve_gene_islands(calls, None)


@dataclass(frozen=True)
class GroupingModelSpec:
    """Canonical resolved Stage-2 model settings owned by a CloneGroupingResult."""

    options: SubclonalMixtureOptions
    baseline_ploidy: float
    ploidy_grid: tuple[float, ...]
    gene_islands: Mapping[str, tuple[np.ndarray, np.ndarray]] | None
    barcode_nuclear_offsets: np.ndarray | None
    state_labels: tuple[str, ...]
    locus_units: str
    using_self_ref: bool


def _freeze_gene_islands(
    islands,
) -> Mapping[str, tuple[np.ndarray, np.ndarray]] | None:
    if islands is None:
        return None
    frozen: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ch, (st, en) in islands.items():
        st_arr = np.array(st, dtype=np.int64, copy=True)
        en_arr = np.array(en, dtype=np.int64, copy=True)
        st_arr.flags.writeable = False
        en_arr.flags.writeable = False
        frozen[str(ch)] = (st_arr, en_arr)
    return MappingProxyType(frozen)


def resolve_grouping_model_spec(
    grouping, *, calls=None, genes=None
) -> GroupingModelSpec:
    """Resolve the single canonical GroupingModelSpec for any CloneGroupingResult."""
    eff_calls = grouping.calls if calls is None else calls
    meta = getattr(grouping, "metadata", None)
    meta_dict = meta if isinstance(meta, dict) else {}
    opts = resolve_grouping_options(meta_dict)
    baseline_ploidy = float(
        meta_dict.get("baseline_ploidy", eff_calls.model.baseline_ploidy)
    )
    raw_ploidy_grid = meta_dict.get("baseline_ploidy_grid_used")
    raw_ploidy_scores = meta_dict.get("baseline_ploidy_scores")
    if isinstance(raw_ploidy_grid, (list, tuple)) and raw_ploidy_grid:
        parsed = [float(p) for p in raw_ploidy_grid]
        if not any(abs(p - baseline_ploidy) < 1e-12 for p in parsed):
            parsed.append(baseline_ploidy)
        ploidy_grid = tuple(parsed)
    elif isinstance(raw_ploidy_scores, dict) and raw_ploidy_scores:
        parsed = [float(k) for k in raw_ploidy_scores]
        if not any(abs(p - baseline_ploidy) < 1e-9 for p in parsed):
            parsed.append(baseline_ploidy)
        ploidy_grid = tuple(parsed)
    else:
        ploidy_grid = (baseline_ploidy,)
    islands = _freeze_gene_islands(
        resolve_grouping_gene_islands(grouping, eff_calls, genes=genes)
    )
    bc_raw = meta_dict.get("barcode_nuclear_offsets")
    if bc_raw is not None:
        bc_off = np.array(bc_raw, dtype=np.float64, copy=True)
        bc_off.flags.writeable = False
    else:
        bc_off = None
    raw_labels = meta_dict.get("state_labels")
    state_labels = (
        tuple(str(lbl) for lbl in raw_labels) if raw_labels is not None else ()
    )
    locus_units = (
        "gene_islands"
        if (eff_calls.kind == "dual" and islands is not None)
        else ("markers" if eff_calls.kind == "dual" else "counts_only")
    )
    using_self_ref = meta_dict.get("reference_mode_used") in (
        "self",
        "self_input",
        "self_fallback",
        "self_forced",
    )
    return GroupingModelSpec(
        options=opts,
        baseline_ploidy=baseline_ploidy,
        ploidy_grid=ploidy_grid,
        gene_islands=islands,
        barcode_nuclear_offsets=bc_off,
        state_labels=state_labels,
        locus_units=locus_units,
        using_self_ref=using_self_ref,
    )


def build_grouping_evidence(
    grouping,
    calls,
    included_indices,
    *,
    genes=None,
    target_labels: tuple[str, ...] | None = None,
):
    """Build Stage-2 evidence channels and offset-grid log-likelihoods using ``grouping``'s spec."""
    from . import segment_evidence as _se

    spec = resolve_grouping_model_spec(grouping, calls=calls, genes=genes)
    channels = _se._build_evidence_channels(
        calls,
        included_indices,
        spec.gene_islands,
        spec.options,
        ploidy_grid=spec.ploidy_grid,
        bc_offset_override=spec.barcode_nuclear_offsets,
        fitted_drift=grouping.metadata.get("drift_posterior", {}),
    )
    labels = channels.state_labels
    desired = (
        tuple(str(lbl) for lbl in target_labels)
        if target_labels is not None
        else (spec.state_labels if spec.state_labels else labels)
    )
    aligned = channels.aligned(desired)
    if target_labels is not None and aligned is None:
        raise ValueError(
            f"target_labels {desired!r} disagree with model state labels {labels!r}"
        )
    # Refine in native order so tie-breaking is independent of requested presentation.
    evidence = _se._assemble_ll_grid(channels, baseline_ploidy=spec.baseline_ploidy)
    evidence = replay_reference_tree(
        evidence, grouping.metadata.get("reference_tree"), spec.options.threads
    )
    if labels != desired and aligned is not None:
        idx = [labels.index(lbl) for lbl in desired]
        marginal = evidence.segment_ll_marginal
        evidence = replace(
            evidence,
            channels=aligned,
            ll_grid=evidence.ll_grid[..., idx],
            state_prior=evidence.state_prior[idx],
            segment_ll_marginal=None if marginal is None else marginal[..., idx],
        )
    mu_log_w = normalize_offset_log_weights(evidence.mu_log_w)
    return (
        spec,
        evidence,
        evidence.ll_grid,
        mu_log_w,
        evidence.state_prior,
        evidence.channels.state_labels,
    )


def group_clones(
    calls,
    *,
    options=None,
    genes=None,
    out=None,
):
    """Group shared-boundary calls into CN-consistent clones via subclonal_mixture.

    Evaluates all nuclear segments directly with bounded nuisance
    marginalization, an unrooted Felsenstein-1981 variational-Bayes clone tree
    (or optional flat state-sharing mixture), and prior-free leave-one-out
    leaf/clade placement. Group 0 denotes clade-placed or abstained barcodes.
    """
    if not isinstance(calls, SharedBoundaryResult):
        raise TypeError("group_clones requires SharedBoundaryResult")
    if options is None:
        options = SubclonalMixtureOptions()
    if not isinstance(options, SubclonalMixtureOptions):
        raise TypeError("group_clones requires SubclonalMixtureOptions")
    result = group_subclonal_mixture(calls, genes=genes, options=options)
    grouping = result.grouping
    grouping.metadata.update(
        method="subclonal_mixture",
        method_options=asdict(result.options),
        region_filter="all",
        grouping_scope="all_nuclear_segments",
        support_kind="unavailable",
    )
    if out is not None:
        grouping.save(out)
    return grouping
