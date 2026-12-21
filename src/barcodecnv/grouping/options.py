"""Frozen grouping settings shared by fitting and downstream scoring."""

from dataclasses import dataclass

import numpy as np

from ..core.genome import ALLELE_FLANK_BP, MITOCHONDRIAL_CHROMOSOMES
from ..core.options import require_finite_real, require_int

# Public InferenceOptions aliases and their corresponding grouping fields.
GROUPING_ALIASES = (
    ("seed", "seed"),
    ("search_threads", "threads"),
    ("reference_mode", "reference_mode"),
    ("placement_odds", "placement_odds"),
    ("grouping_structure", "structure"),
    ("shared_phase", "shared_phase"),
    ("regulatory_probability", "regulatory_probability"),
)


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
