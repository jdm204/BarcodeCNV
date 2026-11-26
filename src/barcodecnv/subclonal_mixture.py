"""Subclonal mixture clone grouping on joint-cut segments.

Builds nuisance-marginalized segment log-likelihoods directly from a
SharedBoundaryResult (exact locus-unit ASE outlier marginalization in the 2x2
phase semiring, per-barcode nuclear RNA baseline centering, regional RNA drift,
and a cohort-shared segment reference offset), then fits a clonal vs. subclonal
state-sharing clone mixture and assigns barcodes via prior-free leave-one-out
predictive Bayes factors.
"""

import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from scipy.special import expit, gammaln, logit, logsumexp
from scipy.stats import betabinom

from .clone_tree import fit_f81_clone_tree, tree_clade_placement
from .depth import poilog_logpmf
from .depth_controls import DepthOptions
from .evidence import cohort_self_reference, with_self_reference
from .joint import JointWorkspace
from .loading import chromosome as normalize_chromosome
from .loading import read_gene_coordinates
from .model import Parameters, allele_terms, nb_logpmf
from .phase_paths import compress_phase
from .region_states import _state_configuration_groups
from .shared_boundary_result import SharedBoundaryResult
from .stages import (
    CloneGroupingResult,
    CountsCloneGroupingResult,
    DualCloneGroupingResult,
)

LOG = logging.getLogger("barcodecnv")


@dataclass(frozen=True)
class SubclonalMixtureOptions:
    """Configuration for subclonal mixture clone grouping.

    Nuisance parameters (Layer 1):
      ase_outlier_probability: Per-locus-unit probability of CN-independent
          gene-level allelic imbalance (integrated over Beta(0.5, 0.5)).
          Empirical useful range: 0.03–0.10 (default 0.05). Setting 0 disables
          gene-level ASE protection and allows single-gene allelic spikes.
      rna_drift_sd: Per-barcode, per-segment non-CNA log-expression drift scale.
          Empirical useful range: 0.05–0.08 (default 0.055). Smaller values risk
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
          cohort reference-bias prior ``|mu_ref| <= bound`` (default 0.45,
          integrated by Gauss-Legendre quadrature). Prevents extreme tails
          from sliding diploid segments to higher-ploidy states (e.g. 2+2 vs
          3+2) in large haplotype catalogues. Set to ``None`` for unbounded
          Gauss-Hermite quadrature.
      center_barcodes: Remove each barcode's median nuclear segment log-ratio.
      exclude_chromosomes: Non-nuclear chromosomes omitted from grouping.
      reference_mode: Expression reference policy for grouping: ``"auto"``
          (default) uses the supplied external reference when healthy and
          automatically falls back to a barcode-balanced cohort self-reference
          when severe external-reference mismatch is detected; ``"external"``
          always keeps the supplied reference; ``"self"`` always uses the
          cohort self-reference for grouping.
      mismatch_alpha_threshold / mismatch_alpha_ratio: Thresholds triggering
          ``reference_mode="auto"`` fallback when external dispersion ``alpha``
          exceeds both ``mismatch_alpha_threshold`` (default 0.5) and
          ``mismatch_alpha_ratio`` times the self-reference dispersion
          (default 5.0).
      self_reference_min_alpha: Minimum dispersion floor used with cohort
          self-reference (default 0.05) to guard against in-sample shrinkage.
      baseline_ploidy_grid: Optional candidate global baseline ploidies (e.g.
          ``(3.0,)`` for a known triploid cohort, or ``(2.0, 3.0)``) scored in
          self-referenced mode. Defaults to ``None`` (fixed 2.0) because
          unpenalized likelihood on dense higher-ploidy catalogues (4N)
          structurally refines lower-ploidy grids and can over-split noisy
          diploid cohorts.

    Partition, tree & placement parameters (Layer 2):
      structure: Clone-relationship model: ``"tree"`` (default) fits an
          unrooted reversible Felsenstein-1981 (F81) variational-Bayes clone
          tree with hierarchical clade placement; ``"flat"`` fits the
          exchangeable clonal-vs-subclonal state-sharing mixture.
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
      placement_odds: Minimum leave-one-out predictive odds ratio (prior-free)
          required to assign a barcode to a leaf clone (or strict tree clade)
          instead of abstaining. Empirical useful range: 5.0–20.0 (default 10.0).
    """

    ase_outlier_probability: float = 0.05
    rna_drift_sd: float = 0.055
    rna_drift_df: float | None = 3.0
    rna_drift_bound: float = 1.0
    reference_bias_sd: float = 0.20
    reference_bias_bound: float | None = 0.45
    structure: str = "tree"
    edge_prior_alpha: float = 0.50
    edge_prior_beta: float = 50.0
    subclonal_probability: float = 0.01
    concentration: float = 0.2
    size_prior_weight: float = 1.0
    placement_odds: float = 10.0
    two_state_weight: float = 0.75
    three_state_weight: float = 0.20
    root_divergence: float = 0.10
    center_barcodes: bool = True
    exclude_chromosomes: tuple[str, ...] = ("chrMT", "MT", "chrM", "M")
    reference_mode: str = "auto"
    mismatch_alpha_threshold: float = 0.5
    mismatch_alpha_ratio: float = 5.0
    self_reference_min_alpha: float = 0.05
    baseline_ploidy_grid: tuple[float, ...] | None = None
    restarts: int = 4
    seed: int = 7311
    threads: int = 8
    reference_nodes: int = 7
    drift_nodes: int = 13
    ase_nodes: int = 9

    def __post_init__(self):
        def _real(name, value):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite real number")

        def _int(name, value, minimum):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

        for name in (
            "ase_outlier_probability",
            "rna_drift_sd",
            "rna_drift_bound",
            "reference_bias_sd",
            "edge_prior_alpha",
            "edge_prior_beta",
            "subclonal_probability",
            "concentration",
            "size_prior_weight",
            "placement_odds",
            "two_state_weight",
            "three_state_weight",
            "root_divergence",
            "mismatch_alpha_threshold",
            "mismatch_alpha_ratio",
            "self_reference_min_alpha",
        ):
            _real(name, getattr(self, name))
        if self.reference_mode not in ("auto", "external", "self"):
            raise ValueError("reference_mode must be 'auto', 'external', or 'self'")
        if self.mismatch_alpha_threshold <= 0:
            raise ValueError("mismatch_alpha_threshold must be positive")
        if self.mismatch_alpha_ratio <= 1:
            raise ValueError("mismatch_alpha_ratio must be greater than 1")
        if self.self_reference_min_alpha < 0:
            raise ValueError("self_reference_min_alpha must be nonnegative")
        if self.baseline_ploidy_grid is not None:
            grid = tuple(float(v) for v in self.baseline_ploidy_grid)
            if not grid or any(not np.isfinite(v) or v <= 0 for v in grid):
                raise ValueError(
                    "baseline_ploidy_grid must contain positive finite numbers or None"
                )
            object.__setattr__(self, "baseline_ploidy_grid", grid)
        if self.rna_drift_df is not None:
            _real("rna_drift_df", self.rna_drift_df)
            if self.rna_drift_df <= 0:
                raise ValueError("rna_drift_df must be positive or None")
        if self.rna_drift_bound <= 0:
            raise ValueError("rna_drift_bound must be positive")
        if self.reference_bias_bound is not None:
            _real("reference_bias_bound", self.reference_bias_bound)
            if self.reference_bias_bound <= 0:
                raise ValueError("reference_bias_bound must be positive or None")
        if self.structure not in ("tree", "flat"):
            raise ValueError("structure must be 'tree' or 'flat'")
        if self.edge_prior_alpha <= 0 or self.edge_prior_beta <= 0:
            raise ValueError("edge_prior_alpha and edge_prior_beta must be positive")
        if not 0 <= self.ase_outlier_probability < 1:
            raise ValueError("ase_outlier_probability must be in [0, 1)")
        if self.rna_drift_sd < 0 or self.reference_bias_sd < 0:
            raise ValueError("rna_drift_sd and reference_bias_sd must be nonnegative")
        if not 0 < self.subclonal_probability < 1:
            raise ValueError("subclonal_probability must be in (0, 1)")
        if self.concentration <= 0 or self.size_prior_weight < 0:
            raise ValueError(
                "concentration must be positive and size_prior_weight >= 0"
            )
        if self.placement_odds <= 1:
            raise ValueError("placement_odds must be greater than 1")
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
        if not isinstance(self.center_barcodes, bool):
            raise ValueError("center_barcodes must be boolean")
        _int("restarts", self.restarts, 0)
        _int("seed", self.seed, 0)
        _int("threads", self.threads, 1)
        _int("reference_nodes", self.reference_nodes, 1)
        _int("drift_nodes", self.drift_nodes, 1)
        _int("ase_nodes", self.ase_nodes, 1)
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


# ---------------------------------------------------------------------------
# Quadrature rules (fixed, exact positive weights)
# ---------------------------------------------------------------------------


def _ase_quadrature(n_nodes):
    """Beta(0.5, 0.5) quadrature on (0, 1) via p = sin^2(theta)."""
    nodes, weights = leggauss(n_nodes)
    theta = (nodes + 1.0) * (np.pi / 4.0)
    p = np.clip(np.sin(theta) ** 2, 1e-4, 1.0 - 1e-4)
    return p, np.log(weights / 2.0)


def _reference_quadrature(sd, bound, n_nodes):
    """Quadrature for cohort reference offset mu_ref ~ N(0, sd^2) on [-bound, bound]."""
    if sd <= 0 or n_nodes <= 1:
        return np.array([0.0]), np.array([0.0])
    if bound is not None:
        t, w = leggauss(n_nodes)
        mu = float(bound) * t
        log_w = np.log(w) - 0.5 * (mu / float(sd)) ** 2
        log_w -= logsumexp(log_w)
        return mu, log_w
    x_mu, w_mu = hermgauss(n_nodes)
    return np.sqrt(2.0) * float(sd) * x_mu, np.log(w_mu / np.sqrt(np.pi))


def _drift_quadrature(sd, df, bound, n_nodes):
    """Quadrature for per-barcode segment RNA drift (Student-t or Gaussian).

    For Student-t(df, scale=sd) truncated to [-bound, bound], substitutes
    ``delta = sd * sqrt(df) * tan(theta)`` so the transformed density is
    proportional to ``cos(theta)^(df - 1)``, integrated smoothly by
    Gauss-Legendre quadrature across both core and heavy tails.
    """
    if sd <= 0 or n_nodes <= 1:
        return np.array([0.0]), np.array([0.0])
    if df is not None:
        c = float(sd) * np.sqrt(float(df))
        theta_max = np.arctan(float(bound) / c)
        t, w = leggauss(n_nodes)
        theta = theta_max * t
        delta = c * np.tan(theta)
        log_w = np.log(w) + (float(df) - 1.0) * np.log(np.cos(theta))
        log_w -= logsumexp(log_w)
        return delta, log_w
    x_d, w_d = hermgauss(n_nodes)
    return np.sqrt(2.0) * float(sd) * x_d, np.log(w_d / np.sqrt(np.pi))


def _quad_2state(n=6):
    nodes, weights = leggauss(n)
    return (nodes + 1.0) / 2.0, np.log(weights / 2.0)


def _quad_3state():
    """9-point positive Duffy-transform quadrature on the 2-simplex for Dirichlet(1,1,1)."""
    nu, wu = leggauss(3)
    nv, wv = leggauss(3)
    u = (nu + 1.0) / 2.0
    v = (nv + 1.0) / 2.0
    pts, wts = [], []
    for i in range(len(u)):
        for j in range(len(v)):
            pts.append((1.0 - u[i], u[i] * (1.0 - v[j]), u[i] * v[j]))
            wts.append(2.0 * u[i] * (wu[i] / 2.0) * (wv[j] / 2.0))
    pts = np.asarray(pts, dtype=np.float64)
    wts = np.asarray(wts, dtype=np.float64)
    wts /= wts.sum()
    return pts, np.log(wts)


_P2, _LW2 = _quad_2state(6)
_P3, _LW3 = _quad_3state()


# ---------------------------------------------------------------------------
# Locus-unit gene islands
# ---------------------------------------------------------------------------


def _load_gene_islands(genes, *, require_spans=False):
    if genes is None:
        return None
    if isinstance(genes, pd.DataFrame):
        table = genes.copy()
    else:
        path = Path(genes).resolve()
        if not path.is_file():
            if require_spans:
                raise FileNotFoundError(f"gene annotation file not found: {genes}")
            return None
        table = read_gene_coordinates(path)
    if "chromosome" not in table:
        if require_spans:
            raise ValueError("gene annotation must contain a chromosome column")
        return None
    start_col = "gene_start" if "gene_start" in table else "start"
    end_col = "gene_end" if "gene_end" in table else "end"
    if start_col not in table or end_col not in table:
        if require_spans:
            raise ValueError(
                "gene annotation must contain start/end coordinate columns"
            )
        return None
    table = table[["chromosome", start_col, end_col]].copy()
    table["chromosome"] = table["chromosome"].map(normalize_chromosome)
    islands = {}
    for chrom, grp in table.groupby("chromosome"):
        starts, ends = [], []
        for a, z in (
            grp[[start_col, end_col]]
            .drop_duplicates()
            .sort_values(start_col)
            .itertuples(index=False, name=None)
        ):
            a, z = int(a), int(z)
            if ends and a <= ends[-1]:
                ends[-1] = max(ends[-1], z)
            else:
                starts.append(a)
                ends.append(z)
        islands[chrom] = (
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
    prov = getattr(getattr(calls, "prepared", None), "provenance", None)
    if not isinstance(prov, dict):
        return None
    for source in (prov, prov.get("counts")):
        if not isinstance(source, dict):
            continue
        entry = (source.get("inputs") or {}).get("genes")
        if isinstance(entry, dict) and entry.get("path"):
            path = Path(entry["path"]).resolve()
            if path.is_file():
                return path
    return None


def _locus_unit_spans(positions, chrom, islands):
    if islands is None or chrom not in islands or not len(islands[chrom][0]):
        return np.arange(len(positions), dtype=np.int64), np.arange(
            1, len(positions) + 1, dtype=np.int64
        )
    starts, ends = islands[chrom]
    idx = np.searchsorted(starts, positions, side="right") - 1
    inside = (idx >= 0) & (positions <= ends[np.maximum(idx, 0)])
    unit = 2 * idx + (~inside)
    bounds = np.r_[0, np.flatnonzero(np.diff(unit)) + 1, len(positions)]
    return bounds[:-1].astype(np.int64), bounds[1:].astype(np.int64)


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
def _robust_allele_segment(
    allele_em, ase_em, ase_log_w, phase, phase_init, u_starts, u_ends, eps_af
):
    """Exact marginalization over all 2^L locus-unit ASE outlier subsets with phase continuity."""
    b_count, _, k_count, _ = allele_em.shape
    q_count = len(ase_log_w)
    u_count = len(u_starts)
    out = np.empty((b_count, k_count))
    use_out = eps_af > 0.0
    log_in = np.log1p(-eps_af) if use_out else 0.0
    log_out = np.log(eps_af) if use_out else -np.inf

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

    for b in range(b_count):
        fwd = np.empty((k_count, 2))
        for s in range(k_count):
            fwd[s, 0] = phase_init[0]
            fwd[s, 1] = phase_init[1]
        for u in range(u_count):
            lo, hi = u_starts[u], u_ends[u]
            has_obs = False
            for i in range(lo, hi):
                for s in range(k_count):
                    if allele_em[b, i, s, 0] != 0.0 or allele_em[b, i, s, 1] != 0.0:
                        has_obs = True
                        break
                if has_obs:
                    break
            bmat = bridges[u]
            if not has_obs:
                for s in range(k_count):
                    f0, f1 = fwd[s, 0], fwd[s, 1]
                    fwd[s, 0] = np.logaddexp(f0 + bmat[0, 0], f1 + bmat[1, 0])
                    fwd[s, 1] = np.logaddexp(f0 + bmat[0, 1], f1 + bmat[1, 1])
                continue

            in_mat = _unit_transfer(allele_em[b, lo:hi], phase[lo:hi])
            if use_out:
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
                        e0, e1 = ase_em[b, i, q, 0], ase_em[b, i, q, 1]
                        n00 = np.logaddexp(m00 + p00, m01 + p10) + e0
                        n01 = np.logaddexp(m00 + p01, m01 + p11) + e1
                        n10 = np.logaddexp(m10 + p00, m11 + p10) + e0
                        n11 = np.logaddexp(m10 + p01, m11 + p11) + e1
                        m00, m01, m10, m11 = n00, n01, n10, n11
                    t0 = np.logaddexp(m00, m01)
                    t1 = np.logaddexp(m10, m11)
                    c_vals[q] = ase_log_w[q] + np.logaddexp(t0, t1) - np.log(2.0)
                mx = np.max(c_vals)
                c_out = mx + np.log(np.sum(np.exp(c_vals - mx)))
                for s in range(k_count):
                    f0, f1 = fwd[s, 0], fwd[s, 1]
                    t00 = np.logaddexp(
                        log_in + in_mat[s, 0, 0], log_out + c_out + bmat[0, 0]
                    )
                    t01 = np.logaddexp(
                        log_in + in_mat[s, 0, 1], log_out + c_out + bmat[0, 1]
                    )
                    t10 = np.logaddexp(
                        log_in + in_mat[s, 1, 0], log_out + c_out + bmat[1, 0]
                    )
                    t11 = np.logaddexp(
                        log_in + in_mat[s, 1, 1], log_out + c_out + bmat[1, 1]
                    )
                    fwd[s, 0] = np.logaddexp(f0 + t00, f1 + t10)
                    fwd[s, 1] = np.logaddexp(f0 + t01, f1 + t11)
            else:
                for s in range(k_count):
                    f0, f1 = fwd[s, 0], fwd[s, 1]
                    fwd[s, 0] = np.logaddexp(f0 + in_mat[s, 0, 0], f1 + in_mat[s, 1, 0])
                    fwd[s, 1] = np.logaddexp(f0 + in_mat[s, 0, 1], f1 + in_mat[s, 1, 1])
        for s in range(k_count):
            out[b, s] = np.logaddexp(fwd[s, 0], fwd[s, 1])
    return out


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


def _depth_options_from_calls(calls, threads):
    meta = calls.metadata.get("depth_options", {})
    return DepthOptions(
        outlier_probability=meta.get(
            "outlier_probability",
            calls.metadata.get("depth_outlier_probability", 0.05),
        ),
        outlier_log_sd=meta.get(
            "outlier_log_sd",
            calls.metadata.get("depth_outlier_log_sd", 3.0),
        ),
        likelihood_threads=threads,
    )


def _is_self_referenced_prepared(prepared) -> bool:
    prov = getattr(prepared, "provenance", None)
    if not isinstance(prov, dict):
        return False
    for source in (prov, prov.get("counts")):
        if not isinstance(source, dict):
            continue
        ref = source.get("reference")
        if isinstance(ref, dict) and (
            ref.get("kind") == "cohort_self_reference"
            or ref.get("source") == "cohort_self_reference"
        ):
            return True
    return False


def _estimate_self_reference_alpha(bundle, model, self_profile, *, depth_opts) -> float:
    """Fast 1D MLE of per-gene depth dispersion alpha under a cohort self-reference."""
    values = [self_profile.get(g, 0.0) for g in bundle.gene_ids]
    self_bundle = replace(bundle, reference_fractions=values)
    g = self_bundle.prepared().genes
    keep = (g.expected > 0) & (g.weight > 0)
    if not np.any(keep):
        return 0.08
    cnt = g.count[keep]
    exp = g.expected[keep]
    wt = g.weight[keep]
    if len(cnt) > 40_000:
        step = len(cnt) // 40_000
        cnt, exp, wt = cnt[::step], exp[::step], wt[::step]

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


def _resolve_grouping_calls(calls, options):
    """Select external or cohort self-reference for Layer-1/Layer-2 grouping."""
    alpha_ext = float(calls.parameters.alpha)
    b_count = len(calls.barcodes)
    if _is_self_referenced_prepared(calls.prepared):
        alpha_use = max(alpha_ext, options.self_reference_min_alpha)
        working = replace(calls, parameters=replace(calls.parameters, alpha=alpha_use))
        return (
            working,
            True,
            dict(
                reference_mode_used="self_input",
                external_alpha=None,
                self_reference_alpha=alpha_ext,
                reference_mismatch_detected=False,
            ),
        )

    if options.reference_mode == "external" or b_count < 3:
        return (
            calls,
            False,
            dict(
                reference_mode_used="external",
                external_alpha=alpha_ext,
                self_reference_alpha=None,
                reference_mismatch_detected=False,
            ),
        )

    has_ext_ref = float(calls.prepared.bundle.reference_fractions.sum()) > 0
    if (
        options.reference_mode == "auto"
        and has_ext_ref
        and alpha_ext <= options.mismatch_alpha_threshold
    ):
        return (
            calls,
            False,
            dict(
                reference_mode_used="external",
                external_alpha=alpha_ext,
                self_reference_alpha=None,
                reference_mismatch_detected=False,
            ),
        )

    # Either reference_mode == "self", missing external reference, or alpha_ext > threshold
    try:
        self_profile = cohort_self_reference(calls.prepared.bundle)
    except ValueError:
        return (
            calls,
            False,
            dict(
                reference_mode_used="external",
                external_alpha=alpha_ext,
                self_reference_alpha=None,
                reference_mismatch_detected=False,
            ),
        )

    depth_opts = _depth_options_from_calls(calls, options.threads)
    alpha_self = _estimate_self_reference_alpha(
        calls.prepared.bundle, calls.model, self_profile, depth_opts=depth_opts
    )

    if options.reference_mode == "self":
        self_prep = with_self_reference(calls.prepared)
        alpha_use = max(alpha_self, options.self_reference_min_alpha)
        working = replace(
            calls,
            prepared=self_prep,
            parameters=replace(calls.parameters, alpha=alpha_use, mu=0.0),
        )
        return (
            working,
            True,
            dict(
                reference_mode_used="self",
                external_alpha=alpha_ext if has_ext_ref else None,
                self_reference_alpha=alpha_self,
                reference_mismatch_detected=False,
            ),
        )

    # reference_mode == "auto" with alpha_ext > threshold or missing external reference
    ratio = alpha_ext / max(alpha_self, 0.02)
    if (not has_ext_ref) or ratio >= options.mismatch_alpha_ratio:
        if has_ext_ref:
            LOG.warning(
                "External reference dispersion (alpha=%.3f) exceeds cohort "
                "self-reference (alpha=%.3f) by %.1fx; falling back to cohort "
                "self-reference for clone grouping.",
                alpha_ext,
                alpha_self,
                ratio,
            )
        self_prep = with_self_reference(calls.prepared)
        alpha_use = max(alpha_self, options.self_reference_min_alpha)
        working = replace(
            calls,
            prepared=self_prep,
            parameters=replace(calls.parameters, alpha=alpha_use, mu=0.0),
        )
        return (
            working,
            True,
            dict(
                reference_mode_used="self_fallback",
                external_alpha=alpha_ext if has_ext_ref else None,
                self_reference_alpha=alpha_self,
                reference_mismatch_detected=bool(has_ext_ref),
            ),
        )

    return (
        calls,
        False,
        dict(
            reference_mode_used="external",
            external_alpha=alpha_ext,
            self_reference_alpha=alpha_self,
            reference_mismatch_detected=False,
        ),
    )


def _ploidy_shifted_prior(
    state_prior, folds_un, state_groups, model, dual, baseline_ploidy
):
    """Center the baseline state prior mass on ``baseline_ploidy`` preserving entropy."""
    prior = np.asarray(state_prior, dtype=np.float64).copy()
    if abs(float(baseline_ploidy) - 2.0) < 1e-6:
        return prior
    target_fold = float(baseline_ploidy) / 2.0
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


def _build_evidence_channels(
    calls, included_indices, islands, options, *, ploidy_grid=None
):
    """Precompute RNA spline + allele segment log-likelihoods once across ploidies."""
    bundle = calls.prepared.bundle
    data = bundle.prepared()
    model = calls.model
    params = calls.parameters
    dual = calls.kind == "dual"
    b_count = len(bundle.barcodes)
    r_count = len(included_indices)
    pos = bundle.grid.start

    state_labels, state_groups = _state_configuration_groups(model, dual)
    k_un = len(state_labels)
    orient_prior = np.asarray(model.initial, dtype=np.float64)
    state_prior = np.array([orient_prior[ids].sum() for ids in state_groups])
    folds_un = np.array([model.depth_folds[ids[0]] for ids in state_groups])
    unique_folds, fold_inv = np.unique(folds_un, return_inverse=True)
    log_unique_folds = np.log(unique_folds)

    mu_nodes, mu_log_w = _reference_quadrature(
        options.reference_bias_sd, options.reference_bias_bound, options.reference_nodes
    )
    delta_nodes, delta_log_w = _drift_quadrature(
        options.rna_drift_sd,
        options.rna_drift_df,
        options.rna_drift_bound,
        options.drift_nodes,
    )

    seg_rows = [calls.segments.iloc[i] for i in included_indices]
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

    ploidies = (2.0,) if not ploidy_grid else tuple(float(v) for v in ploidy_grid)
    ploidy_shifts = [float(np.log(2.0 / b0)) for b0 in ploidies]
    exact_rna = (
        options.rna_drift_sd == 0.0
        and options.reference_bias_sd == 0.0
        and len(ploidies) == 1
        and abs(ploidy_shifts[0]) < 1e-12
    )
    if exact_rna:
        xi_grid = log_unique_folds
    else:
        xi_lo = float(
            log_unique_folds.min()
            + min(ploidy_shifts)
            + mu_nodes.min()
            + delta_nodes.min()
            - 0.1
        )
        xi_hi = float(
            log_unique_folds.max()
            + max(ploidy_shifts)
            + mu_nodes.max()
            + delta_nodes.max()
            + 0.1
        )
        n_xi = max(12, int(np.ceil((xi_hi - xi_lo) / 0.18)) + 1)
        xi_grid = np.linspace(xi_lo, xi_hi, n_xi)

    rna_seg_xi = np.zeros((b_count, r_count, len(xi_grid)), dtype=np.float64)
    if len(g_count):
        out_ll = (
            poilog_logpmf(g_count, adj_expected, out_sd, threads=options.threads)
            if p_out > 0
            else None
        )
        sigma = np.sqrt(np.log1p(params.alpha))
        for k_xi, xi in enumerate(xi_grid):
            rate = adj_expected * np.exp(params.mu + xi)
            if model.depth_family == "pln":
                ll = poilog_logpmf(g_count, rate, sigma, threads=options.threads)
            else:
                ll = nb_logpmf(g_count, rate, params.alpha)
            if p_out > 0:
                ll = np.logaddexp(np.log1p(-p_out) + ll, np.log(p_out) + out_ll)
            np.add.at(rna_seg_xi[:, :, k_xi], (g_group, g_seg), g_weight * ll)

    spline = None if exact_rna else CubicSpline(xi_grid, rna_seg_xi, axis=-1)

    # --- Allele channel (dual mode) ---
    af_ll = np.zeros((b_count, r_count, k_un), dtype=np.float64)
    if dual:
        work = JointWorkspace(
            data,
            model,
            params,
            depth_options=depth_opts,
            shared_phase=calls.shared_phase,
            phase_paths=calls.phase_paths,
        )
        a_terms = allele_terms(data, model, params)
        p_ase, ase_log_w = _ase_quadrature(options.ase_nodes)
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

        for r, (row, ix) in enumerate(zip(seg_rows, seg_markers)):
            m_len = len(ix)
            chrom = normalize_chromosome(row.chromosome)
            u_starts, u_ends = _locus_unit_spans(pos[ix], chrom, islands)
            seg_ph = compress_phase(work.phase_transitions, ix)
            ph = np.concatenate([ident, seg_ph], axis=0)
            seg_obs = order[seg_starts[r] : seg_ends[r]]
            al_em = np.zeros((b_count, m_len, k_or, 2), dtype=np.float64)
            as_em = np.zeros((b_count, m_len, len(p_ase), 2), dtype=np.float64)
            if len(seg_obs):
                gb = obs_groups[seg_obs]
                lm = marker_to_local[obs_markers[seg_obs]]
                np.add.at(al_em, (gb, lm), a_terms[seg_obs])
                np.add.at(as_em, (gb, lm), ase_t[seg_obs])
            if has_shared_pot:
                sp_idx = np.flatnonzero(shared_seg == r)
                if len(sp_idx):
                    lm_sp = marker_to_local[shared_markers[sp_idx]]
                    al_em[:, lm_sp] += work.shared_potential[sp_idx][None, :, None, :]
            af_or = _robust_allele_segment(
                al_em,
                as_em,
                ase_log_w,
                ph,
                work.phase_initial[ix[0]],
                u_starts,
                u_ends,
                options.ase_outlier_probability,
            )
            for k_u, ids in enumerate(state_groups):
                w = orient_prior[ids]
                w = w / w.sum() if w.sum() else np.ones(len(ids)) / len(ids)
                af_ll[:, r, k_u] = logsumexp(af_or[:, ids] + np.log(w), axis=1)

    return dict(
        exact_rna=exact_rna,
        rna_seg_xi=rna_seg_xi,
        spline=spline,
        xi_grid=xi_grid,
        af_ll=af_ll,
        mu_nodes=mu_nodes,
        mu_log_w=mu_log_w,
        delta_nodes=delta_nodes,
        delta_log_w=delta_log_w,
        log_unique_folds=log_unique_folds,
        folds_un=folds_un,
        fold_inv=fold_inv,
        state_labels=state_labels,
        state_groups=state_groups,
        state_prior=state_prior,
        bc_offset=bc_offset,
        model=model,
        dual=dual,
    )


def _assemble_ll_grid(channels, *, baseline_ploidy: float = 2.0):
    """Assemble ``(ll_grid, ll_shift, state_prior)`` for a candidate baseline ploidy."""
    mu_nodes = channels["mu_nodes"]
    delta_nodes = channels["delta_nodes"]
    delta_log_w = channels["delta_log_w"]
    log_unique_folds = channels["log_unique_folds"]
    af_ll = channels["af_ll"]
    q_mu = len(mu_nodes)
    b_count, r_count, _ = af_ll.shape
    rna_ll = np.empty((q_mu, b_count, r_count, len(log_unique_folds)), dtype=np.float64)
    if channels["exact_rna"] and abs(float(baseline_ploidy) - 2.0) < 1e-12:
        rna_ll[0] = channels["rna_seg_xi"]
    else:
        spline = channels["spline"]
        xi_lo, xi_hi = channels["xi_grid"][0], channels["xi_grid"][-1]
        p_shift = float(np.log(2.0 / float(baseline_ploidy)))
        for q_idx, mu_q in enumerate(mu_nodes):
            for f_idx, lf in enumerate(log_unique_folds):
                targets = np.clip(lf + p_shift + mu_q + delta_nodes, xi_lo, xi_hi)
                rna_ll[q_idx, :, :, f_idx] = logsumexp(
                    spline(targets) + delta_log_w[None, None, :], axis=-1
                )

    raw_ll = rna_ll[:, :, :, channels["fold_inv"]] + af_ll[None, :, :, :]
    ll_shift = raw_ll.max(axis=(0, 3), keepdims=True)
    ll_grid = raw_ll - ll_shift
    state_prior = _ploidy_shifted_prior(
        channels["state_prior"],
        channels["folds_un"],
        channels["state_groups"],
        channels["model"],
        channels["dual"],
        baseline_ploidy,
    )
    return ll_grid, ll_shift.squeeze(axis=(0, 3)), state_prior


def _compute_robust_segment_evidence(
    calls, included_indices, islands, options, *, baseline_ploidy: float = 2.0
):
    """Build (Q_mu, B, R_inc, S_unordered) nuisance-marginalized log-likelihoods."""
    channels = _build_evidence_channels(
        calls, included_indices, islands, options, ploidy_grid=(baseline_ploidy,)
    )
    ll_grid, _, state_prior = _assemble_ll_grid(
        channels, baseline_ploidy=baseline_ploidy
    )
    return (
        ll_grid,
        channels["mu_log_w"],
        channels["state_labels"],
        state_prior,
        channels["bc_offset"],
    )


# ---------------------------------------------------------------------------
# Layer 2: Sparse-event state-sharing clone mixture + prior-free abstention
# ---------------------------------------------------------------------------


@njit(cache=True)
def _lse1d(a):
    m = np.max(a)
    if m == -np.inf:
        return -np.inf
    s = 0.0
    for i in range(len(a)):
        s += np.exp(a[i] - m)
    return m + np.log(s)


@njit(cache=True)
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
    log_1m_rho = np.log1p(-rho)
    log_rho = np.log(rho)
    log_w2 = np.log(w2) if w2 > 0 else -np.inf
    log_w3 = np.log(w3) if w3 > 0 else -np.inf
    log_wr = np.log(w_root) if w_root > 0 else -np.inf

    z2 = 0.0
    for a in range(s_count):
        for b in range(a + 1, s_count):
            z2 += prior[a] * prior[b]
    log_z2 = np.log(z2) if z2 > 0 else 0.0

    z3 = 0.0
    if s_count >= 3:
        for a in range(s_count):
            for b in range(a + 1, s_count):
                for c in range(b + 1, s_count):
                    z3 += prior[a] * prior[b] * prior[c]
    log_z3 = np.log(z3) if z3 > 0 else 0.0

    pool = np.zeros((q_count, k_clones, r_count, s_count))
    for b in range(b_count):
        c = z[b]
        for q in range(q_count):
            for r in range(r_count):
                for s in range(s_count):
                    pool[q, c, r, s] += ll_grid[q, b, r, s]

    n_p2 = len(p2)
    n_p3 = len(lw3)
    log_p2 = np.log(p2)
    log_1m_p2 = np.log1p(-p2)
    log_p3 = np.log(p3)

    for r in range(r_count):
        q_l0 = np.empty(q_count)
        q_l1 = np.empty(q_count)
        for q in range(q_count):
            tot = np.zeros(s_count)
            sum_max = 0.0
            for c in range(k_clones):
                cm = -np.inf
                for s in range(s_count):
                    v = pool[q, c, r, s]
                    tot[s] += v
                    if v > cm:
                        cm = v
                sum_max += cm
            q_l0[q] = mu_log_w[q] + _lse1d(tot + log_prior)

            if k_clones == 1 or (sum_max - np.max(tot) < 1.5):
                q_l1[q] = q_l0[q] - 2.0
                continue

            best_state_score = np.full(s_count, -np.inf)
            distinct_modes = np.zeros(s_count, np.int8)
            for c in range(k_clones):
                m_c = np.max(pool[q, c, r])
                arg_c = 0
                best_c = -np.inf
                for s in range(s_count):
                    val = pool[q, c, r, s] - m_c + log_prior[s]
                    if val > best_state_score[s]:
                        best_state_score[s] = val
                    if val > best_c:
                        best_c = val
                        arg_c = s
                distinct_modes[arg_c] = 1

            order = np.argsort(-best_state_score)
            sub_val = -np.inf

            # Branch 1: exact 2-state sharing over top states
            if w2 > 0 and s_count >= 2:
                m2 = min(s_count, 6)
                acc2 = -np.inf
                for ia in range(m2):
                    a = order[ia]
                    for ib in range(ia + 1, m2):
                        b = order[ib]
                        lp_pair = log_prior[a] + log_prior[b] - log_z2
                        acc_p = -np.inf
                        for j in range(n_p2):
                            s_sum = lw2[j]
                            for c in range(k_clones):
                                s_sum += np.logaddexp(
                                    log_1m_p2[j] + pool[q, c, r, a],
                                    log_p2[j] + pool[q, c, r, b],
                                )
                            acc_p = np.logaddexp(acc_p, s_sum)
                        acc2 = np.logaddexp(acc2, lp_pair + acc_p)
                sub_val = np.logaddexp(sub_val, log_w2 + acc2)

            # Branch 2: exact 3-state sharing when >= 3 distinct clone modes exist
            n_modes = 0
            for s in range(s_count):
                n_modes += distinct_modes[s]
            if w3 > 0 and s_count >= 3 and k_clones >= 3 and n_modes >= 3:
                m3 = min(s_count, 5)
                acc3 = -np.inf
                for ia in range(m3):
                    a = order[ia]
                    for ib in range(ia + 1, m3):
                        b = order[ib]
                        for ic in range(ib + 1, m3):
                            d = order[ic]
                            lp_trip = (
                                log_prior[a] + log_prior[b] + log_prior[d] - log_z3
                            )
                            acc_p = -np.inf
                            for j in range(n_p3):
                                s_sum = lw3[j]
                                for c in range(k_clones):
                                    t1 = np.logaddexp(
                                        log_p3[j, 0] + pool[q, c, r, a],
                                        log_p3[j, 1] + pool[q, c, r, b],
                                    )
                                    s_sum += np.logaddexp(
                                        t1, log_p3[j, 2] + pool[q, c, r, d]
                                    )
                                acc_p = np.logaddexp(acc_p, s_sum)
                            acc3 = np.logaddexp(acc3, lp_trip + acc_p)
                sub_val = np.logaddexp(sub_val, log_w3 + acc3)

            # Branch 3: unrestricted cohort-root fallback (supports 4+ genotypes cleanly)
            if w_root > 0:
                root = log_prior.copy()
                for c in range(k_clones):
                    row = pool[q, c, r]
                    top = np.max(row)
                    if top == -np.inf:
                        for s in range(s_count):
                            root[s] = -np.inf
                    else:
                        marg = 0.0
                        for s in range(s_count):
                            marg += np.exp(row[s] - top) * prior[s]
                        for s in range(s_count):
                            val = (1.0 - eta_root) * np.exp(
                                row[s] - top
                            ) + eta_root * marg
                            root[s] += top + np.log(val)
                sub_val = np.logaddexp(sub_val, log_wr + _lse1d(root))

            q_l1[q] = mu_log_w[q] + sub_val

        l0[r] = _lse1d(q_l0)
        l1[r] = _lse1d(q_l1)
        lmix[r] = np.logaddexp(log_1m_rho + l0[r], log_rho + l1[r])
    return l0, l1, lmix


def _canonical(z):
    mapping = {}
    out = np.empty(len(z), dtype=np.int64)
    for i, v in enumerate(z):
        iv = int(v)
        if iv not in mapping:
            mapping[iv] = len(mapping)
        out[i] = mapping[iv]
    return out


def _partition_prior(z, concentration, size_weight):
    counts = np.bincount(z)
    counts = counts[counts > 0]
    return float(
        len(counts) * np.log(concentration) + size_weight * gammaln(counts).sum()
    )


def _fit_partition(ll_grid, mu_log_w, prior, options):
    q_count, b_count, r_count, _ = ll_grid.shape
    log_prior = np.log(prior)
    w2 = options.two_state_weight
    w3 = options.three_state_weight
    w_root = max(0.0, 1.0 - w2 - w3)
    cache = {}

    def evaluate(z):
        zc = _canonical(z)
        key = zc.tobytes()
        if key not in cache:
            k_c = int(zc.max()) + 1
            _, _, lmix = _segment_scores(
                ll_grid,
                mu_log_w,
                log_prior,
                prior,
                zc,
                k_c,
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
            cache[key] = float(lmix.sum()) + _partition_prior(
                zc, options.concentration, options.size_prior_weight
            )
        return cache[key]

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

    def polish(z):
        z = _canonical(z)
        sc = evaluate(z)
        for _ in range(30):
            moved = False
            for b in rng.permutation(b_count):
                k_c = int(z.max()) + 1
                best_sc = sc
                best_z = z
                for g in range(k_c + 1):
                    if g == z[b]:
                        continue
                    v = z.copy()
                    v[b] = g
                    s = evaluate(v)
                    if s > best_sc + 1e-7:
                        best_sc = s
                        best_z = _canonical(v)
                if best_sc > sc + 1e-7:
                    z, sc = best_z, best_sc
                    moved = True
            if not moved:
                break
        return z, sc

    best_z, best_sc = None, -np.inf
    for st in starts:
        z, sc = polish(st)
        for _round in range(20):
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
                k = vc.tobytes()
                if k not in uniq_props:
                    uniq_props[k] = vc
            scored = [(evaluate(v), v) for v in uniq_props.values()]
            scored.sort(key=lambda t: t[0], reverse=True)
            improved = (sc, z)
            for _, v in scored[:8]:
                vp, sp = polish(v)
                if sp > improved[0] + 1e-7:
                    improved = (sp, vp)
            if improved[0] > sc + 1e-7:
                sc, z = improved
            else:
                break
        if sc > best_sc:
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


def _predictive_abstention(ll_grid, mu_log_w, prior, z, barcodes, options):
    """Prior-free leave-one-out predictive clone scoring and abstention."""
    _, b_count, _, _ = ll_grid.shape
    log_prior = np.log(prior)
    log_odds = np.log(options.placement_odds)
    w2 = options.two_state_weight
    w3 = options.three_state_weight
    w_root = max(0.0, 1.0 - w2 - w3)
    k_clones = int(z.max()) + 1

    rows = []
    for b in range(b_count):
        if k_clones == 1:
            rows.append(
                dict(
                    barcode=barcodes[b],
                    fit_group=1,
                    group=1,
                    credible_groups=(1,),
                    clade=(1,),
                    log_margin=np.nan,
                    clade_log_margin=np.nan,
                    status="assigned",
                    is_singleton=(b_count == 1),
                )
            )
            continue

        mask = np.ones(b_count, dtype=bool)
        mask[b] = False
        z_minus = z[mask]
        ll_minus = ll_grid[:, mask]
        present = sorted(set(z_minus.tolist()))
        is_singleton = int(z[b]) not in present

        remap = {g: i for i, g in enumerate(present)}
        z_m_can = np.array([remap[g] for g in z_minus], dtype=np.int64)
        _, _, lmix_m = _segment_scores(
            ll_minus,
            mu_log_w,
            log_prior,
            prior,
            z_m_can,
            len(present),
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

        pred_scores = {}
        for g in present:
            z_try = z.copy()
            z_try[b] = g
            zc = _canonical(z_try)
            _, _, lmix_try = _segment_scores(
                ll_grid,
                mu_log_w,
                log_prior,
                prior,
                zc,
                int(zc.max()) + 1,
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
            pred_scores[g] = float((lmix_try - lmix_m).sum())

        if is_singleton:
            zc = _canonical(z)
            _, _, lmix_try = _segment_scores(
                ll_grid,
                mu_log_w,
                log_prior,
                prior,
                zc,
                int(zc.max()) + 1,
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
            pred_scores[int(z[b])] = float((lmix_try - lmix_m).sum())

        ordered = sorted(pred_scores.items(), key=lambda kv: kv[1], reverse=True)
        best_g, best_s = ordered[0]
        margin = best_s - ordered[1][1]
        credible = tuple(
            sorted(g + 1 for g, s in pred_scores.items() if best_s - s <= log_odds)
        )
        assigned = len(credible) == 1
        rows.append(
            dict(
                barcode=barcodes[b],
                fit_group=int(z[b]) + 1,
                group=(best_g + 1) if assigned else pd.NA,
                credible_groups=credible,
                clade=credible,
                log_margin=float(margin),
                clade_log_margin=float(margin) if assigned else np.nan,
                status="assigned" if assigned else "abstained",
                is_singleton=is_singleton,
            )
        )

    df = pd.DataFrame(rows)
    df["group"] = pd.array(df["group"], dtype="Int64")
    return df


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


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

    if calls.parameters is None:
        raise ValueError(
            "subclonal_mixture requires fitted parameters; use fit_shared_boundaries"
        )
    if calls.kind == "dual" and not isinstance(calls.parameters, Parameters):
        raise ValueError("dual subclonal_mixture requires Parameters")

    working_calls, using_self_ref, ref_diag = _resolve_grouping_calls(calls, options)

    if working_calls.kind == "dual":
        if genes is not None:
            islands = _load_gene_islands(genes, require_spans=False)
        else:
            islands = _bundle_gene_islands(
                working_calls.prepared.bundle
            ) or _load_gene_islands(
                _provenance_genes_path(working_calls), require_spans=False
            )
    else:
        islands = None

    max_fold = float(np.max(working_calls.model.depth_folds))
    if using_self_ref and options.baseline_ploidy_grid is not None:
        cand_ploidies = tuple(
            b0
            for b0 in options.baseline_ploidy_grid
            if abs(b0 - 2.0) < 1e-6 or max_fold >= b0 / 2.0 - 1e-6
        )
        if not cand_ploidies:
            cand_ploidies = (2.0,)
    else:
        cand_ploidies = (2.0,)

    channels = _build_evidence_channels(
        working_calls, included_indices, islands, options, ploidy_grid=cand_ploidies
    )
    mu_log_w = channels["mu_log_w"]
    state_labels = channels["state_labels"]
    bc_offset = channels["bc_offset"]

    def _fit_for_ploidy(b0: float):
        ll_g, ll_sh, sp = _assemble_ll_grid(channels, baseline_ploidy=b0)
        ff = _fit_partition(ll_g, mu_log_w, sp, options)
        if options.structure == "tree":
            f_res = fit_f81_clone_tree(ll_g, mu_log_w, sp, options, init_z=ff["z"])
        else:
            f_res = ff
        unshifted = float(f_res["score"] + float(ll_sh.sum()))
        return b0, ll_g, sp, f_res, unshifted

    ploidy_fits = [_fit_for_ploidy(b0) for b0 in cand_ploidies]
    ploidy_scores = {f"{b0:g}": float(unsh) for b0, _, _, _, unsh in ploidy_fits}
    # Parsimony: prefer diploid (2.0) on near-ties (e.g. clonal 1+1 vs 2+2); require >2 nats
    diploid_entry = next(
        (item for item in ploidy_fits if abs(item[0] - 2.0) < 1e-6), None
    )
    best_entry = max(ploidy_fits, key=lambda item: item[4])
    if (
        diploid_entry is not None
        and best_entry is not diploid_entry
        and (best_entry[4] - diploid_entry[4]) <= 2.0
    ):
        best_entry = diploid_entry

    baseline_ploidy, ll_grid, state_prior, fit, _ = best_entry
    if options.structure == "tree":
        placements = tree_clade_placement(
            ll_grid,
            mu_log_w,
            state_prior,
            fit,
            barcodes,
            placement_odds=options.placement_odds,
        )
        tree_edges = fit["tree_edges"]
        tree_n_nodes = int(fit["n_nodes"])
    else:
        placements = _predictive_abstention(
            ll_grid, mu_log_w, state_prior, fit["z"], barcodes, options
        )
        tree_edges = None
        tree_n_nodes = int(fit["k"])

    seg_df = all_segs[["segment_id", "chromosome", "start", "end"]].copy()
    seg_df["included"] = included_mask
    for col in (
        "log_clonal",
        "log_subclonal",
        "log_bf_subclonal",
        "subclonal_probability",
    ):
        seg_df[col] = np.nan
    seg_df.iloc[included_indices, seg_df.columns.get_loc("log_clonal")] = fit["l0"]
    seg_df.iloc[included_indices, seg_df.columns.get_loc("log_subclonal")] = fit["l1"]
    seg_df.iloc[included_indices, seg_df.columns.get_loc("log_bf_subclonal")] = (
        fit["l1"] - fit["l0"]
    )
    seg_df.iloc[included_indices, seg_df.columns.get_loc("subclonal_probability")] = (
        fit["w"]
    )

    groups = np.array(
        [0 if pd.isna(v) else int(v) for v in placements["group"]], dtype=int
    )
    metadata = {
        "status": "complete",
        "structure": options.structure,
        "options": asdict(options),
        **ref_diag,
        "baseline_ploidy": float(baseline_ploidy),
        "baseline_ploidy_scores": ploidy_scores,
        "locus_units": (
            "gene_islands"
            if (calls.kind == "dual" and islands is not None)
            else ("markers" if calls.kind == "dual" else "counts_only")
        ),
        "state_labels": list(state_labels),
        "state_prior": state_prior.tolist(),
        "barcode_nuclear_offsets": bc_offset.tolist(),
        "objective": float(fit["score"]),
        "n_groups": int(fit["k"]),
        "fit_groups": placements["fit_group"].tolist(),
        "credible_groups": [list(c) for c in placements["credible_groups"]],
        "clades": [list(c) for c in placements["clade"]],
        "placement_status": placements["status"].tolist(),
        "log_margins": [
            None if pd.isna(v) else float(v) for v in placements["log_margin"]
        ],
        "clade_log_margins": [
            None if pd.isna(v) else float(v) for v in placements["clade_log_margin"]
        ],
        "subclonal_segments": int((fit["w"] > 0.5).sum()),
        "region_filter": "all",
        "support_kind": "unavailable",
    }
    if tree_edges is not None:
        metadata["tree_n_nodes"] = tree_n_nodes
        metadata["tree_edges"] = tree_edges.to_dict(orient="records")
    grouping = cls(
        calls=calls,
        groups=groups,
        method="subclonal_mixture",
        support=np.full(b_count, np.nan),
        metadata=metadata,
    )
    if out is not None:
        grouping.save(out)
    return SubclonalMixtureResult(
        placements=placements,
        segments=seg_df,
        grouping=grouping,
        objective=float(fit["score"]),
        n_groups=int(fit["k"]),
        options=options,
        tree_edges=tree_edges,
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
        method_options=asdict(options),
        region_filter="all",
        grouping_scope="all_nuclear_segments",
        support_kind="unavailable",
    )
    if out is not None:
        grouping.save(out)
    return grouping
