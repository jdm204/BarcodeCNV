"""Layer 2: Clone-tree and subclonal-mixture grouping on joint-cut segments.

Consumes Layer-1 nuisance-marginalised segment log-likelihoods from
``segment_evidence.py`` and fits either an unrooted reversible Felsenstein-1981
variational-Bayes clone tree (with hierarchical clade placement) or an optional
flat clonal-vs-subclonal state-sharing mixture.
"""

import hashlib
import logging
import math
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, fields

import numpy as np
import pandas as pd
from numba import config as numba_config
from numba import get_num_threads, njit, prange, set_num_threads
from scipy.special import gammaln, logsumexp

from ..calling.depth_controls import DepthOptions
from ..calling.model import Parameters
from ..calling.shared_boundary_result import SharedBoundaryResult
from ..genome import MITOCHONDRIAL_CHROMOSOMES, normalize_chromosome
from ..io.stages import (
    CloneGroupingResult,
    CountsCloneGroupingResult,
    DualCloneGroupingResult,
)
from .clone_tree import (
    _reorder_partition_and_tree,
    _tree_partition_prior,
    fit_f81_clone_tree,
    score_tree_vb,
    tree_clade_placement,
)
from .segment_evidence import (
    _LW2,
    _LW3,
    _P2,
    _P3,
    _assemble_ll_grid,
    _build_evidence_channels,
    _bundle_gene_islands,
    _estimate_reference_alpha,
    _load_gene_islands,
    _provenance_genes_path,
    _resolve_grouping_calls,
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
      gene_island_pad_bp: Flanking window (bp) attaching nearby UTR/intronic
          SNPs to their nearest gene island without merging distinct genes
          (default 25_000).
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
    gene_island_pad_bp: int = 25_000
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
    exclude_chromosomes: tuple[str, ...] = MITOCHONDRIAL_CHROMOSOMES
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
        _int("gene_island_pad_bp", self.gene_island_pad_bp, 0)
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
# Layer 2: Sparse-event state-sharing clone mixture + prior-free abstention
# ---------------------------------------------------------------------------


@contextmanager
def _numba_threads(threads: int):
    workers = max(1, int(threads))
    previous = get_num_threads()
    max_allowed = int(numba_config.NUMBA_NUM_THREADS)
    target = min(workers, max_allowed)
    if target != previous:
        set_num_threads(target)
        try:
            yield target
        finally:
            set_num_threads(previous)
    else:
        yield target


@njit(cache=True, nogil=True)
def _lse1d(a):
    m = -np.inf
    for i in range(len(a)):
        if a[i] > m:
            m = a[i]
    if not np.isfinite(m):
        return -np.inf
    s = 0.0
    for i in range(len(a)):
        s += math.exp(a[i] - m)
    return m + math.log(s)


@njit(cache=True, nogil=True)
def _lae(a, b):
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    if a > b:
        d = b - a
        return a if d < -45.0 else a + math.log1p(math.exp(d))
    d = a - b
    return b if d < -45.0 else b + math.log1p(math.exp(d))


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
                    for c in range(k_clones):
                        xa = pool_r[q, c, a]
                        xb = pool_r[q, c, b]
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
        n_modes = 0
        for s in range(s_count):
            n_modes += distinct_modes[s]
        if w3 > 0.0 and s_count >= 3 and k_clones >= 3 and n_modes >= 3:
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
                        for c in range(k_clones):
                            xa = pool_r[q, c, a]
                            xb = pool_r[q, c, b]
                            xd = pool_r[q, c, d_st]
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
            for c in range(k_clones):
                _root_clone_terms(pool_r[q, c], prior, eta_root, root_c)
                for s in range(s_count):
                    root[s] += root_c[s]
            sub_val = _lae(sub_val, log_wr + _lse1d(root))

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
    sub_val = -np.inf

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
                for c in range(new_k):
                    xa = mod[c, a]
                    xb = mod[c, b]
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

    if w3 > 0.0 and s_count >= 3 and new_k >= 3 and n_modes >= 3:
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
                    for c in range(new_k):
                        xa = mod[c, a]
                        xb = mod[c, b]
                        xd = mod[c, d_st]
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

    if w_root > 0.0:
        for s in range(s_count):
            root[s] = log_prior[s]
        for c in range(new_k):
            _root_clone_terms(mod[c], prior, eta_root, root_c)
            for s in range(s_count):
                root[s] += root_c[s]
        sub_val = _lae(sub_val, log_wr + _lse1d(root))

    return sub_val


@njit(cache=True, nogil=True)
def _polish_partition_numba(
    ll_brqs,  # (B, R, Q, S)
    z_init,  # (B,) int64 canonical
    perms,  # (max_sweeps, B) int64
    conc_log,
    size_w,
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
    init_sc,
):
    """Compiled coordinate-ascent polish with cross-barcode cached clone sums."""
    b_count, r_count, q_count, s_count = ll_brqs.shape
    max_sweeps = perms.shape[0]
    z = z_init.copy()
    k_c = 0
    for b in range(b_count):
        if z[b] + 1 > k_c:
            k_c = z[b] + 1
    if b_count <= 1:
        return z, init_sc

    n_p2 = len(p2)
    n_p3 = len(lw3)
    m2 = min(s_count, 6)
    n_pairs = max(1, (m2 * (m2 - 1)) // 2)
    m3 = min(s_count, 5)
    n_triples = max(1, (m3 * (m3 - 1) * (m3 - 2)) // 6)

    cap_k = min(b_count, max(k_c + 12, 16))
    counts = np.zeros(cap_k, dtype=np.int64)
    pool = np.zeros((r_count, q_count, cap_k, s_count), dtype=np.float64)
    for b in range(b_count):
        c = z[b]
        counts[c] += 1
        for r in range(r_count):
            for q in range(q_count):
                for s in range(s_count):
                    pool[r, q, c, s] += ll_brqs[b, r, q, s]

    # Partition-invariant totals (tot, mx_tot, q_l0, l0_r) computed ONCE
    mx_tot = np.empty((r_count, q_count))
    q_l0 = np.empty((r_count, q_count))
    l0_r_arr = np.empty(r_count)
    tot_tmp = np.empty(s_count)
    for r in range(r_count):
        for q in range(q_count):
            for s in range(s_count):
                tot_tmp[s] = 0.0
            for c in range(k_c):
                for s in range(s_count):
                    tot_tmp[s] += pool[r, q, c, s]
            mt = -np.inf
            ml0 = -np.inf
            for s in range(s_count):
                if tot_tmp[s] > mt:
                    mt = tot_tmp[s]
                v = tot_tmp[s] + log_prior[s]
                if v > ml0:
                    ml0 = v
            mx_tot[r, q] = mt
            if np.isfinite(ml0):
                ss = 0.0
                for s in range(s_count):
                    ss += math.exp(tot_tmp[s] + log_prior[s] - ml0)
                q_l0[r, q] = mu_log_w[q] + ml0 + math.log(ss)
            else:
                q_l0[r, q] = -np.inf
        l0_r_arr[r] = _lse1d(q_l0[r])

    # Cached per-(r, q) base state across non-moving barcodes
    dirty_rq = np.ones((r_count, q_count), dtype=np.int8)
    has_terms2_rq = np.zeros((r_count, q_count), dtype=np.int8)
    has_terms3_rq = np.zeros((r_count, q_count), dtype=np.int8)
    has_base2_rq = np.zeros((r_count, q_count), dtype=np.int8)
    has_base3_rq = np.zeros((r_count, q_count), dtype=np.int8)
    has_root_rq = np.zeros((r_count, q_count), dtype=np.int8)

    clone_max = np.empty((r_count, q_count, cap_k))
    clone_arg = np.empty((r_count, q_count, cap_k), dtype=np.int64)
    sum_max_rq = np.empty((r_count, q_count))
    base_order_rq = np.empty((r_count, q_count, s_count), dtype=np.int64)
    base_mask2_rq = np.zeros((r_count, q_count), dtype=np.int64)

    pair_a_rq = np.empty((r_count, q_count, n_pairs), dtype=np.int64)
    pair_b_rq = np.empty((r_count, q_count, n_pairs), dtype=np.int64)
    pair_lp_rq = np.empty((r_count, q_count, n_pairs))
    term2_rq = np.empty((r_count, q_count, cap_k, n_pairs, n_p2))
    sum2_rq = np.empty((r_count, q_count, n_pairs, n_p2))

    trip_a_rq = np.empty((r_count, q_count, n_triples), dtype=np.int64)
    trip_b_rq = np.empty((r_count, q_count, n_triples), dtype=np.int64)
    trip_d_rq = np.empty((r_count, q_count, n_triples), dtype=np.int64)
    trip_lp_rq = np.empty((r_count, q_count, n_triples))
    term3_rq = np.empty((r_count, q_count, cap_k, n_triples, n_p3))
    sum3_rq = np.empty((r_count, q_count, n_triples, n_p3))

    term_root_rq = np.empty((r_count, q_count, cap_k, s_count))
    sum_root_rq = np.empty((r_count, q_count, s_count))

    # Tiny reusable scratch buffers (allocated ONCE per polish!)
    base_score = np.empty(s_count)
    new_score = np.empty(s_count)
    new_order = np.empty(s_count, dtype=np.int64)
    distinct_modes = np.empty(s_count, dtype=np.int8)
    row_old = np.empty(s_count)
    row_tgt = np.empty(s_count)
    sum2_adj = np.empty((n_pairs, n_p2))
    t2_tmp = np.empty(n_p2)
    sum3_adj = np.empty((n_triples, n_p3))
    t3_tmp = np.empty(n_p3)
    sum_root_adj = np.empty(s_count)
    tr_tmp = np.empty(s_count)
    new_sum_max = np.empty(cap_k + 1)
    q_l1 = np.empty((cap_k + 1, q_count))
    lmix_totals = np.empty(cap_k + 1)

    sc = init_sc
    base_prior = k_c * conc_log
    for c in range(k_c):
        base_prior += size_w * math.lgamma(float(counts[c]))

    for sw in range(max_sweeps):
        moved = False
        for bi in range(b_count):
            b = perms[sw, bi]
            old_c = z[b]
            old_size = counts[old_c]
            n_targets = k_c if old_size == 1 else k_c + 1
            for g in range(n_targets):
                lmix_totals[g] = 0.0

            for r in range(r_count):
                for q in range(q_count):
                    if dirty_rq[r, q] != 0:
                        smax = 0.0
                        for s in range(s_count):
                            base_score[s] = -np.inf
                        for c in range(k_c):
                            cm = -np.inf
                            for s in range(s_count):
                                v = pool[r, q, c, s]
                                if v > cm:
                                    cm = v
                            clone_max[r, q, c] = cm
                            smax += cm
                            bc = -np.inf
                            ac = 0
                            for s in range(s_count):
                                val = pool[r, q, c, s] - cm + log_prior[s]
                                if val > base_score[s]:
                                    base_score[s] = val
                                if val > bc:
                                    bc = val
                                    ac = s
                            clone_arg[r, q, c] = ac
                        sum_max_rq[r, q] = smax
                        _argsort_desc_stable(base_score, base_order_rq[r, q])
                        bm2 = np.int64(0)
                        for i in range(m2):
                            bm2 |= np.int64(1) << base_order_rq[r, q, i]
                        base_mask2_rq[r, q] = bm2
                        dirty_rq[r, q] = 0
                        has_terms2_rq[r, q] = 0
                        has_terms3_rq[r, q] = 0

                    mtot = mx_tot[r, q]
                    ql0 = q_l0[r, q]

                    max_old = -np.inf
                    arg_old = 0
                    best_old_v = -np.inf
                    if old_size > 1:
                        for s in range(s_count):
                            v = pool[r, q, old_c, s] - ll_brqs[b, r, q, s]
                            row_old[s] = v
                            if v > max_old:
                                max_old = v
                        for s in range(s_count):
                            val = row_old[s] - max_old + log_prior[s]
                            if val > best_old_v:
                                best_old_v = val
                                arg_old = s

                    any_sub = False
                    base_max_less_old = (
                        sum_max_rq[r, q]
                        - clone_max[r, q, old_c]
                        + (0.0 if old_size == 1 else max_old)
                    )
                    for g in range(n_targets):
                        if g == old_c:
                            new_sum_max[g] = -np.inf
                            q_l1[g, q] = ql0 - 2.0
                            continue
                        new_k = (
                            k_c - 1 if old_size == 1 else (k_c + 1 if g == k_c else k_c)
                        )
                        if new_k <= 1:
                            new_sum_max[g] = mtot
                            q_l1[g, q] = ql0 - 2.0
                            continue
                        mt = -np.inf
                        if g < k_c:
                            for s in range(s_count):
                                v = pool[r, q, g, s] + ll_brqs[b, r, q, s]
                                if v > mt:
                                    mt = v
                            nsm = base_max_less_old - clone_max[r, q, g] + mt
                        else:
                            for s in range(s_count):
                                v = ll_brqs[b, r, q, s]
                                if v > mt:
                                    mt = v
                            nsm = base_max_less_old + mt
                        new_sum_max[g] = nsm
                        if nsm - mtot >= 1.5:
                            any_sub = True
                        else:
                            q_l1[g, q] = ql0 - 2.0

                    if not any_sub:
                        continue

                    # Lazily populate cross-barcode cached 2-state + root sums for (r, q)
                    if has_terms2_rq[r, q] == 0:
                        hb2 = 1 if (w2 > 0.0 and s_count >= 2) else 0
                        if hb2 != 0:
                            pi = 0
                            for ia in range(m2):
                                a = base_order_rq[r, q, ia]
                                for ib in range(ia + 1, m2):
                                    b_st = base_order_rq[r, q, ib]
                                    pair_a_rq[r, q, pi] = a
                                    pair_b_rq[r, q, pi] = b_st
                                    pair_lp_rq[r, q, pi] = (
                                        log_prior[a] + log_prior[b_st] - log_z2
                                    )
                                    for j in range(n_p2):
                                        sum2_rq[r, q, pi, j] = lw2[j]
                                    for c in range(k_c):
                                        _pair_clone_terms(
                                            pool[r, q, c, a],
                                            pool[r, q, c, b_st],
                                            p2,
                                            one_m_p2,
                                            log_p2,
                                            log_1m_p2,
                                            term2_rq[r, q, c, pi],
                                        )
                                        for j in range(n_p2):
                                            sum2_rq[r, q, pi, j] += term2_rq[
                                                r, q, c, pi, j
                                            ]
                                    if not np.isfinite(sum2_rq[r, q, pi, 0]):
                                        hb2 = 0
                                    pi += 1
                        has_base2_rq[r, q] = hb2

                        hbr = 1 if w_root > 0.0 else 0
                        if hbr != 0:
                            for s in range(s_count):
                                sum_root_rq[r, q, s] = log_prior[s]
                            for c in range(k_c):
                                _root_clone_terms(
                                    pool[r, q, c],
                                    prior,
                                    eta_root,
                                    term_root_rq[r, q, c],
                                )
                                for s in range(s_count):
                                    sum_root_rq[r, q, s] += term_root_rq[r, q, c, s]
                            if not np.isfinite(sum_root_rq[r, q, 0]):
                                hbr = 0
                        has_root_rq[r, q] = hbr
                        has_terms2_rq[r, q] = 1

                    # Adjust cached 2-state + root sums for removing barcode b from old_c
                    hb2 = has_base2_rq[r, q] != 0
                    if hb2:
                        for pi in range(n_pairs):
                            if old_size > 1:
                                _pair_clone_terms(
                                    row_old[pair_a_rq[r, q, pi]],
                                    row_old[pair_b_rq[r, q, pi]],
                                    p2,
                                    one_m_p2,
                                    log_p2,
                                    log_1m_p2,
                                    t2_tmp,
                                )
                                for j in range(n_p2):
                                    sum2_adj[pi, j] = (
                                        sum2_rq[r, q, pi, j]
                                        - term2_rq[r, q, old_c, pi, j]
                                        + t2_tmp[j]
                                    )
                            else:
                                for j in range(n_p2):
                                    sum2_adj[pi, j] = (
                                        sum2_rq[r, q, pi, j]
                                        - term2_rq[r, q, old_c, pi, j]
                                    )
                            if not np.isfinite(sum2_adj[pi, 0]):
                                hb2 = False

                    hbr = has_root_rq[r, q] != 0
                    if hbr:
                        if old_size > 1:
                            _root_clone_terms(row_old, prior, eta_root, tr_tmp)
                            for s in range(s_count):
                                sum_root_adj[s] = (
                                    sum_root_rq[r, q, s]
                                    - term_root_rq[r, q, old_c, s]
                                    + tr_tmp[s]
                                )
                        else:
                            for s in range(s_count):
                                sum_root_adj[s] = (
                                    sum_root_rq[r, q, s] - term_root_rq[r, q, old_c, s]
                                )
                        if not np.isfinite(sum_root_adj[0]):
                            hbr = False

                    sum3_adj_ready = False
                    hb3 = False
                    bm2_base = base_mask2_rq[r, q]

                    for g in range(n_targets):
                        if g == old_c or new_sum_max[g] - mtot < 1.5:
                            continue
                        new_k = (
                            k_c - 1 if old_size == 1 else (k_c + 1 if g == k_c else k_c)
                        )
                        if new_k <= 1:
                            continue
                        mt = -np.inf
                        if g < k_c:
                            for s in range(s_count):
                                v = pool[r, q, g, s] + ll_brqs[b, r, q, s]
                                row_tgt[s] = v
                                if v > mt:
                                    mt = v
                        else:
                            for s in range(s_count):
                                v = ll_brqs[b, r, q, s]
                                row_tgt[s] = v
                                if v > mt:
                                    mt = v

                        for s in range(s_count):
                            new_score[s] = -np.inf
                            distinct_modes[s] = 0
                        for c in range(k_c):
                            if c == old_c or c == g:
                                continue
                            mc = clone_max[r, q, c]
                            for s in range(s_count):
                                val = pool[r, q, c, s] - mc + log_prior[s]
                                if val > new_score[s]:
                                    new_score[s] = val
                            distinct_modes[clone_arg[r, q, c]] = 1
                        if old_size > 1:
                            for s in range(s_count):
                                val = row_old[s] - max_old + log_prior[s]
                                if val > new_score[s]:
                                    new_score[s] = val
                            distinct_modes[arg_old] = 1
                        bt = -np.inf
                        at = 0
                        for s in range(s_count):
                            val = row_tgt[s] - mt + log_prior[s]
                            if val > new_score[s]:
                                new_score[s] = val
                            if val > bt:
                                bt = val
                                at = s
                        distinct_modes[at] = 1
                        n_modes = 0
                        for s in range(s_count):
                            n_modes += distinct_modes[s]

                        _argsort_desc_stable(new_score, new_order)

                        # 2-state Gauss-Legendre quadrature is symmetric in (a, b), so
                        # unordered set equality via bitmask preserves exact 2-state scores.
                        if s_count <= 62:
                            m2_new = np.int64(0)
                            for i in range(m2):
                                m2_new |= np.int64(1) << new_order[i]
                            same_m2 = hb2 and (m2_new == bm2_base)
                        else:
                            same_m2 = hb2
                            if same_m2:
                                for i in range(m2):
                                    if new_order[i] != base_order_rq[r, q, i]:
                                        same_m2 = False
                                        break

                        need_3 = (
                            w3 > 0.0 and s_count >= 3 and new_k >= 3 and n_modes >= 3
                        )
                        same_m3 = False
                        if need_3:
                            # 3-state Duffy quadrature is asymmetric across (a, b, d), so
                            # cached 3-state terms are valid only when shortlist order matches.
                            match3 = True
                            for i in range(m3):
                                if new_order[i] != base_order_rq[r, q, i]:
                                    match3 = False
                                    break
                            if match3:
                                # Lazily build 3-state cache only if a target actually needs it
                                if has_terms3_rq[r, q] == 0:
                                    hb3_init = 1
                                    ti = 0
                                    for ia in range(m3):
                                        a = base_order_rq[r, q, ia]
                                        for ib in range(ia + 1, m3):
                                            b_st = base_order_rq[r, q, ib]
                                            for ic in range(ib + 1, m3):
                                                d_st = base_order_rq[r, q, ic]
                                                trip_a_rq[r, q, ti] = a
                                                trip_b_rq[r, q, ti] = b_st
                                                trip_d_rq[r, q, ti] = d_st
                                                trip_lp_rq[r, q, ti] = (
                                                    log_prior[a]
                                                    + log_prior[b_st]
                                                    + log_prior[d_st]
                                                    - log_z3
                                                )
                                                for j in range(n_p3):
                                                    sum3_rq[r, q, ti, j] = lw3[j]
                                                for c in range(k_c):
                                                    _triple_clone_terms(
                                                        pool[r, q, c, a],
                                                        pool[r, q, c, b_st],
                                                        pool[r, q, c, d_st],
                                                        p3,
                                                        log_p3,
                                                        term3_rq[r, q, c, ti],
                                                    )
                                                    for j in range(n_p3):
                                                        sum3_rq[r, q, ti, j] += (
                                                            term3_rq[r, q, c, ti, j]
                                                        )
                                                if not np.isfinite(
                                                    sum3_rq[r, q, ti, 0]
                                                ):
                                                    hb3_init = 0
                                                ti += 1
                                    has_base3_rq[r, q] = hb3_init
                                    has_terms3_rq[r, q] = 1
                                if not sum3_adj_ready:
                                    hb3 = has_base3_rq[r, q] != 0
                                    if hb3:
                                        for ti in range(n_triples):
                                            if old_size > 1:
                                                _triple_clone_terms(
                                                    row_old[trip_a_rq[r, q, ti]],
                                                    row_old[trip_b_rq[r, q, ti]],
                                                    row_old[trip_d_rq[r, q, ti]],
                                                    p3,
                                                    log_p3,
                                                    t3_tmp,
                                                )
                                                for j in range(n_p3):
                                                    sum3_adj[ti, j] = (
                                                        sum3_rq[r, q, ti, j]
                                                        - term3_rq[r, q, old_c, ti, j]
                                                        + t3_tmp[j]
                                                    )
                                            else:
                                                for j in range(n_p3):
                                                    sum3_adj[ti, j] = (
                                                        sum3_rq[r, q, ti, j]
                                                        - term3_rq[r, q, old_c, ti, j]
                                                    )
                                            if not np.isfinite(sum3_adj[ti, 0]):
                                                hb3 = False
                                    sum3_adj_ready = True
                                same_m3 = hb3

                        if (
                            (not (w2 > 0.0 and s_count >= 2) or same_m2)
                            and (not need_3 or same_m3)
                            and (not (w_root > 0.0) or hbr)
                        ):
                            sub_val = -np.inf
                            if w2 > 0.0 and s_count >= 2:
                                acc2 = -np.inf
                                for pi in range(n_pairs):
                                    _pair_clone_terms(
                                        row_tgt[pair_a_rq[r, q, pi]],
                                        row_tgt[pair_b_rq[r, q, pi]],
                                        p2,
                                        one_m_p2,
                                        log_p2,
                                        log_1m_p2,
                                        t2_tmp,
                                    )
                                    if g < k_c:
                                        for j in range(n_p2):
                                            t2_tmp[j] = (
                                                sum2_adj[pi, j]
                                                - term2_rq[r, q, g, pi, j]
                                                + t2_tmp[j]
                                            )
                                    else:
                                        for j in range(n_p2):
                                            t2_tmp[j] = sum2_adj[pi, j] + t2_tmp[j]
                                    acc2 = _lae(
                                        acc2, pair_lp_rq[r, q, pi] + _lse1d(t2_tmp)
                                    )
                                sub_val = _lae(sub_val, log_w2 + acc2)

                            if need_3:
                                acc3 = -np.inf
                                for ti in range(n_triples):
                                    _triple_clone_terms(
                                        row_tgt[trip_a_rq[r, q, ti]],
                                        row_tgt[trip_b_rq[r, q, ti]],
                                        row_tgt[trip_d_rq[r, q, ti]],
                                        p3,
                                        log_p3,
                                        t3_tmp,
                                    )
                                    if g < k_c:
                                        for j in range(n_p3):
                                            t3_tmp[j] = (
                                                sum3_adj[ti, j]
                                                - term3_rq[r, q, g, ti, j]
                                                + t3_tmp[j]
                                            )
                                    else:
                                        for j in range(n_p3):
                                            t3_tmp[j] = sum3_adj[ti, j] + t3_tmp[j]
                                    acc3 = _lae(
                                        acc3, trip_lp_rq[r, q, ti] + _lse1d(t3_tmp)
                                    )
                                sub_val = _lae(sub_val, log_w3 + acc3)

                            if w_root > 0.0:
                                _root_clone_terms(row_tgt, prior, eta_root, tr_tmp)
                                if g < k_c:
                                    for s in range(s_count):
                                        tr_tmp[s] = (
                                            sum_root_adj[s]
                                            - term_root_rq[r, q, g, s]
                                            + tr_tmp[s]
                                        )
                                else:
                                    for s in range(s_count):
                                        tr_tmp[s] = sum_root_adj[s] + tr_tmp[s]
                                sub_val = _lae(sub_val, log_wr + _lse1d(tr_tmp))
                            q_l1[g, q] = mu_log_w[q] + sub_val
                        else:
                            sub_val = _score_single_segment_move_exact(
                                pool[r, q, :k_c],
                                row_old,
                                row_tgt,
                                old_c,
                                g,
                                old_size,
                                k_c,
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
                                new_order,
                                n_modes,
                                new_k,
                            )
                            q_l1[g, q] = mu_log_w[q] + sub_val

                l0_r = l0_r_arr[r]
                for g in range(n_targets):
                    if g != old_c:
                        l1_r = _lse1d(q_l1[g])
                        lmix_totals[g] += _lae(log_1m_rho + l0_r, log_rho + l1_r)

            best_sc = sc
            best_g = -1
            lg_old = math.lgamma(float(old_size))
            lg_old_m1 = math.lgamma(float(old_size - 1)) if old_size > 1 else 0.0
            for g in range(n_targets):
                if g == old_c:
                    continue
                if old_size == 1:
                    cnt_g = float(counts[g])
                    prior_g = (
                        base_prior
                        - conc_log
                        + size_w * (math.lgamma(cnt_g + 1.0) - math.lgamma(cnt_g))
                    )
                elif g < k_c:
                    cnt_g = float(counts[g])
                    prior_g = base_prior + size_w * (
                        (lg_old_m1 - lg_old)
                        + (math.lgamma(cnt_g + 1.0) - math.lgamma(cnt_g))
                    )
                else:
                    prior_g = base_prior + conc_log + size_w * (lg_old_m1 - lg_old)
                cand_sc = lmix_totals[g] + prior_g
                if cand_sc > best_sc + 1e-7:
                    best_sc = cand_sc
                    best_g = g

            if best_g != -1:
                if old_size == 1:
                    for r in range(r_count):
                        for q in range(q_count):
                            for s in range(s_count):
                                pool[r, q, best_g, s] += ll_brqs[b, r, q, s]
                    counts[best_g] += 1
                    z[b] = best_g
                    if old_c < k_c - 1:
                        for c in range(old_c, k_c - 1):
                            counts[c] = counts[c + 1]
                            for r in range(r_count):
                                for q in range(q_count):
                                    for s in range(s_count):
                                        pool[r, q, c, s] = pool[r, q, c + 1, s]
                        for b2 in range(b_count):
                            if z[b2] > old_c:
                                z[b2] -= 1
                    counts[k_c - 1] = 0
                    k_c -= 1
                    for r in range(r_count):
                        for q in range(q_count):
                            dirty_rq[r, q] = 1
                elif best_g == k_c:
                    if k_c >= cap_k:
                        new_cap = min(b_count, cap_k * 2)
                        new_counts = np.zeros(new_cap, dtype=np.int64)
                        new_counts[:cap_k] = counts
                        counts = new_counts
                        new_pool = np.zeros(
                            (r_count, q_count, new_cap, s_count), dtype=np.float64
                        )
                        new_pool[:, :, :cap_k, :] = pool
                        pool = new_pool
                        clone_max = np.empty((r_count, q_count, new_cap))
                        clone_arg = np.empty(
                            (r_count, q_count, new_cap), dtype=np.int64
                        )
                        term2_rq = np.empty((r_count, q_count, new_cap, n_pairs, n_p2))
                        term3_rq = np.empty(
                            (r_count, q_count, new_cap, n_triples, n_p3)
                        )
                        term_root_rq = np.empty((r_count, q_count, new_cap, s_count))
                        new_sum_max = np.empty(new_cap + 1)
                        q_l1 = np.empty((new_cap + 1, q_count))
                        lmix_totals = np.empty(new_cap + 1)
                        cap_k = new_cap
                    for r in range(r_count):
                        for q in range(q_count):
                            for s in range(s_count):
                                pool[r, q, old_c, s] -= ll_brqs[b, r, q, s]
                                pool[r, q, k_c, s] = ll_brqs[b, r, q, s]
                    counts[old_c] -= 1
                    counts[k_c] = 1
                    z[b] = k_c
                    k_c += 1
                    for r in range(r_count):
                        for q in range(q_count):
                            dirty_rq[r, q] = 1
                else:
                    for r in range(r_count):
                        for q in range(q_count):
                            for s in range(s_count):
                                pool[r, q, old_c, s] -= ll_brqs[b, r, q, s]
                                pool[r, q, best_g, s] += ll_brqs[b, r, q, s]
                            if dirty_rq[r, q] == 0:
                                # Update only old_c and best_g in place (O(1) clones!)
                                cm_o = -np.inf
                                cm_g = -np.inf
                                for s in range(s_count):
                                    vo = pool[r, q, old_c, s]
                                    if vo > cm_o:
                                        cm_o = vo
                                    vg = pool[r, q, best_g, s]
                                    if vg > cm_g:
                                        cm_g = vg
                                sum_max_rq[r, q] += (cm_o - clone_max[r, q, old_c]) + (
                                    cm_g - clone_max[r, q, best_g]
                                )
                                clone_max[r, q, old_c] = cm_o
                                clone_max[r, q, best_g] = cm_g
                                bo = -np.inf
                                ao = 0
                                bg = -np.inf
                                ag = 0
                                for s in range(s_count):
                                    vo = pool[r, q, old_c, s] - cm_o + log_prior[s]
                                    if vo > bo:
                                        bo = vo
                                        ao = s
                                    vg = pool[r, q, best_g, s] - cm_g + log_prior[s]
                                    if vg > bg:
                                        bg = vg
                                        ag = s
                                clone_arg[r, q, old_c] = ao
                                clone_arg[r, q, best_g] = ag
                                # Recompute base_order_rq and check 2-state set / 3-state order
                                for s in range(s_count):
                                    base_score[s] = -np.inf
                                for c in range(k_c):
                                    mc = clone_max[r, q, c]
                                    for s in range(s_count):
                                        val = pool[r, q, c, s] - mc + log_prior[s]
                                        if val > base_score[s]:
                                            base_score[s] = val
                                _argsort_desc_stable(base_score, new_order)
                                same_order3 = True
                                for i in range(m3):
                                    if new_order[i] != base_order_rq[r, q, i]:
                                        same_order3 = False
                                        break
                                for s in range(s_count):
                                    base_order_rq[r, q, s] = new_order[s]
                                bm2 = np.int64(0)
                                for i in range(m2):
                                    bm2 |= np.int64(1) << base_order_rq[r, q, i]

                                if (
                                    has_terms2_rq[r, q] != 0
                                    and s_count <= 62
                                    and bm2 == base_mask2_rq[r, q]
                                ):
                                    if has_base2_rq[r, q] != 0:
                                        ok2 = 1
                                        for pi in range(n_pairs):
                                            a = pair_a_rq[r, q, pi]
                                            b_st = pair_b_rq[r, q, pi]
                                            _pair_clone_terms(
                                                pool[r, q, old_c, a],
                                                pool[r, q, old_c, b_st],
                                                p2,
                                                one_m_p2,
                                                log_p2,
                                                log_1m_p2,
                                                t2_tmp,
                                            )
                                            for j in range(n_p2):
                                                sum2_rq[r, q, pi, j] += (
                                                    t2_tmp[j]
                                                    - term2_rq[r, q, old_c, pi, j]
                                                )
                                                term2_rq[r, q, old_c, pi, j] = t2_tmp[j]
                                            _pair_clone_terms(
                                                pool[r, q, best_g, a],
                                                pool[r, q, best_g, b_st],
                                                p2,
                                                one_m_p2,
                                                log_p2,
                                                log_1m_p2,
                                                t2_tmp,
                                            )
                                            for j in range(n_p2):
                                                sum2_rq[r, q, pi, j] += (
                                                    t2_tmp[j]
                                                    - term2_rq[r, q, best_g, pi, j]
                                                )
                                                term2_rq[r, q, best_g, pi, j] = t2_tmp[
                                                    j
                                                ]
                                            if not np.isfinite(sum2_rq[r, q, pi, 0]):
                                                ok2 = 0
                                        has_base2_rq[r, q] = ok2
                                    if has_root_rq[r, q] != 0:
                                        _root_clone_terms(
                                            pool[r, q, old_c], prior, eta_root, tr_tmp
                                        )
                                        for s in range(s_count):
                                            sum_root_rq[r, q, s] += (
                                                tr_tmp[s] - term_root_rq[r, q, old_c, s]
                                            )
                                            term_root_rq[r, q, old_c, s] = tr_tmp[s]
                                        _root_clone_terms(
                                            pool[r, q, best_g], prior, eta_root, tr_tmp
                                        )
                                        for s in range(s_count):
                                            sum_root_rq[r, q, s] += (
                                                tr_tmp[s]
                                                - term_root_rq[r, q, best_g, s]
                                            )
                                            term_root_rq[r, q, best_g, s] = tr_tmp[s]
                                        if not np.isfinite(sum_root_rq[r, q, 0]):
                                            has_root_rq[r, q] = 0
                                else:
                                    has_terms2_rq[r, q] = 0

                                if has_terms3_rq[r, q] != 0 and same_order3:
                                    if has_base3_rq[r, q] != 0:
                                        ok3 = 1
                                        for ti in range(n_triples):
                                            a = trip_a_rq[r, q, ti]
                                            b_st = trip_b_rq[r, q, ti]
                                            d_st = trip_d_rq[r, q, ti]
                                            _triple_clone_terms(
                                                pool[r, q, old_c, a],
                                                pool[r, q, old_c, b_st],
                                                pool[r, q, old_c, d_st],
                                                p3,
                                                log_p3,
                                                t3_tmp,
                                            )
                                            for j in range(n_p3):
                                                sum3_rq[r, q, ti, j] += (
                                                    t3_tmp[j]
                                                    - term3_rq[r, q, old_c, ti, j]
                                                )
                                                term3_rq[r, q, old_c, ti, j] = t3_tmp[j]
                                            _triple_clone_terms(
                                                pool[r, q, best_g, a],
                                                pool[r, q, best_g, b_st],
                                                pool[r, q, best_g, d_st],
                                                p3,
                                                log_p3,
                                                t3_tmp,
                                            )
                                            for j in range(n_p3):
                                                sum3_rq[r, q, ti, j] += (
                                                    t3_tmp[j]
                                                    - term3_rq[r, q, best_g, ti, j]
                                                )
                                                term3_rq[r, q, best_g, ti, j] = t3_tmp[
                                                    j
                                                ]
                                            if not np.isfinite(sum3_rq[r, q, ti, 0]):
                                                ok3 = 0
                                        has_base3_rq[r, q] = ok3
                                else:
                                    has_terms3_rq[r, q] = 0

                                base_mask2_rq[r, q] = bm2
                    counts[old_c] -= 1
                    counts[best_g] += 1
                    z[b] = best_g
                sc = best_sc
                base_prior = k_c * conc_log
                for c in range(k_c):
                    base_prior += size_w * math.lgamma(float(counts[c]))
                moved = True
        if not moved:
            break
    return z, sc


@njit(cache=True, nogil=True, parallel=True)
def _polish_batch_par(
    ll_brqs,
    z_batch,
    perms_batch,
    init_scores,
    conc_log,
    size_w,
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
    """Polish multiple candidate partitions in parallel across threads."""
    m_count, b_count = z_batch.shape
    z_out = np.empty((m_count, b_count), dtype=np.int64)
    sc_out = np.empty(m_count, dtype=np.float64)
    for m in prange(m_count):
        zp, sp = _polish_partition_numba(
            ll_brqs,
            z_batch[m],
            perms_batch[m],
            conc_log,
            size_w,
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
            init_scores[m],
        )
        for b in range(b_count):
            z_out[m, b] = zp[b]
        sc_out[m] = sp
    return z_out, sc_out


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
                    mu_log_w,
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
                    mu_log_w,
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


def _partition_prior(z, concentration, size_weight):
    counts = np.bincount(z)
    counts = counts[counts > 0]
    return float(
        len(counts) * np.log(concentration) + size_weight * gammaln(counts).sum()
    )


def _fit_partition(ll_grid, mu_log_w, prior, options):
    q_count, b_count, r_count, s_count = ll_grid.shape
    log_prior = np.log(prior)
    w2 = float(options.two_state_weight)
    w3 = float(options.three_state_weight)
    w_root = max(0.0, 1.0 - w2 - w3)
    rho = float(options.subclonal_probability)
    eta_root = float(options.root_divergence)
    conc = float(options.concentration)
    log_conc = math.log(conc)
    size_w = float(options.size_prior_weight)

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
    cache: dict[bytes, float] = {}
    max_cache = 50_000

    score_args = (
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

    def evaluate(z):
        return evaluate_batch([z])[0]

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
            if m_cnt == 1:
                zp, sp = _polish_partition_numba(
                    ll_brqs,
                    z_arr[0],
                    perms_batch[0],
                    log_conc,
                    size_w,
                    *score_args,
                    float(sc_arr[0]),
                )
                z_out_list = [_canonical(zp)]
                sc_out_list = [float(sp)]
            else:
                z_out, sc_out = _polish_batch_par(
                    ll_brqs,
                    z_arr,
                    perms_batch,
                    sc_arr,
                    log_conc,
                    size_w,
                    *score_args,
                )
                z_out_list = [_canonical(z_out[m]) for m in range(m_cnt)]
                sc_out_list = [float(sc_out[m]) for m in range(m_cnt)]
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
                prop_list = list(uniq_props.values())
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
                fit_group=int(z[b]) + 1,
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
                _provenance_genes_path(working_calls),
                require_spans=False,
            )
    else:
        islands = None

    model_ploidy = float(working_calls.model.baseline_ploidy)
    max_fold = float(np.max(working_calls.model.depth_folds))
    if using_self_ref and options.baseline_ploidy_grid is not None:
        cand_ploidies = tuple(
            b0
            for b0 in options.baseline_ploidy_grid
            if abs(b0 - model_ploidy) < 1e-6 or max_fold >= b0 / model_ploidy - 1e-6
        )
        if not cand_ploidies:
            cand_ploidies = (model_ploidy,)
    else:
        cand_ploidies = (model_ploidy,)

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
    # Parsimony: prefer model baseline ploidy on near-ties (e.g. clonal 1+1 vs 2+2); require >2 nats
    native_entry = next(
        (item for item in ploidy_fits if abs(item[0] - model_ploidy) < 1e-6), None
    )
    best_entry = max(ploidy_fits, key=lambda item: item[4])
    if (
        native_entry is not None
        and best_entry is not native_entry
        and (best_entry[4] - native_entry[4]) <= 2.0
    ):
        best_entry = native_entry

    baseline_ploidy, ll_grid, state_prior, fit, _ = best_entry
    if options.structure == "tree":
        placements = tree_clade_placement(
            ll_grid,
            mu_log_w,
            state_prior,
            fit,
            barcodes,
            placement_odds=options.placement_odds,
            threads=options.threads,
        )
        tree_edges = _annotate_tree_edge_allele_support(
            fit["tree_edges"], fit, channels, ll_grid, state_prior
        )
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
    cohort_diag = _compute_cohort_diagnostics(
        working_calls,
        channels,
        ll_grid,
        state_prior,
        fit,
        bc_offset,
        using_self_ref=using_self_ref,
        threads=options.threads,
        tree_edges=tree_edges,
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
        "cohort_diagnostics": cohort_diag,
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
        "segment_subclonal_probability": [
            None if pd.isna(v) else float(v) for v in seg_df["subclonal_probability"]
        ],
        "region_filter": "all",
        "support_kind": "unavailable",
    }
    if tree_edges is not None:
        metadata["tree_n_nodes"] = tree_n_nodes
        metadata["tree_edges"] = _serialize_tree_edges(tree_edges)
    grouping = cls(
        calls=working_calls,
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


def _serialize_tree_edges(tree_edges: pd.DataFrame) -> list[dict]:
    """Convert tree_edges DataFrame to JSON-safe records (no NaN / pd.NA)."""
    rows = []
    for rec in tree_edges.to_dict(orient="records"):
        clean = {}
        for k, v in rec.items():
            if pd.isna(v):
                clean[k] = None
            elif isinstance(v, (float, np.floating)):
                clean[k] = None if not np.isfinite(v) else float(v)
            elif isinstance(v, np.integer):
                clean[k] = int(v)
            elif isinstance(v, np.bool_):
                clean[k] = bool(v)
            else:
                clean[k] = v
        rows.append(clean)
    return rows


def _annotate_tree_edge_allele_support(
    tree_edges: pd.DataFrame | None,
    fit: dict,
    channels: dict,
    ll_grid: np.ndarray,
    state_prior: np.ndarray,
    *,
    threshold: float = 2.0,
) -> pd.DataFrame | None:
    """Add per-edge allele-only support across differing segments for each tree split."""
    if tree_edges is None:
        return None
    out = tree_edges.copy()
    if out.empty:
        out["n_diff_segments"] = pd.Series(dtype="int64")
        out["n_supported_segments"] = pd.Series(dtype="Int64")
        out["n_rna_only_segments"] = pd.Series(dtype="Int64")
        out["n_opposed_segments"] = pd.Series(dtype="Int64")
        out["allele_log_bf"] = pd.Series(dtype="float64")
        out["allele_support"] = pd.Series(dtype="object")
        return out

    k_cnt = int(fit["k"])
    n_nodes = int(fit["n_nodes"])
    z = np.asarray(fit["z"], dtype=int)
    var_idx = np.flatnonzero(np.asarray(fit["w"], dtype=float) > 0.5)
    lp = np.log(np.asarray(state_prior, dtype=float))
    mu_lw = np.asarray(channels["mu_log_w"], dtype=float)
    dual = bool(channels["dual"])
    af_ll = channels["af_ll"]

    # Reuse F81 BP messages from fit (or compute them when a minimal fit dict is passed)
    bp = fit.get("bp")
    if bp is not None:
        _, _, root, up, down, _, _, _ = bp
    else:
        from .clone_tree import _f81_bp_step, postorder_arrays

        q_count, _, r_count, s_count = ll_grid.shape
        pooled = np.zeros((q_count, r_count, k_cnt, s_count), dtype=np.float64)
        for c in range(k_cnt):
            pooled[:, :, c, :] = ll_grid[:, z == c, :, :].sum(axis=1)
        e_p, e_c, root = postorder_arrays(fit["edges"], n_nodes)
        eps = np.asarray(fit.get("eps", np.full(len(e_p), 0.02)), dtype=np.float64)
        eps = np.clip(eps, 1e-6, 1.0 - 1e-6)
        _, _, _, _, up, down, _ = _f81_bp_step(
            pooled,
            mu_lw,
            lp,
            e_p,
            e_c,
            n_nodes,
            root,
            np.log(eps),
            np.log(1.0 - eps),
        )

    # Exact F81 marginal MAP state at every tree node (observed + Steiner) per variable segment
    node_post = up + down  # (N, Q, R, S)
    seg_node_states: dict[int, np.ndarray] = {}
    for r in var_idx:
        root_lq = logsumexp(node_post[root, :, r, :], axis=1) + mu_lw
        q_best = int(np.argmax(root_lq))
        seg_node_states[int(r)] = np.argmax(node_post[:, q_best, r, :], axis=1)

    # Build undirected adjacency list on 0-based tree nodes (0..k-1 are observed clones)
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in fit["edges"]:
        adj[int(u)].append(int(v))
        adj[int(v)].append(int(u))

    n_diffs: list[int] = []
    n_sups: list = []
    n_rnas: list = []
    n_opps: list = []
    al_bfs: list[float] = []
    al_sups: list[str] = []

    for row in out.itertuples(index=False):
        u = int(row.parent) - 1
        v = int(row.child) - 1
        # BFS from u without crossing edge (u, v) to get the observed clone bipartition
        seen = {u}
        stack = [u]
        while stack:
            cur = stack.pop()
            for nb in adj[cur]:
                if (cur == u and nb == v) or (cur == v and nb == u):
                    continue
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        side_u = [c for c in seen if c < k_cnt]
        side_v = [c for c in range(k_cnt) if c not in seen]

        n_diff = 0
        n_sup = 0
        n_rna = 0
        n_opp = 0
        total_daf = 0.0
        if side_u and side_v and seg_node_states:
            for r, node_s in seg_node_states.items():
                s_u = int(node_s[u])
                s_v = int(node_s[v])
                if s_u != s_v:
                    n_diff += 1
                    if dual:
                        clones_u = [
                            c for c in side_u if int(node_s[c]) == s_u
                        ] or side_u
                        clones_v = [
                            c for c in side_v if int(node_s[c]) == s_v
                        ] or side_v
                        b_u = np.isin(z, clones_u)
                        b_v = np.isin(z, clones_v)
                        both = b_u | b_v
                        af_split = float(
                            af_ll[b_u, r, s_u].sum() + af_ll[b_v, r, s_v].sum()
                        )
                        af_common = float(
                            max(
                                af_ll[both, r, s_u].sum(),
                                af_ll[both, r, s_v].sum(),
                            )
                        )
                        daf = af_split - af_common
                        total_daf += daf
                        if daf >= threshold:
                            n_sup += 1
                        elif daf <= -threshold:
                            n_opp += 1
                        else:
                            n_rna += 1

        n_diffs.append(n_diff)
        if not dual:
            n_sups.append(pd.NA)
            n_rnas.append(pd.NA)
            n_opps.append(pd.NA)
            al_bfs.append(np.nan)
            al_sups.append("counts_only")
        else:
            n_sups.append(n_sup)
            n_rnas.append(n_rna)
            n_opps.append(n_opp)
            al_bfs.append(round(total_daf, 4))
            if total_daf >= threshold:
                al_sups.append("allele_supported")
            elif total_daf <= -threshold:
                if n_sup == 0:
                    al_sups.append("allele_opposed")
                elif n_sup > n_opp:
                    al_sups.append("allele_supported")
                else:
                    al_sups.append("rna_only")
            else:
                al_sups.append("rna_only")

    out["n_diff_segments"] = n_diffs
    out["n_supported_segments"] = pd.array(n_sups, dtype="Int64")
    out["n_rna_only_segments"] = pd.array(n_rnas, dtype="Int64")
    out["n_opposed_segments"] = pd.array(n_opps, dtype="Int64")
    out["allele_log_bf"] = al_bfs
    out["allele_support"] = al_sups
    return out


def _compute_cohort_diagnostics(
    calls,
    channels,
    ll_grid,
    state_prior,
    fit,
    bc_offset,
    *,
    using_self_ref: bool,
    threads: int,
    tree_edges: pd.DataFrame | None = None,
) -> dict:
    """Lightweight post-grouping diagnostics for cell-type skew and RNA-only splits."""
    max_abs_offset = float(np.max(np.abs(bc_offset))) if len(bc_offset) else 0.0
    try:
        alpha_p05 = float(
            _estimate_reference_alpha(
                calls.prepared.bundle,
                calls.model,
                None,
                depth_opts=DepthOptions(0.05, likelihood_threads=threads),
                center_offset=not using_self_ref,
            )
        )
    except Exception:
        alpha_p05 = float("nan")
    expr_het_warn = bool(
        (np.isfinite(alpha_p05) and alpha_p05 > 0.08) or max_abs_offset > 0.35
    )

    diag: dict = {
        "alpha_p05": None if not np.isfinite(alpha_p05) else round(alpha_p05, 4),
        "max_abs_barcode_offset": round(max_abs_offset, 4),
        "expression_heterogeneity_warning": expr_het_warn,
    }

    var_idx = np.flatnonzero(np.asarray(fit["w"], dtype=float) > 0.5)
    if channels["dual"] and len(var_idx) > 0 and int(fit["k"]) > 1:
        af_ll = channels["af_ll"]
        mu_lw = channels["mu_log_w"]
        lp = np.log(np.asarray(state_prior, dtype=float))
        z = np.asarray(fit["z"], dtype=int)
        k_cnt = int(fit["k"])
        n_sup = 0
        n_opp = 0
        n_rna_only = 0
        for r in var_idx:
            pooled = np.stack(
                [ll_grid[:, z == c, r, :].sum(axis=1) for c in range(k_cnt)],
                axis=1,
            )
            lind_q = logsumexp(pooled + lp[None, None, :], axis=2).sum(axis=1)
            q_best = int(np.argmax(lind_q + mu_lw))
            # Compare allele likelihood under the fitted group states against
            # the best single common allele state on the same barcodes so shared
            # clonal allelic imbalance earns zero credit for separating clones.
            assigned = (z >= 0) & (z < k_cnt)
            af_split = 0.0
            for c in range(k_cnt):
                s_c = int(np.argmax(pooled[q_best, c] + lp))
                af_split += float(af_ll[z == c, r, s_c].sum())
            af_common = (
                float(np.max(af_ll[assigned, r, :].sum(axis=0)))
                if np.any(assigned)
                else 0.0
            )
            d_af = af_split - af_common
            if d_af > 2.0:
                n_sup += 1
            elif d_af < -2.0:
                n_opp += 1
            else:
                n_rna_only += 1
        n_var = int(len(var_idx))
        sup_frac = float(n_sup / n_var)
        rna_only_warn = bool(n_var >= 5 and sup_frac < 0.25)
        diag["channel_concordance"] = {
            "n_variable_segments": n_var,
            "n_allele_supported": n_sup,
            "n_allele_opposed": n_opp,
            "n_rna_only": n_rna_only,
            "allele_supported_fraction": round(sup_frac, 4),
            "rna_only_warning": rna_only_warn,
        }
        if rna_only_warn:
            LOG.warning(
                "Only %d/%d (%.0f%%) variable segments have positive allelic support "
                "(dAF > 2; %d opposed, %d RNA-only); subclonal splits may reflect "
                "transcriptional/cell-type heterogeneity rather than true CNAs.",
                n_sup,
                n_var,
                100.0 * sup_frac,
                n_opp,
                n_rna_only,
            )

    if (
        tree_edges is not None
        and not tree_edges.empty
        and "allele_support" in tree_edges.columns
        and channels["dual"]
    ):
        sup_s = tree_edges["allele_support"]
        n_edges = int(len(tree_edges))
        n_sup_e = int((sup_s == "allele_supported").sum())
        n_opp_e = int((sup_s == "allele_opposed").sum())
        n_rna_e = int((sup_s == "rna_only").sum())
        diag["edge_concordance"] = {
            "n_edges": n_edges,
            "n_allele_supported_edges": n_sup_e,
            "n_allele_opposed_edges": n_opp_e,
            "n_rna_only_edges": n_rna_e,
            "rna_only_or_opposed_edge_fraction": round(
                float((n_rna_e + n_opp_e) / n_edges), 4
            ),
        }

    if expr_het_warn:
        LOG.warning(
            "Elevated cohort expression heterogeneity detected (alpha_p05=%s, "
            "max|barcode_offset|=%.3f); inspect for cell-type or library-composition skew.",
            f"{alpha_p05:.3f}" if np.isfinite(alpha_p05) else "nan",
            max_abs_offset,
        )
    return diag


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


_VALID_DROP_EDGE_STATUSES = frozenset({"rna_only", "allele_opposed"})


def _options_from_metadata(meta: dict) -> SubclonalMixtureOptions:
    opt_dict = meta.get("options") or meta.get("method_options") or {}
    valid = {f.name for f in fields(SubclonalMixtureOptions)}
    kwargs = {}
    for k, v in opt_dict.items():
        if k not in valid:
            continue
        if k == "baseline_ploidy_grid" and v is not None:
            kwargs[k] = tuple(float(x) for x in v)
        elif k == "exclude_chromosomes" and v is not None:
            kwargs[k] = tuple(str(x) for x in v)
        else:
            kwargs[k] = v
    return SubclonalMixtureOptions(**kwargs)


def _contract_tree_edges(
    z: np.ndarray,
    edges: list[tuple[int, int]],
    n_nodes: int,
    drop_mask: list[bool],
) -> tuple[np.ndarray, list[tuple[int, int]], int]:
    """Contract marked edges in an unrooted clone tree (0-based node IDs)."""
    k_old = int(np.max(z)) + 1
    parent = list(range(n_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for (u, v), drop in zip(edges, drop_mask):
        if drop:
            union(int(u), int(v))

    comp_members: dict[int, list[int]] = {}
    for node in range(n_nodes):
        comp_members.setdefault(find(node), []).append(node)

    obs_roots = sorted(
        r for r, mems in comp_members.items() if any(m < k_old for m in mems)
    )
    steiner_roots = sorted(
        r for r, mems in comp_members.items() if all(m >= k_old for m in mems)
    )
    comp_to_new: dict[int, int] = {}
    for new_id, r in enumerate(obs_roots):
        comp_to_new[r] = new_id
    k_new = len(obs_roots)
    for offset, r in enumerate(steiner_roots):
        comp_to_new[r] = k_new + offset
    n_tmp = k_new + len(steiner_roots)

    z_new = np.array([comp_to_new[find(int(c))] for c in z], dtype=np.int64)
    if k_new <= 1:
        return z_new, [], 1

    seen_e: set[tuple[int, int]] = set()
    kept_edges: list[tuple[int, int]] = []
    for (u, v), drop in zip(edges, drop_mask):
        if drop:
            continue
        nu = comp_to_new[find(int(u))]
        nv = comp_to_new[find(int(v))]
        if nu == nv:
            continue
        key = (min(nu, nv), max(nu, nv))
        if key not in seen_e:
            seen_e.add(key)
            kept_edges.append((nu, nv))

    return _reorder_partition_and_tree(z_new, kept_edges, n_tmp)


def collapse_unsupported_edges(
    result: CloneGroupingResult,
    *,
    min_allele_log_bf: float = 2.0,
    drop_statuses: tuple[str, ...] | None = None,
    genes=None,
    out=None,
) -> CloneGroupingResult:
    """Opt-in allele-corroborated tree contraction for dual-mode clone groupings.

    Iteratively contracts tree edges lacking allelic corroboration—either those
    with ``allele_log_bf < min_allele_log_bf`` (default ``2.0`` nats, collapsing
    both ``rna_only`` and ``allele_opposed`` splits) or those whose
    ``allele_support`` lies in ``drop_statuses`` (e.g. ``("allele_opposed",)``).
    Contracting an edge between an unobserved Steiner node and a single observed
    clone absorbs the Steiner node into that clone without merging observed
    clones; contracting an edge separating observed clones merges them. After
    contraction, Layer-2 F81 branch lengths, leave-one-out leaf/clade
    placements, per-edge allele support, and cohort diagnostics are re-evaluated
    on the contracted tree so every downstream table stays self-consistent.

    Notes
    -----
    This filter is strictly opt-in: balanced copy-number changes
    (``1+1 <-> 2+2``), SNP-sparse focal events, and amplicon-dosage splits atop
    clonal amplifications can legitimately produce low or negative per-edge
    allelic Bayes factors and will be collapsed when ``min_allele_log_bf`` is
    applied indiscriminately.
    """
    if not isinstance(result, CloneGroupingResult):
        raise TypeError("collapse_unsupported_edges requires CloneGroupingResult")
    if result.calls.kind != "dual":
        raise ValueError(
            "collapse_unsupported_edges requires dual evidence (allele counts)."
        )
    if result.metadata.get("structure", "tree") != "tree":
        raise ValueError(
            "collapse_unsupported_edges requires a tree-structured grouping (structure='tree')."
        )
    if drop_statuses is not None:
        drop_set = {str(s) for s in drop_statuses}
        if not drop_set or not drop_set.issubset(_VALID_DROP_EDGE_STATUSES):
            raise ValueError(
                f"drop_statuses must be a non-empty subset of "
                f"{sorted(_VALID_DROP_EDGE_STATUSES)}, got {drop_statuses!r}"
            )
    else:
        drop_set = None

    edges_df = result.tree_edges_table()
    fit_groups_meta = result.metadata.get("fit_groups")
    k_before = (
        int(max(fit_groups_meta))
        if fit_groups_meta
        else int(result.metadata.get("n_groups", int(np.max(result.groups))))
    )
    n_edges_before = int(len(edges_df))

    def _make_collapse_meta(n_collapsed: int, k_after: int, n_passes: int) -> dict:
        return {
            "min_allele_log_bf": None
            if drop_set is not None
            else float(min_allele_log_bf),
            "drop_statuses": sorted(drop_set) if drop_set is not None else None,
            "n_edges_before": n_edges_before,
            "n_edges_collapsed": int(n_collapsed),
            "n_groups_before": int(k_before),
            "n_groups_after": int(k_after),
            "n_passes": int(n_passes),
        }

    def _edge_dropped(row) -> bool:
        if drop_set is not None:
            return str(row.allele_support) in drop_set
        bf = row.allele_log_bf
        return (
            bf is None
            or not np.isfinite(float(bf))
            or float(bf) < float(min_allele_log_bf)
        )

    if edges_df.empty or k_before <= 1:
        meta_copy = deepcopy(result.metadata)
        meta_copy["edge_collapse"] = _make_collapse_meta(0, max(k_before, 1), 0)
        cls = (
            DualCloneGroupingResult
            if result.calls.kind == "dual"
            else CountsCloneGroupingResult
        )
        out_res = cls(
            calls=result.calls,
            groups=result.groups.copy(),
            method=result.method,
            support=result.support.copy(),
            metadata=meta_copy,
        )
        if out is not None:
            out_res.save(out)
        return out_res

    if (edges_df["allele_support"] == "unavailable").any():
        raise ValueError(
            "Tree edges lack allele_support annotations; re-run group_clones() first."
        )

    drop_mask = [_edge_dropped(r) for r in edges_df.itertuples(index=False)]
    if not any(drop_mask):
        meta_copy = deepcopy(result.metadata)
        meta_copy["edge_collapse"] = _make_collapse_meta(0, k_before, 0)
        cls = DualCloneGroupingResult
        out_res = cls(
            calls=result.calls,
            groups=result.groups.copy(),
            method=result.method,
            support=result.support.copy(),
            metadata=meta_copy,
        )
        if out is not None:
            out_res.save(out)
        return out_res

    if not fit_groups_meta or len(fit_groups_meta) != len(result.groups):
        raise ValueError(
            "Grouping metadata is missing 'fit_groups'; cannot contract clone tree."
        )

    options = _options_from_metadata(result.metadata)
    working_calls = result.calls
    all_segs = working_calls.segments
    barcodes = working_calls.barcodes
    b_count = len(barcodes)
    excluded = {normalize_chromosome(c) for c in options.exclude_chromosomes}
    included_mask = np.array(
        [normalize_chromosome(str(c)) not in excluded for c in all_segs.chromosome],
        dtype=bool,
    )
    included_indices = np.flatnonzero(included_mask)

    if genes is not None:
        islands = _load_gene_islands(genes, require_spans=False)
    else:
        islands = _bundle_gene_islands(
            working_calls.prepared.bundle
        ) or _load_gene_islands(
            _provenance_genes_path(working_calls),
            require_spans=False,
        )

    baseline_ploidy = float(
        result.metadata.get("baseline_ploidy", working_calls.model.baseline_ploidy)
    )
    channels = _build_evidence_channels(
        working_calls,
        included_indices,
        islands,
        options,
        ploidy_grid=(baseline_ploidy,),
    )
    ll_grid, _, state_prior = _assemble_ll_grid(
        channels, baseline_ploidy=baseline_ploidy
    )
    mu_log_w = channels["mu_log_w"]
    bc_offset = channels["bc_offset"]
    lp = np.log(state_prior)
    a = float(options.edge_prior_alpha)
    b = float(options.edge_prior_beta)
    conc = float(options.concentration)
    size_w = float(options.size_prior_weight)

    z = np.asarray(fit_groups_meta, dtype=np.int64) - 1
    edges = [
        (int(r.parent) - 1, int(r.child) - 1) for r in edges_df.itertuples(index=False)
    ]
    n_nodes = int(
        result.metadata.get(
            "tree_n_nodes",
            max((max(u, v) for u, v in edges), default=int(z.max())) + 1,
        )
    )

    total_collapsed = 0
    n_passes = 0
    max_passes = len(edges) + 1
    cur_edges_df = edges_df
    fit: dict = {}

    while n_passes < max_passes:
        drop_mask = [_edge_dropped(r) for r in cur_edges_df.itertuples(index=False)]
        if not any(drop_mask):
            break
        n_passes += 1
        total_collapsed += sum(drop_mask)
        z, edges, n_nodes = _contract_tree_edges(z, edges, n_nodes, drop_mask)
        elbo, eps, m_hat, seg_l0, seg_ltree, seg_sub_prob, bp = score_tree_vb(
            ll_grid,
            mu_log_w,
            lp,
            z,
            edges,
            n_nodes,
            alpha_prior=a,
            beta_prior=b,
        )
        score = float(elbo + _tree_partition_prior(z, conc, size_w))
        k_cur = int(z.max()) + 1
        if bp is not None:
            e_p, e_c = bp[0], bp[1]
            edge_rows = [
                dict(
                    parent=int(e_p[i]) + 1,
                    child=int(e_c[i]) + 1,
                    parent_is_observed=bool(int(e_p[i]) < k_cur),
                    child_is_observed=bool(int(e_c[i]) < k_cur),
                    expected_events=float(m_hat[i]),
                    reset_probability=float(eps[i]),
                )
                for i in range(len(e_p))
            ]
        else:
            edge_rows = []
        raw_edges_df = pd.DataFrame(
            edge_rows,
            columns=[
                "parent",
                "child",
                "parent_is_observed",
                "child_is_observed",
                "expected_events",
                "reset_probability",
            ],
        )
        fit = dict(
            z=z,
            k=k_cur,
            edges=edges,
            n_nodes=n_nodes,
            score=score,
            elbo=float(elbo),
            eps=eps,
            m_hat=m_hat,
            l0=seg_l0,
            l1=seg_ltree,
            w=seg_sub_prob,
            bp=bp,
            tree_edges=raw_edges_df,
        )
        cur_edges_df = _annotate_tree_edge_allele_support(
            raw_edges_df, fit, channels, ll_grid, state_prior
        )
        if k_cur <= 1 or cur_edges_df.empty:
            break

    placements = tree_clade_placement(
        ll_grid,
        mu_log_w,
        state_prior,
        fit,
        barcodes,
        placement_odds=options.placement_odds,
        threads=options.threads,
    )
    groups = np.array(
        [0 if pd.isna(v) else int(v) for v in placements["group"]], dtype=int
    )
    using_self_ref = result.metadata.get("reference_mode_used") in (
        "self",
        "self_input",
        "self_fallback",
    )
    cohort_diag = _compute_cohort_diagnostics(
        working_calls,
        channels,
        ll_grid,
        state_prior,
        fit,
        bc_offset,
        using_self_ref=using_self_ref,
        threads=options.threads,
        tree_edges=cur_edges_df,
    )

    seg_sub = np.full(len(all_segs), np.nan, dtype=float)
    seg_sub[included_indices] = fit["w"]

    meta = deepcopy(result.metadata)
    meta.update(
        {
            "cohort_diagnostics": cohort_diag,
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
            "segment_subclonal_probability": [
                None if pd.isna(v) else float(v) for v in seg_sub
            ],
            "tree_n_nodes": int(fit["n_nodes"]),
            "tree_edges": _serialize_tree_edges(cur_edges_df),
            "edge_collapse": _make_collapse_meta(
                total_collapsed, int(fit["k"]), n_passes
            ),
        }
    )
    out_res = DualCloneGroupingResult(
        calls=working_calls,
        groups=groups,
        method=result.method,
        support=np.full(b_count, np.nan),
        metadata=meta,
    )
    if out is not None:
        out_res.save(out)
    return out_res
