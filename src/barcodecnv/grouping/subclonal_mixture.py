"""Layer 2: Clone-tree and subclonal-mixture grouping on joint-cut segments.

Consumes Layer-1 nuisance-marginalised segment log-likelihoods from
``segment_evidence.py`` and fits either an unrooted reversible Felsenstein-1981
variational-Bayes clone tree (with hierarchical clade placement) or an optional
flat clonal-vs-subclonal state-sharing mixture.
"""

import logging
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numba import njit
from scipy.special import gammaln, logsumexp

from ..calling.depth_controls import DepthOptions
from ..calling.model import Parameters
from ..calling.shared_boundary_result import SharedBoundaryResult
from ..io.loading import chromosome as normalize_chromosome
from ..io.stages import (
    CloneGroupingResult,
    CountsCloneGroupingResult,
    DualCloneGroupingResult,
)
from .clone_tree import fit_f81_clone_tree, tree_clade_placement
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
    cohort_diag = _compute_cohort_diagnostics(
        working_calls,
        channels,
        ll_grid,
        state_prior,
        fit,
        bc_offset,
        using_self_ref=using_self_ref,
        threads=options.threads,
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
        metadata["tree_edges"] = tree_edges.to_dict(orient="records")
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
