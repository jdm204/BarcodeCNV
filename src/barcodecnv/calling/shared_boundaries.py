"""Shared boundaries from counts or counts plus phased allele evidence.

The objective integrates each barcode's states on a common partition, paying
one cohort penalty per cut. The normalized sticky transition retains no-change
paths. Single births and relocations use every measured gap. Focal search
also checks every pair of cuts bracketing a single interior observation.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import batched, combinations
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from ..io.evidence import PreparedCountsEvidence, PreparedDualEvidence, with_reference
from .boundary_evidence import CountsBoundaryEvidence, DualBoundaryEvidence
from .depth_controls import DepthOptions, DepthWorkspace
from .fitting import FitOptions
from .genome_partitions import (
    HG38_CENTROMERES,
    HG38_CHRY_CENTROMERE_START,
    HG38_PAR1_END,
    HG38_PAR2_START,
)
from .hmm import HMMEngine
from .model import (
    HaplotypeCNModel,
    HaplotypeCNModel1,
    Parameters,
    estimate_parameters,
)
from .total_cn import TotalCNModel, TotalCNModel3States
from .workspaces import DepthParameters

LOG = logging.getLogger("barcodecnv")


@dataclass(frozen=True)
class SharedBoundaryOptions:
    """Experimental shared-boundary settings, not calibrated detection thresholds.

    reset_probability redraws from the model state prior at a catalogue cut;
    otherwise the barcode keeps its state. It is not the probability of a
    biological change (a redraw may choose the same state).

    learn_reset_probabilities profiles one shared redraw strength per cut,
    with a Beta reset_prior relative to its mode. Position profiles refit all
    strengths; downstream probabilities condition on their fitted values.

    centromere_policy="include" uses eligible observations in centromeres.
    "mask" omits overlapping observation units but allows CN continuity across
    them. "split" reproduces the former independent-arm fits. In include/mask
    modes, annotated centromere bases do not count towards max_gap_bp; other
    long unobserved gaps and requested assessment limits still split domains.

    focal_candidates adds a bounded shortlist from multi-scale CN likelihood
    contrasts. Before reporting convergence, the search checks the original
    add, grid-pair, delete and relocate neighborhood at the current solution.
    If those moves stall, it tests paired births around each interior marker.

    search_threads controls independent candidate fits, consumed in proposal
    order for deterministic search. Use 1 when distributing domains externally.
    """

    boundary_penalty: float = 5.0
    reset_probability: float = 0.1
    pair_candidates: int = 32
    max_boundaries: int = 24
    max_iterations: int = 30
    max_gap_bp: int = 5_000_000
    centromeres: tuple = HG38_CENTROMERES
    profile_drop: float = 2.0
    min_state_probability: float = 0.9
    min_state_bf: float = 3.0
    learn_reset_probabilities: bool = True
    reset_prior: tuple = (1.0, 2.0)
    reset_tolerance: float = 1e-7
    reset_score_tolerance: float = 1e-9
    reset_max_iterations: int = 1000
    centromere_policy: str = "include"
    search_threads: int = 8
    focal_candidates: int = 0
    split_par: bool = True
    chry_max_gap_bp: int | None = 10_000_000
    exclude_chromosomes: tuple[str, ...] = ()
    allele_gene_units: bool = True
    prune_single_gene_allele_cuts: bool = True

    def __post_init__(self):
        if self.centromere_policy not in ("include", "mask", "split"):
            raise ValueError("centromere_policy must be 'include', 'mask' or 'split'")
        if not isinstance(self.learn_reset_probabilities, bool):
            raise ValueError("learn_reset_probabilities must be boolean")
        if not isinstance(self.split_par, bool):
            raise ValueError("split_par must be boolean")
        if not isinstance(self.allele_gene_units, bool):
            raise ValueError("allele_gene_units must be boolean")
        if not isinstance(self.prune_single_gene_allele_cuts, bool):
            raise ValueError("prune_single_gene_allele_cuts must be boolean")
        if self.chry_max_gap_bp is not None and (
            isinstance(self.chry_max_gap_bp, bool)
            or not isinstance(self.chry_max_gap_bp, int)
            or self.chry_max_gap_bp < 0
        ):
            raise ValueError("chry_max_gap_bp must be None or a nonnegative integer")
        object.__setattr__(
            self,
            "exclude_chromosomes",
            tuple(str(c) for c in self.exclude_chromosomes),
        )
        if len(self.reset_prior) != 2 or any(
            not np.isfinite(v) or v < 1 for v in self.reset_prior
        ):
            raise ValueError("reset_prior must contain two finite Beta shapes >= 1")
        object.__setattr__(self, "reset_prior", tuple(map(float, self.reset_prior)))
        if not np.isfinite(self.reset_tolerance) or not 0 < self.reset_tolerance < 1:
            raise ValueError("invalid reset_tolerance")
        if (
            not np.isfinite(self.reset_score_tolerance)
            or not 0 < self.reset_score_tolerance < 1
        ):
            raise ValueError("invalid reset_score_tolerance")
        for key in ("boundary_penalty", "profile_drop", "min_state_bf"):
            v = getattr(self, key)
            if not np.isfinite(v) or v <= (1 if key == "min_state_bf" else 0):
                raise ValueError(f"invalid {key}")
        if not 0 < self.reset_probability < 1:
            raise ValueError("reset_probability must be between zero and one")
        if not 0.5 < self.min_state_probability < 1:
            raise ValueError("min_state_probability must be between 0.5 and one")
        for key, minimum in (
            ("pair_candidates", 2),
            ("focal_candidates", 0),
            ("max_boundaries", 2),
            ("max_iterations", 1),
            ("max_gap_bp", 0),
            ("reset_max_iterations", 1),
            ("search_threads", 1),
        ):
            v = getattr(self, key)
            if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
        object.__setattr__(self, "centromeres", _intervals(self.centromeres))


def _intervals(values):
    out = []
    for value in values:
        if len(value) != 3:
            raise ValueError("intervals require chromosome, start, end")
        c, a, z = value
        if (
            not isinstance(c, str)
            or not c
            or any(
                isinstance(x, bool) or not isinstance(x, (int, np.integer))
                for x in (a, z)
            )
            or not 0 <= a < z
        ):
            raise ValueError("intervals must be zero-based half-open coordinates")
        out.append((c, int(a), int(z)))
    return tuple(out)


def _blocks(
    data,
    regions,
    options,
    *,
    dual=False,
    shared_phase=None,
    depth_options=DepthOptions(),
    baseline_ploidy=2,
):
    """Partition the UNION of usable channel observations without splitting units."""
    grid = data.grid
    usable = np.zeros(len(grid), dtype=bool)
    g = data.genes
    usable[g.marker[(g.expected > 0) & (g.weight > 0)]] = True
    if dual:
        alleles = data.alleles
        active = (alleles.het > 0) & ((alleles.h1 + alleles.h2) > 0)
        usable[data.loci.marker[alleles.locus[active]]] = True
        if shared_phase is not None:
            q = np.asarray(shared_phase, float)
            if (
                q.shape != (len(data.loci),)
                or np.isinf(q).any()
                or np.any((q < 0) | (q > 1))
            ):
                raise ValueError("shared phase must match the prepared SNP axis")
            # Marginal phase inputs are unary potentials in JointWorkspace.
            # Keep these even at SNPs without reads: they can orient nearby
            # allele observations. Path inputs instead travel in transitions.
            usable[data.loci.marker[np.isfinite(q) & (q != 0.5)]] = True
    chrom = np.asarray(grid.chrom)
    excluded = set(options.exclude_chromosomes)
    for c in dict.fromkeys(chrom):
        if c in excluded:
            continue
        domain = (
            [(0, int(grid.end[chrom == c].max()))]
            if regions is None
            else [(a, z) for cc, a, z in regions if cc == c]
        )
        union = []
        for a, z in sorted(domain):
            if union and a <= union[-1][1]:
                union[-1][1] = max(union[-1][1], z)
            else:
                union.append([a, z])
        # Merge annotations before subtracting their lengths from observation
        # gaps, so overlapping masks cannot erase unrelated missing sequence.
        centromeres = []
        for lo, hi in sorted((a, z) for cc, a, z in options.centromeres if cc == c):
            if centromeres and lo <= centromeres[-1][1]:
                centromeres[-1][1] = max(centromeres[-1][1], hi)
            else:
                centromeres.append([lo, hi])
        eligible = usable & (chrom == c)
        if options.centromere_policy == "split":
            for lo, hi in centromeres:
                union = [
                    (a, z)
                    for left, right in union
                    for a, z in ((left, min(right, lo)), (max(left, hi), right))
                    if a < z
                ]
        elif options.centromere_policy == "mask":
            for lo, hi in centromeres:
                # Observation units remain indivisible, including a gene or
                # overlapping gene/SNP unit that straddles a mask edge.
                eligible &= ~((grid.start - 1 < hi) & (grid.end > lo))
        for a, z in union:
            ix = np.flatnonzero(eligible & (grid.start - 1 >= a) & (grid.end <= z))
            if len(ix):
                left, right = grid.end[ix[:-1]], grid.start[ix[1:]] - 1
                gap = right - left
                if options.centromere_policy != "split":
                    for lo, hi in centromeres:
                        gap -= np.maximum(
                            0, np.minimum(right, hi) - np.maximum(left, lo)
                        )
                split_mask = gap > options.max_gap_bp
                # Always keep PAR1/PAR2 and non-PAR chrX in separate blocks when
                # their native baseline copy numbers differ (2N vs 1N in XY/X0)
                # so segments and exported events never mix diploid & haploid CN.
                karyotype = getattr(data, "sex_karyotype", None)
                need_par_split = options.split_par or (
                    int(baseline_ploidy) == 2 and karyotype in ("XY", "X0")
                )
                if len(ix) > 1 and c in ("chrX", "X") and need_par_split:
                    mids = 0.5 * (
                        grid.start[ix].astype(np.float64)
                        - 1.0
                        + grid.end[ix].astype(np.float64)
                    )
                    zone = np.where(
                        mids <= HG38_PAR1_END,
                        0,
                        np.where(mids >= HG38_PAR2_START, 2, 1),
                    )
                    split_mask = split_mask | (zone[:-1] != zone[1:])
                elif len(ix) > 1 and c in ("chrY", "Y"):
                    mids = 0.5 * (
                        grid.start[ix].astype(np.float64)
                        - 1.0
                        + grid.end[ix].astype(np.float64)
                    )
                    zone = (mids >= HG38_CHRY_CENTROMERE_START).astype(np.int8)
                    y_gap = (
                        options.max_gap_bp
                        if options.chry_max_gap_bp is None
                        else options.chry_max_gap_bp
                    )
                    split_mask = (gap > y_gap) | (zone[:-1] != zone[1:])
                yield from np.split(ix, np.flatnonzero(split_mask) + 1)


@njit(cache=True)
def _state_evidence(prefix, cuts, prior, reset):
    """Per-barcode integrated likelihood, O(barcodes * segments * states)."""
    b, _, k = prefix.shape
    result = np.empty(b)
    lp = np.log(prior)
    stay, redraw = np.log1p(-reset), np.log(reset)
    for barcode in range(b):
        forward = lp.copy()
        for j in range(len(cuts) - 1):
            if j:
                m = np.max(forward)
                normal = m + np.log(np.exp(forward - m).sum())
                for s in range(k):
                    forward[s] = np.logaddexp(
                        stay + forward[s], redraw + lp[s] + normal
                    )
            forward += prefix[barcode, cuts[j + 1]] - prefix[barcode, cuts[j]]
        m = np.max(forward)
        result[barcode] = m + np.log(np.exp(forward - m).sum())
    return result


def _prefix(emission):
    # Remove only state-independent constants; all configurations explain the
    # same observations. This keeps cumulative sums and differences well scaled.
    e = emission - emission.max(-1, keepdims=True)
    return np.concatenate((np.zeros_like(e[:, :1]), np.cumsum(e, axis=1)), axis=1)


class _BoundarySearch:
    def __init__(self, emission, prior, options, *, use_focal=True):
        self.scorer = (
            CountsBoundaryEvidence(emission, prior)
            if isinstance(emission, np.ndarray)
            else emission
        )
        self.n = self.scorer.n
        self.prior, self.options = prior, options
        self.cache = {}
        self.transition_cache = {}
        self.bound_cache = {}
        self.pruned = set()
        self.relocation_seeds = {}
        self.rank_gaps = None
        if (
            use_focal
            and options.focal_candidates
            and hasattr(self.scorer, "focal_prefixes")
        ):
            from .focal_proposals import gap_ranking

            self.focal_prefixes = self.scorer.focal_prefixes()
            self.rank_gaps = gap_ranking(self.focal_prefixes, options.focal_candidates)

    def transitions(self, cuts):
        cuts = tuple(cuts)
        if cuts not in self.transition_cache:
            seed = self.relocation_seeds.get(cuts)
            self.transition_cache[cuts] = (
                self.scorer.fit(cuts, self.options)
                if seed is None
                else self.scorer.fit(cuts, self.options, relocation_seed=seed)
            )
        return self.transition_cache[cuts]

    def profile(self, cuts):
        """Reconstruct the candidate with the same starts used during this search."""
        return self.scorer.profile(
            cuts, self.options, relocation_seed=self.relocation_seeds.get(cuts)
        )

    def evidence(self, cuts):
        if self.options.learn_reset_probabilities:
            return self.transitions(cuts).evidence
        return self.scorer.evidence(cuts, self.options.reset_probability)

    def score(self, cuts):
        cuts = tuple(cuts)
        if cuts not in self.cache:
            self.cache[cuts] = (
                float(self.evidence(cuts).sum())
                + (
                    self.transitions(cuts).log_prior
                    if self.options.learn_reset_probabilities
                    else 0
                )
                - (len(cuts) - 2) * self.options.boundary_penalty
            )
        return self.cache[cuts]

    def can_improve(self, cuts, score):
        """Discard only candidates whose relaxed score cannot improve."""
        if cuts in self.cache or not self.options.learn_reset_probabilities:
            return True
        if cuts not in self.bound_cache:
            # The Beta log density is relative to its mode, hence <= 0.
            penalty = (len(cuts) - 2) * self.options.boundary_penalty
            unrestricted = float(self.scorer.upper_bound(cuts).sum())
            upper = unrestricted - penalty
            refine = getattr(self.scorer, "refined_upper_bound", None)
            margin = 1e-7 + 1e-10 * max(abs(upper), abs(score))
            if refine is not None and upper + margin >= score:
                upper = min(
                    upper,
                    refine(cuts, target=score + penalty, unrestricted=unrestricted)
                    - penalty,
                )
            self.bound_cache[cuts] = upper
        upper = self.bound_cache[cuts]
        # Keep candidates near the bound to absorb floating-point roundoff.
        margin = 1e-7 + 1e-10 * max(abs(upper), abs(score))
        if upper + margin < score:
            self.pruned.add(cuts)
            return False
        return True

    def score_many(self, candidates, executor=None):
        """Populate exact scores, fitting each distinct partition only once."""
        pending = tuple(
            dict.fromkeys(tuple(c) for c in candidates if tuple(c) not in self.cache)
        )
        # Fixed-strength counts take only microseconds per candidate; thread
        # scheduling costs more than that already-compiled forward pass.
        parallel = self.options.search_threads > 1 and (
            self.options.learn_reset_probabilities
            or not isinstance(self.scorer, CountsBoundaryEvidence)
        )
        if parallel and executor is not None and len(pending) >= 16:
            list(executor.map(self.score, pending))
        elif parallel and len(pending) >= 16:
            with ThreadPoolExecutor(max_workers=self.options.search_threads) as pool:
                list(pool.map(self.score, pending))
        else:
            for cuts in pending:
                self.score(cuts)

    def neighbors(self, cuts):
        interior = set(cuts[1:-1])
        if len(interior) < self.options.max_boundaries:
            for cut in range(1, self.n):
                if cut not in interior:
                    yield tuple(sorted((*cuts, cut))), "add"
        if len(interior) + 2 <= self.options.max_boundaries:
            for left, right in zip(cuts, cuts[1:]):
                span = right - left
                limit = self.options.pair_candidates
                if isinstance(self.scorer, CountsBoundaryEvidence):
                    # Keep ~20-marker maximum pair-grid spacing on wide unsplit
                    # counts chromosomes (e.g. >640 genes) without bloating
                    # already-subdivided intervals or allele passes.
                    limit = min(2 * limit, max(limit, span // 20))
                count = min(span - 1, limit)
                proposals = np.unique(
                    np.linspace(left + 1, right - 1, count, dtype=int)
                )
                for a, z in combinations(proposals, 2):
                    yield tuple(sorted((*cuts, int(a), int(z)))), "add_pair"
        for j in range(1, len(cuts) - 1):
            yield cuts[:j] + cuts[j + 1 :], "delete"
            if j + 1 < len(cuts) - 1:
                yield cuts[:j] + cuts[j + 2 :], "delete_pair"
            for cut in range(cuts[j - 1] + 1, cuts[j + 1]):
                if cut != cuts[j]:
                    yield cuts[:j] + (cut,) + cuts[j + 1 :], "relocate"

    def focal_neighbors(self, cuts):
        interior = len(cuts) - 2
        for left, right in zip(cuts, cuts[1:]):
            if interior < self.options.max_boundaries:
                ranks = self.rank_gaps(left, right)
                for cut in ranks:
                    yield tuple(sorted((*cuts, cut))), "add"
                if interior + 2 <= self.options.max_boundaries:
                    for a, z in combinations(ranks, 2):
                        yield tuple(sorted((*cuts, a, z))), "add_pair"

    def single_marker_pairs(self, cuts):
        interior = len(cuts) - 2
        if interior + 2 > self.options.max_boundaries:
            return
        for j, (left, right) in enumerate(zip(cuts, cuts[1:]), start=1):
            for gap in range(left + 1, right - 1):
                yield cuts[:j] + (gap, gap + 1) + cuts[j:], "add_pair"

    def refine_neighbors(self, cuts):
        from .focal_proposals import relocation_gaps

        if len(cuts) == 2:
            return
        if self.options.learn_reset_probabilities and hasattr(self.scorer, "profile"):
            fit = self.profile(cuts)
            q, resets = fit.frequencies, fit.resets
        else:
            q = np.broadcast_to(self.prior, (len(cuts) - 1, len(self.prior)))
            resets = (
                self.transitions(cuts).resets
                if self.options.learn_reset_probabilities
                else np.full(len(cuts) - 2, self.options.reset_probability)
            )
        constants = getattr(
            self.scorer, "constants", np.zeros(len(self.focal_prefixes))
        )
        for j in range(1, len(cuts) - 1):
            yield cuts[:j] + cuts[j + 1 :], "delete"
            if j + 1 < len(cuts) - 1:
                yield cuts[:j] + cuts[j + 2 :], "delete_pair"
            for gap in relocation_gaps(
                self.focal_prefixes,
                constants,
                cuts,
                j,
                q,
                resets,
                self.options.focal_candidates,
            ):
                if gap != cuts[j]:
                    yield cuts[:j] + (gap,) + cuts[j + 1 :], "relocate"

    def fit(self, initial_cuts=None):
        cuts = (0, self.n) if initial_cuts is None else tuple(initial_cuts)
        if (
            len(cuts) < 2
            or any(
                isinstance(c, bool) or not isinstance(c, (int, np.integer))
                for c in cuts
            )
            or cuts[0] != 0
            or cuts[-1] != self.n
            or any(a >= z for a, z in zip(cuts, cuts[1:]))
            or len(cuts) - 2 > self.options.max_boundaries
        ):
            raise ValueError("initial cuts must partition the assessed marker domain")
        with ThreadPoolExecutor(max_workers=self.options.search_threads) as pool:
            return self._fit(pool if self.options.search_threads > 1 else None, cuts)

    def _best_move(self, candidates, cuts, score, executor, *, warm_relocations=False):
        best, move, value = cuts, None, score
        seed = None
        for batch in batched(candidates, 128, strict=False):
            active = [(c, op) for c, op in batch if self.can_improve(c, value)]
            if warm_relocations and self.options.learn_reset_probabilities:
                relocations = [
                    c for c, op in active if op == "relocate" and c not in self.cache
                ]
                if relocations:
                    if seed is None:
                        seed = (
                            self.profile(cuts)
                            if hasattr(self.scorer, "profile")
                            else self.transitions(cuts).resets
                        )
                    for candidate in relocations:
                        self.relocation_seeds.setdefault(candidate, seed)
            self.score_many((c for c, _ in active), executor)
            for candidate, operation in active:
                proposed = self.cache[candidate]
                # Consume parallel scores in the original proposal order.
                if proposed > value + 1e-8:
                    best, move, value = candidate, operation, proposed
        return best, move, value

    def _fit(self, executor, cuts):
        score = self.score(cuts)
        trace = [dict(iteration=0, move="initial", score=score, cuts=cuts)]
        converged = False
        for iteration in range(1, self.options.max_iterations + 1):
            best, move, value = cuts, None, score
            if self.rank_gaps is not None:
                best, move, value = self._best_move(
                    self.refine_neighbors(cuts),
                    cuts,
                    score,
                    executor,
                    warm_relocations=True,
                )
                if best == cuts:
                    best, move, value = self._best_move(
                        self.focal_neighbors(cuts), cuts, score, executor
                    )
            if best == cuts:
                best, move, value = self._best_move(
                    self.neighbors(cuts), cuts, score, executor
                )
            if best == cuts and self.rank_gaps is not None:
                best, move, value = self._best_move(
                    self.single_marker_pairs(cuts), cuts, score, executor
                )
            if best == cuts:
                converged = True
                break
            cuts, score = best, value
            trace.append(dict(iteration=iteration, move=move, score=score, cuts=cuts))
            LOG.debug(
                "Shared boundaries: iteration %d, %s, cuts=%s, score=%.6f",
                iteration,
                move,
                cuts,
                score,
            )
        return cuts, trace, converged


def _engine(segments, prior, reset):
    resets = np.broadcast_to(np.asarray(reset, dtype=float), (segments - 1,))
    tr = (1 - resets[:, None, None]) * np.eye(len(prior)) + resets[
        :, None, None
    ] * prior
    with np.errstate(divide="ignore"):
        log_tr = np.log(tr)
    return HMMEngine(log_tr, np.log(prior))


def _cut_gap(grid, ix, cut):
    """Inclusive range of zero-based half-open cut coordinates between units."""
    return int(grid.end[ix[cut - 1]]), int(grid.start[ix[cut]] - 1)


def _block_gene_units(bundle, data, ix):
    """Group markers falling inside the same merged gene span into atomic units.

    Intergenic markers outside all gene spans remain singleton units so valid
    breakpoints in intergenic gaps are preserved. Returns ``((u_starts, u_ends),
    unit_labels, unit_depths)`` where ``unit_depths`` sums heterozygous allele
    reads (``h1 + h2``) across all markers in each unit.
    """
    m_count = len(ix)
    chrom = str(data.grid.chrom[ix[0]])
    # Accumulate total heterozygous allele read depth per global grid marker.
    marker_depth = np.zeros(len(data.grid), dtype=np.float64)
    a = data.alleles
    if len(a.locus):
        active = (a.het > 0) & ((a.h1 + a.h2) > 0)
        if np.any(active):
            np.add.at(
                marker_depth,
                data.loci.marker[a.locus[active]],
                (a.h1[active] + a.h2[active]).astype(np.float64),
            )
    local_depth = marker_depth[ix]

    gene_starts = getattr(bundle, "gene_starts", None)
    gene_ends = getattr(bundle, "gene_ends", None)
    gene_markers = getattr(bundle, "gene_markers", None)
    gene_ids = getattr(bundle, "gene_ids", None)
    if (
        gene_starts is None
        or gene_ends is None
        or gene_markers is None
        or gene_ids is None
        or len(gene_ids) == 0
    ):
        u_starts = np.arange(m_count, dtype=np.int64)
        u_ends = np.arange(1, m_count + 1, dtype=np.int64)
        u_coords = np.column_stack(
            (
                np.asarray(data.grid.start[ix], dtype=np.int64),
                np.asarray(data.grid.end[ix], dtype=np.int64),
            )
        )
        return (
            (u_starts, u_ends),
            tuple("" for _ in range(m_count)),
            local_depth,
            u_coords,
        )

    g_chrom = np.asarray(bundle.grid.chrom)[gene_markers]
    on_chrom = np.flatnonzero(g_chrom == chrom)
    if len(on_chrom) == 0:
        u_starts = np.arange(m_count, dtype=np.int64)
        u_ends = np.arange(1, m_count + 1, dtype=np.int64)
        u_coords = np.column_stack(
            (
                np.asarray(data.grid.start[ix], dtype=np.int64),
                np.asarray(data.grid.end[ix], dtype=np.int64),
            )
        )
        return (
            (u_starts, u_ends),
            tuple("" for _ in range(m_count)),
            local_depth,
            u_coords,
        )

    gs = np.asarray(gene_starts, dtype=np.int64)[on_chrom]
    ge = np.asarray(gene_ends, dtype=np.int64)[on_chrom]
    gnames = [str(gene_ids[i]) for i in on_chrom]
    order = np.lexsort((ge, gs))
    istarts = []
    iends = []
    ilabels = []
    for k in order:
        s0, e0, name = int(gs[k]), int(ge[k]), gnames[k]
        if e0 < s0:
            continue
        if istarts and s0 <= iends[-1]:
            if e0 > iends[-1]:
                iends[-1] = e0
            ilabels[-1].append(name)
        else:
            istarts.append(s0)
            iends.append(e0)
            ilabels.append([name])
    if not istarts:
        u_starts = np.arange(m_count, dtype=np.int64)
        u_ends = np.arange(1, m_count + 1, dtype=np.int64)
        u_coords = np.column_stack(
            (
                np.asarray(data.grid.start[ix], dtype=np.int64),
                np.asarray(data.grid.end[ix], dtype=np.int64),
            )
        )
        return (
            (u_starts, u_ends),
            tuple("" for _ in range(m_count)),
            local_depth,
            u_coords,
        )

    istarts_arr = np.asarray(istarts, dtype=np.int64)
    iends_arr = np.asarray(iends, dtype=np.int64)
    pos = np.asarray(data.grid.start[ix], dtype=np.int64)
    idx = np.searchsorted(istarts_arr, pos, side="right") - 1
    inside = (idx >= 0) & (pos <= iends_arr[np.maximum(idx, 0)])
    # Fuse only markers inside the same gene island; keep each intergenic marker distinct.
    unit_id = np.where(inside, idx, -(np.arange(m_count, dtype=np.int64) + 1))
    bounds = np.r_[0, np.flatnonzero(np.diff(unit_id)) + 1, m_count]
    u_starts = bounds[:-1].astype(np.int64)
    u_ends = bounds[1:].astype(np.int64)
    u_count = len(u_starts)
    unit_depths = np.empty(u_count, dtype=np.float64)
    unit_coords = np.empty((u_count, 2), dtype=np.int64)
    unit_labels = []
    starts_ix = np.asarray(data.grid.start[ix], dtype=np.int64)
    ends_ix = np.asarray(data.grid.end[ix], dtype=np.int64)
    for u in range(u_count):
        lo, hi = int(u_starts[u]), int(u_ends[u])
        unit_depths[u] = float(local_depth[lo:hi].sum())
        unit_coords[u, 0] = int(starts_ix[lo])
        unit_coords[u, 1] = int(ends_ix[hi - 1])
        uid = int(unit_id[lo])
        if uid >= 0:
            names = ilabels[uid]
            unit_labels.append(names[0] if len(names) == 1 else "+".join(names[:3]))
        else:
            unit_labels.append("")
    return (u_starts, u_ends), tuple(unit_labels), unit_depths, unit_coords


def fit_shared_boundaries(
    prepared,
    *,
    reference=None,
    model=None,
    parameters=None,
    regions=None,
    options=None,
    depth_options=None,
    fit_options=FitOptions(),
    shared_phase=None,
    phase_paths=None,
    min_alpha: float = 0.0,
    fixed_cuts_by_chrom: dict[str, list[int]] | None = None,
    gene_units: bool = False,
    prune_single_gene_cuts: bool = False,
    out=None,
):
    """Fit an experimental cohort partition and individual reference-backed calls.

    regions optionally restricts assessment to (chromosome, start, end) tuples
    in zero-based half-open coordinates. All reference-backed observation units
    entirely within those intervals are eligible; dual includes observed SNPs
    independently of gene coverage. Seeds/clone labels are not
    required. Calibration uses the whole sample unless parameters are supplied.
    State probabilities condition on the selected partition. Boundary profiles
    are local likelihood diagnostics, not posterior intervals. Dual inference
    integrates each barcode's phase process, optionally conditional on supplied
    shared phase paths/marginals. It does not relearn a joint cohort phase path.
    """
    from .region_states import (
        RegionStateEvidence,
        _state_configuration_groups,
        region_evidence_context_key,
    )
    from .shared_boundary_result import SharedBoundaryResult, build_block_tables

    if not isinstance(prepared, (PreparedCountsEvidence, PreparedDualEvidence)):
        raise TypeError(
            "fit_shared_boundaries requires prepared counts or dual evidence"
        )
    dual = isinstance(prepared, PreparedDualEvidence)
    if not dual and (shared_phase is not None or phase_paths is not None):
        raise ValueError("phase inputs require dual evidence")
    if out is not None and Path(out).exists():
        raise FileExistsError(f"output directory already exists: {out}")
    options = SharedBoundaryOptions() if options is None else options
    if not isinstance(options, SharedBoundaryOptions):
        raise TypeError("options must be SharedBoundaryOptions")
    depth_options = DepthOptions() if depth_options is None else depth_options
    if not isinstance(depth_options, DepthOptions):
        raise TypeError("depth_options must be DepthOptions")
    model = (
        (HaplotypeCNModel1() if dual else TotalCNModel3States())
        if model is None
        else model
    )
    if not isinstance(model, HaplotypeCNModel if dual else TotalCNModel):
        raise TypeError("boundary model must match the prepared evidence kind")
    if parameters is not None and not isinstance(
        parameters, Parameters if dual else DepthParameters
    ):
        raise TypeError("boundary parameters must match the prepared evidence kind")
    if reference is not None:
        prepared = with_reference(prepared, reference)
    if not dual and prepared.bundle.reference_fractions.sum() <= 0:
        raise ValueError("count boundary inference requires an external reference")
    regions = None if regions is None else _intervals(regions)
    if regions is not None and set(c for c, _, _ in regions) - set(
        prepared.bundle.grid.chrom
    ):
        raise ValueError("requested chromosome is absent from prepared evidence")
    from dataclasses import replace as _replace

    from ..prep.sex_chromosomes import resolve_sex_info

    sex_info = resolve_sex_info(prepared)
    requested_chroms = set(c for c, _, _ in regions) if regions is not None else set()
    effective_options = options
    if not sex_info.y_present and not (requested_chroms & {"chrY", "Y"}):
        excl = tuple(dict.fromkeys((*options.exclude_chromosomes, "chrY", "Y")))
        if excl != options.exclude_chromosomes:
            effective_options = _replace(options, exclude_chromosomes=excl)
    data = prepared.bundle.prepared(sex_karyotype=sex_info.karyotype)
    blocks = list(
        _blocks(
            data,
            regions,
            effective_options,
            dual=dual,
            shared_phase=shared_phase if phase_paths is None else None,
            depth_options=depth_options,
            baseline_ploidy=int(model.baseline_ploidy),
        )
    )
    calibration = "supplied" if parameters is not None else "not_needed"
    diagnostics = None
    fitted_alpha = float(parameters.alpha) if parameters is not None else None
    if blocks and parameters is None:
        if dual:
            from .joint import fit_joint_depth

            fitted = fit_joint_depth(
                data,
                model,
                options=fit_options,
                depth_options=depth_options,
                shared_phase=shared_phase,
                phase_paths=phase_paths,
            )
        else:
            fitted = model.compile(data, depth_options=depth_options).fit_parameters(
                options=fit_options
            )
        if not fitted.converged:
            raise RuntimeError("shared-boundary calibration did not converge")
        parameters, diagnostics = fitted.parameters, asdict(fitted)
        fitted_alpha = float(parameters.alpha)
        if min_alpha > 0 and float(parameters.alpha) < min_alpha:
            from dataclasses import replace as _replace

            LOG.info(
                "Flooring Stage-1 depth dispersion alpha from %.4f to %.4f",
                float(parameters.alpha),
                float(min_alpha),
            )
            parameters = _replace(parameters, alpha=float(min_alpha))
        calibration = "whole_sample"
    p = np.full((len(data.group_ids), len(data.grid), len(model.states)), np.nan)
    assessed = np.zeros(len(data.grid), bool)
    tables = {
        name: []
        for name in (
            "boundaries",
            "profiles",
            "segments",
            "events",
            "assignments",
            "search",
        )
    }
    state_labels, _ = _state_configuration_groups(model, dual)
    segment_lls = []
    if blocks:
        active = np.sort(np.concatenate(blocks))
        if dual:
            from .joint import JointWorkspace

            workspace = JointWorkspace(
                data,
                model,
                parameters,
                depth_options=depth_options,
                shared_phase=shared_phase,
                phase_paths=phase_paths,
            )
            # Retain only the assessed axis, especially for regional dual fits
            # on a large union of genes and SNPs. Generate each full barcode
            # once, then release it before requesting the next.
            emissions = np.stack([e[active] for e in workspace.emissions(parameters)])
        else:
            emissions = DepthWorkspace(data, model, depth_options).emissions(
                parameters
            )[:, active]
        if (
            np.isnan(emissions).any()
            or np.isposinf(emissions).any()
            or not np.isfinite(
                emissions.max(axis=tuple(range(2, emissions.ndim)))
            ).all()
        ):
            raise ValueError("shared boundaries require finite observation emissions")
        for block, ix in enumerate(blocks):
            LOG.info(
                "Fitting shared boundaries: block %d, %s, %d markers",
                block + 1,
                data.grid.chrom[ix[0]],
                len(ix),
            )
            prior = np.asarray(model.initial)
            local_emissions = emissions[:, np.searchsorted(active, ix)]
            fixed_cuts = None
            if fixed_cuts_by_chrom is not None:
                chrom_name = data.grid.chrom[ix[0]]
                bp_cuts = fixed_cuts_by_chrom.get(chrom_name, ())
                starts_ix = data.grid.start[ix]
                local_cuts = []
                for bp in sorted(bp_cuts):
                    if bp <= int(starts_ix[0]) or bp >= int(starts_ix[-1]):
                        continue
                    pos = int(np.searchsorted(starts_ix, bp))
                    if 0 < pos < len(ix) and (not local_cuts or pos > local_cuts[-1]):
                        local_cuts.append(pos)
                fixed_cuts = (0, *local_cuts, len(ix))
            if dual:
                from .phase_paths import compress_phase

                unit_bounds = unit_labels = unit_depths = unit_coords = None
                if fixed_cuts is None and gene_units:
                    unit_bounds, unit_labels, unit_depths, unit_coords = (
                        _block_gene_units(prepared.bundle, data, ix)
                    )
                scorer = DualBoundaryEvidence(
                    local_emissions,
                    prior,
                    compress_phase(workspace.phase_transitions, ix),
                    workspace.phase_initial[ix],
                    fixed_cuts=fixed_cuts,
                    unit_bounds=unit_bounds,
                    unit_labels=unit_labels,
                    unit_depths=unit_depths,
                    unit_coords=unit_coords,
                )
            else:
                scorer = CountsBoundaryEvidence(local_emissions, prior)
            search = _BoundarySearch(
                scorer, prior, options, use_focal=fixed_cuts is None
            )
            if fixed_cuts is not None:
                cuts = fixed_cuts
                trace = [
                    dict(
                        iteration=0,
                        move="merged_cuts",
                        cuts=cuts,
                        score=search.score(cuts),
                        gain=0.0,
                    )
                ]
                # Merged cross-channel cuts are evaluated without joint relocation/deletion.
                converged = False
                rows, posterior, seg_ll = build_block_tables(
                    data,
                    model,
                    ix,
                    block,
                    search,
                    cuts,
                    trace,
                    converged,
                    compute_profiles=False,
                )
            else:
                cuts, trace, converged = search.fit()
                if (
                    dual
                    and prune_single_gene_cuts
                    and hasattr(scorer, "cut_logo_sensitivity")
                    and scorer.unit_depths is not None
                    and len(cuts) > 2
                ):
                    logo_info = scorer.cut_logo_sensitivity(cuts, options)
                    drop_indices = [
                        j
                        for j in range(1, len(cuts) - 1)
                        if logo_info[j]["logo_removal_gain"] <= 0.0
                    ]
                    if drop_indices:
                        keep_cuts = tuple(
                            c for i, c in enumerate(cuts) if i not in set(drop_indices)
                        )
                        for j in drop_indices:
                            LOG.info(
                                "Pruned single-gene allele cut on %s (logo_gain=%.2f, dominant=%s)",
                                data.grid.chrom[ix[0]],
                                logo_info[j]["logo_removal_gain"],
                                logo_info[j]["dominant_flank_gene"] or "unknown",
                            )
                        cuts = keep_cuts
                        trace.append(
                            dict(
                                iteration=len(trace),
                                move="prune_single_gene",
                                score=search.score(cuts),
                                cuts=cuts,
                            )
                        )
                rows, posterior, seg_ll = build_block_tables(
                    data, model, ix, block, search, cuts, trace, converged
                )
            p[:, ix] = posterior
            assessed[ix] = True
            segment_lls.append(seg_ll)
            for name, values in rows.items():
                tables[name].extend(values)
    all_seg_ll = (
        np.concatenate(segment_lls, axis=1)
        if segment_lls
        else np.empty((len(data.group_ids), 0, len(state_labels)))
    )
    result_metadata = dict(
        status="experimental",
        options=asdict(options),
        sex=sex_info.to_dict(),
        regions=regions,
        calibration_scope=calibration,
        calibration_diagnostics=diagnostics,
        depth_options=asdict(depth_options),
        depth_reference_model="independent_reference_emissions_v1",
        evidence_channels=("counts", "alleles") if dual else ("counts",),
        shared_phase_used=bool(shared_phase is not None or phase_paths is not None),
        phase_paths_used=bool(phase_paths is not None),
        physical_phase_used=bool(
            dual and prepared.bundle.loci.physical_transitions is not None
        ),
        stage1_alpha_fitted=fitted_alpha,
        stage1_alpha_used=(float(parameters.alpha) if parameters is not None else None),
        stage1_mu_used=(
            float(getattr(parameters, "mu", 0.0)) if parameters is not None else None
        ),
        phase_assumption=(
            "barcode-wise phase integration conditional on supplied phase inputs; no joint cohort phase refit"
            if dual
            else "not applicable"
        ),
        coordinate_system="zero-based half-open",
        objective=(
            "sum barcode integrated sticky-state log likelihoods plus profiled "
            "Beta log prior relative to its mode minus boundary_penalty per cut"
            if options.learn_reset_probabilities
            else "sum barcode integrated sticky-state log likelihoods minus boundary_penalty per cut"
        ),
        transition_fit=(
            "per-cut MAP Beta strengths; log prior relative to its mode; "
            "two-start coordinate ascent, local optimum only"
            if options.learn_reset_probabilities
            else "fixed reset probability"
        ),
        transition_uncertainty="plug-in strengths; not integrated out",
        uncertainty="States conditional on selected partition; local relocation profiles conditional on neighboring cuts, not posterior confidence",
        search=(
            "merged fixed cuts (no joint relocation/deletion)"
            if fixed_cuts_by_chrom is not None
            else "single add, paired add on bounded rank grid, delete, paired delete, full-gap relocation; local optimum only"
        ),
    )
    state_evidence = RegionStateEvidence(
        barcodes=prepared.bundle.barcodes,
        state_labels=state_labels,
        chromosomes=tuple(r["chromosome"] for r in tables["segments"]),
        starts=[int(r["start"]) for r in tables["segments"]],
        ends=[int(r["end"]) for r in tables["segments"]],
        marker_starts=[int(r["marker_indices"][0]) for r in tables["segments"]],
        marker_stops=[int(r["marker_indices"][-1]) + 1 for r in tables["segments"]],
        log_likelihoods=all_seg_ll,
        context_key=region_evidence_context_key(
            prepared,
            parameters,
            model,
            result_metadata,
            shared_phase=shared_phase,
            phase_paths=phase_paths,
        ),
    )
    result = SharedBoundaryResult(
        prepared=prepared,
        model=model,
        parameters=parameters,
        shared_phase=shared_phase,
        phase_paths=phase_paths,
        state_evidence=state_evidence,
        probabilities=p,
        assessed=assessed,
        **{name: pd.DataFrame(rows) for name, rows in tables.items()},
        metadata=result_metadata,
    )
    if out is not None:
        result.save(out)
    return result


def _merge_breakpoint_coordinates(
    rna_calls,
    allele_calls,
    *,
    merge_window_bp: int = 500_000,
    min_gap_block_markers: int = 10,
) -> dict[str, list[int]]:
    """Merge interior RNA and allele breakpoint coordinates per chromosome.

    Allele cuts take precedence when an RNA cut lies within ``merge_window_bp``
    so a single physical breakpoint is not split into a sliver segment.
    When allele-only search splits a chromosome across a large SNP desert
    (``> max_gap_bp``), the gap midpoint between consecutive multi-marker
    allele blocks is also retained so a haplotype state change across the
    desert is not merged back into one mixed segment.
    """
    allele_by_chrom: dict[str, list[int]] = {}
    if not allele_calls.boundaries.empty:
        inner_al = allele_calls.boundaries[
            allele_calls.boundaries["kind"] == "inferred_change"
        ]
        for row in inner_al.itertuples():
            allele_by_chrom.setdefault(str(row.chromosome), []).append(
                int(row.coordinate)
            )

    by_chrom: dict[str, list[int]] = {
        chrom: list(coords) for chrom, coords in allele_by_chrom.items()
    }
    if not rna_calls.boundaries.empty:
        from scipy.optimize import linear_sum_assignment

        inner_rna = rna_calls.boundaries[
            rna_calls.boundaries["kind"] == "inferred_change"
        ]
        rna_by_chrom: dict[str, list[int]] = {}
        for row in inner_rna.itertuples():
            rna_by_chrom.setdefault(str(row.chromosome), []).append(int(row.coordinate))
        # Match nearby RNA and allele cuts one-to-one (maximum cardinality,
        # minimum total distance within merge_window_bp) so corroborating one
        # boundary of a narrow focal RNA event never erases its opposite end.
        for chrom, raw_rna in rna_by_chrom.items():
            rna_coords = sorted(set(raw_rna))
            al_coords = sorted(set(allele_by_chrom.get(chrom, ())))
            if not al_coords:
                by_chrom.setdefault(chrom, []).extend(rna_coords)
                continue
            n_rna, n_al = len(rna_coords), len(al_coords)
            k_max = min(n_rna, n_al)
            scale = float(merge_window_bp + 1)
            unmatch_cost = float(k_max + 1)
            forbidden_cost = float((k_max + 2) * (k_max + 1))
            cost = np.full((n_rna, n_al + n_rna), forbidden_cost, dtype=np.float64)
            for i, r_bp in enumerate(rna_coords):
                for j, a_bp in enumerate(al_coords):
                    dist = abs(r_bp - a_bp)
                    if dist <= merge_window_bp:
                        cost[i, j] = float(dist) / scale
                cost[i, n_al + i] = unmatch_cost
            row_ind, col_ind = linear_sum_assignment(cost)
            for i, j in zip(row_ind, col_ind):
                if j >= n_al:
                    by_chrom.setdefault(chrom, []).append(rna_coords[i])

    if not allele_calls.segments.empty:
        # Only insert a gap midpoint between consecutive multi-marker allele
        # blocks when at least one barcode switches confidently between
        # distinct unordered haplotype states across the SNP desert.
        al_model = allele_calls.model
        al_probs = allele_calls.probabilities
        state_keys = [(max(s.h1, s.h2), min(s.h1, s.h2)) for s in al_model.states]
        unique_keys = list(dict.fromkeys(state_keys))
        key_groups = [np.flatnonzero([k == u for k in state_keys]) for u in unique_keys]

        def _seg_map_and_conf(seg_row):
            ix_s = np.asarray(seg_row.marker_indices, dtype=int)
            p_mean = np.nanmean(al_probs[:, ix_s, :], axis=1)  # (B, S)
            q = np.stack([p_mean[:, ids].sum(axis=1) for ids in key_groups], axis=1)
            return q.argmax(axis=1), q.max(axis=1)

        block_spans: dict[str, list[tuple[int, int, object, object]]] = {}
        for _, grp in allele_calls.segments.groupby("block", sort=False):
            chrom = str(grp.iloc[0]["chromosome"])
            start = int(grp["start"].min())
            end = int(grp["end"].max())
            n_markers = sum(len(ix) for ix in grp["marker_indices"])
            if n_markers >= min_gap_block_markers:
                first_row = grp.iloc[0]
                last_row = grp.iloc[-1]
                block_spans.setdefault(chrom, []).append(
                    (start, end, first_row, last_row)
                )
        for chrom, spans in block_spans.items():
            spans.sort(key=lambda item: item[0])
            existing = by_chrom.setdefault(chrom, [])
            for (_, end_prev, _, last_prev), (start_next, _, first_next, _) in zip(
                spans, spans[1:]
            ):
                if start_next <= end_prev:
                    continue
                st_prev, cf_prev = _seg_map_and_conf(last_prev)
                st_next, cf_next = _seg_map_and_conf(first_next)
                changed = (st_prev != st_next) & (cf_prev >= 0.80) & (cf_next >= 0.80)
                if not np.any(changed):
                    continue
                mid = (end_prev + start_next) // 2
                if all(abs(mid - prev) > merge_window_bp for prev in existing):
                    existing.append(mid)

    for chrom in by_chrom:
        by_chrom[chrom] = sorted(set(by_chrom[chrom]))
    return by_chrom


def fit_decoupled_dual_boundaries(
    prepared,
    *,
    model,
    options=None,
    depth_options=None,
    fit_options=FitOptions(),
    shared_phase=None,
    phase_paths=None,
    min_alpha: float = 0.0,
    merge_window_bp: int = 500_000,
    stage1_mode: str = "decoupled_dual",
    out=None,
    _fit_fn=None,
):
    """Decoupled Stage-1 breakpoint discovery for dual evidence.

    Discovers RNA dosage breakpoints (counts-only) and haplotype allele
    breakpoints (allele-only) separately, then merges their union into a single
    joint dual ``SharedBoundaryResult`` evaluated at the calibrated depth
    parameters. Separating RNA and allele search prevents RNA-vs-allele boundary
    oscillation (both under cohort self-references and under noisy external
    references) while retaining full joint RNA + allele evidence on every
    resulting segment.
    """
    from dataclasses import replace as _replace

    from ..io.evidence import prepared_from_bundle

    if not isinstance(prepared, PreparedDualEvidence):
        raise TypeError("decoupled Stage 1 requires dual evidence")
    fit_fn = fit_shared_boundaries if _fit_fn is None else _fit_fn
    depth_options = DepthOptions() if depth_options is None else depth_options
    rna_model = TotalCNModel3States(
        correlation_length_bp=float(
            getattr(model, "correlation_length_bp", 30_000_000.0)
        ),
        baseline_probability=float(getattr(model, "baseline_probability", 0.8)),
        depth_family=str(getattr(model, "depth_family", "pln")),
        baseline_ploidy=int(getattr(model, "baseline_ploidy", 2)),
    )
    LOG.info(
        "[infer 1a/2] Discovering RNA breakpoints (counts, p_out=%.2f)",
        depth_options.outlier_probability,
    )
    rna_calls = fit_fn(
        prepared.counts,
        model=rna_model,
        options=options,
        depth_options=depth_options,
        fit_options=fit_options,
        min_alpha=min_alpha,
    )
    alpha_fitted = rna_calls.metadata.get("stage1_alpha_fitted")
    alpha_use = max(float(rna_calls.parameters.alpha), float(min_alpha))
    mu_use = float(rna_calls.parameters.mu)
    init_bias = float(estimate_parameters(prepared.bundle.prepared()).allele_logit_bias)
    dual_params = Parameters(mu=mu_use, alpha=alpha_use, allele_logit_bias=init_bias)

    LOG.info("[infer 1b/2] Discovering haplotype allele breakpoints (allele-only)")
    al_bundle = _replace(
        prepared.bundle,
        reference_fractions=np.zeros_like(prepared.bundle.reference_fractions),
    )
    al_prepared = prepared_from_bundle(
        al_bundle, kind="dual", provenance=prepared.provenance
    )
    eff_options = SharedBoundaryOptions() if options is None else options
    allele_calls = fit_fn(
        al_prepared,
        model=model,
        parameters=dual_params,
        options=options,
        depth_options=depth_options,
        shared_phase=shared_phase,
        phase_paths=phase_paths,
        gene_units=eff_options.allele_gene_units,
        prune_single_gene_cuts=eff_options.prune_single_gene_allele_cuts,
    )

    merged_cuts = _merge_breakpoint_coordinates(
        rna_calls, allele_calls, merge_window_bp=merge_window_bp
    )
    n_rna = (
        int((rna_calls.boundaries["kind"] == "inferred_change").sum())
        if not rna_calls.boundaries.empty
        else 0
    )
    n_al = (
        int((allele_calls.boundaries["kind"] == "inferred_change").sum())
        if not allele_calls.boundaries.empty
        else 0
    )
    n_merged = sum(len(v) for v in merged_cuts.values())
    LOG.info(
        "[infer 1c/2] Merging Stage-1 breakpoints (%d RNA + %d allele -> %d merged cuts)",
        n_rna,
        n_al,
        n_merged,
    )
    result = fit_fn(
        prepared,
        model=model,
        parameters=dual_params,
        options=options,
        depth_options=depth_options,
        shared_phase=shared_phase,
        phase_paths=phase_paths,
        fixed_cuts_by_chrom=merged_cuts,
        out=out,
    )
    result.metadata["stage1_alpha_fitted"] = alpha_fitted
    result.metadata["stage1_alpha_used"] = alpha_use
    result.metadata["stage1_mu_used"] = mu_use
    result.metadata["stage1_mode"] = stage1_mode
    result.metadata["stage1_rna_cuts"] = n_rna
    result.metadata["stage1_allele_cuts"] = n_al
    result.metadata["stage1_merged_cuts"] = n_merged
    return result


fit_decoupled_self_ref_dual_boundaries = fit_decoupled_dual_boundaries
