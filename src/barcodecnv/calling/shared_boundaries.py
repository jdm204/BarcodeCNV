"""Shared boundaries from counts or counts plus phased allele evidence.

The objective integrates each barcode's states on a common partition, paying
one cohort penalty per cut. The normalized sticky transition retains no-change
paths. Single births and relocations use every measured gap. Focal search
also checks every pair of cuts bracketing a single interior observation.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import batched, combinations
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..core.genome import (
    DEFAULT_GENOME,
    MITOCHONDRIAL_CHROMOSOMES,
    get_genome,
    normalize_chromosome,
)
from ..core.numerics.gene_variance import gene_variance
from ..prep.evidence import PreparedCountsEvidence, PreparedDualEvidence, with_reference
from .allele_genes import AlleleGenes, make_logo_audit_entry
from .boundary_evidence import (
    CountsBoundaryEvidence,
    DualBoundaryEvidence,
    GeneSpan,
)
from .depth_controls import DepthOptions, DepthWorkspace
from .fitting import FitOptions
from .model import (
    HaplotypeCNModel,
    HaplotypeCNModel1,
    Parameters,
)
from .region_states import _state_configuration_groups
from .total_cn import TotalCNModel, TotalCNModel3States
from .workspaces import DepthParameters

if TYPE_CHECKING:
    from ..io.data import PreparedCounts
    from ..prep.sex_chromosomes import SexInference
    from .phase_paths import PhasePathPosterior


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
    contrasts. None selects 32 for allele-only discovery and 0 otherwise.
    Before reporting convergence, the search checks the original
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
    centromeres: tuple | None = None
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
    focal_candidates: int | None = None
    split_par: bool = True
    chry_max_gap_bp: int | None = 10_000_000
    exclude_chromosomes: tuple[str, ...] = MITOCHONDRIAL_CHROMOSOMES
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
            if key == "focal_candidates" and v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
        if self.centromeres is not None:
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
    spec = get_genome(getattr(data, "genome", DEFAULT_GENOME))
    allowed = set(spec.primary_chromosomes) - {
        normalize_chromosome(c) for c in options.exclude_chromosomes
    }
    for c in dict.fromkeys(chrom):
        if normalize_chromosome(c) not in allowed:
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
        raw_centromeres = (
            spec.centromeres if options.centromeres is None else options.centromeres
        )
        centromeres = []
        for lo, hi in sorted((a, z) for cc, a, z in raw_centromeres if cc == c):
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
                    zone = spec.sex_block_zones(c, mids)
                    if zone is not None:
                        split_mask = split_mask | (zone[:-1] != zone[1:])
                elif len(ix) > 1 and c in ("chrY", "Y"):
                    mids = 0.5 * (
                        grid.start[ix].astype(np.float64)
                        - 1.0
                        + grid.end[ix].astype(np.float64)
                    )
                    y_gap = (
                        options.max_gap_bp
                        if options.chry_max_gap_bp is None
                        else options.chry_max_gap_bp
                    )
                    zone = spec.sex_block_zones(c, mids)
                    split_mask = gap > y_gap
                    if zone is not None:
                        split_mask = split_mask | (zone[:-1] != zone[1:])
                yield from np.split(ix, np.flatnonzero(split_mask) + 1)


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
            self.transition_cache[cuts] = self.scorer.fit_operators(
                self.scorer.operators(cuts), self.options
            )
        return self.transition_cache[cuts]

    def evidence(self, cuts):
        if self.options.learn_reset_probabilities:
            return self.transitions(cuts).evidence
        return self.scorer.evidence(cuts, self.options.reset_probability)

    def score(self, cuts):
        cuts = tuple(cuts)
        if cuts not in self.cache:
            self.score_many([cuts])
        return self.cache[cuts]

    def _evaluate(self, cuts, minimum, seed):
        """Screen then fit on the same operators. Workers only read the search caches."""
        penalty = (len(cuts) - 2) * self.options.boundary_penalty
        if not self.options.learn_reset_probabilities:
            return None, None, float(self.evidence(cuts).sum()) - penalty

        upper = self.bound_cache.get(cuts)
        operators = None
        fit_kwargs = {"relocation_seed": seed}
        if minimum is not None:
            if upper is None:
                operators = self.scorer.operators(cuts)
                # Preparing a rejected proposal is wasted work. Start in log
                # space and only pre-scale when most previous proposals passed.
                # These caches change between batches, never within a batch.
                if (
                    isinstance(self.scorer, DualBoundaryEvidence)
                    and len(cuts) > 2
                    and len(self.bound_cache) > 2 * len(self.pruned)
                ):
                    # The scaled estimate can admit a candidate directly. Confirm
                    # every possible rejection in log space before caching it.
                    estimate, prepared = self.scorer.prepare_screen(operators)
                    fit_kwargs["prepared"] = prepared
                    if np.isfinite(estimate) and estimate - penalty > minimum:
                        upper = estimate - penalty
                if upper is None:
                    # The Beta log density relative to its mode cannot be positive.
                    relaxed = self.scorer.operator_upper_bound(operators)
                    upper = float(relaxed.sum()) - penalty
            margin = 1e-7 + 1e-10 * max(abs(upper), abs(minimum))
            if upper + margin < minimum:
                return upper, None, None

        fit = self.transition_cache.get(cuts)
        if fit is None:
            if operators is None:
                operators = self.scorer.operators(cuts)
            fit = self.scorer.fit_operators(operators, self.options, **fit_kwargs)
        return upper, fit, float(fit.evidence.sum()) + fit.log_prior - penalty

    def score_many(self, candidates, executor=None, *, minimum=None, seeds=None):
        """Evaluate distinct partitions in parallel, publishing in proposal order."""
        pending = tuple(
            dict.fromkeys(tuple(c) for c in candidates if tuple(c) not in self.cache)
        )
        if not pending:
            return

        def evaluate(cuts):
            return self._evaluate(cuts, minimum, seeds.get(cuts) if seeds else None)

        parallel = (
            len(pending) >= 16
            and self.options.search_threads > 1
            and (
                self.options.learn_reset_probabilities
                or not isinstance(self.scorer, CountsBoundaryEvidence)
            )
        )
        if parallel and executor is None:
            with ThreadPoolExecutor(max_workers=self.options.search_threads) as pool:
                results = list(pool.map(evaluate, pending))
        elif parallel:
            results = list(executor.map(evaluate, pending))
        else:
            results = list(map(evaluate, pending))
        for cuts, (upper, fit, score) in zip(pending, results):
            if upper is not None:
                self.bound_cache[cuts] = upper
            if fit is not None:
                self.transition_cache[cuts] = fit
            if score is None:
                self.pruned.add(cuts)
            else:
                self.cache[cuts] = score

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
        q = np.broadcast_to(self.prior, (len(cuts) - 1, len(self.prior)))
        resets = (
            self.transitions(cuts).resets
            if self.options.learn_reset_probabilities
            else np.full(len(cuts) - 2, self.options.reset_probability)
        )
        constants = np.zeros(len(self.focal_prefixes))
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
        warm = warm_relocations and self.options.learn_reset_probabilities
        for batch in batched(candidates, 128, strict=False):
            seeds = (
                {
                    c: self.transitions(cuts).resets
                    for c, op in batch
                    if op == "relocate"
                }
                if warm
                else None
            )
            self.score_many((c for c, _ in batch), executor, minimum=value, seeds=seeds)
            for candidate, operation in batch:
                proposed = self.cache.get(candidate)
                if proposed is None:
                    continue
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


def _cut_gap(grid, ix, cut):
    """Inclusive range of zero-based half-open cut coordinates between units."""
    return int(grid.end[ix[cut - 1]]), int(grid.start[ix[cut]] - 1)


def _allele_marker_depths(data):
    """Total heterozygous allele read depth (h1 + h2) per global grid marker."""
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
    return marker_depth


def _block_snp_positions(data, ix):
    """Map block markers ``ix`` to sorted ``(snp_positions, local_marker_idx)``.

    Uses observed SNP coordinates from ``data.loci.position`` (falling back to
    ``data.grid.start`` only for any marker in ``ix`` without an indexed locus)
    so interval grids assign gene membership from actual SNP coordinates rather
    than marker-interval start edges, while preserving all SNP memberships when
    multiple SNPs share one marker.
    """
    m_count = len(ix)
    if m_count == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    loci = getattr(data, "loci", None)
    if loci is None or len(loci.marker) == 0:
        return (
            np.asarray(data.grid.start[ix], dtype=np.int64),
            np.arange(m_count, dtype=np.int64),
        )

    l_markers = np.asarray(loci.marker, dtype=np.int64)
    l_positions = np.asarray(loci.position, dtype=np.int64)
    # Prefer loci with active allele observations; fall back to all loci on ix
    # if a synthetic fixture provides phase-only loci without allele counts.
    alleles = getattr(data, "alleles", None)
    active_locus = None
    if alleles is not None and len(alleles.locus):
        act = (alleles.het > 0) & ((alleles.h1 + alleles.h2) > 0)
        if np.any(act):
            active_locus = np.zeros(len(l_markers), dtype=bool)
            active_locus[alleles.locus[act]] = True

    loc_idx = np.searchsorted(ix, l_markers)
    in_ix = (loc_idx < m_count) & (ix[np.minimum(loc_idx, m_count - 1)] == l_markers)
    if active_locus is not None:
        use = in_ix & active_locus
    else:
        use = in_ix

    has_locus = np.zeros(m_count, dtype=bool)
    pos_parts = []
    midx_parts = []
    if np.any(use):
        sel_pos = l_positions[use]
        sel_midx = loc_idx[use].astype(np.int64)
        has_locus[sel_midx] = True
        pos_parts.append(sel_pos)
        midx_parts.append(sel_midx)
    # Any marker in ix with loci that had no active reads (e.g. phase-only)
    if active_locus is not None:
        rest_l = in_ix & ~has_locus[np.minimum(loc_idx, m_count - 1)]
        if np.any(rest_l):
            sel_pos = l_positions[rest_l]
            sel_midx = loc_idx[rest_l].astype(np.int64)
            has_locus[sel_midx] = True
            pos_parts.append(sel_pos)
            midx_parts.append(sel_midx)
    # Fallback to grid.start only for markers with no locus entry at all.
    missing = np.flatnonzero(~has_locus)
    if len(missing):
        pos_parts.append(np.asarray(data.grid.start[ix[missing]], dtype=np.int64))
        midx_parts.append(missing.astype(np.int64))

    all_pos = np.concatenate(pos_parts) if len(pos_parts) > 1 else pos_parts[0]
    all_midx = np.concatenate(midx_parts) if len(midx_parts) > 1 else midx_parts[0]
    if len(all_pos) > 1 and (
        np.any(np.diff(all_pos) < 0) or np.any(np.diff(all_midx) < 0)
    ):
        order = np.lexsort((all_midx, all_pos))
        all_pos = all_pos[order]
        all_midx = all_midx[order]
    return all_pos, all_midx


def _individual_gene_spans(genes, snp_pos, snp_midx, local_depth):
    """Map individual gene spans on ``chrom`` onto a block's marker axis.

    Uses observed SNP coordinates ``snp_pos`` (mapped to local marker indices
    ``snp_midx``) rather than marker interval start coordinates. Overlapping
    genes with distinct observed marker slices stay separate so omitting one
    gene retains SNPs unique to its neighbour while conservatively omitting
    ambiguous overlap SNPs. Genes that map to the exact same observed marker
    slice are combined once and tagged with ``ambiguous_snps``.
    """
    gs, ge, gene_ids = genes
    if not len(gs) or not len(snp_pos):
        return ()
    a_idx = np.searchsorted(snp_pos, gs, side="left")
    b_idx = np.searchsorted(snp_pos, ge, side="right")
    valid = np.flatnonzero((ge >= gs) & (a_idx < b_idx))
    if len(valid) == 0:
        return ()

    m_count = len(local_depth)
    diff = np.zeros(m_count + 1, dtype=np.int64)
    by_slice: dict[tuple[int, int], tuple[list[str], int, int]] = {}
    for idx in valid:
        a0 = int(a_idx[idx])
        b0 = int(b_idx[idx])
        lo = int(snp_midx[a0:b0].min())
        hi = int(snp_midx[a0:b0].max()) + 1
        s0 = int(gs[idx])
        e0 = int(ge[idx])
        name = str(gene_ids[idx])
        diff[lo] += 1
        diff[hi] -= 1
        key = (lo, hi)
        prev = by_slice.get(key)
        if prev is None:
            by_slice[key] = ([name], s0, e0)
        else:
            prev[0].append(name)
            by_slice[key] = (prev[0], min(prev[1], s0), max(prev[2], e0))

    cover_count = np.cumsum(diff[:-1])
    spans = []
    for (lo, hi), (names, s0, e0) in sorted(by_slice.items()):
        label = names[0] if len(names) == 1 else "+".join(names[:3])
        spans.append(
            GeneSpan(
                name=label,
                m_lo=lo,
                m_hi=hi,
                depth=float(local_depth[lo:hi].sum()),
                start_bp=s0,
                end_bp=e0,
                ambiguous_snps=int(np.sum(cover_count[lo:hi] >= 2)),
            )
        )
    return tuple(spans)


def _block_gene_structure(annotations, data, ix, marker_depth):
    """Build atomic search units and individual-gene LOGO memberships for a block.

    Transitively overlapping gene spans are merged into single atomic search
    units (carrying full genomic extents in ``unit_span_coords`` so exported
    breakpoints never land inside an atomic gene span), while individual gene
    memberships are kept separate in ``gene_memberships`` for leave-one-gene-out
    sensitivity testing. Gene membership is evaluated at observed SNP
    coordinates while marker intervals are preserved for segment geometry.
    """
    m_count = len(ix)
    chrom = str(data.grid.chrom[ix[0]])
    local_depth = marker_depth[ix]
    starts_ix = np.asarray(data.grid.start[ix], dtype=np.int64)
    ends_ix = np.asarray(data.grid.end[ix], dtype=np.int64)
    marker_coords = np.column_stack((starts_ix, ends_ix))
    snp_pos, snp_midx = _block_snp_positions(data, ix)
    genes = annotations.on_chromosome(chrom)
    gene_memberships = _individual_gene_spans(genes, snp_pos, snp_midx, local_depth)

    if not gene_memberships:
        u_starts = np.arange(m_count, dtype=np.int64)
        u_ends = np.arange(1, m_count + 1, dtype=np.int64)
        return dict(
            unit_bounds=(u_starts, u_ends),
            unit_labels=tuple("" for _ in range(m_count)),
            unit_depths=local_depth,
            unit_coords=marker_coords,
            unit_span_coords=marker_coords,
            gene_memberships=gene_memberships,
            marker_depths=local_depth,
            marker_coords=marker_coords,
        )

    gs, ge, gnames = genes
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

    istarts_arr = np.asarray(istarts, dtype=np.int64)
    iends_arr = np.asarray(iends, dtype=np.int64)
    # Assign each marker to any gene island containing an observed SNP on that
    # marker. If a single multi-SNP marker bridges multiple islands, fuse those
    # islands for the search representation while keeping gene_memberships separate.
    idx_l = np.searchsorted(istarts_arr, snp_pos, side="right") - 1
    inside_l = (idx_l >= 0) & (snp_pos <= iends_arr[np.maximum(idx_l, 0)])
    marker_islands: list[list[int]] = [[] for _ in range(m_count)]
    for k_l in np.flatnonzero(inside_l):
        m_i = int(snp_midx[k_l])
        uid = int(idx_l[k_l])
        if not marker_islands[m_i] or marker_islands[m_i][-1] != uid:
            marker_islands[m_i].append(uid)

    parent = list(range(len(istarts)))

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for uids in marker_islands:
        if len(uids) > 1:
            r0 = _find(uids[0])
            for u_other in uids[1:]:
                r_other = _find(u_other)
                if r0 != r_other:
                    lo_r, hi_r = (r0, r_other) if r0 < r_other else (r_other, r0)
                    parent[hi_r] = lo_r
                    r0 = lo_r

    # Aggregate merged island bounds & labels by root.
    root_start = istarts_arr.copy()
    root_end = iends_arr.copy()
    root_labels = [list(names) for names in ilabels]
    for uid in range(len(istarts)):
        r = _find(uid)
        if r != uid:
            root_start[r] = min(root_start[r], istarts_arr[uid])
            root_end[r] = max(root_end[r], iends_arr[uid])
            root_labels[r].extend(ilabels[uid])

    unit_id = np.empty(m_count, dtype=np.int64)
    for m_i in range(m_count):
        if marker_islands[m_i]:
            unit_id[m_i] = _find(marker_islands[m_i][0])
        else:
            unit_id[m_i] = -(m_i + 1)

    bounds = np.r_[0, np.flatnonzero(np.diff(unit_id)) + 1, m_count]
    u_starts = bounds[:-1].astype(np.int64)
    u_ends = bounds[1:].astype(np.int64)
    u_count = len(u_starts)
    unit_depths = np.empty(u_count, dtype=np.float64)
    unit_coords = np.empty((u_count, 2), dtype=np.int64)
    unit_span_coords = np.empty((u_count, 2), dtype=np.int64)
    unit_labels = []
    for u in range(u_count):
        lo, hi = int(u_starts[u]), int(u_ends[u])
        unit_depths[u] = float(local_depth[lo:hi].sum())
        unit_coords[u, 0] = int(starts_ix[lo])
        unit_coords[u, 1] = int(ends_ix[hi - 1])
        uid = int(unit_id[lo])
        if uid >= 0:
            names = root_labels[uid]
            unit_labels.append(names[0] if len(names) == 1 else "+".join(names[:3]))
            unit_span_coords[u, 0] = min(int(starts_ix[lo]), int(root_start[uid]))
            unit_span_coords[u, 1] = max(int(ends_ix[hi - 1]), int(root_end[uid]))
        else:
            unit_labels.append("")
            unit_span_coords[u, 0] = int(starts_ix[lo])
            unit_span_coords[u, 1] = int(ends_ix[hi - 1])
    return dict(
        unit_bounds=(u_starts, u_ends),
        unit_labels=tuple(unit_labels),
        unit_depths=unit_depths,
        unit_coords=unit_coords,
        unit_span_coords=unit_span_coords,
        gene_memberships=gene_memberships,
        marker_depths=local_depth,
        marker_coords=marker_coords,
    )


@dataclass(frozen=True)
class _BoundaryInputs:
    prepared: PreparedCountsEvidence | PreparedDualEvidence
    data: PreparedCounts
    model: HaplotypeCNModel | TotalCNModel
    options: SharedBoundaryOptions
    block_options: SharedBoundaryOptions
    depth_options: DepthOptions
    regions: tuple | None
    sex_info: SexInference
    shared_phase: np.ndarray | None
    phase_paths: PhasePathPosterior | None

    @property
    def dual(self):
        return isinstance(self.prepared, PreparedDualEvidence)

    def blocks(self):
        return list(
            _blocks(
                self.data,
                self.regions,
                self.block_options,
                dual=self.dual,
                shared_phase=self.shared_phase if self.phase_paths is None else None,
                baseline_ploidy=int(self.model.baseline_ploidy),
            )
        )


def _validate_shared_boundary_inputs(
    prepared,
    reference,
    model,
    parameters,
    regions,
    options,
    depth_options,
    shared_phase,
    phase_paths,
    out,
):
    """Validate inputs, resolve defaults and sex-chromosome exclusions, and prepare data."""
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

    from ..prep.sex_chromosomes import resolve_sex_info

    sex_info = resolve_sex_info(prepared)
    requested_chroms = set(c for c, _, _ in regions) if regions is not None else set()
    effective_options = options
    if not sex_info.y_present and not (requested_chroms & {"chrY", "Y"}):
        excl = tuple(dict.fromkeys((*options.exclude_chromosomes, "chrY", "Y")))
        if excl != options.exclude_chromosomes:
            effective_options = replace(options, exclude_chromosomes=excl)
    data = prepared.bundle.prepared(
        sex_karyotype=sex_info.karyotype, genome=getattr(prepared, "genome", None)
    )
    return _BoundaryInputs(
        prepared=prepared,
        data=data,
        model=model,
        options=options,
        block_options=effective_options,
        depth_options=depth_options,
        regions=regions,
        sex_info=sex_info,
        shared_phase=shared_phase,
        phase_paths=phase_paths,
    )


@dataclass(frozen=True)
class _Calibration:
    parameters: Parameters | DepthParameters | None
    scope: str
    diagnostics: dict | None
    fitted_alpha: float | None


def _calibrate_shared_boundary_parameters(
    inputs, blocks, parameters, fit_options, min_alpha
):
    """Fit on the whole sample when no parameters were supplied."""
    data, model, depth_options = inputs.data, inputs.model, inputs.depth_options
    calibration = "supplied" if parameters is not None else "not_needed"
    diagnostics = None
    fitted_alpha = float(parameters.alpha) if parameters is not None else None
    if blocks and parameters is None:
        if inputs.dual:
            from .joint import fit_joint_depth

            fitted = fit_joint_depth(
                data,
                model,
                options=fit_options,
                depth_options=depth_options,
                shared_phase=inputs.shared_phase,
                phase_paths=inputs.phase_paths,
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
            LOG.info(
                "Flooring Stage-1 depth dispersion alpha from %.4f to %.4f",
                float(parameters.alpha),
                float(min_alpha),
            )
            parameters = replace(parameters, alpha=float(min_alpha))
        calibration = "whole_sample"
    return _Calibration(parameters, calibration, diagnostics, fitted_alpha)


@dataclass(frozen=True)
class _AlleleGuard:
    allele_only: bool
    has_gene_spans: bool
    status: str
    gene_units: bool = False
    prune: bool = False

    @property
    def audit(self):
        return self.gene_units or self.prune


def _resolve_allele_logo_policy(inputs: _BoundaryInputs, fixed_cuts_by_chrom):
    """Determine allele gene-unit and LOGO pruning flags for Stage-1b discovery."""
    prepared, data, dual, options = (
        inputs.prepared,
        inputs.data,
        inputs.dual,
        inputs.options,
    )
    allele_only = bool(
        dual and not np.any((data.genes.expected > 0) & (data.genes.weight > 0))
    )
    gene_starts = getattr(prepared.bundle, "gene_starts", None)
    gene_ends = getattr(prepared.bundle, "gene_ends", None)
    gene_markers = getattr(prepared.bundle, "gene_markers", None)
    gene_ids = getattr(prepared.bundle, "gene_ids", None)
    has_gene_spans = bool(
        gene_starts is not None
        and gene_ends is not None
        and gene_markers is not None
        and gene_ids is not None
        and len(gene_ids) > 0
    )
    if not dual:
        return _AlleleGuard(allele_only, has_gene_spans, "not_applicable_counts_only")
    if fixed_cuts_by_chrom is not None:
        return _AlleleGuard(allele_only, has_gene_spans, "not_applicable_fixed_cuts")
    if not allele_only:
        return _AlleleGuard(allele_only, has_gene_spans, "not_applicable_joint_dual")
    if not has_gene_spans:
        return _AlleleGuard(allele_only, has_gene_spans, "unavailable_no_gene_spans")
    units = bool(options.allele_gene_units)
    prune = bool(options.prune_single_gene_allele_cuts)
    status = "active" if prune else ("diagnostics_only" if units else "disabled")
    return _AlleleGuard(allele_only, has_gene_spans, status, units, prune)


def _resolve_block_fixed_cuts(data, ix, fixed_cuts_by_chrom, fixed_cut_gaps_by_chrom):
    """Map fixed genomic cut positions and gap specs onto block-local marker indices."""
    if fixed_cuts_by_chrom is None:
        return None, None
    chrom_name = data.grid.chrom[ix[0]]
    bp_cuts = fixed_cuts_by_chrom.get(chrom_name, ())
    chrom_gaps = (
        fixed_cut_gaps_by_chrom.get(chrom_name, {})
        if fixed_cut_gaps_by_chrom is not None
        else {}
    )
    starts_ix = data.grid.start[ix]
    local_cuts = []
    specs: dict[int, tuple[int, int, int]] = {}
    for bp in sorted(bp_cuts):
        bp_i = int(bp)
        # Zero-based half-open cut at bp puts 1-based positions <= bp
        # on the left and positions > bp on the right.
        if bp_i < int(starts_ix[0]) or bp_i >= int(starts_ix[-1]):
            continue
        pos = int(np.searchsorted(starts_ix, bp_i, side="right"))
        if 0 < pos < len(ix) and (not local_cuts or pos > local_cuts[-1]):
            local_cuts.append(pos)
            gap_pair = chrom_gaps.get(bp_i)
            if gap_pair is not None:
                specs[pos] = (bp_i, int(gap_pair[0]), int(gap_pair[1]))
    fixed_cuts = (0, *local_cuts, len(ix))
    return fixed_cuts, (specs or None)


def _prune_single_gene_cuts(
    scorer,
    search,
    data,
    ix,
    block: int,
    cuts,
    trace: list[dict],
    options,
    logo_info: dict,
    allele_logo_audit: list[dict],
):
    """Greedily prune interior allele cuts supported only by a single flanking gene."""
    block_id = f"D{block + 1:03d}"
    chrom_str = str(data.grid.chrom[ix[0]])
    while len(cuts) > 2:
        worst_j = None
        worst_gain = np.inf
        for j in range(1, len(cuts) - 1):
            g_val = float(logo_info[j]["logo_removal_gain"])
            if np.isfinite(g_val) and g_val <= 0.0 and g_val < worst_gain:
                worst_gain = g_val
                worst_j = j
        if worst_j is None:
            break
        lo_j, hi_j = scorer.cut_gap(data.grid, ix, cuts[worst_j])
        coord_j = (lo_j + hi_j) // 2
        deleted_j = cuts[:worst_j] + cuts[worst_j + 1 :]
        rem_gain_j = float(search.score(cuts) - search.score(deleted_j))
        info_j = logo_info[worst_j]
        LOG.info(
            "Pruned single-gene allele cut on %s:%d (logo_gain=%.2f, removal_gain=%.2f, dominant=%s)",
            chrom_str,
            coord_j,
            info_j["logo_removal_gain"],
            rem_gain_j,
            info_j["dominant_flank_gene"] or "unknown",
        )
        allele_logo_audit.append(
            make_logo_audit_entry(
                source="stage1b_search",
                chromosome=chrom_str,
                block=block_id,
                coordinate=coord_j,
                gap_start=lo_j,
                gap_end=hi_j,
                removal_gain=rem_gain_j,
                logo_status=info_j.get("logo_status", "tested"),
                logo_removal_gain=float(info_j["logo_removal_gain"]),
                dominant_flank_gene=info_j["dominant_flank_gene"],
                dominant_flank_obs_fraction=float(
                    info_j["dominant_flank_obs_fraction"]
                ),
                dominant_flank_ambiguous_snps=info_j.get(
                    "dominant_flank_ambiguous_snps", 0
                ),
                decision="pruned",
            )
        )
        cuts = deleted_j
        trace.append(
            dict(
                iteration=len(trace),
                move="prune_single_gene",
                score=search.score(cuts),
                cuts=cuts,
            )
        )
        if len(cuts) > 2:
            logo_info = scorer.cut_logo_sensitivity(cuts, options)
        else:
            logo_info = {}
    return cuts, logo_info


def _append_kept_logo_audit(rows: dict, logo_info: dict, allele_logo_audit: list[dict]):
    """Append 'kept' LOGO audit records for surviving inferred boundaries in a block."""
    j_inner = 0
    for b_row in rows["boundaries"]:
        if b_row["kind"] != "inferred_change":
            continue
        j_inner += 1
        info_k = logo_info.get(j_inner, {})
        l_gain = b_row["logo_removal_gain"]
        l_frac = b_row["dominant_flank_obs_fraction"]
        allele_logo_audit.append(
            make_logo_audit_entry(
                source="stage1b_search",
                chromosome=b_row["chromosome"],
                block=b_row["block"],
                stage1b_boundary_id=str(b_row["boundary_id"]),
                coordinate=b_row["coordinate"],
                gap_start=b_row["gap_start"],
                gap_end=b_row["gap_end"],
                removal_gain=float(b_row["removal_gain"]),
                logo_status=b_row.get("logo_status", ""),
                logo_removal_gain=None if pd.isna(l_gain) else float(l_gain),
                dominant_flank_gene=b_row["dominant_flank_gene"],
                dominant_flank_obs_fraction=(
                    None if pd.isna(l_frac) else float(l_frac)
                ),
                dominant_flank_ambiguous_snps=info_k.get(
                    "dominant_flank_ambiguous_snps", 0
                ),
                decision="kept",
            )
        )


def _build_shared_boundary_metadata(
    inputs,
    fit,
    guard,
    fixed_cuts_by_chrom,
    all_blocks_pruning_completed,
    allele_logo_audit,
):
    options, dual, parameters = inputs.options, inputs.dual, fit.parameters
    allele_gene_guard_meta = dict(
        allele_only_input=guard.allele_only,
        requested_allele_gene_units=bool(options.allele_gene_units),
        requested_prune_single_gene_allele_cuts=bool(
            options.prune_single_gene_allele_cuts
        ),
        effective_allele_gene_units=bool(guard.gene_units),
        effective_prune_single_gene_allele_cuts=bool(guard.prune),
        gene_spans_available=bool(guard.has_gene_spans),
        logo_status=guard.status,
        pruning_completed=bool(guard.prune and all_blocks_pruning_completed),
    )
    return dict(
        status="experimental",
        options=asdict(options),
        sex=inputs.sex_info.to_dict(),
        regions=inputs.regions,
        calibration_scope=fit.scope,
        calibration_diagnostics=fit.diagnostics,
        depth_options=asdict(inputs.depth_options),
        depth_reference_model="independent_reference_emissions_v1",
        evidence_channels=("counts", "alleles") if dual else ("counts",),
        shared_phase_used=bool(
            inputs.shared_phase is not None or inputs.phase_paths is not None
        ),
        phase_paths_used=bool(inputs.phase_paths is not None),
        physical_phase_used=bool(
            dual and inputs.prepared.bundle.loci.physical_transitions is not None
        ),
        stage1_alpha_fitted=fit.fitted_alpha,
        stage1_alpha_used=(float(parameters.alpha) if parameters is not None else None),
        stage1_mu_used=(
            float(getattr(parameters, "mu", 0.0)) if parameters is not None else None
        ),
        allele_gene_guard=allele_gene_guard_meta,
        stage1_allele_logo_audit=allele_logo_audit,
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


def _compute_block_emissions(
    data,
    model,
    parameters,
    active: np.ndarray,
    *,
    dual: bool,
    depth_options,
    shared_phase,
    phase_paths,
):
    """Evaluate validated finite observation emissions on the active marker axis."""
    variance = gene_variance(data, parameters.alpha)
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
        emissions = np.stack(
            [e[active] for e in workspace.emissions(parameters, variance=variance)]
        )
    else:
        workspace = None
        emissions = DepthWorkspace(data, model, depth_options).emissions(
            parameters, variance=variance
        )[:, active]
    if (
        np.isnan(emissions).any()
        or np.isposinf(emissions).any()
        or not np.isfinite(emissions.max(axis=tuple(range(2, emissions.ndim)))).all()
    ):
        raise ValueError("shared boundaries require finite observation emissions")
    return emissions, workspace


def _fit_boundary_block(
    block: int,
    ix: np.ndarray,
    *,
    inputs: _BoundaryInputs,
    guard: _AlleleGuard,
    annotations,
    workspace,
    active: np.ndarray,
    emissions: np.ndarray,
    prior: np.ndarray,
    fixed_cuts_by_chrom,
    fixed_cut_gaps_by_chrom,
    marker_depth,
    allele_logo_audit: list[dict],
):
    """Build local channel scorer, fit or evaluate cuts, and tabulate one chromosome block."""
    from .shared_boundary_result import build_block_tables

    data, model, options = inputs.data, inputs.model, inputs.options
    LOG.info(
        "Fitting shared boundaries: block %d, %s, %d markers",
        block + 1,
        data.grid.chrom[ix[0]],
        len(ix),
    )
    local_emissions = emissions[:, np.searchsorted(active, ix)]
    fixed_cuts, fixed_cut_specs = _resolve_block_fixed_cuts(
        data, ix, fixed_cuts_by_chrom, fixed_cut_gaps_by_chrom
    )
    if inputs.dual:
        from .phase_paths import compress_phase

        gene_args = {}
        if fixed_cuts is None and guard.audit:
            gene_args = _block_gene_structure(annotations, data, ix, marker_depth)
            if not guard.gene_units:
                gene_args = {
                    key: gene_args[key]
                    for key in ("gene_memberships", "marker_depths", "marker_coords")
                }
        scorer = DualBoundaryEvidence(
            local_emissions,
            prior,
            compress_phase(workspace.phase_transitions, ix),
            workspace.phase_initial[ix],
            fixed_cuts=fixed_cuts,
            **gene_args,
        )
    else:
        scorer = CountsBoundaryEvidence(local_emissions, prior)

    search = _BoundarySearch(scorer, prior, options, use_focal=fixed_cuts is None)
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
        rows, posterior, seg_ll = build_block_tables(
            data,
            model,
            ix,
            block,
            search,
            cuts,
            trace,
            False,
            compute_profiles=False,
            logo_info={},
            logo_pruning_completed=False,
            fixed_cut_specs=fixed_cut_specs,
        )
        return rows, posterior, seg_ll, False

    cuts, trace, converged = search.fit()
    logo_info = {}
    block_pruning_completed = False
    if guard.audit and hasattr(scorer, "cut_logo_sensitivity"):
        if len(cuts) > 2:
            logo_info = scorer.cut_logo_sensitivity(cuts, options)
        if guard.prune:
            cuts, logo_info = _prune_single_gene_cuts(
                scorer,
                search,
                data,
                ix,
                block,
                cuts,
                trace,
                options,
                logo_info,
                allele_logo_audit,
            )
            block_pruning_completed = True
    rows, posterior, seg_ll = build_block_tables(
        data,
        model,
        ix,
        block,
        search,
        cuts,
        trace,
        converged,
        logo_info=logo_info,
        logo_pruning_completed=block_pruning_completed,
    )
    if guard.audit:
        _append_kept_logo_audit(rows, logo_info, allele_logo_audit)
    return rows, posterior, seg_ll, block_pruning_completed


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
    fixed_cut_gaps_by_chrom: dict[str, dict[int, tuple[int, int]]] | None = None,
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
    inputs = _validate_shared_boundary_inputs(
        prepared,
        reference,
        model,
        parameters,
        regions,
        options,
        depth_options,
        shared_phase,
        phase_paths,
        out,
    )
    blocks = inputs.blocks()
    fit = _calibrate_shared_boundary_parameters(
        inputs, blocks, parameters, fit_options, min_alpha
    )
    guard = _resolve_allele_logo_policy(inputs, fixed_cuts_by_chrom)
    if inputs.options.focal_candidates is None:
        focal = 32 if guard.allele_only and fixed_cuts_by_chrom is None else 0
        inputs = replace(
            inputs, options=replace(inputs.options, focal_candidates=focal)
        )
    result = _fit_boundary_blocks(
        inputs, blocks, fit, guard, fixed_cuts_by_chrom, fixed_cut_gaps_by_chrom
    )
    if out is not None:
        result.save(out)
    return result


def _fit_boundary_blocks(
    inputs, blocks, fit, guard, fixed_cuts_by_chrom, fixed_cut_gaps_by_chrom
):
    """Share emissions across blocks and collect each block's rows and posteriors."""
    data, model, dual = inputs.data, inputs.model, inputs.dual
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
    allele_logo_audit: list[dict] = []
    all_blocks_pruning_completed = guard.prune
    marker_depth = _allele_marker_depths(data) if guard.audit else None
    if blocks:
        active = np.sort(np.concatenate(blocks))
        emissions, workspace = _compute_block_emissions(
            data,
            model,
            fit.parameters,
            active,
            dual=dual,
            depth_options=inputs.depth_options,
            shared_phase=inputs.shared_phase,
            phase_paths=inputs.phase_paths,
        )
        prior = np.asarray(model.initial)
        annotations = (
            AlleleGenes.for_discovery(inputs.prepared, data)
            if marker_depth is not None
            else None
        )
        for block, ix in enumerate(blocks):
            rows, posterior, seg_ll, block_pruned = _fit_boundary_block(
                block,
                ix,
                inputs=inputs,
                guard=guard,
                annotations=annotations,
                workspace=workspace,
                active=active,
                emissions=emissions,
                prior=prior,
                fixed_cuts_by_chrom=fixed_cuts_by_chrom,
                fixed_cut_gaps_by_chrom=fixed_cut_gaps_by_chrom,
                marker_depth=marker_depth,
                allele_logo_audit=allele_logo_audit,
            )
            if guard.prune:
                all_blocks_pruning_completed = (
                    all_blocks_pruning_completed and block_pruned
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
    metadata = _build_shared_boundary_metadata(
        inputs,
        fit,
        guard,
        fixed_cuts_by_chrom,
        all_blocks_pruning_completed,
        allele_logo_audit,
    )
    return _assemble_boundary_result(
        inputs, fit.parameters, metadata, tables, state_labels, all_seg_ll, p, assessed
    )


def _assemble_boundary_result(
    inputs, parameters, result_metadata, tables, state_labels, all_seg_ll, p, assessed
):
    from .region_states import (
        RegionStateEvidence,
        region_evidence_context_key,
    )
    from .shared_boundary_result import SharedBoundaryResult

    prepared, model = inputs.prepared, inputs.model
    shared_phase, phase_paths = inputs.shared_phase, inputs.phase_paths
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
    return SharedBoundaryResult(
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
