"""Molecule-aware dual allele counting and physical phase conditioning.

Each RNA molecule (cell, UMI, unambiguous gene tag) contributes at most one
allele-blind dosage vote at its leftmost non-conflicting eligible heterozygous
SNP, preventing same-read double counting across linked variants. Molecules
spanning two or more eligible SNPs provide copy-state-independent relative
parity factors that condition the genetic-map phase switch prior via exact
binary variable elimination within each linked block.
"""

import logging
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import groupby

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.special import logsumexp

from .preprocessing_io import variant_key
from .read_patterns import pattern_blocks

LOG = logging.getLogger(__name__)
PHYSICAL_PHASE_ERROR = 0.01
MAX_ELIMINATION_FRONTIER = 16


def witnessed_pattern(patterns, eligible):
    """Select one actual alignment pattern per molecule without stitching.

    Any eligible SNP with conflicting allele calls across alignments of the
    same molecule is dropped before selecting the alignment covering the most
    non-conflicting eligible SNPs (tie-broken by leftmost locus indices, never
    by allele identity).
    """
    seen = {}
    for pattern in patterns:
        for row, allele in pattern:
            if row in eligible:
                seen[row] = seen[row] | {allele} if row in seen else {allele}
    options = [
        tuple(
            sorted(
                (eligible[row], allele)
                for row, allele in pat
                if row in eligible and len(seen[row]) == 1
            )
        )
        for pat in patterns
    ]
    return min(options, key=lambda pat: (-len(pat), tuple(j for j, _ in pat))), len(
        seen
    )


def records_for_key(rows):
    """Split or conservatively merge records sharing (chromosome, cell, UMI).

    A reused UMI on distinct single-gene annotations with disjoint SNP sets
    represents distinct molecules; otherwise all records for that (cell, UMI)
    are conservatively pooled into a single molecule vote.
    """
    if len(rows) == 1:
        return [rows[0][4]]
    sites = set()
    for _, _, _, gene, patterns in rows:
        observed = {s for p in patterns for s, _ in p}
        if not gene or ";" in gene or sites.intersection(observed):
            return [[p for r in rows for p in r[4]]]
        sites.update(observed)
    return [r[4] for r in rows]


def collapse_molecule_counts(measured, derivation, *, keep_loci=None):
    """Collapse physical read patterns into one dosage vote per molecule and parity links.

    Returns ``(h1, h2, links, audit)`` where ``h1`` and ``h2`` are sparse
    ``csc_matrix`` counts on ``(len(derivation.source_rows), len(measured.cell_ids))``,
    ``links`` maps relative parity tuples to molecule counts, and ``audit``
    summarizes molecule and link totals. When ``keep_loci`` is supplied (a
    boolean mask aligned to ``derivation.source_rows``), excluded loci are
    removed before molecule anchoring and physical phase-link construction so
    molecules spanning an excluded SNP and retained SNPs anchor on the leftmost
    retained SNP and link only retained observations.
    """
    if measured.read_patterns is None:
        raise ValueError("molecule-aware counting requires physical read patterns")
    n_loci = len(derivation.source_rows)
    n_cells = len(measured.cell_ids)
    shape = (n_loci, n_cells)
    cells = {cell: idx for idx, cell in enumerate(measured.cell_ids)}
    if keep_loci is not None:
        keep_arr = np.asarray(keep_loci, dtype=bool)
        if keep_arr.shape != (n_loci,):
            raise ValueError("keep_loci must align with derivation.source_rows")
    else:
        keep_arr = None
    eligible = {
        int(row): idx
        for idx, row in enumerate(derivation.source_rows)
        if derivation.het[idx] > 0 and (keep_arr is None or bool(keep_arr[idx]))
    }
    orientation = derivation.h1_is_alt.tolist()

    h1_rows, h1_cols = [], []
    h2_rows, h2_cols = [], []
    links = Counter()
    stats = Counter()
    by_chrom = {}

    for chrom, skipped, chrom_records in pattern_blocks(
        measured.read_patterns, measured.cell_ids, len(measured.records), eligible
    ):
        before = stats.copy()
        stats["catalogue_entries"] += skipped
        for (_, cell, _umi), group in groupby(
            chrom_records, lambda r: (r[0], r[1], r[2])
        ):
            col = cells.get(cell)
            if col is None:
                continue
            records = list(group)
            stats["catalogue_entries"] += len(records)
            for patterns in records_for_key(records):
                pat, distinct = witnessed_pattern(patterns, eligible)
                if not pat:
                    continue
                anchor, base = pat[0]
                if base != orientation[anchor]:
                    h2_rows.append(anchor)
                    h2_cols.append(col)
                else:
                    h1_rows.append(anchor)
                    h1_cols.append(col)
                stats["molecules"] += 1
                stats["observed_site_votes_in_chosen_alignments"] += len(pat)
                stats["distinct_eligible_sites_before_conflict_filter"] += distinct
                if len(pat) > 1:
                    stats["linked_molecules"] += 1
                    # Copy-state-independent parity vector, invariant to homolog swap.
                    haps = [int(allele != orientation[j]) for j, allele in pat]
                    links[tuple((j, h ^ haps[0]) for (j, _), h in zip(pat, haps))] += 1
        by_chrom[chrom] = dict(stats - before)

    def _to_csc(rows, cols):
        if not rows:
            return csc_matrix(shape, dtype=np.int64)
        mat = coo_matrix(
            (np.ones(len(rows), dtype=np.int64), (rows, cols)),
            shape=shape,
            dtype=np.int64,
        ).tocsc()
        mat.sum_duplicates()
        mat.eliminate_zeros()
        mat.sort_indices()
        return mat

    h1 = _to_csc(h1_rows, h1_cols)
    h2 = _to_csc(h2_rows, h2_cols)
    audit = dict(totals=dict(stats), by_chromosome=by_chrom)
    return h1, h2, links, audit


def _frontier_width(n_links: int, factors) -> int:
    last = np.arange(n_links + 1)
    for pattern, _ in factors:
        end = pattern[-1][0]
        for site, _ in pattern:
            if end > last[site]:
                last[site] = end
    live = [0]
    width = 1
    for j in range(1, n_links + 1):
        if len(live) > width:
            width = len(live)
        live = [s for s in live if last[s] > j] + [j]
    return width


def eliminate(
    prior,
    factors,
    *,
    error_probability=PHYSICAL_PHASE_ERROR,
    max_frontier: int = MAX_ELIMINATION_FRONTIER,
):
    """Exact binary variable elimination for adjacent phase switch posteriors.

    Parameters
    ----------
    prior:
        Log transition array of shape ``(n_links, 2)`` where column 0 is
        ``log P(stay)`` and column 1 is ``log P(switch)``.
    factors:
        Sequence of ``(pattern, count)`` pairs where ``pattern`` is a sorted
        sequence of ``(local_site_index, parity_bit)`` tuples within the block.
    error_probability:
        Per-SNP base/phase-link error rate (default 0.01).

    Returns
    -------
    posterior:
        Array of shape ``(n_links, 2)`` with normalized ``(log P(stay), log P(switch))``.
    max_frontier:
        Maximum active elimination frontier width encountered in the block.
    """
    if not 0 < error_probability < 0.5:
        raise ValueError("error_probability must lie in (0, 0.5)")
    if len(prior) == 0:
        return np.empty((0, 2), dtype=float), 0

    active_factors = list(factors)
    if max_frontier is not None and max_frontier >= 1 and active_factors:
        dropped = 0
        while _frontier_width(len(prior), active_factors) > max_frontier:
            # Drop the single longest-span factor first so short local links stay exact.
            worst_i = max(
                range(len(active_factors)),
                key=lambda idx: (
                    active_factors[idx][0][-1][0] - active_factors[idx][0][0][0],
                    len(active_factors[idx][0]),
                ),
            )
            active_factors.pop(worst_i)
            dropped += 1
        if dropped:
            LOG.warning(
                "Dropped %d ultra-long spanning phase factor(s) to keep elimination "
                "frontier <= %d sites",
                dropped,
                max_frontier,
            )

    ends = defaultdict(list)
    last = np.arange(len(prior) + 1)
    for pattern, count in active_factors:
        end = pattern[-1][0]
        ends[end].append((pattern, count))
        for site, _ in pattern:
            last[site] = max(last[site], end)

    r = np.log(error_probability)
    q = np.log1p(-error_probability)

    live = [0]
    alpha = np.array([0.0, -np.inf])
    trace = []
    for j, tr in enumerate(prior, 1):
        size = 1 << len(live)
        old = np.repeat(np.arange(size), 2)
        new = np.tile([0, 1], size)
        indices = {s: i for i, s in enumerate(live)}
        bit_values = {site: (old >> index) & 1 for site, index in indices.items()}
        bit_values[j] = new
        flip = bit_values[j - 1] ^ new
        potentials = tr[flip].copy()
        for pattern, count in ends[j]:
            mismatches = sum(bit_values[s] ^ parity for s, parity in pattern)
            matches = len(pattern) - mismatches
            potentials += count * np.logaddexp(
                r * mismatches + q * matches, q * mismatches + r * matches
            )
        retained = [s for s in live if last[s] > j] + [j]
        dest = sum(bit_values[s] << i for i, s in enumerate(retained))
        previous = alpha[old] + potentials
        alpha = np.full(1 << len(retained), -np.inf)
        np.logaddexp.at(alpha, dest, previous)
        norm = logsumexp(alpha)
        if not np.isfinite(norm):
            raise ValueError("no supported phase configuration")
        alpha -= norm
        trace.append((old, dest, previous - norm, potentials - norm, flip, size))
        live = retained

    beta = np.zeros_like(alpha)
    posterior = np.zeros((len(prior), 2))
    for j in reversed(range(len(trace))):
        old, dest, forward, potential, flip, size = trace[j]
        logjoint = forward + beta[dest]
        posterior[j] = [logsumexp(logjoint[flip == bit]) for bit in (0, 1)]
        posterior[j] -= logsumexp(posterior[j])
        preceding = np.full(size, -np.inf)
        np.logaddexp.at(preceding, old, potential + beta[dest])
        beta = preceding - logsumexp(preceding)

    max_frontier = max((x[-1].bit_length() - 1 for x in trace), default=0)
    return posterior, max_frontier


def condition_phase_transitions(
    chromosomes,
    genetic_cm,
    links,
    *,
    switch_rate_per_cm=1.0,
    error_probability=PHYSICAL_PHASE_ERROR,
    keep_loci=None,
):
    """Condition adjacent genetic-map phase transitions on same-read parity links.

    Returns ``(transitions, audit)`` where ``transitions`` has shape
    ``(max(0, n_loci - 1), 2, 2)`` containing normalized log transition matrices.
    When ``keep_loci`` excludes masked or ineligible loci, transitions are
    conditioned directly between consecutive retained loci and embedded onto the
    full locus axis (with identity matrices across excluded interior edges) so
    downstream matrix products across masked intervals preserve the exact
    flanking physical phase probability.
    """
    chrom = np.asarray(chromosomes)
    cm = np.asarray(genetic_cm, dtype=float)
    n = len(chrom)
    if len(cm) != n:
        raise ValueError("chromosomes and genetic_cm lengths disagree")
    if n < 2:
        return np.empty((0, 2, 2), dtype=float), dict(
            blocks=0,
            patterns=0,
            molecules=0,
            max_frontier=0,
            touched_links=0,
            change_above_1pp=0,
            switches_below_to_above_half=0,
            error_probability=float(error_probability),
        )

    same = chrom[:-1] == chrom[1:]
    switch = (
        -np.expm1(-2.0 * switch_rate_per_cm * np.where(same, np.diff(cm), 0.0)) / 2.0
    )
    # Keep zero-cM adjacent intervals (e.g. clamped outside the genetic map or
    # sharing a map coordinate) strictly positive so physical read-backed phase
    # links can still override a switch error instead of hitting -inf.
    switch[same] = np.maximum(switch[same], 1e-12)
    switch[~same] = 0.5
    with np.errstate(divide="ignore"):
        prior = np.stack((np.log1p(-switch), np.log(switch)), axis=1)

    if keep_loci is not None:
        keep_arr = np.asarray(keep_loci, dtype=bool)
        if keep_arr.shape != (n,):
            raise ValueError("keep_loci must align with chromosomes")
        if not np.all(keep_arr):
            mat = np.stack((prior, prior[:, ::-1]), axis=1)
            retained = np.flatnonzero(keep_arr)
            if len(retained) < 2:
                return mat, dict(
                    blocks=0,
                    patterns=0,
                    molecules=0,
                    max_frontier=0,
                    touched_links=0,
                    change_above_1pp=0,
                    switches_below_to_above_half=0,
                    error_probability=float(error_probability),
                )
            remap = {int(full_i): k for k, full_i in enumerate(retained)}
            remapped_links = {}
            for pat, count in links.items():
                if any(int(s) not in remap for s, _ in pat):
                    raise ValueError(
                        "physical phase factor references an excluded locus"
                    )
                remapped_links[tuple((remap[int(s)], a) for s, a in pat)] = int(count)
            ret_mat, audit = condition_phase_transitions(
                chrom[retained],
                cm[retained],
                remapped_links,
                switch_rate_per_cm=switch_rate_per_cm,
                error_probability=error_probability,
                keep_loci=None,
            )
            ident = np.array([[0.0, -np.inf], [-np.inf, 0.0]], dtype=float)
            for k in range(len(retained) - 1):
                i_left = int(retained[k])
                i_right = int(retained[k + 1])
                mat[i_left] = ret_mat[k]
                if i_right > i_left + 1:
                    mat[i_left + 1 : i_right] = ident
            return mat, audit

    posterior = prior.copy()

    factors = []
    for pat, count in sorted(links.items()):
        if chrom[pat[0][0]] != chrom[pat[-1][0]]:
            raise ValueError("physical phase factor cannot span different chromosomes")
        factors.append((pat, int(count)))

    blocks = []
    for pat, count in sorted(factors, key=lambda row: row[0][0][0]):
        left, right = pat[0][0], pat[-1][0]
        if not blocks or left > blocks[-1][1]:
            blocks.append([left, right, []])
        blocks[-1][1] = max(blocks[-1][1], right)
        blocks[-1][2].append((pat, count))

    width = 0
    for left, right, within in blocks:
        local = [([(s - left, a) for s, a in pat], count) for pat, count in within]
        posterior[left:right], w = eliminate(
            prior[left:right], local, error_probability=error_probability
        )
        width = max(width, w)

    mat = np.stack((posterior, posterior[:, ::-1]), axis=1)
    ps = np.exp(posterior[:, 1])
    audit = dict(
        blocks=len(blocks),
        patterns=len(factors),
        molecules=int(sum(count for _, count in factors)),
        max_frontier=int(width),
        touched_links=int(sum(right - left for left, right, _ in blocks)),
        change_above_1pp=int(np.sum(np.abs(ps - switch) > 0.01)),
        switches_below_to_above_half=int(np.sum((switch < 0.5) & (ps > 0.5))),
        error_probability=float(error_probability),
    )
    return mat, audit


def apply_molecule_counting(
    bundle,
    measured,
    derivation,
    *,
    error_probability=PHYSICAL_PHASE_ERROR,
    keep_loci=None,
):
    """Apply molecule-aware dosage counting and physical phase transitions to a bundle."""
    if measured.cell_ids != bundle.cell_ids:
        raise ValueError("measured allele and bundle cell axes differ")
    keys = [variant_key(measured.records[i]) for i in derivation.source_rows]
    chroms = tuple(bundle.grid.chrom[m] for m in bundle.loci.marker)
    if (
        len(keys) != len(bundle.loci)
        or tuple(k[0] for k in keys) != chroms
        or not np.array_equal([k[1] for k in keys], bundle.loci.position)
    ):
        raise ValueError("derived allele loci disagree with bundle SNP axis")

    raw_h1, raw_h2 = derivation.haplotype_counts(measured)
    site_votes = int(raw_h1.sum() + raw_h2.sum())
    keep_arr = (
        np.asarray(keep_loci, dtype=bool)
        if keep_loci is not None
        else np.ones(len(derivation.source_rows), dtype=bool)
    )
    if keep_arr.shape != (len(derivation.source_rows),):
        raise ValueError("keep_loci must align with derivation.source_rows")
    retained_site_votes = (
        int(raw_h1[keep_arr].sum() + raw_h2[keep_arr].sum())
        if keep_loci is not None
        else site_votes
    )
    active_phase_loci = (derivation.het > 0) & keep_arr

    h1, h2, links, count_audit = collapse_molecule_counts(
        measured, derivation, keep_loci=keep_loci
    )
    transitions, phase_audit = condition_phase_transitions(
        chroms,
        bundle.loci.genetic_cm,
        links,
        error_probability=error_probability,
        keep_loci=active_phase_loci,
    )
    count_audit["totals"]["site_votes_before_collapse"] = site_votes
    if keep_loci is not None:
        count_audit["totals"]["retained_site_votes_before_collapse"] = (
            retained_site_votes
        )
    updated = replace(
        bundle,
        h1=h1,
        h2=h2,
        loci=replace(bundle.loci, physical_transitions=transitions),
    )
    return updated, dict(counting=count_audit, physical_phase=phase_audit)
