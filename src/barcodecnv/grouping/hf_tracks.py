"""Matched input and peer-oriented haplotype fractions for the signals plot."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from ..core.genome import ALLELE_FLANK_BP, locus_unit_spans, normalize_chromosome
from ..core.numerics.hf_orientation import peer_flips
from .allele_channel import _observed_islands

_BIN_BP = 5_000_000


@dataclass(frozen=True)
class HaplotypeTracks:
    chromosomes: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    depth: np.ndarray
    observed: np.ndarray
    adjusted: np.ndarray


def haplotype_tracks(result) -> HaplotypeTracks | None:
    """Pool each barcode's own votes in identical bins before and after flips."""
    calls = result.calls
    bundle = calls._require_prepared("plot_signals").bundle
    loci = bundle.loci
    if not len(loci):
        return None
    nb = len(bundle.barcodes)
    cells = np.arange(len(bundle.cell_ids))
    pool = csr_matrix(
        (np.ones(len(cells)), (cells, bundle.membership)), shape=(len(cells), nb)
    )
    h1 = (bundle.h1 @ pool).tocsr()
    h2 = (bundle.h2 @ pool).tocsr()
    chrom = np.asarray(bundle.grid.chrom)[loci.marker]
    islands = _observed_islands(bundle, result.gene_islands, ALLELE_FLANK_BP)
    switch = np.exp(calls.model.phase_transitions(bundle)[:, 0, 1])
    # One deterministic partition for the whole genome, independent of clone order.
    folds = np.random.default_rng(781).permutation(nb) % 5
    supplied = calls.shared_phase
    unknown = supplied is not None and not np.isfinite(supplied).any()
    rows = []
    totals = []
    for ch in dict.fromkeys(chrom):
        ix = np.flatnonzero(chrom == ch)
        pos = loci.position[ix]
        starts, _ = locus_unit_spans(pos, normalize_chromosome(ch), islands)
        weight = bundle.het[ix, None]
        if unknown:
            weight = np.zeros_like(weight)
        first = h1[ix].toarray() * weight
        depth = first + h2[ix].toarray() * weight
        flips = peer_flips(first, depth, pos, starts, switch[ix[:-1]], folds)
        adjusted = np.where(flips, depth - first, first)
        # Preserve explicitly supplied phase in the observed track. Peer phase
        # is always inferred directly from the prepared haplotypes.
        if supplied is not None:
            q = np.where(np.isfinite(supplied[ix]), supplied[ix], 1.0)[:, None]
            first = q * first + (1 - q) * (depth - first)
        bins = pos // _BIN_BP
        ids, index = np.unique(bins, return_index=True)
        for i in ids:
            rows.append((ch, i * _BIN_BP, min((i + 1) * _BIN_BP, int(pos[-1]) + 1)))
        totals.append(
            np.stack(
                [np.add.reduceat(x, index, axis=0) for x in (depth, first, adjusted)]
            )
        )
    chromosomes, left, right = zip(*rows)
    depth, observed, adjusted = np.concatenate(totals, axis=1).transpose(0, 2, 1)

    def fraction(x):
        return np.divide(x, depth, out=np.full_like(depth, np.nan), where=depth > 0)

    return HaplotypeTracks(
        np.asarray(chromosomes),
        np.asarray(left),
        np.asarray(right),
        depth,
        fraction(observed),
        fraction(adjusted),
    )
