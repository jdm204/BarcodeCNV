"""In-memory count resampling shared by discovery and region extension."""

from dataclasses import replace

import numpy as np
from scipy.sparse import csr_matrix

from .smoothing import infercnv_smoothing


class InsufficientExpression(ValueError):
    """A resample cannot support cohort-median expression centring."""


class DiscoveryData:
    def __init__(self, prepared, seed):
        original = prepared.bundle
        sizes = np.bincount(original.membership, minlength=len(original.barcodes))
        self.barcodes = tuple(np.asarray(original.barcodes)[sizes >= 2])
        self.excluded = tuple(np.asarray(original.barcodes)[sizes < 2])
        selected = np.flatnonzero(sizes[original.membership] >= 2)
        self.bundle = (
            replace(
                original,
                cell_ids=tuple(original.cell_ids[i] for i in selected),
                barcode_labels=tuple(original.barcode_labels[i] for i in selected),
                libraries=original.libraries[selected],
                expression=original.expression[:, selected],
                h1=original.h1[:, selected],
                h2=original.h2[:, selected],
            )
            if len(selected)
            else None
        )
        self.rng = np.random.default_rng(seed)
        self.kind = prepared.kind
        if self.bundle is None:
            self.members = []
            return
        b = self.bundle
        # Fix the expression axis once across the whole cohort, before splitting
        # or resampling cells. Unmeasured rows must not dilute window/bin means,
        # satisfy minimum-gene thresholds, or extend the genomic search domain.
        # Zeros within particular barcodes or resamples remain observations.
        informative = np.asarray(original.expression.sum(axis=1)).ravel() > 0
        self.expression = b.expression[informative]
        self.gene_ids = np.asarray(b.gene_ids)[informative]
        gene_markers = b.gene_markers[informative]
        self.members = [
            np.flatnonzero(b.membership == i) for i in range(len(b.barcodes))
        ]
        self.halves = [[], []]
        for ix in self.members:
            perm = self.rng.permutation(ix)
            self.halves[0].append(perm[: len(ix) // 2])
            self.halves[1].append(perm[len(ix) // 2 :])
        self.chrom = np.asarray(b.grid.chrom)[gene_markers]
        self.position = ((b.grid.start.astype(float) + b.grid.end) / 2)[gene_markers]
        self.locus_chrom = np.asarray(b.grid.chrom)[b.loci.marker]
        self.locus_position = ((b.grid.start.astype(float) + b.grid.end) / 2)[
            b.loci.marker
        ]

    def weights(self, groups, *, rng=None):
        weights = np.zeros(len(self.bundle.cell_ids))
        for ix in groups:
            np.add.at(
                weights, ix if rng is None else rng.choice(ix, len(ix), replace=True), 1
            )
        return weights

    def pool(self, weights, *, alleles=False):
        b = self.bundle
        matrix = csr_matrix(
            (weights, (np.arange(len(weights)), b.membership)),
            shape=(len(weights), len(b.barcodes)),
        )
        if alleles:
            return (b.h1 @ matrix).toarray(), (b.h2 @ matrix).toarray()
        return (self.expression @ matrix).toarray(), np.asarray(
            b.libraries @ matrix
        ).ravel()

    def feature(self, counts, library, width=1):
        reference = np.median(counts / library[None, :], axis=1)
        if reference.sum() <= 0 or np.any(counts.sum(0) <= 0):
            raise InsufficientExpression(
                "insufficient expression for cohort-median centring"
            )
        reference *= np.median(counts.sum(0)) / reference.sum()
        return np.nan_to_num(
            infercnv_smoothing(
                counts, self.chrom, reference=reference, window_length=width
            ),
            nan=0.0,
        )

    def effective_cells(self, weights):
        b = self.bundle
        return np.array(
            [
                np.sum(b.libraries[ix] * weights[ix]) ** 2
                / np.sum(b.libraries[ix] ** 2 * weights[ix])
                for ix in self.members
            ]
        )

    def phase_transitions(self, ix):
        switch = -np.expm1(-2 * np.diff(self.bundle.loci.genetic_cm[ix])) / 2
        transition = np.empty((len(switch), 2, 2))
        transition[:, 0, 0] = transition[:, 1, 1] = 1 - switch
        transition[:, 0, 1] = transition[:, 1, 0] = switch
        with np.errstate(divide="ignore"):
            return np.log(transition)


def partition_modes(values, weights, minimum):
    order = np.argsort(values)
    best = (np.inf, None)
    for k in range(minimum, len(values) - minimum + 1):
        labels = np.zeros(len(values), int)
        labels[order[k:]] = 1
        means = np.array(
            [
                np.average(values[labels == g], weights=weights[labels == g] + 1e-6)
                for g in [0, 1]
            ]
        )
        loss = np.sum(weights * (values - means[labels]) ** 2)
        if loss < best[0]:
            best = (loss, labels)
    return best[1]
