"""Conditional breakpoint relocation with optimum gene-scale factors on either side."""

from functools import cache

import numpy as np


def reference_edge_profiles(work, post):
    """Yield cut ordinal, legal gap offsets and their profiled changes in bound."""
    if len(post.cuts) < 3:
        return
    w = work._restore(post)
    ref = w.reference
    n = len(w.marker_indices)
    members = post.barcode_to_clone or tuple(range(ref.depth.shape[0]))
    genes = [[] for _ in range(n)]
    for g in ref.genes:
        genes[ref.local[int(ref.depth.markers[g])]].append(g)
    states = [
        np.stack([chain.probabilities for chain in chains])[list(members)]
        for chains in post.cn_chains
    ]
    allele = (
        [
            np.einsum("bmks,ms->bmk", w._component_emission(i), phase.probabilities)
            for i, phase in enumerate(post.phase_chains)
        ]
        if len(ref.depth.data.alleles.group)
        else []
    )

    @cache
    def gene_score(component, segment, gene):
        _, law = ref.gene_update(gene, states[component][:, segment])
        return law.log_normalizer

    for j, (left, cut, right) in enumerate(
        zip(post.cuts, post.cuts[1:], post.cuts[2:])
    ):
        # Endpoints cannot be relocated onto another boundary.
        difference = np.zeros(right - left)
        for i, mass in enumerate(post.component_weights):
            if not mass:
                continue
            a, b = states[i][:, j], states[i][:, j + 1]
            if np.array_equal(a, b):
                continue
            if allele:
                difference += mass * np.einsum(
                    "bk,bmk->m", a - b, allele[i][:, left:right]
                )
            for k in range(left + 1, right - 1):
                for gene in genes[k]:
                    difference[k - left] += mass * (
                        gene_score(i, j, gene) - gene_score(i, j + 1, gene)
                    )
        gaps = np.arange(left + 1, right)
        cumulative = np.r_[0.0, np.cumsum(difference)]
        yield j + 1, gaps, cumulative[gaps - left] - cumulative[cut - left]


def best_reference_relocation(work, post, tolerance):
    best_cuts, best_gain = post.cuts, tolerance
    for j, gaps, changes in reference_edge_profiles(work, post):
        index = int(np.argmax(changes))
        if changes[index] > best_gain:
            best_gain = float(changes[index])
            best_cuts = (*post.cuts[:j], int(gaps[index]), *post.cuts[j + 1 :])
    return best_cuts, best_gain if best_cuts != post.cuts else 0.0


def identifiable_gap_ranges(work, post):
    """Inclusive offsets of observationally equivalent gaps for a single CN chain.

    A reference-free expression gene contributes the same joint likelihood at
    every common dosage. With one shared chain, only anchored depth or measured
    alleles can localize its transitions. Preserve the ordering of multiple
    cuts between the same pair of informative markers.
    """
    cuts = np.asarray(post.cuts, dtype=int)
    bounds = np.column_stack((cuts, cuts))
    if len(cuts) <= 2 or len(post.cn_chains[0]) != 1:
        return bounds
    ref = work.reference
    data = ref.depth.data
    g, a = data.genes, data.alleles
    depth_markers = g.marker[(g.weight > 0) & (g.expected > 0)]
    allele_markers = data.loci.marker[a.locus[(a.het > 0) & ((a.h1 > 0) | (a.h2 > 0))]]
    anchors = np.flatnonzero(
        np.isin(work.marker_indices, np.union1d(depth_markers, allele_markers))
    )
    # Each internal gap is indexed by the number of informative markers on its left.
    ids = np.searchsorted(anchors, cuts[1:-1])
    for k in np.unique(ids):
        rows = np.flatnonzero(ids == k) + 1
        left = anchors[k - 1] + 1 if k else 1
        right = anchors[k] if k < len(anchors) else cuts[-1] - 1
        order = np.arange(len(rows))
        bounds[rows, 0] = left + order
        bounds[rows, 1] = right - len(rows) + 1 + order
    return bounds
