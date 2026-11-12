"""Collective expression proposals; acceptance belongs to local validation."""

import numpy as np
from scipy.cluster.hierarchy import linkage

from .bootstrap import aggregate_cells
from .smoothing import infercnv_smoothing


def expression_profiles(bundle, window_length):
    members = [
        np.flatnonzero(bundle.membership == i) for i in range(len(bundle.barcodes))
    ]
    counts = aggregate_cells(bundle.expression, members)
    libraries = np.array([bundle.libraries[ix].sum() for ix in members])
    if np.any(libraries <= 0) or np.any(counts.sum(0) <= 0):
        return np.empty((len(members), 0))
    reference = np.median(counts / libraries[None, :], axis=1)
    if reference.sum() <= 0:
        return np.empty((len(members), 0))
    reference *= np.median(counts.sum(0)) / reference.sum()
    values = infercnv_smoothing(
        counts,
        np.asarray(bundle.grid.chrom)[bundle.gene_markers],
        reference=reference,
        window_length=window_length,
    )
    return values[np.isfinite(values).all(axis=1)].T


def tree_bipartitions(profiles, members, barcodes):
    """Each internal subtree versus its complement, with stable tie ordering.

    This gives at most n-2 additional collective proposals. Constant profiles
    cannot define correlation distances, so no tree is proposed in that case.
    Singleton proposals remain the responsibility of the caller.
    """
    members = tuple(sorted(members, key=lambda i: barcodes[i]))
    if len(members) < 4 or profiles.shape[1] < 2:
        return []
    values = profiles[list(members)]
    if not np.isfinite(values).all() or np.any(np.ptp(values, axis=1) == 0):
        return []
    tree = linkage(values, method="average", metric="correlation")
    descendants = {i: (member,) for i, member in enumerate(members)}
    pairs = set()
    for node, row in enumerate(tree, len(members)):
        left = tuple(sorted(descendants[int(row[0])] + descendants[int(row[1])]))
        descendants[node] = left
        right = tuple(sorted(set(members) - set(left)))
        if min(len(left), len(right)) >= 2:
            pairs.add(tuple(sorted((left, right))))
    return sorted(pairs)
