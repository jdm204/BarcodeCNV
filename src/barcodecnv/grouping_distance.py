"""Distance grouping adapters; each retains its original feature construction."""

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform

from .data import Grid


def group_distance(calls, selected, options, *, method):
    from .spectral_clones import _bin_probabilities, _silhouette, call_depth_spectral

    b = calls.discovery.prepared.bundle
    groups = np.zeros(len(b.barcodes), int)
    markers = np.unique(b.gene_markers[selected[b.gene_markers]])
    metadata = {
        "status": "no_selected_genes",
        "support_kind": "unavailable",
        "selected_markers": int(selected.sum()),
    }
    if len(markers) and len(groups) >= 2:
        # Physical binning extends markers to adjacent midpoints. Give each
        # assessed component its own axis so it cannot fill an unassessed gap.
        components = np.empty(len(b.grid), dtype=object)
        # Split at exclusions, including internal clonal/unresolved intervals.
        # Never interpolate across a filtered gap or across chromosomes.
        active = np.flatnonzero(selected)
        boundaries = (
            np.flatnonzero(
                (np.diff(active) != 1)
                | (
                    np.asarray(b.grid.chrom)[active[1:]]
                    != np.asarray(b.grid.chrom)[active[:-1]]
                )
            )
            + 1
        )
        for run in np.split(active, boundaries):
            a, z = int(run[0]), int(run[-1]) + 1
            components[a:z] = f"{b.grid.chrom[a]}:{a}:{z}"
        grid = Grid(
            tuple(components[markers]), b.grid.start[markers], b.grid.end[markers]
        )
        probabilities = calls.classes[:, markers]
        cells = np.bincount(b.membership, minlength=len(groups))
        if method == "depth_spectral":
            result = call_depth_spectral(probabilities, cells, grid)
            groups = result.groups
            metadata.update(status="complete", feature_info=result.feature_info)
        else:
            bins = _bin_probabilities(probabilities, grid)
            x = bins[:, :, 1:].reshape(len(groups), -1)
            tree = linkage(x, method="average")
            distance = squareform(pdist(x))
            candidates = []
            limit = (
                len(groups) - 1
                if options.max_groups is None
                else min(options.max_groups, len(groups) - 1)
            )
            for k in range(2, limit + 1):
                lab = cut_tree(tree, n_clusters=k).ravel() + 1
                candidates.append((float(_silhouette(distance, lab)), k, lab))
            # Identical profiles do not constitute a discovered split.
            if candidates and np.any(distance > 0):
                best = max(candidates, key=lambda v: v[0])
                if best[0] > 0:
                    groups = best[2]
            metadata.update(
                status="complete",
                candidates=[{"silhouette": s, "groups": k} for s, k, _ in candidates],
            )
    return groups, metadata
