"""Experimental grouping of depth-adjusted CN probability shapes.

Candidate partitions are compared with a covariance-matched Gaussian cloud.
This stopping heuristic is not calibrated and can hide small clones or retain
false splits. Distance margins are not clone probabilities.
"""

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import cdist, pdist, squareform

from .clone_calling import CloneCalls
from .data import Grid

BIN_BP = 5_000_000
CORE_FRACTION = 0.5
MEMBERSHIP_MARGIN = 0.15
STOPPING_DRAWS = 255
STOPPING_SEED = 47022
STOPPING_CUTOFF = 0.05


def _bin_probabilities(probabilities, grid):
    """Physical-bin means of midpoint-extended marker calls, not gene averages.

    As in the genome plots, internal gaps meet at marker midpoints, without
    extrapolating beyond the first/last observed interval on each chromosome.
    """
    chrom = np.asarray(grid.chrom)
    left = grid.start.astype(float) - 1
    right = grid.end.astype(float).copy()
    centers = (left + right) / 2
    values = []
    for chromosome in dict.fromkeys(chrom):
        ix = np.flatnonzero(chrom == chromosome)
        midpoints = (centers[ix[:-1]] + centers[ix[1:]]) / 2
        left[ix[1:]] = midpoints
        right[ix[:-1]] = midpoints
        for lo in range(0, int(right[ix].max()), BIN_BP):
            hi = min(lo + BIN_BP, int(right[ix].max()))
            weights = np.maximum(
                0, np.minimum(right[ix], hi) - np.maximum(left[ix], lo)
            )
            keep = weights > 0
            if keep.any():
                values.append(
                    np.average(
                        probabilities[:, ix[keep]], axis=1, weights=weights[keep]
                    )
                )
    return np.stack(values, axis=1)


def _normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _silhouette(distance, labels):
    values = []
    groups = np.unique(labels)
    for i, group in enumerate(labels):
        own = labels == group
        if own.sum() == 1:
            # A singleton has no within-cluster distance; its silhouette is zero.
            values.append(0.0)
            continue
        within = distance[i, own].sum() / (own.sum() - 1)
        between = min(distance[i, labels == g].mean() for g in groups if g != group)
        values.append((between - within) / max(within, between, 1e-12))
    return float(np.mean(values))


def _partition(xc):
    """Select K by silhouette after spectral embedding of normalized core rows."""
    distance = squareform(pdist(xc, "euclidean"))
    scale = np.sort(distance, axis=1)[:, min(5, len(xc) - 1)]
    affinity = np.exp(
        -(distance**2) / np.maximum(scale[:, None] * scale[None, :], 1e-10)
    )
    np.fill_diagonal(affinity, 0)
    degree = np.sqrt(np.maximum(affinity.sum(1), 1e-12))
    affinity /= degree[:, None] * degree[None, :]
    eigenvalues, vectors = np.linalg.eigh(affinity)
    dimensions = min(8, max(1, len(xc) // 2))
    embedding = _normalize(
        vectors[:, np.argsort(eigenvalues)[::-1][1 : dimensions + 1]]
    )
    tree = linkage(embedding, method="ward")
    candidates, nodes = [], []
    for k in range(2, min(8, len(xc) // 2) + 1):
        labels = cut_tree(tree, n_clusters=k).ravel() + 1
        sizes = np.bincount(labels)[1:]
        if sizes.min() < 2:
            continue
        score = _silhouette(distance, labels)
        candidates.append((labels, score))
        nodes.append(dict(groups=k, sizes=sizes.tolist(), silhouette=score))
    if not candidates:
        return None
    labels, score = max(candidates, key=lambda item: item[1])
    return labels, score, nodes, dimensions


def _gaussian_stopping(residual, design, core, observed):
    """Repeat the full K search against a continuous covariance-matched cloud.

    Covariance is estimated from observed residual shapes, including any clone
    signal. Original row amplitudes are restored before depth projection. This
    heuristic reference does not simulate counts or refit the HMM.
    """
    n = len(residual)
    shapes = _normalize(residual)
    norms = np.linalg.norm(residual, axis=1)
    projector = np.eye(n) - design @ np.linalg.pinv(design)
    rng = np.random.default_rng(STOPPING_SEED)
    scores = []
    for _ in range(STOPPING_DRAWS):
        cloud = rng.normal(size=(n, n)) @ shapes / np.sqrt(n)
        cloud = projector @ (cloud * norms[:, None])
        fitted = _partition(_normalize(cloud)[core])
        scores.append(fitted[1] if fitted is not None else -1.0)
    tail = float((1 + np.sum(np.asarray(scores) >= observed)) / (STOPPING_DRAWS + 1))
    return dict(
        status="assessed",
        observed_silhouette=observed,
        reference_scores=scores,
        tail_fraction=tail,
        split_supported=tail <= STOPPING_CUTOFF,
    )


def call_depth_spectral(probabilities, cells, grid):
    """Called via call_clones after probability/cell-axis validation.

    Discovery uses high-cell-count barcodes; queries use fixed normalized group
    centroids, excluding the query from its own discovery-group centroid. The
    regression removes an intercept and linear/quadratic standardized log-cell
    effects separately for each bin/class. It can remove biology confounded
    with cell count. The original probability arrays are never modified.
    """
    if not isinstance(grid, Grid) or len(grid) != probabilities.shape[1]:
        raise ValueError("depth_spectral requires the matching full marker Grid")
    n = len(cells)
    binned = _bin_probabilities(probabilities, grid)
    x = binned[:, :, 1:].reshape(n, -1)
    depth = np.log1p(cells)
    depth = (depth - depth.mean()) / max(depth.std(), 1e-12)
    design = np.column_stack([np.ones(n), depth, depth * depth])
    x = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    # Do not magnify numerical residuals from an exactly explained/flat profile.
    informative = np.linalg.norm(x, axis=1) > 1e-10
    x[~informative] = 0
    residual = x.copy()
    x = _normalize(x)
    cutoff = float(np.quantile(cells, 1 - CORE_FRACTION))
    core = np.flatnonzero((cells >= cutoff) & informative)
    discovered = np.zeros(n, dtype=int)
    info = dict(
        experimental=True,
        bin_bp=BIN_BP,
        bins=binned.shape[1],
        bin_weighting="physical span of midpoint-extended marker calls",
        depth_covariate="standardized log1p(cells), intercept plus linear and quadratic",
        core_fraction=CORE_FRACTION,
        core_cell_cutoff=cutoff,
        core_indices=core.tolist(),
        membership_margin=MEMBERSHIP_MARGIN,
        membership_metric="relative nearest-versus-second squared centroid distance",
        stability="unavailable; preference_margin is not bootstrap support",
        cluster_search=[2, 8],
        stopping_rule=dict(
            method="covariance_gaussian",
            status="unassessable",
            draws=STOPPING_DRAWS,
            seed=STOPPING_SEED,
            cutoff=STOPPING_CUTOFF,
            interpretation="approximate continuous-cloud comparison, not a calibrated one-clone test",
        ),
    )

    def unresolved(reason, nodes=None):
        return CloneCalls(
            "depth_spectral",
            np.zeros(n, dtype=int),
            discovered.copy(),
            discovered.copy(),
            np.full(n, np.nan),
            [] if nodes is None else nodes,
            [dict(barcode_index=i, accepted=False, reason=reason) for i in range(n)],
            evidence="depth_adjusted_cn",
            feature_info=dict(info, status=reason),
        )

    if not informative.any():
        return unresolved("no_residual_variation")
    if len(core) < 4:
        return unresolved("insufficient_discovery_barcodes")
    xc = x[core]
    selected = _partition(xc)
    if selected is None:
        return unresolved("no_admissible_partition")
    labels, score, nodes, dimensions = selected
    groups = np.unique(labels)
    discovered[core] = labels
    for node in nodes:
        node["selected"] = node["groups"] == len(groups)
    info.update(
        status="partition_selected",
        selected_groups=len(groups),
        selection_score=score,
        embedding_dimensions=dimensions,
    )
    stopping = _gaussian_stopping(residual, design, core, score)
    info["stopping_rule"].update(stopping)
    if not stopping["split_supported"]:
        info["status"] = "undivided"
        return CloneCalls(
            "depth_spectral",
            np.ones(n, dtype=int),
            discovered,
            np.zeros(n, dtype=int),
            np.full(n, np.nan),
            nodes,
            [
                dict(
                    barcode_index=i,
                    proposed_group=1,
                    accepted=True,
                    reason="no_excess_spectral_structure",
                    preference_margin=np.nan,
                )
                for i in range(n)
            ],
            evidence="depth_adjusted_cn",
            feature_info=info,
        )
    centers = _normalize(np.stack([xc[labels == g].mean(0) for g in groups]))
    costs = cdist(x, centers, "euclidean") ** 2
    for ci, i in enumerate(core):
        others = xc[(labels == labels[ci]) & (np.arange(len(core)) != ci)]
        costs[i, labels[ci] - 1] = np.sum(
            (x[i] - _normalize(others.mean(0)[None, :])[0]) ** 2
        )
    order = np.argsort(costs, axis=1)
    nearest = costs[np.arange(n), order[:, 0]]
    second = costs[np.arange(n), order[:, 1]]
    margin = (second - nearest) / np.maximum(second, 1e-12)
    proposed = groups[order[:, 0]]
    result = proposed.copy()
    result[(margin < MEMBERSHIP_MARGIN) | ~informative] = 0
    for group in groups:
        if np.sum(result == group) < 2:
            result[result == group] = 0
    audit = []
    for i in range(n):
        peers = core[(labels == proposed[i]) & (core != i)]
        audit.append(
            dict(
                barcode_index=i,
                anchor_group=int(discovered[i]),
                proposed_group=int(proposed[i]),
                reference_members=peers.tolist(),
                nearest_distance=float(nearest[i]),
                second_distance=float(second[i]),
                preference_margin=float(margin[i]) if informative[i] else np.nan,
                accepted=bool(result[i]),
                reason="no_residual_variation"
                if not informative[i]
                else "ambiguous_preference"
                if margin[i] < MEMBERSHIP_MARGIN
                else "unreplicated_group"
                if result[i] == 0
                else "assigned",
            )
        )
    return CloneCalls(
        "depth_spectral",
        result,
        discovered,
        discovered.copy(),
        np.full(n, np.nan),
        nodes,
        audit,
        evidence="depth_adjusted_cn",
        feature_info=info,
    )
