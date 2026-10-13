"""Experimental search-maximum residual null; not calibrated family-wise error."""

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from .clone_calling import _split_tree
from .self_clones import correlation_distance


def maximum(d, cells):
    n = len(cells)
    tree = linkage(squareform(d, checks=False), method="average")
    members = {i: [i] for i in range(n)}
    best = 0.0
    for k, row in enumerate(tree):
        a, b = [members[int(i)] for i in row[:2]]
        members[n + k] = a + b
        if min(len(a), len(b)) != 1:
            continue
        sib = a if len(a) > len(b) else b
        if len(sib) < 3:
            continue
        between = np.average(d[np.ix_(a, b)], weights=np.outer(cells[a], cells[b]))
        scores = [
            np.average(
                d[i, [j for j in sib if j != i]],
                weights=cells[[j for j in sib if j != i]],
            )
            for i in sib
        ]
        best = max(best, between - np.quantile(scores, 0.95))
    return best


def calibrate(x, distances, cells, seed=9231, repeats=256):
    pilot, _ = _split_tree(distances, cells, proposal=correlation_distance(x))
    groups = [
        np.flatnonzero(pilot == g) for g in set(pilot) - {0} if sum(pilot == g) >= 3
    ]
    if not groups:
        return float("inf"), dict(status="no_pilot_groups")
    # Whole barcode residual vectors preserve spatial covariance and biological variability.
    centres = [x[:, ix].mean(1) for ix in groups]
    residual = np.concatenate(
        [x[:, ix] - mu[:, None] for ix, mu in zip(groups, centres)], axis=1
    )
    rng = np.random.default_rng(seed)
    maxima = []
    for _ in range(repeats):
        peak = 0.0
        for mu in centres:
            ix = rng.integers(residual.shape[1], size=len(cells))
            sign = rng.choice([-1.0, 1.0], size=len(cells))
            null = mu[:, None] + residual[:, ix] * sign
            peak = max(peak, maximum(correlation_distance(null), cells))
        maxima.append(peak)
    return float(np.quantile(maxima, 0.95)), dict(
        status="complete",
        pilot_sizes=[len(ix) for ix in groups],
        repeats=repeats,
        maxima=maxima,
    )
