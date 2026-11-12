"""Fixed-grid, arm-aware smoothed expression seed scores."""

import numpy as np
from scipy.linalg import helmert
from scipy.ndimage import convolve1d

from .discovery_data import DiscoveryData, InsufficientExpression


def smoothing_grid(data, options):
    cent = {c: (a, z) for c, a, z in options.centromeres}
    blocks, current, previous = [], [], None
    for i, (chrom, position) in enumerate(zip(data.chrom, data.position)):
        a, z = cent.get(chrom, (np.inf, np.inf))
        key = (chrom, "p" if position < a else "q" if position >= z else "centromere")
        if previous is not None and (
            key != previous[0] or position - previous[1] > options.smoothing_gap_bp
        ):
            blocks.append(np.array(current))
            current = []
        current.append(i)
        previous = (key, position)
    if current:
        blocks.append(np.array(current))
    radius = options.smoothing_genes // 2
    selected = []
    for block in blocks:
        valid = [
            i
            for i in block
            if data.chrom[i] not in options.excluded_chromosomes
            and not (
                data.chrom[i] in cent
                and cent[data.chrom[i]][0] <= data.position[i] < cent[data.chrom[i]][1]
            )
        ]
        for j in range(0, len(valid), options.smoothing_stride):
            if (
                min(len(valid), j + radius + 1) - max(0, j - radius)
                >= options.min_genes
            ):
                selected.append(valid[j])
    return blocks, np.array(selected, int)


def smooth_features(raw, blocks, width):
    radius = width // 2
    kernel = (radius + 1 - abs(np.arange(-radius, radius + 1))).astype(float)
    smooth = np.empty_like(raw)
    for block in blocks:
        mass = convolve1d(np.ones(len(block)), kernel, mode="constant", cval=0.0)
        smooth[block] = (
            convolve1d(raw[block], kernel, axis=0, mode="constant", cval=0.0)
            / mass[:, None]
        )
    return smooth - np.median(smooth, axis=0)


def score_windows(prepared, rows, options):
    from .discovery import _covariance, _expression_score

    data = DiscoveryData(prepared, options.seed)
    blocks, centers = smoothing_grid(data, options)
    scores = np.full((len(rows), 2), np.nan)
    diagnostics = {
        "representation": "fixed_grid_triangular_recentered",
        "scan_centers": len(centers),
        "bootstrap": [],
        "center_scores": [],
    }
    if not len(centers):
        return scores, diagnostics

    def transform(weights):
        raw = data.feature(*data.pool(weights))
        return smooth_features(raw, blocks, options.smoothing_genes)[centers]

    try:
        observed = np.array([transform(data.weights(h)) for h in data.halves])
    except InsufficientExpression:
        diagnostics["status"] = "insufficient_expression_for_centering"
        return scores, diagnostics
    boot = np.empty((2, options.bootstraps, len(centers), len(data.members)))
    for side, half in enumerate(data.halves):
        accepted = attempted = 0
        limit = options.max_bootstrap_attempts or 2 * options.bootstraps
        while accepted < options.bootstraps and attempted < limit:
            attempted += 1
            try:
                boot[side, accepted] = transform(data.weights(half, rng=data.rng))
            except InsufficientExpression:
                continue
            accepted += 1
        diagnostics["bootstrap"].append(
            dict(
                half=side,
                attempted=attempted,
                accepted=accepted,
                rejected=attempted - accepted,
            )
        )
        if accepted < options.bootstraps:
            diagnostics["status"] = "insufficient_valid_expression_bootstraps"
            return scores, diagnostics
    h = helmert(len(data.members))
    neff = [data.effective_cells(data.weights(v)) for v in data.halves]
    cells = [np.array([len(v) for v in half]) for half in data.halves]
    scan = np.empty((len(centers), 2))
    for j in range(len(centers)):
        cov = [
            h @ _covariance(boot[s, :, j], neff[s], cells[s], options) @ h.T
            for s in [0, 1]
        ]
        y = [h @ observed[s, j] for s in [0, 1]]
        for s in [0, 1]:
            scan[j, s] = _expression_score(
                y[s], cov[s], y[1 - s], cov[1 - s], options.expression_prior_sd
            )
        diagnostics["center_scores"].append(
            dict(
                chromosome=str(data.chrom[centers[j]]),
                position=float(data.position[centers[j]]),
                ab=float(scan[j, 0]),
                ba=float(scan[j, 1]),
            )
        )
    for j, row in enumerate(rows):
        hits = np.flatnonzero(
            (data.chrom[centers] == row["chrom"])
            & (data.position[centers] >= row["start"])
            & (data.position[centers] < row["end"])
        )
        if len(hits):
            scores[j] = scan[hits[np.argmax(scan[hits].min(1))]]
    diagnostics["status"] = "complete"
    return scores, diagnostics
