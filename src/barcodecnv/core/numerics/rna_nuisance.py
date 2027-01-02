"""Conditional RNA offset and drift moments, and matched expression diagnostics."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.special import logsumexp, softmax

from .quadrature_rules import fine_reference_node_count
from .segment_grid import SegmentGrid


def segment_shifts(grid: SegmentGrid, prior, weights):
    """Integrate a shared reference offset over independent barcode dosages."""
    barcodes, regions, states = grid.alleles.shape
    nuisance = np.empty((barcodes, regions))
    # Integrating L(delta) * (1 + delta / scale) with the same kernel gives
    # Z * (1 + posterior_mean(delta) / scale). Keep the multiplier positive.
    scale = 1 + np.max(np.abs(grid.drift))
    tilted = replace(
        grid, drift_log_weights=grid.drift_log_weights + np.log1p(grid.drift / scale)
    )
    nodes = grid.offsets
    n_nodes = (
        fine_reference_node_count(grid.ref_nodes, grid.ref_bound)
        if grid.selective
        else len(nodes)
    )
    chunk = max(1, 1_000_000 // (barcodes * states * n_nodes))
    if grid.selective:
        chunks = grid.fine_chunks(chunk)
    else:
        chunks = (
            (
                i,
                min(regions, i + chunk),
                grid.evaluate(nodes, i, min(regions, i + chunk)),
                nodes,
                weights,
            )
            for i in range(0, regions, chunk)
        )
    with np.errstate(divide="ignore"):
        log_prior = np.log(prior)
    for start, stop, scores, offsets, log_w in chunks:
        drift = scale * np.expm1(tilted.evaluate(offsets, start, stop) - scores)
        joint = scores + log_prior
        marginal = logsumexp(joint, axis=-1)
        # Sum over states per barcode, then multiply across barcodes at fixed q.
        offset_prob = softmax(log_w[:, None] + marginal.sum(axis=1), axis=0)
        prob = np.exp(joint - marginal[..., None]) * offset_prob[:, None, :, None]
        zero = grid.dosage.zero_cn[grid.dosage.inverse]
        ambient = np.broadcast_to(zero, scores.shape[2:]).copy()
        if grid.haploid is not None:
            hap = grid.haploid_mask[start:stop]
            lookup = grid.haploid.inverse
            ambient[hap] = grid.haploid.zero_cn[lookup]
        # Complete deletions emit ambient RNA independently of reference bias.
        drift += offsets[:, None, None, None] * (~ambient)
        nuisance[:, start:stop] = (prob * drift).sum(axis=(0, 3))
    return nuisance


def smooth_rna(counts, expected, effect, chrom):
    """Matched 101-gene rolling ratios, with bounded influence of abundant genes."""
    values = np.full_like(expected, np.nan)
    valid = np.any(expected > 0, axis=1)
    if effect is not None:
        valid &= np.isfinite(effect[:, 0])
    for chromosome in dict.fromkeys(chrom):
        use = np.flatnonzero((chrom == chromosome) & valid)
        if not len(use):
            continue
        exposure = expected[use]
        weight = 1 / (1 + exposure)

        def rolling(values, weight=weight):
            return uniform_filter1d(values * weight, 101, axis=0, mode="constant")

        baseline = rolling(exposure)

        local = counts[use]
        if effect is not None:
            local = local * np.exp(-effect[use])
        values[use] = np.log2((rolling(local) + 0.5 / 101) / (baseline + 0.5 / 101))
    return values.T
