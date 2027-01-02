"""Conditional RNA offset and drift moments, and matched expression diagnostics."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.special import logsumexp, softmax

from .quadrature_rules import fine_reference_node_count
from .segment_grid import SegmentGrid


def condition_dosage(grid: SegmentGrid, prior, fixed, ploidy):
    """Keep the fitted prior only where no composed copy number was reported.

    Allele likelihood is constant across shifts given a fixed state. A clonal
    call may have a dosage absent from the smaller Stage-2 catalogue, so add
    RNA-only entries accessible exclusively to those fixed observations.
    """
    hap = np.zeros(fixed.shape[1], bool) if grid.haploid is None else grid.haploid_mask
    requested = np.where(
        hap[None, :], np.maximum(fixed, 0.05), np.maximum(fixed, 0.1) / ploidy
    )
    known = fixed >= 0

    def expanded(d, ratio):
        return np.exp(d.log_folds[d.inverse]) * ratio

    folds = expanded(grid.dosage, grid.ploidy_ratio)
    available = np.broadcast_to(folds, (fixed.shape[1], len(folds))).copy()
    if grid.haploid is not None:
        available[hap] = expanded(grid.haploid, 1.0)
    matches = np.isclose(requested[..., None], available[None, :, :])
    missing = np.unique(requested[known & ~matches.any(axis=-1)])
    if len(missing):

        def extend(d, ratio):
            return replace(
                d,
                log_folds=np.r_[d.log_folds, np.log(missing / ratio)],
                inverse=np.r_[d.inverse, len(d.log_folds) + np.arange(len(missing))],
                zero_cn=np.r_[d.zero_cn, missing < 0.1],
            )

        grid = replace(
            grid,
            dosage=extend(grid.dosage, grid.ploidy_ratio),
            haploid=extend(grid.haploid, 1.0) if grid.haploid is not None else None,
            alleles=np.pad(grid.alleles, ((0, 0), (0, 0), (0, len(missing)))),
        )
        prior = np.pad(prior, (0, len(missing)))
        matches = np.concatenate(
            (matches, np.isclose(requested[..., None], missing)), axis=-1
        )
    conditioned = np.broadcast_to(prior, matches.shape).copy()
    conditioned[known] = 0.0
    b, r = np.nonzero(known)
    conditioned[b, r, matches[known].argmax(axis=-1)] = 1.0
    return grid, conditioned


def segment_shifts(grid: SegmentGrid, prior, weights):
    """Integrate a shared reference offset given fixed or unknown barcode dosages."""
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
    for start, stop, scores, offsets, log_w in chunks:
        drift = scale * np.expm1(tilted.evaluate(offsets, start, stop) - scores)
        local_prior = prior if prior.ndim == 1 else prior[:, start:stop]
        with np.errstate(divide="ignore"):
            joint = scores + np.log(local_prior)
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
    observed = np.full_like(expected, np.nan)
    corrected = None if effect is None else np.full_like(expected, np.nan)
    valid = (
        np.any(expected > 0, axis=1) if effect is None else np.isfinite(effect[:, 0])
    )
    for chromosome in dict.fromkeys(chrom):
        use = np.flatnonzero((chrom == chromosome) & valid)
        if not len(use):
            continue
        exposure = expected[use]
        weight = 1 / (1 + exposure)

        def rolling(values, weight=weight):
            return uniform_filter1d(values * weight, 101, axis=0, mode="constant")

        baseline = rolling(exposure)

        def ratio(values, baseline=baseline):
            return np.log2((rolling(values) + 0.5 / 101) / (baseline + 0.5 / 101))

        observed[use] = ratio(counts[use])
        if corrected is not None:
            corrected[use] = ratio(counts[use] * np.exp(-effect[use]))
    return observed.T, None if corrected is None else corrected.T
