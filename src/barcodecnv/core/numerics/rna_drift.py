"""Learn barcode RNA drift from other chromosomes, for tree search and focal refinement."""

import math
from dataclasses import replace

import numpy as np
from numba import njit, prange
from scipy.special import logsumexp, softmax

from .clone_tree_kernels import numba_threads

MIN_PEER_SCALE = 0.020


def _scale_weights(grid, scales, df, *, base=None):
    """Reweight the same quadrature for each truncated Student-t scale."""

    def density(scale):
        return -0.5 * (df + 1) * np.log1p((grid.drift / scale) ** 2 / df)

    target = density(scales[:, None])
    reference = target[0] if base is None else density(base)
    return softmax(grid.drift_log_weights + (target - reference), axis=1)


@njit(cache=True, parallel=True)
def _marginals(coeff, indices, dx, weights):
    """Evaluate each spline once per node and share it across all scales."""
    b_count, r_count = coeff.shape[:2]
    n, d = indices.shape
    out = np.empty((b_count, r_count, n, len(weights)))
    for br in prange(b_count * r_count):
        b, r = br // r_count, br % r_count
        buf = np.empty(d)
        for i in range(n):
            peak = -np.inf
            for j in range(d):
                c = coeff[b, r, indices[i, j]]
                t = dx[i, j]
                buf[j] = ((c[0] * t + c[1]) * t + c[2]) * t + c[3]
                peak = max(peak, buf[j])
            for j in range(d):
                buf[j] = math.exp(buf[j] - peak)
            for k in range(len(weights)):
                total = 0.0
                for j in range(d):
                    total += buf[j] * weights[k, j]
                out[b, r, i, k] = peak + math.log(total)
    return out


def _scores(grid, offsets, weights, ploidy, regions):
    """Per-barcode log evidence relative to the narrowest scale."""
    coeff = np.ascontiguousarray(grid.spline.c[:, :, :, regions].transpose(2, 3, 1, 0))

    def marginal(shift):
        x = offsets[:, None] + grid.drift + shift
        x = np.clip(x, grid.xi[0], grid.xi[-1])
        indices = np.clip(
            grid.xi.searchsorted(x, side="right") - 1, 0, len(grid.xi) - 2
        )
        return _marginals(coeff, indices, x - grid.xi[indices], weights)

    baseline = marginal(0.0)
    # Predict the reference from the other barcodes at the base scale.
    ref = baseline[..., 0]
    prior = -0.5 * (offsets / grid.ref_sd) ** 2
    prior[[0, -1]] -= np.log(2.0)
    log_w = ref.sum(axis=0) - ref + prior
    log_w -= logsumexp(log_w, axis=2, keepdims=True)

    def integrate(ll):
        return logsumexp(ll + log_w[..., None], axis=2)

    # Allow genuine single-copy changes during training without using fitted clones.
    score = integrate(baseline) + np.log(0.8)
    for step in (-1, 1):
        alt = integrate(marginal(np.log1p(step / ploidy)))
        score = np.logaddexp(score, alt + np.log(0.1))
    return score - score[..., :1]


def segment_drift_scales(marker_counts, base):
    """Approximate persistent plus locally averaged variation in log dosage.

    Keep the configured scale through 150 informative markers. Above that,
    only the local component averages down with the marker count.
    """
    persistent = base * (0.035 / 0.060)
    count = np.asarray(marker_counts)
    fraction = 150 / np.maximum(count, 150)
    return np.where(
        count <= 150,
        base,
        np.sqrt(persistent**2 + (base**2 - persistent**2) * fraction),
    )


def calibrate_drift(
    grid,
    chromosomes,
    ploidy,
    nuisance,
    *,
    fitted=None,
    floors=None,
    marker_counts=None,
    nodes=135,
):
    """Return the weighted grid and a reusable chromosome -> B x scale posterior.

    Clipped segments reuse the original fit. No chromosome trains its own
    scale. Uninformative training selects only the baseline component.
    """
    if (
        not nuisance.adaptive_rna_drift
        or nuisance.rna_drift_df is None
        or len(grid.drift) < 2
        or grid.ref_bound is None
        or grid.ref_sd <= 0
        or len(grid.alleles) < 2
        or ploidy <= 1
        or not len(chromosomes)
    ):
        return grid, {}
    scales = nuisance.rna_drift_sd * np.array([6, 10, 15, 20, 30, 45]) / 6
    weights = _scale_weights(grid, scales, nuisance.rna_drift_df)
    names, index = np.unique(chromosomes, return_inverse=True)
    if fitted is None:
        if len(names) < 3:
            return grid, {}
        offsets = np.linspace(-grid.ref_bound, grid.ref_bound, nodes)
        # Limit the temporary barcode x segment x offset x scale arrays.
        batch = max(1, 2_000_000 // (nodes * len(weights) * len(grid.alleles)))
        with numba_threads(grid.threads):
            scores = np.concatenate(
                [
                    _scores(grid, offsets, weights, ploidy, slice(i, i + batch))
                    for i in range(0, len(index), batch)
                ],
                axis=1,
            )
        # A one-copy change around the autosomal baseline cannot model a haploid loss.
        if grid.haploid_mask is not None:
            scores[:, grid.haploid_mask] = 0
        # One unusual chromosome cannot establish a barcode-wide variance.
        # With only one training chromosome the flat scale prior alone
        # substantially broadens the predictive distribution.
        by_chrom = np.stack(
            [scores[:, index == i].sum(axis=1) for i in range(len(names))], axis=1
        )
        informative = np.max(np.abs(by_chrom), axis=2) > 1e-10
        fitted = {}
        for i, name in enumerate(names):
            train = np.arange(len(names)) != i
            posterior = softmax(scores[:, index != i].sum(axis=1), axis=1)
            empty = informative[:, train].sum(axis=1) < 2
            posterior[empty] = 0
            posterior[empty, 0] = 1
            fitted[str(name)] = posterior.tolist()
    if not fitted:
        return grid, {}

    # Calibrate barcode noise at a common reference scale. Only the predictive
    # distribution depends on the target segment or its parent clone.
    base = scales[0]
    targets = (
        np.full(len(index), base)
        if marker_counts is None
        else segment_drift_scales(marker_counts, base)
    )
    mixed = np.empty((len(grid.alleles), len(index), len(grid.drift)))
    for i, name in enumerate(names):
        name = str(name)
        regions = np.flatnonzero(index == i)
        if name not in fitted:
            # Unseen chromosomes (e.g. excluded sex chromosomes) retain fixed drift.
            mixed[:, regions] = weights[0]
            continue
        posterior = np.asarray(fitted[name])
        # Both estimates describe the same residual scale. Use the tighter
        # estimate once, without applying two discounts to the same signal.
        peer = np.full(len(posterior), base)
        if floors and name in floors:
            peer = np.asarray(floors[name])
        target = np.minimum(targets[regions], peer[:, None])
        for value in np.unique(target):
            rows, cols = np.nonzero(target == value)
            density = weights
            if value < base:
                adjusted = np.sqrt(scales**2 - base**2 + value**2)
                density = _scale_weights(
                    grid, adjusted, nuisance.rna_drift_df, base=base
                )
            mixed[rows, regions[cols]] = (posterior @ density)[rows]
    return replace(grid, drift_log_weights=np.log(mixed)), fitted


def peer_drift_floors(totals, chromosomes, membership, base, min_members):
    """Freeze one conservative residual scale per parent and held-out chromosome.

    Each member predicts its regional expression from the other members.
    The margin and lower bound are empirical safeguards for focal refinement.
    """
    names, index = np.unique(chromosomes, return_inverse=True)
    targets = np.full((len(names), len(membership)), base, dtype=float)
    eligible = []
    for group in np.unique(membership):
        members = np.flatnonzero(membership == group)
        if len(members) < min_members:
            continue
        obs, exp = totals[:, members]
        peer = exp * (obs.sum(0) - obs + 0.5) / (exp.sum(0) - exp + 0.5)
        for i in range(len(names)):
            train = index != i
            x, mu = obs[:, train], peer[:, train]
            mu = mu * (
                (x.sum(1, keepdims=True) + 0.5) / (mu.sum(1, keepdims=True) + 0.5)
            )
            keep = (mu >= 50) & (x > 0)
            if keep.any():
                error = np.abs(np.log((x[keep] + 0.5) / (mu[keep] + 0.5)))
                scale = 1.4826 * np.median(error)
                targets[i, members] = min(base, max(MIN_PEER_SCALE, 1.25 * scale))
        if np.any(targets[:, members[0]] < base):
            eligible.append(int(group))
    return {
        str(k): row.tolist() for k, row in zip(names, targets) if np.any(row < base)
    }, eligible
