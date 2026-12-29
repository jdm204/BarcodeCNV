"""Excess RNA variation across barcodes after allowing local dosage changes."""

import numpy as np
from numba import njit


@njit(cache=True)
def _neighbour_medians(values):
    """Median of up to seven eligible markers on either side, excluding self."""
    n = len(values)
    medians = np.empty(n)
    buf = np.empty(14)
    for i in range(n):
        size = 0
        for j in range(max(0, i - 7), min(n, i + 8)):
            if i != j:
                buf[size] = values[j]
                size += 1
        medians[i] = np.median(buf[:size])
    return medians


def _local_means(count, expected, chrom, start):
    """Follow coherent changes without using the target gene to predict itself."""
    result = expected.astype(float, copy=True)
    for name in np.unique(chrom):
        indices = np.flatnonzero(chrom == name)
        order = indices[np.argsort(start[indices], kind="stable")]
        ranks = np.arange(len(order))
        for y, e in zip(count, result, strict=True):
            anchors = np.flatnonzero(e[order] >= 0.5)
            if len(anchors) < 5:
                continue
            idx = order[anchors]
            ratio = np.log((y[idx] + 0.5) / (e[idx] + 0.5))
            e[order] *= np.exp(np.interp(ranks, anchors, _neighbour_medians(ratio)))
    # Remove the gene's shared reference error before comparing barcodes.
    exposure = result.sum(axis=0)
    result *= count.sum(axis=0) / np.maximum(exposure, 1e-12)
    return result


def gene_variance(data, alpha):
    """Extra relative variance, broadcast in CellBundle.prepared observation order.

    With mean m, subtract m + alpha*m² from squared residuals. The excess
    estimates (1+alpha)*m²*v. Downweight high exposures and shrink towards
    zero with two units of information. No adjustment for unlabelled records.
    """
    g = data.genes
    b = len(data.group_ids)
    # An exact Poisson model explicitly excludes extra dispersion.
    if alpha == 0 or g.gene is None or b < 2 or not len(g.count):
        return None
    n, rem = divmod(len(g.count), b)
    if (
        rem
        or not np.all(g.group.reshape(b, n) == np.arange(b)[:, None])
        or not np.all(g.gene.reshape(b, n) == g.gene[:n])
        or not np.all(g.marker.reshape(b, n) == g.marker[:n])
    ):
        raise ValueError("gene variance requires aligned barcode-by-gene counts")
    marker = g.marker[:n]
    valid = ((g.weight > 0) & (g.expected > 0)).reshape(b, n)
    y = np.where(valid, g.count.reshape(b, n), 0)
    e = np.where(valid, g.expected.reshape(b, n), 0.0)
    mu = _local_means(
        y, e, np.asarray(data.grid.chrom)[marker], data.grid.start[marker]
    )
    numerator = np.zeros(n)
    information = np.full(n, 2.0)
    for obs, m in zip(y, mu, strict=True):
        weight = 1 / ((1 + m) ** 2 * (1 + alpha))
        numerator += weight * ((obs - m) ** 2 - m - alpha * m**2)
        information += weight * (1 + alpha) * m**2
    variance = np.clip(numerator / information, 0, np.expm1(9.0))
    return np.tile(variance, b)


def _sd_batches(sigma, variance):
    """Share spline tables by rounding log SD changes to steps of 0.15."""
    if variance is None or not np.any(variance):
        yield slice(None), sigma
        return
    sd = np.sqrt(sigma**2 + np.log1p(variance))
    # A zero residual has no log SD. Keep zero exactly and anchor nonzero
    # bins at unit SD in that case.
    anchor = sigma or 1.0
    positive = sd > 0
    bins = np.full(len(sd), -np.inf)
    bins[positive] = np.rint(np.log(sd[positive] / anchor) / 0.15)
    for j in np.unique(bins):
        yield np.flatnonzero(bins == j), anchor * np.exp(0.15 * j)


def dispersion_batches(family, mu, alpha, variance):
    """Preserve the inlier mean as gene and residual variations multiply."""
    sigma = float(np.sqrt(np.log1p(alpha)))
    for rows, sd in _sd_batches(sigma, variance):
        # NB2 is parameterised by its mean. PLN uses a log location.
        shift = mu - 0.5 * (sd**2 - sigma**2) if family == "pln" else mu
        yield rows, shift, sd, alpha if sd == sigma else np.expm1(sd**2)
