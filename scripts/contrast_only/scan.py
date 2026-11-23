"""Reciprocal whole-cell validation of regional contrasts; no global partition enters."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import ndtri


def split_cells(labels, rng):
    fold = np.zeros(len(labels), dtype=int)
    for barcode in np.unique(labels):
        cells = rng.permutation(np.flatnonzero(labels == barcode))
        fold[cells[::2]] = 1
    return fold


def depth_strata(libraries, fold):
    strata = []
    for h in (0, 1):
        cells = np.flatnonzero(fold == h)
        order = cells[np.argsort(libraries[cells], kind="stable")]
        strata.extend(np.array_split(order, max(1, min(10, len(order) // 12))))
    return strata


def permute(labels, strata, rng):
    shuffled = labels.copy()
    for cells in strata:
        shuffled[cells] = rng.permutation(labels[cells])
    return shuffled


def ratio(x, y):
    return np.divide(x, y, out=np.zeros_like(x, dtype=float), where=y > 0)


def propose(signal, weight):
    """Best weighted two-level split along each training region's barcode means."""
    value = ratio(signal, weight)
    order = np.argsort(np.where(weight > 0, value, np.inf), axis=1, kind="stable")
    ordered = np.take_along_axis(signal, order, axis=1)
    mass = np.take_along_axis(weight, order, axis=1)
    cum, low = ordered.cumsum(1), mass.cumsum(1)
    high = np.maximum(low[:, -1:] - low, 0)
    hi_mean = ratio(cum[:, -1:] - cum, high)
    lo_mean = ratio(cum, low)
    score = (hi_mean - lo_mean) * np.sqrt(ratio(low * high, low + high))
    valid = (low > 0) & (high > 1e-10 * np.maximum(low[:, -1:], 1))
    best = np.where(valid, score, -np.inf).argmax(axis=1)[:, None]

    def select(x):
        return np.take_along_axis(x, best, axis=1)

    midpoint = (select(hi_mean) + select(lo_mean)) / 2
    var_mid = (
        ratio(np.ones_like(best), select(low)) + ratio(np.ones_like(best), select(high))
    ) / 4
    sides = np.where(weight > 0, np.sign(value - midpoint), 0)
    sides *= select(valid)
    return sides, midpoint, var_mid


def scan(weighted, precision, labels, fold, n):
    regions, panels, cells = weighted.shape
    mapping = csr_matrix(
        (np.ones(cells), (fold * n + labels, np.arange(cells))), shape=(2 * n, cells)
    )

    def pool(measure):
        sums = mapping @ measure.reshape(-1, cells).T
        return sums.reshape(2, n, regions, panels).transpose(0, 2, 3, 1)

    x, w = pool(weighted), pool(precision)
    combined, weight = x.sum(2), w.sum(2)

    def validate(trials):
        scores, verified = [], []
        for train, (sides, midpoint, var_mid) in enumerate(trials):
            test = 1 - train
            z = (ratio(combined[test], weight[test]) - midpoint) * np.sqrt(
                ratio(weight[test], 1 + weight[test] * var_mid)
            )
            verified.append(np.where(z * sides >= ndtri(0.9), sides, 0))
            stats = []
            for sign in (-1, 1):
                member = sides[:, None, :] == sign
                stats.append(((x[test] * member).sum(-1), (w[test] * member).sum(-1)))
            (xl, wl), (xh, wh) = stats
            scores.append(
                (ratio(xh, wh) - ratio(xl, wl)) * np.sqrt(ratio(wl * wh, wl + wh))
            )
        confirmed = np.where(verified[0] == verified[1], verified[0], 0).astype(np.int8)
        score = np.minimum(scores[0], scores[1]).min(axis=1)
        usable = (confirmed.min(1) < 0) & (confirmed.max(1) > 0)
        return np.where(usable, score, 0.0), confirmed

    candidates = [validate([propose(combined[h], weight[h]) for h in (0, 1)])]
    # A population split can hide a distinct singleton. Test both tails in all
    # regions and include their search in the same genome-wide null maximum.
    for direction in (-1, 1):
        trials, winners = [], []
        for h in (0, 1):
            signal, mass = combined[h], weight[h]
            other_mass = np.maximum(0, mass.sum(1, keepdims=True) - mass)
            own = ratio(signal, mass)
            other = ratio(signal.sum(1, keepdims=True) - signal, other_mass)
            separ = (
                direction
                * (own - other)
                * np.sqrt(ratio(mass * other_mass, mass + other_mass))
            )
            best = np.where((mass > 0) & (other_mass > 0), separ, -np.inf).argmax(1)
            row = np.arange(len(best))
            mid = ((own[row, best] + other[row, best]) / 2)[:, None]
            var = (
                ratio(np.ones(len(best)), mass[row, best])
                + ratio(np.ones(len(best)), other_mass[row, best])
            )[:, None] / 4
            sides = np.full_like(signal, -direction)
            sides[row, best] = direction
            sides[mass <= 0] = 0
            trials.append((sides, mid, var))
            winners.append(best)
        score, side = validate(trials)
        matched = winners[0] == winners[1]
        candidates.append(
            (np.where(matched, score, 0), np.where(matched[:, None], side, 0))
        )
    return np.concatenate([v[0] for v in candidates]), np.concatenate(
        [v[1] for v in candidates]
    )
