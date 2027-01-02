"""Allele-only orientation for display. No fitted CN states or group labels."""

import numpy as np
from numba import njit
from scipy.special import betaln

# A symmetric approximation to the cohort haplotype fraction, including
# balance and both signs of imbalance. These are not copy-number states.
_FRACTIONS = np.array([0.08, 0.20, 0.32, 0.41, 0.50, 0.59, 0.68, 0.80, 0.92])
_PRIOR = np.array([1, 2, 4, 5, 36, 5, 4, 2, 1], dtype=float) / 60
_RESET_BP = 20_000_000


@njit(cache=True, nogil=True)
def _viterbi(emission, switch, stay):
    """Remember the fraction, mirror it on a switch, or redraw from the prior."""
    n, k = emission.shape
    back = np.empty((n, k), np.int32)
    score = np.log(_PRIOR) + emission[0]
    for i in range(1, n):
        current = np.empty(k)
        for j in range(k):
            best = -np.inf
            for prev in range(k):
                p = (1 - stay[i - 1]) * _PRIOR[j]
                if prev == j:
                    p += stay[i - 1] * (1 - switch[i - 1])
                if prev == k - 1 - j:
                    p += stay[i - 1] * switch[i - 1]
                value = score[prev] + np.log(p)
                if value > best:
                    best = value
                    back[i, j] = prev
            current[j] = best + emission[i, j]
        score = current
    path = np.empty(n, np.bool_)
    j = np.argmax(score)
    for i in range(n - 1, -1, -1):
        path[i] = _FRACTIONS[j] < 0.5
        if i:
            j = back[i, j]
    return path


def peer_flips(h1, depth, positions, starts, switch, folds):
    """Return SNP × barcode flips learned exclusively from other folds.

    Inputs cover one chromosome. Each correlated unit is represented by its
    first SNP. Compose intervening switch probabilities by parity. A uniform
    outlier component limits the influence of a single gene on orientation.
    """
    flips = np.zeros(h1.shape, dtype=bool)
    if not len(starts) or len(folds) < 2:
        return flips
    h = np.add.reduceat(h1, starts, axis=0)
    n = np.add.reduceat(depth, starts, axis=0)
    stay = np.exp(-np.diff(positions[starts]) / _RESET_BP)
    parity = np.multiply.reduceat(1 - 2 * switch[: starts[-1]], starts[:-1])
    jumps = (1 - parity) / 2
    unit = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(h1)]))
    a = 20 * _FRACTIONS
    b = 20 - a
    for fold in np.unique(folds):
        train = folds != fold
        y = h[:, train].sum(axis=1, keepdims=True)
        other = n[:, train].sum(axis=1, keepdims=True) - y
        normal = betaln(a + y, b + other) - betaln(a, b)
        outlier = betaln(1 + y, 1 + other)
        ll = np.logaddexp(np.log(0.95) + normal, np.log(0.05) + outlier)
        path = _viterbi(ll, jumps, stay)
        flips[:, ~train] = path[unit, None]
    return flips
