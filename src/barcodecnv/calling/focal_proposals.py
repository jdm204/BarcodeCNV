"""Rank observable gaps for additional shared-boundary proposals.

Use adjacent windows of increasing marker count. At a gap, splitting a
constant-state emission fit can improve the optimum for a single barcode, for
separate barcode states jointly, or for one shared state. These quantities
rank proposals only. The fitted likelihood still supplies every move score.
"""

from functools import lru_cache
from itertools import zip_longest

import numpy as np
from numba import njit
from scipy.signal import find_peaks
from scipy.special import logsumexp

from ..core.numerics.boundary_transitions import _lse


@njit(cache=True, nogil=True)
def _contrasts(prefix, left, right, width):
    barcodes, _, states = prefix.shape
    scores = np.zeros((3, right - left - 1))
    for gap in range(left + 1, right):
        lo, hi = max(left, gap - width), min(right, gap + width)
        pooled_left, pooled_right = np.zeros(states), np.zeros(states)
        total, private = 0.0, 0.0
        for b in range(barcodes):
            best_left, best_right, best_span = -np.inf, -np.inf, -np.inf
            for k in range(states):
                before = prefix[b, gap, k] - prefix[b, lo, k]
                after = prefix[b, hi, k] - prefix[b, gap, k]
                best_left = max(best_left, before)
                best_right = max(best_right, after)
                best_span = max(best_span, before + after)
                pooled_left[k] += before
                pooled_right[k] += after
            gain = max(0.0, best_left + best_right - best_span)
            total += gain
            private = max(private, gain)
        ix = gap - left - 1
        scores[0, ix] = total
        scores[1, ix] = private
        scores[2, ix] = max(
            0.0,
            pooled_left.max() + pooled_right.max() - (pooled_left + pooled_right).max(),
        )
    return scores


def gap_ranking(prefixes, limit):
    """Return a bounded per-search cache of ranked, unique interior gaps."""

    @lru_cache(maxsize=256)
    def ranked(left, right):
        if right - left < 2 or limit == 0:
            return ()
        ranks = []
        width = 1
        while width < right - left:
            scores = _contrasts(prefixes[0], left, right, width)
            for prefix in prefixes[1:]:
                np.maximum(scores, _contrasts(prefix, left, right, width), out=scores)
            for values in scores:
                peaks = find_peaks(np.r_[-np.inf, values, -np.inf])[0] - 1
                peaks = peaks[values[peaks] > 1e-8]
                order = np.argsort(-values[peaks], kind="stable")[:limit]
                ranks.append(peaks[order] + left + 1)
            width *= 2
        # Interleave scales and carrier patterns. A broad alteration cannot
        # consume the entire proposal budget simply by covering more markers.
        selected = {}
        for row in zip_longest(*ranks):
            for index in row:
                if index is not None:
                    selected[int(index)] = None
                    if len(selected) == limit:
                        return tuple(selected)
        return tuple(selected)

    return ranked


@njit(cache=True, nogil=True)
def _relocation_scores(prefix, cuts, j, log_q, resets):
    """Integrated scores for moving boundary j, conditional on the transition law."""
    left, right = cuts[j - 1], cuts[j + 1]
    scores = np.zeros(right - left - 1)
    for b in range(len(prefix)):
        forward = log_q[0].copy()
        for seg in range(j - 1):
            forward += prefix[b, cuts[seg + 1]] - prefix[b, cuts[seg]]
            r = resets[seg]
            log_stay = np.log1p(-r) if r < 1.0 else -np.inf
            log_reset = np.log(r) if r > 0.0 else -np.inf
            forward = np.logaddexp(
                log_stay + forward, log_reset + log_q[seg + 1] + _lse(forward)
            )
        back = np.zeros(len(forward))
        for seg in range(len(cuts) - 2, j, -1):
            tail = back + (prefix[b, cuts[seg + 1]] - prefix[b, cuts[seg]])
            r = resets[seg - 1]
            log_stay = np.log1p(-r) if r < 1.0 else -np.inf
            log_reset = np.log(r) if r > 0.0 else -np.inf
            back = np.logaddexp(log_stay + tail, log_reset + _lse(log_q[seg] + tail))
        # The no-redraw term contains the likelihood of the entire window
        # in one state and is independent of the moving boundary coordinate.
        r = resets[j - 1]
        log_stay = np.log1p(-r) if r < 1.0 else -np.inf
        log_reset = np.log(r) if r > 0.0 else -np.inf
        keep = log_stay + _lse(forward + back + (prefix[b, right] - prefix[b, left]))
        for gap in range(left + 1, right):
            before = _lse(forward + (prefix[b, gap] - prefix[b, left]))
            after = _lse(log_q[j] + back + (prefix[b, right] - prefix[b, gap]))
            scores[gap - left - 1] += np.logaddexp(keep, log_reset + before + after)
    return scores


def relocation_gaps(prefixes, constants, cuts, j, q, resets, limit):
    """Rank the best local maxima with parameters frozen; all winners are refitted."""
    scores = logsumexp(
        np.stack(
            [
                _relocation_scores(p, np.asarray(cuts), j, np.log(q), resets)
                for p in prefixes
            ]
        )
        + constants[:, None],
        axis=0,
    )
    peaks = find_peaks(np.r_[-np.inf, scores, -np.inf])[0] - 1
    ordered = peaks[np.argsort(-scores[peaks], kind="stable")]
    return tuple(int(cuts[j - 1] + 1 + k) for k in ordered[:limit])
