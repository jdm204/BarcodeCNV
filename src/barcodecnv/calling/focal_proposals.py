"""Rank observable gaps for additional shared-boundary proposals.

Use adjacent windows of increasing marker count. At a gap, splitting a
constant-state emission fit can improve the optimum for a single barcode, for
separate barcode states jointly, or for one shared state. These quantities
rank proposals only. The fitted likelihood still supplies every move score.
"""

from functools import lru_cache
from itertools import zip_longest

import numpy as np
from scipy.signal import find_peaks
from scipy.special import logsumexp

from ..core.numerics.boundary_evidence_kernels import (
    _contrasts as _contrasts,
)
from ..core.numerics.boundary_evidence_kernels import (
    _relocation_scores as _relocation_scores,
)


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
