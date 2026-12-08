"""Exact log-space forward recursion for reset-CN × two-state phase transitions.

CN transitions are stay * I + reset * initial. Summing the reset term once
per phase reduces the recursion from quadratic to linear in catalogue size.
Emissions and the statistical model are unchanged; no probability floors or
quadrature approximations are introduced here.
"""

import numpy as np
from numba import njit

from .hmm import _logsum


@njit(cache=True)
def log_evidence(emissions, stay, reset, phase, initial, phase_initial=None):
    n, k, _ = emissions.shape
    predicted = np.empty((k, 2))
    for j in range(k):
        if phase_initial is None:
            predicted[j, :] = initial[j] - np.log(2.0)
        else:
            predicted[j, :] = initial[j] + phase_initial
    score = 0.0
    for t in range(n):
        row = predicted + emissions[t]
        normalizer = _logsum(row.ravel())
        if not np.isfinite(normalizer):
            return normalizer
        score += normalizer
        filtered = row - normalizer
        if t + 1 < n:
            mass0 = _logsum(filtered[:, 0])
            mass1 = _logsum(filtered[:, 1])
            for j in range(k):
                a = np.logaddexp(
                    stay[t] + filtered[j, 0], reset[t] + initial[j] + mass0
                )
                b = np.logaddexp(
                    stay[t] + filtered[j, 1], reset[t] + initial[j] + mass1
                )
                predicted[j, 0] = np.logaddexp(a + phase[t, 0, 0], b + phase[t, 1, 0])
                predicted[j, 1] = np.logaddexp(a + phase[t, 0, 1], b + phase[t, 1, 1])
    return score
