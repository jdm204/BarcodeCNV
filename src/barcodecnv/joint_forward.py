"""Exact log-space forward/backward recursions for reset-CN × two-state phase transitions.

CN transitions are stay * I + reset * initial. Summing the reset term once
per phase reduces the recursion from quadratic to linear in catalogue size.
Emissions and the statistical model are unchanged; no probability floors or
quadrature approximations are introduced here.
"""

import numpy as np
from numba import njit

from .hmm import _logsum


@njit(cache=True)
def _forward(emissions, stay, reset, phase, initial, retain, phase_initial=None):
    n, k, _ = emissions.shape
    messages = np.empty((n if retain else 0, k, 2))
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
            return messages, normalizer
        score += normalizer
        filtered = row - normalizer
        if retain:
            messages[t] = filtered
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
    return messages, score


@njit(cache=True)
def log_evidence(emissions, stay, reset, phase, initial, phase_initial=None):
    return _forward(emissions, stay, reset, phase, initial, False, phase_initial)[1]


@njit(cache=True)
def _smooth(filtered, emissions, stay, reset, phase, initial):
    n, k, _ = emissions.shape
    beta = np.zeros((k, 2))
    probabilities = np.empty_like(emissions)
    for t in range(n - 1, -1, -1):
        row = filtered[t] + beta
        probabilities[t] = np.exp(row - _logsum(row.ravel()))
        if t:
            potential = emissions[t] + beta
            potential -= np.max(potential)
            mass0 = _logsum(initial + potential[:, 0])
            mass1 = _logsum(initial + potential[:, 1])
            for j in range(k):
                a = np.logaddexp(stay[t - 1] + potential[j, 0], reset[t - 1] + mass0)
                b = np.logaddexp(stay[t - 1] + potential[j, 1], reset[t - 1] + mass1)
                beta[j, 0] = np.logaddexp(
                    phase[t - 1, 0, 0] + a, phase[t - 1, 0, 1] + b
                )
                beta[j, 1] = np.logaddexp(
                    phase[t - 1, 1, 0] + a, phase[t - 1, 1, 1] + b
                )
            beta -= np.max(beta)
    return probabilities


def marginals(emissions, stay, reset, phase, initial, phase_initial=None):
    """Exact joint state marginals; dense sampling/Viterbi remain in HMMEngine."""
    filtered, score = _forward(
        emissions, stay, reset, phase, initial, True, phase_initial
    )
    if not np.isfinite(score):
        raise ValueError(
            "observations have zero or nonfinite probability under this HMM"
        )
    return _smooth(filtered, emissions, stay, reset, phase, initial)
