"""Phase-preserving segment scores and shared CN redraw-strength updates.

Uses the same scalar mixture maximizer and Beta prior as the counts scorer.
Segment operators integrate phase within segments; only CN redraws are fitted.
"""

import numpy as np
from numba import njit

from .count_boundary_transitions import TransitionFit, _best_reset, reset_log_prior


@njit(cache=True)
def _logsum(a):
    """Allocation-free reduction for the small CN/phase messages."""
    m = np.max(a)
    if m == -np.inf:
        return m
    total = 0.0
    for x in a:
        total += np.exp(x - m)
    return m + np.log(total)


@njit(cache=True)
def _logdot(a, b):
    """Log inner product without materializing the elementwise sum."""
    m = -np.inf
    for i in range(len(a)):
        m = max(m, a[i] + b[i])
    if m == -np.inf:
        return m
    total = 0.0
    for i in range(len(a)):
        total += np.exp(a[i] + b[i] - m)
    return m + np.log(total)


@njit(cache=True)
def _transfer(forward, operator):
    result = np.empty_like(forward)
    for k in range(len(forward)):
        for q in range(2):
            result[k, q] = np.logaddexp(
                forward[k, 0] + operator[k, 0, q],
                forward[k, 1] + operator[k, 1, q],
            )
    return result


@njit(cache=True)
def _redraw(forward, lp, r):
    result = np.empty_like(forward)
    stay, redraw = np.log1p(-r), np.log(r)
    for p in range(2):
        total = _logsum(forward[:, p])
        for k in range(len(lp)):
            result[k, p] = np.logaddexp(stay + forward[k, p], redraw + lp[k] + total)
    return result


@njit(cache=True)
def _right(operator, backward):
    result = np.empty_like(backward)
    for k in range(len(backward)):
        for p in range(2):
            result[k, p] = np.logaddexp(
                operator[k, p, 0] + backward[k, 0],
                operator[k, p, 1] + backward[k, 1],
            )
    return result


@njit(cache=True, nogil=True)
def phase_evidence(operators, prior, phase_initial, resets):
    lp = np.log(prior)
    result = np.empty(len(operators))
    for b, ops in enumerate(operators):
        forward = _transfer(lp[:, None] + phase_initial[None, :], ops[0])
        normal = _logsum(forward.ravel())
        forward -= normal
        for j, r in enumerate(resets):
            forward = _transfer(_redraw(forward, lp, r), ops[j + 1])
            z = _logsum(forward.ravel())
            normal += z
            forward -= z
        result[b] = normal
    return result


@njit(cache=True)
def phase_evidence_upper_bound(operators, prior, phase_initial):
    """Bound every reset choice by maximizing each outgoing message entry.

    In probability space a redraw is (1-r)*keep + r*redraw, bounded by
    max(keep, redraw) for every r in [0, 1]. Positive phase operators preserve
    the bound. This relaxes shared resets, without changing the phase model.
    """
    lp = np.log(prior)
    result = np.empty(len(operators))
    for b, ops in enumerate(operators):
        forward = _transfer(lp[:, None] + phase_initial[None, :], ops[0])
        normal = _logsum(forward.ravel())
        forward -= normal
        for j in range(1, len(ops)):
            for p in range(2):
                total = _logsum(forward[:, p])
                for k in range(len(lp)):
                    forward[k, p] = max(forward[k, p], lp[k] + total)
            forward = _transfer(forward, ops[j])
            z = _logsum(forward.ravel())
            normal += z
            forward -= z
        result[b] = normal
    return result


@njit(cache=True)
def _backward(operators, lp, resets):
    """Right messages before the CN transition, reused by scalar updates."""
    b, s, k = operators.shape[:3]
    result = np.empty((b, s - 1, k, 2))
    for barcode in range(b):
        back = np.zeros((k, 2))
        for j in range(s - 2, -1, -1):
            value = _right(operators[barcode, j + 1], back)
            result[barcode, j] = value
            stay, reset = np.log1p(-resets[j]), np.log(resets[j])
            for p in range(2):
                redraw = _logdot(lp, value[:, p]) + reset
                for state in range(k):
                    back[state, p] = np.logaddexp(stay + value[state, p], redraw)
            back -= _logsum(back.ravel())
    return result


@njit(cache=True, nogil=True)
def _coordinate_fit(
    operators,
    prior,
    phase_initial,
    initial,
    alpha,
    beta,
    tolerance,
    score_tolerance,
    max_iterations,
):
    count = operators.shape[1] - 1
    resets = initial.copy()
    lp = np.log(prior)
    previous = phase_evidence(
        operators, prior, phase_initial, resets
    ).sum() + reset_log_prior(resets, alpha, beta)
    for iteration in range(1, max_iterations + 1):
        backward = _backward(operators, lp, resets)
        forward = np.empty_like(backward[:, 0])
        normal = 0.0
        for b in range(len(operators)):
            forward[b] = _transfer(
                lp[:, None] + phase_initial[None, :], operators[b, 0]
            )
            z = _logsum(forward[b].ravel())
            normal += z
            forward[b] -= z
        change = 0.0
        for j in range(count):
            keep, redraw = np.empty(len(operators)), np.empty(len(operators))
            for b in range(len(operators)):
                right = backward[b, j]
                a = _logdot(forward[b].ravel(), right.ravel())
                mixed = np.empty(2)
                for p in range(2):
                    mixed[p] = _logsum(forward[b, :, p]) + _logdot(lp, right[:, p])
                c = np.logaddexp(mixed[0], mixed[1])
                if abs(a - c) < 1e-12:
                    keep[b], redraw[b] = 1.0, 1.0
                else:
                    scale = max(a, c)
                    keep[b], redraw[b] = np.exp(a - scale), np.exp(c - scale)
            r = _best_reset(keep, redraw, alpha, beta)
            change = max(change, abs(r - resets[j]))
            resets[j] = r
            for b in range(len(operators)):
                forward[b] = _transfer(_redraw(forward[b], lp, r), operators[b, j + 1])
                z = _logsum(forward[b].ravel())
                normal += z
                forward[b] -= z
        score = normal + reset_log_prior(resets, alpha, beta)
        if change <= tolerance or abs(score - previous) <= score_tolerance:
            return resets, True, iteration
        previous = score
    return resets, False, max_iterations


def fit_phase_transitions(operators, prior, phase_initial, options, *, initial=None):
    count = operators.shape[1] - 1
    if not options.learn_reset_probabilities or not count:
        resets = np.full(count, options.reset_probability)
        return TransitionFit(
            phase_evidence(operators, prior, phase_initial, resets),
            resets,
            0.0,
            True,
            0,
        )
    alpha, beta = options.reset_prior
    best, score = None, -np.inf
    starts = [np.full(count, options.reset_probability), np.full(count, 0.8)]
    if initial is not None:
        starts.append(np.asarray(initial, dtype=float))
    for start in starts:
        resets, converged, iterations = _coordinate_fit(
            operators,
            prior,
            phase_initial,
            start,
            alpha,
            beta,
            options.reset_tolerance,
            options.reset_score_tolerance,
            options.reset_max_iterations,
        )
        evidence = phase_evidence(operators, prior, phase_initial, resets)
        log_prior = float(reset_log_prior(resets, alpha, beta))
        value = evidence.sum() + log_prior
        if best is None or value > score + 1e-10:
            best = TransitionFit(evidence, resets, log_prior, converged, iterations)
            score = value
    return best
