"""Profile shared reset strengths without pooling barcode CN states.

For a fixed partition, coordinate ascent maximizes the integrated barcode
likelihood plus independent Beta log densities, relative to their modes.
Each scalar update is a concave problem solved by bisection. The joint problem
need not be concave; two deterministic starts are used, not a global guarantee.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass(frozen=True)
class TransitionFit:
    evidence: np.ndarray
    resets: np.ndarray
    log_prior: float
    converged: bool
    iterations: int


@njit(cache=True)
def _lse(x):
    m = np.max(x)
    if m == -np.inf:
        return m
    return m + np.log(np.exp(x - m).sum())


@njit(cache=True, nogil=True)
def state_evidence(emission, prior, resets):
    """Integrate barcode chains under a common or segment-specific state prior."""
    result = np.empty(len(emission))
    lp = np.log(prior)
    for b in range(len(emission)):
        forward = (lp if prior.ndim == 1 else lp[0]) + emission[b, 0]
        for j, r in enumerate(resets):
            normal = _lse(forward)
            redraw = lp if prior.ndim == 1 else lp[j + 1]
            forward = (
                np.logaddexp(np.log1p(-r) + forward, np.log(r) + redraw + normal)
                + emission[b, j + 1]
            )
        result[b] = _lse(forward)
    return result


@njit(cache=True)
def state_evidence_upper_bound(emission, prior):
    """Relax each reset mixture to its larger component, entry by entry."""
    result = np.empty(len(emission))
    lp = np.log(prior)
    for b in range(len(emission)):
        forward = lp + emission[b, 0]
        for j in range(1, emission.shape[1]):
            normal = _lse(forward)
            forward = np.maximum(forward, lp + normal) + emission[b, j]
        result[b] = _lse(forward)
    return result


@njit(cache=True, nogil=True)
def partition_evidence_upper_bound(emission, prior):
    """Allow each barcode to choose its best subset of the proposed cuts.

    For one barcode, the probability is multi-affine in reset strengths, so
    its maximum on [0,1]^J occurs at a vertex. A zero reset joins adjacent
    segments; a unit reset redraws CN from its normalized prior. Dynamic
    programming maximizes over these subsets in O(B * J**2 * K), integrating
    CN states within each resulting run. Permitting barcode-specific resets
    bounds the shared-reset likelihood without choosing transitions separately
    for every latent state/path, as the cheaper entrywise relaxation does.
    The Beta density relative to its mode is <= 1 and can be omitted safely.
    """
    result = np.empty(len(emission))
    lp = np.log(prior)
    segments = emission.shape[1]
    for b in range(len(emission)):
        best = np.full(segments + 1, -np.inf)
        best[0] = 0.0
        for stop in range(1, segments + 1):
            # Accumulation rather than prefix subtraction also handles
            # impossible constant-state runs without subtracting -inf - -inf.
            run = lp.copy()
            for start in range(stop - 1, -1, -1):
                run += emission[b, start]
                value = best[start] + _lse(run)
                best[stop] = max(best[stop], value)
        result[b] = best[-1]
    return result


@njit(cache=True)
def reset_log_prior(resets, alpha, beta):
    """Beta log density relative to its maximum; no extra per-cut constant."""
    a, b = alpha - 1, beta - 1
    mode = a / (a + b) if a + b else 0.5
    value = 0.0
    for r in resets:
        if a:
            value += a * (np.log(r) - np.log(mode))
        if b:
            value += b * (np.log1p(-r) - np.log1p(-mode))
    return value


@njit(cache=True)
def _derivative(r, keep, redraw, alpha, beta):
    if r == 0 and alpha > 1:
        return np.inf
    if r == 1 and beta > 1:
        return -np.inf
    value = 0.0
    for a, c in zip(keep, redraw):
        d = c - a
        if d == 0:
            continue
        den = (1 - r) * a + r * c
        if den == 0:
            return np.inf if d > 0 else -np.inf
        value += d / den
    if alpha > 1:
        value += (alpha - 1) / r
    if beta > 1:
        value -= (beta - 1) / (1 - r)
    return value


@njit(cache=True)
def _best_reset(keep, redraw, alpha, beta):
    if _derivative(0.0, keep, redraw, alpha, beta) <= 0:
        return 0.0
    if _derivative(1.0, keep, redraw, alpha, beta) >= 0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if _derivative(mid, keep, redraw, alpha, beta) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@njit(cache=True)
def _backward(emission, lp, resets):
    back = np.zeros_like(emission)
    for b in range(len(emission)):
        for j in range(len(resets) - 1, -1, -1):
            r = resets[j]
            v = emission[b, j + 1] + back[b, j + 1]
            redraw = np.log(r) + _lse(lp + v)
            value = np.logaddexp(np.log1p(-r) + v, redraw)
            back[b, j] = value - _lse(value)
    return back


@njit(cache=True, nogil=True)
def _coordinate_fit(
    emission, prior, initial, alpha, beta, tolerance, score_tolerance, max_iterations
):
    count = emission.shape[1] - 1
    resets = initial.copy()
    lp = np.log(prior)
    previous = state_evidence(emission, prior, resets).sum() + reset_log_prior(
        resets, alpha, beta
    )
    for iteration in range(1, max_iterations + 1):
        back = _backward(emission, lp, resets)
        forward = emission[:, 0] + lp
        normal = 0.0
        for b in range(len(emission)):
            scale = _lse(forward[b])
            normal += scale
            forward[b] -= scale
        change = 0.0
        for j in range(count):
            keep, redraw = np.empty(len(emission)), np.empty(len(emission))
            for b in range(len(emission)):
                right = emission[b, j + 1] + back[b, j + 1]
                a, c = _lse(forward[b] + right), _lse(lp + right)
                # A completely flat barcode must contribute zero to the
                # reset fit, rather than numerical noise or a pseudocount.
                if abs(a - c) < 1e-12:
                    keep[b], redraw[b] = 1.0, 1.0
                else:
                    scale = max(a, c)
                    keep[b], redraw[b] = np.exp(a - scale), np.exp(c - scale)
            r = _best_reset(keep, redraw, alpha, beta)
            change = max(change, abs(r - resets[j]))
            resets[j] = r
            for b in range(len(emission)):
                value = (
                    np.logaddexp(np.log1p(-r) + forward[b], np.log(r) + lp)
                    + emission[b, j + 1]
                )
                scale = _lse(value)
                normal += scale
                forward[b] = value - scale
        score = normal + reset_log_prior(resets, alpha, beta)
        # Strengths can trade off along a flat likelihood ridge. Stable
        # evidence is then the relevant check for comparing partitions.
        if change <= tolerance or abs(score - previous) <= score_tolerance:
            return resets, True, iteration
        previous = score
    return resets, False, max_iterations


def fit_transitions(emission, prior, options, *, initial=None):
    count = emission.shape[1] - 1
    if not options.learn_reset_probabilities or not count:
        resets = np.full(count, options.reset_probability)
        return TransitionFit(
            state_evidence(emission, prior, resets), resets, 0.0, True, 0
        )
    alpha, beta = options.reset_prior
    best, score = None, -np.inf
    starts = [np.full(count, options.reset_probability), np.full(count, 0.8)]
    if initial is not None:
        starts.append(np.asarray(initial, dtype=float))
    for start in starts:
        resets, converged, iterations = _coordinate_fit(
            emission,
            prior,
            start,
            alpha,
            beta,
            options.reset_tolerance,
            options.reset_score_tolerance,
            options.reset_max_iterations,
        )
        evidence = state_evidence(emission, prior, resets)
        log_prior = float(reset_log_prior(resets, alpha, beta))
        value = evidence.sum() + log_prior
        if best is None or value > score + 1e-10:
            best = TransitionFit(evidence, resets, log_prior, converged, iterations)
            score = value
    return best
