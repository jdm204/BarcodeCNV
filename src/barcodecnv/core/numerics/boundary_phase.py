"""Phase-preserving segment scores and shared CN redraw-strength updates.

Uses the same scalar mixture maximizer and Beta prior as the counts scorer.
Segment operators integrate phase within segments; only CN redraws are fitted.
"""

import math

import numpy as np
from numba import njit

from .boundary_transitions import (
    _best_reset_buf,
    _resets_safe_linear,
    _run_reset_multistart,
    reset_log_prior,
)
from .logmath import (
    lae as _lae,
)
from .logmath import (
    lse1d as _lse,
)
from .logmath import (
    lse_add as _logdot,
)
from .logmath import (
    lse_dot_pair as _logdot2,
)
from .logmath import (
    lse_pair as _lse2,
)


@njit(cache=True, nogil=True)
def _has_safe_path(row, maxima, prior, p0, p1):
    """Certify non-negligible evidence for *every* reset vector.

    Staying in state k has probability 1-r+r*prior[k] >= prior[k], even
    at a forced redraw. Track the best phase path for each constant CN.
    After subtracting each segment maximum, entries are <= 1. Allowing
    a factor of two per segment bounds the total mass of all phase paths
    (CN transitions are stochastic). Thus a single path above this floor
    keeps underflowed terms negligible even after conditioning on either
    keeping or redrawing at any one cut.

    This path is a lower bound only. The fit still sums over all paths.
    """
    n = len(maxima)
    for k in range(len(prior)):
        if prior[k] <= 0:
            continue
        x, y = p0, p1
        i = 4 * k
        for j in range(n):
            # Row-major 2 x 2 phase operator for this state.
            x, y = (
                max(x + (row[j, i] - maxima[j]), y + (row[j, i + 2] - maxima[j])),
                max(x + (row[j, i + 1] - maxima[j]), y + (row[j, i + 3] - maxima[j])),
            )
        if max(x, y) + n * (math.log(prior[k]) - math.log(2.0)) > -400.0:
            return True
    return False


@njit(cache=True, nogil=True)
def _prep_linear_ops(operators, prior, phase_initial, audit=False):
    """Choose a representation independently for each barcode.

    First try the finite path spread bound (450 nats plus 150 for resets).
    In search, a very unlikely state can break this bound even if a
    constant CN path alone certifies safe scaling. Preserve the stricter
    audit rule for tied omission scores. Use one scale per segment, whose
    summed log is restored once in its evidence.
    """
    b_count, s_count, k_count = operators.shape[:3]
    scales = np.zeros(b_count)
    linear = np.zeros(b_count, dtype=np.bool_)
    lp_max, lp_min = -np.inf, np.inf
    for k in range(k_count):
        if prior[k] > 0:
            lp = math.log(prior[k])
            lp_max = max(lp_max, lp)
            lp_min = min(lp_min, lp)
    spread = (lp_max - lp_min) * s_count if lp_max > -np.inf else np.inf
    p0, p1 = phase_initial
    if p0 > -np.inf and p1 > -np.inf:
        spread += abs(p0 - p1)
    if max(p0, p1) <= -700.0 or spread > 450.0:
        return operators.astype(np.float64), scales, linear

    ops = np.empty(operators.shape)
    maxima = np.empty(s_count)
    # A contiguous segment has four phase transitions per CN state.
    source = np.ascontiguousarray(operators).reshape(b_count, s_count, 4 * k_count)
    target = ops.reshape(b_count, s_count, 4 * k_count)
    for b in range(b_count):
        row_spread = spread
        for j in range(s_count):
            lo, hi = np.inf, -np.inf
            for i in range(4 * k_count):
                value = source[b, j, i]
                hi = max(hi, value)
                if value > -np.inf:
                    lo = min(lo, value)
            row_spread += hi - lo
            if hi == -np.inf or (audit and row_spread > 450.0):
                target[b] = source[b]
                break
            maxima[j] = hi
        else:
            if row_spread > 450.0 and not _has_safe_path(
                source[b], maxima, prior, p0, p1
            ):
                target[b] = source[b]
                continue
            linear[b] = True
            for j in range(s_count):
                scales[b] += maxima[j]
                for i in range(4 * k_count):
                    target[b, j, i] = math.exp(source[b, j, i] - maxima[j])
    return ops, scales, linear


@njit(cache=True, nogil=True)
def _forward_log(op, lp, phase, f0, f1, first, r):
    if not first:
        ls = math.log1p(-r) if r < 1.0 else -np.inf
        lr = math.log(r) if r > 0.0 else -np.inf
        tot0, tot1 = _lse(f0), _lse(f1)
    for k in range(len(lp)):
        if first:
            g0, g1 = lp[k] + phase[0], lp[k] + phase[1]
        else:
            g0 = _lae(ls + f0[k], lr + lp[k] + tot0)
            g1 = _lae(ls + f1[k], lr + lp[k] + tot1)
        f0[k] = _lae(g0 + op[k, 0, 0], g1 + op[k, 1, 0])
        f1[k] = _lae(g0 + op[k, 0, 1], g1 + op[k, 1, 1])
    z = _lse2(f0, f1)
    if z > -np.inf:
        for k in range(len(lp)):
            f0[k] -= z
            f1[k] -= z
    return z


@njit(cache=True, nogil=True)
def _phase_evidence_log(operators, prior, phase_initial, resets):
    b_count, s_count, k_count = operators.shape[:3]
    lp = np.log(prior)
    result = np.empty(b_count)
    f0 = np.empty(k_count)
    f1 = np.empty(k_count)
    for b in range(b_count):
        normal = _forward_log(operators[b, 0], lp, phase_initial, f0, f1, True, 0.0)
        for j in range(s_count - 1):
            normal += _forward_log(
                operators[b, j + 1], lp, phase_initial, f0, f1, False, resets[j]
            )
        result[b] = normal
    return result


@njit(cache=True, nogil=True)
def phase_evidence(operators, prior, phase_initial, resets):
    """Exact log-space integrated phase-preserving evidence."""
    return _phase_evidence_log(operators, prior, phase_initial, resets)


@njit(cache=True, nogil=True)
def _phase_evidence_upper_bound_log(operators, prior, phase_initial):
    b_count, s_count, k_count = operators.shape[:3]
    lp = np.log(prior)
    p0 = phase_initial[0]
    p1 = phase_initial[1]
    result = np.empty(b_count)
    f0 = np.empty(k_count)
    f1 = np.empty(k_count)
    for b in range(b_count):
        for k in range(k_count):
            i0 = lp[k] + p0
            i1 = lp[k] + p1
            f0[k] = _lae(i0 + operators[b, 0, k, 0, 0], i1 + operators[b, 0, k, 1, 0])
            f1[k] = _lae(i0 + operators[b, 0, k, 0, 1], i1 + operators[b, 0, k, 1, 1])
        normal = _lse2(f0, f1)
        if normal > -np.inf:
            for k in range(k_count):
                f0[k] -= normal
                f1[k] -= normal
        for j in range(1, s_count):
            tot0 = _lse(f0)
            tot1 = _lse(f1)
            for k in range(k_count):
                alt0 = lp[k] + tot0
                g0 = f0[k] if f0[k] >= alt0 else alt0
                alt1 = lp[k] + tot1
                g1 = f1[k] if f1[k] >= alt1 else alt1
                f0[k] = _lae(
                    g0 + operators[b, j, k, 0, 0],
                    g1 + operators[b, j, k, 1, 0],
                )
                f1[k] = _lae(
                    g0 + operators[b, j, k, 0, 1],
                    g1 + operators[b, j, k, 1, 1],
                )
            z = _lse2(f0, f1)
            normal += z
            if z > -np.inf:
                for k in range(k_count):
                    f0[k] -= z
                    f1[k] -= z
        result[b] = normal
    return result


@njit(cache=True, nogil=True)
def phase_evidence_upper_bound(operators, prior, phase_initial):
    """Bound every reset choice by maximizing each outgoing message entry.

    In probability space a redraw is (1-r)*keep + r*redraw, bounded by
    max(keep, redraw) for every r in [0, 1]. Positive phase operators preserve
    the bound. Evaluated in log space so multi-segment phase paths cannot
    underflow and invalidate the conservative pruning bound.
    """
    return _phase_evidence_upper_bound_log(operators, prior, phase_initial)


@njit(cache=True, nogil=True)
def _backward_log(ops, lp, resets, back0, back1, b0, b1):
    """Right messages just before each CN transition for one barcode."""
    for k in range(len(lp)):
        b0[k] = b1[k] = 0.0
    for j in range(len(resets) - 1, -1, -1):
        r = resets[j]
        ls = math.log1p(-r) if r < 1.0 else -np.inf
        lr = math.log(r) if r > 0.0 else -np.inf
        for k in range(len(lp)):
            back0[j, k] = _lae(ops[j + 1, k, 0, 0] + b0[k], ops[j + 1, k, 0, 1] + b1[k])
            back1[j, k] = _lae(ops[j + 1, k, 1, 0] + b0[k], ops[j + 1, k, 1, 1] + b1[k])
        red0 = _logdot(lp, back0[j]) + lr
        red1 = _logdot(lp, back1[j]) + lr
        for k in range(len(lp)):
            b0[k] = _lae(ls + back0[j, k], red0)
            b1[k] = _lae(ls + back1[j, k], red1)
        z = _lse2(b0, b1)
        if z > -np.inf:
            for k in range(len(lp)):
                b0[k] -= z
                b1[k] -= z


# The linear kernels operate on the full arrays by barcode index. Creating
# views for each segment and barcode can cost as much as the update itself.
@njit(cache=True, nogil=True, inline="always")
def _backward_linear(ops, prior, resets, back0, back1, b0, b1, b):
    for k in range(len(prior)):
        b0[k] = b1[k] = 1.0
    for j in range(len(resets) - 1, -1, -1):
        r = resets[j]
        red0 = red1 = 0.0
        for k in range(len(prior)):
            back0[b, j, k] = (
                ops[b, j + 1, k, 0, 0] * b0[k] + ops[b, j + 1, k, 0, 1] * b1[k]
            )
            back1[b, j, k] = (
                ops[b, j + 1, k, 1, 0] * b0[k] + ops[b, j + 1, k, 1, 1] * b1[k]
            )
            red0 += prior[k] * back0[b, j, k]
            red1 += prior[k] * back1[b, j, k]
        # No earlier boundary needs a message across the first reset.
        if j == 0:
            break
        z = 0.0
        for k in range(len(prior)):
            b0[k] = (1 - r) * back0[b, j, k] + r * red0
            b1[k] = (1 - r) * back1[b, j, k] + r * red1
            z += b0[k] + b1[k]
        if z <= 1e-200 or not math.isfinite(z):
            return False
        inv = 1.0 / z
        for k in range(len(prior)):
            b0[k] *= inv
            b1[k] *= inv
    return True


@njit(cache=True, nogil=True, inline="always")
def _forward_linear(op, prior, phase, f0, f1, b, s, r):
    """Advance a fitted reset, or maximise each entry for screening (r=None)."""
    first = s == 0
    if not first:
        tot0 = tot1 = 0.0
        for k in range(len(prior)):
            tot0 += f0[b, k]
            tot1 += f1[b, k]
    z = 0.0
    for k in range(len(prior)):
        if first:
            g0, g1 = prior[k] * phase[0], prior[k] * phase[1]
        elif r is None:
            g0 = max(f0[b, k], tot0 * prior[k])
            g1 = max(f1[b, k], tot1 * prior[k])
        else:
            g0 = (1 - r) * f0[b, k] + r * tot0 * prior[k]
            g1 = (1 - r) * f1[b, k] + r * tot1 * prior[k]
        f0[b, k] = g0 * op[b, s, k, 0, 0] + g1 * op[b, s, k, 1, 0]
        f1[b, k] = g0 * op[b, s, k, 0, 1] + g1 * op[b, s, k, 1, 1]
        z += f0[b, k] + f1[b, k]
    if z <= 1e-200 or not math.isfinite(z):
        return -np.inf
    inv = 1.0 / z
    for k in range(len(prior)):
        f0[b, k] *= inv
        f1[b, k] *= inv
    return math.log(z)


@njit(cache=True, nogil=True)
def _screen_prepared(ops, scales, linear, prior, phase_initial):
    """Estimate the relaxed evidence sum. Only the log bound may reject a move."""
    if not linear.any():
        return -np.inf
    b_count, s_count, k_count = ops.shape[:3]
    f0 = np.empty((b_count, k_count))
    f1 = np.empty_like(f0)
    phase = np.exp(phase_initial)
    total = 0.0
    for b in range(b_count):
        if not linear[b]:
            # Preparation preserves the original logs for unsafe barcodes.
            total += _phase_evidence_upper_bound_log(
                ops[b : b + 1], prior, phase_initial
            )[0]
            continue
        normal = scales[b]
        for s in range(s_count):
            z = _forward_linear(ops, prior, phase, f0, f1, b, s, None)
            if not math.isfinite(z):
                return -np.inf
            normal += z
        total += normal
    return total


def prepare_phase_screen(operators, prior, phase_initial):
    """Keep the scaled operators local to one proposal until its reset fit."""
    prepared = _prep_linear_ops(operators, prior, phase_initial)
    return _screen_prepared(*prepared, prior, phase_initial), prepared


@njit(cache=True, nogil=True)
def _reset_weights_log(f0, f1, b0, b1, lp):
    a = _logdot2(f0, f1, b0, b1)
    c = _lae(_lse(f0) + _logdot(lp, b0), _lse(f1) + _logdot(lp, b1))
    if abs(a - c) < 1e-12:
        return 1.0, 1.0
    scale = max(a, c)
    return (
        math.exp(a - scale) if a - scale > -700 else 0.0,
        math.exp(c - scale) if c - scale > -700 else 0.0,
    )


@njit(cache=True, nogil=True, inline="always")
def _reset_weights_linear(f0, f1, b0, b1, prior, b, j):
    a = tot0 = tot1 = pb0 = pb1 = 0.0
    for k in range(len(prior)):
        a += f0[b, k] * b0[b, j, k] + f1[b, k] * b1[b, j, k]
        tot0 += f0[b, k]
        tot1 += f1[b, k]
        pb0 += prior[k] * b0[b, j, k]
        pb1 += prior[k] * b1[b, j, k]
    c = tot0 * pb0 + tot1 * pb1
    scale = max(a, c)
    if scale <= 1e-200 or not math.isfinite(scale):
        return 0.0, 0.0
    if abs(a - c) < 1e-12 * scale:
        return 1.0, 1.0
    inv = 1.0 / scale
    return a * inv, c * inv


@njit(cache=True, nogil=True)
def _fit_coordinates(
    ops,
    scales,
    linear,
    prior,
    phase_initial,
    initial,
    alpha,
    beta,
    tolerance,
    score_tolerance,
    max_iterations,
):
    """Fit one shared reset vector, keeping all reductions in barcode order.

    Pass zero scores the supplied start. Subsequent passes update each reset
    from every barcode before advancing any forward message. A failed safety
    check asks the multistart driver to retry the original start in log space.
    """
    b_count, s_count, k_count = ops.shape[:3]
    count = s_count - 1
    resets = initial.copy()
    evidence = np.empty(b_count)
    lp = np.log(prior)
    phase = np.exp(phase_initial)
    use_linear = linear is None or np.any(linear)
    if use_linear and not _resets_safe_linear(resets):
        return resets, evidence, False, 0, False

    back0 = np.empty((b_count, count, k_count))
    back1 = np.empty_like(back0)
    fwd0 = np.empty((b_count, k_count))
    fwd1 = np.empty_like(fwd0)
    b0 = np.empty(k_count)
    b1 = np.empty(k_count)
    keep = np.empty(b_count)
    redraw = np.empty(b_count)
    a_act = np.empty(b_count)
    d_act = np.empty(b_count)

    # The first segment precedes every reset. Its normalised messages
    # and likelihood contribution are identical on every sweep.
    first0 = np.empty_like(fwd0)
    first1 = np.empty_like(fwd1)
    base = np.empty_like(evidence)
    for b in range(b_count):
        if linear is None or linear[b]:
            z = _forward_linear(ops, prior, phase, first0, first1, b, 0, 0.0)
            if not math.isfinite(z):
                return resets, evidence, False, 0, False
        else:
            z = _forward_log(
                ops[b, 0], lp, phase_initial, first0[b], first1[b], True, 0.0
            )
        base[b] = z + scales[b]
    start_normal = base.sum()
    previous = -np.inf

    for iteration in range(max_iterations + 1):
        if iteration:
            for b in range(b_count):
                if linear is None or linear[b]:
                    if not _backward_linear(
                        ops, prior, resets, back0, back1, b0, b1, b
                    ):
                        return resets, evidence, False, 0, False
                else:
                    _backward_log(ops[b], lp, resets, back0[b], back1[b], b0, b1)

        change = 0.0
        normal = start_normal
        fwd0[:] = first0
        fwd1[:] = first1
        evidence[:] = base
        for s in range(1, s_count):
            j = s - 1
            r = resets[j]
            if iteration:
                for b in range(b_count):
                    if linear is None or linear[b]:
                        keep[b], redraw[b] = _reset_weights_linear(
                            fwd0, fwd1, back0, back1, prior, b, j
                        )
                        if keep[b] == redraw[b] == 0.0:
                            return resets, evidence, False, 0, False
                    else:
                        keep[b], redraw[b] = _reset_weights_log(
                            fwd0[b], fwd1[b], back0[b, j], back1[b, j], lp
                        )
                r = _best_reset_buf(keep, redraw, alpha, beta, a_act, d_act)
                change = max(change, abs(r - resets[j]))
                resets[j] = r
                if use_linear and not _resets_safe_linear(resets):
                    return resets, evidence, False, 0, False

            for b in range(b_count):
                if linear is None or linear[b]:
                    z = _forward_linear(ops, prior, phase, fwd0, fwd1, b, s, r)
                    if not math.isfinite(z):
                        return resets, evidence, False, 0, False
                else:
                    z = _forward_log(
                        ops[b, s], lp, phase_initial, fwd0[b], fwd1[b], False, r
                    )
                evidence[b] += z
                normal += z
        penalty = reset_log_prior(resets, alpha, beta)
        if iteration == 0:
            previous = evidence.sum() + penalty
            continue
        score = normal + penalty
        if (
            count == 1
            or change <= tolerance
            or abs(score - previous) <= score_tolerance
        ):
            return resets, evidence, True, iteration, True
        previous = score
    return resets, evidence, False, max_iterations, True


def _coordinate_fit(operators, prior, phase_initial, *args):
    """All-log replay from an unmodified start."""
    n = len(operators)
    return _fit_coordinates(
        operators, np.zeros(n), np.zeros(n, dtype=bool), prior, phase_initial, *args
    )[:4]


def fit_phase_transitions(
    operators,
    prior,
    phase_initial,
    options,
    *,
    initial=None,
    audit=False,
    prepared=None,
):
    """Fit shared resets for search or a leave-one-gene-out audit.

    Omission gains can tie at exactly the boundary penalty. Keep the original
    whole-fit arithmetic for those comparisons so rounding cannot reorder
    the greedy pruning trace when only some barcodes need log space.
    """
    count = operators.shape[1] - 1
    settings = (
        options.reset_tolerance,
        options.reset_score_tolerance,
        options.reset_max_iterations,
    )
    linear_fn = None
    if options.learn_reset_probabilities and count:
        if prepared is None or audit:
            prepared = _prep_linear_ops(operators, prior, phase_initial, audit)
        ops, scales, linear = prepared
        # With every row linear, omit the mask so Numba can specialise
        # the same coordinate loop without row-by-row dispatch.
        if linear.all():
            linear = None
        if linear is None or (not audit and linear.any()):

            def linear_fn(start, alpha, beta):
                return _fit_coordinates(
                    ops,
                    scales,
                    linear,
                    prior,
                    phase_initial,
                    start,
                    alpha,
                    beta,
                    *settings,
                )

    return _run_reset_multistart(
        count,
        options,
        fixed_evidence_fn=lambda resets: phase_evidence(
            operators, prior, phase_initial, resets
        ),
        linear_fit_fn=linear_fn,
        log_fit_fn=lambda start, alpha, beta: _coordinate_fit(
            operators, prior, phase_initial, start, alpha, beta, *settings
        ),
        initial=initial,
    )
