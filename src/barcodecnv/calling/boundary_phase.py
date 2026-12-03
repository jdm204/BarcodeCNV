"""Phase-preserving segment scores and shared CN redraw-strength updates.

Uses the same scalar mixture maximizer and Beta prior as the counts scorer.
Segment operators integrate phase within segments; only CN redraws are fitted.
"""

import math

import numpy as np
from numba import njit

from .count_boundary_transitions import (
    TransitionFit,
    _best_reset_buf,
    _lae,
    _lse,
    reset_log_prior,
)


@njit(cache=True, nogil=True)
def _lse2(a, b):
    """Log-sum-exp across two equal-length 1D arrays without allocation."""
    n = len(a)
    m = -np.inf
    for i in range(n):
        if a[i] > m:
            m = a[i]
        if b[i] > m:
            m = b[i]
    if m == -np.inf:
        return m
    total = 0.0
    for i in range(n):
        da = a[i] - m
        if da == 0.0:
            total += 1.0
        elif da > -45.0:
            total += math.exp(da)
        db = b[i] - m
        if db == 0.0:
            total += 1.0
        elif db > -45.0:
            total += math.exp(db)
    return m + math.log(total)


@njit(cache=True, nogil=True)
def _logdot(a, b):
    """Log inner product without materializing the elementwise sum."""
    n = len(a)
    m = -np.inf
    for i in range(n):
        v = a[i] + b[i]
        if v > m:
            m = v
    if m == -np.inf:
        return m
    total = 0.0
    for i in range(n):
        d = a[i] + b[i] - m
        if d == 0.0:
            total += 1.0
        elif d > -45.0:
            total += math.exp(d)
    return m + math.log(total)


@njit(cache=True, nogil=True)
def _logdot2(a0, a1, b0, b1):
    """Log inner product across paired (phase 0, phase 1) 1D arrays."""
    n = len(a0)
    m = -np.inf
    for i in range(n):
        v0 = a0[i] + b0[i]
        if v0 > m:
            m = v0
        v1 = a1[i] + b1[i]
        if v1 > m:
            m = v1
    if m == -np.inf:
        return m
    total = 0.0
    for i in range(n):
        d0 = a0[i] + b0[i] - m
        if d0 == 0.0:
            total += 1.0
        elif d0 > -45.0:
            total += math.exp(d0)
        d1 = a1[i] + b1[i] - m
        if d1 == 0.0:
            total += 1.0
        elif d1 > -45.0:
            total += math.exp(d1)
    return m + math.log(total)


@njit(cache=True, nogil=True)
def _prep_linear_ops(operators):
    """Scale each (barcode, segment) operator by its max and exponentiate to [0, 1]."""
    b_count, s_count, k_count = operators.shape[:3]
    p_ops = np.empty((b_count, s_count, k_count, 2, 2))
    scale_sum = np.zeros(b_count)
    for b in range(b_count):
        s_acc = 0.0
        for s in range(s_count):
            mx = -np.inf
            for k in range(k_count):
                v = operators[b, s, k, 0, 0]
                if v > mx:
                    mx = v
                v = operators[b, s, k, 0, 1]
                if v > mx:
                    mx = v
                v = operators[b, s, k, 1, 0]
                if v > mx:
                    mx = v
                v = operators[b, s, k, 1, 1]
                if v > mx:
                    mx = v
            if mx == -np.inf:
                s_acc = -np.inf
                for k in range(k_count):
                    p_ops[b, s, k, 0, 0] = 0.0
                    p_ops[b, s, k, 0, 1] = 0.0
                    p_ops[b, s, k, 1, 0] = 0.0
                    p_ops[b, s, k, 1, 1] = 0.0
            else:
                s_acc += mx
                for k in range(k_count):
                    d = operators[b, s, k, 0, 0] - mx
                    p_ops[b, s, k, 0, 0] = math.exp(d) if d > -700.0 else 0.0
                    d = operators[b, s, k, 0, 1] - mx
                    p_ops[b, s, k, 0, 1] = math.exp(d) if d > -700.0 else 0.0
                    d = operators[b, s, k, 1, 0] - mx
                    p_ops[b, s, k, 1, 0] = math.exp(d) if d > -700.0 else 0.0
                    d = operators[b, s, k, 1, 1] - mx
                    p_ops[b, s, k, 1, 1] = math.exp(d) if d > -700.0 else 0.0
        scale_sum[b] = s_acc
    return p_ops, scale_sum


@njit(cache=True, nogil=True)
def _phase_evidence_linear(p_ops, scale_sum, prior, p0, p1, resets):
    b_count, s_count, k_count = p_ops.shape[:3]
    n_res = len(resets)
    ev = np.empty(b_count)
    f0 = np.empty(k_count)
    f1 = np.empty(k_count)
    for b in range(b_count):
        if scale_sum[b] == -np.inf:
            return ev, False
        z = 0.0
        for k in range(k_count):
            i0 = prior[k] * p0
            i1 = prior[k] * p1
            v0 = i0 * p_ops[b, 0, k, 0, 0] + i1 * p_ops[b, 0, k, 1, 0]
            v1 = i0 * p_ops[b, 0, k, 0, 1] + i1 * p_ops[b, 0, k, 1, 1]
            f0[k] = v0
            f1[k] = v1
            z += v0 + v1
        if z <= 1e-200 or not math.isfinite(z):
            return ev, False
        inv_z = 1.0 / z
        normal = scale_sum[b] + math.log(z)
        for k in range(k_count):
            f0[k] *= inv_z
            f1[k] *= inv_z
        for j in range(n_res):
            r = resets[j]
            stay = 1.0 - r
            tot0 = 0.0
            tot1 = 0.0
            for k in range(k_count):
                tot0 += f0[k]
                tot1 += f1[k]
            rt0 = r * tot0
            rt1 = r * tot1
            z = 0.0
            for k in range(k_count):
                g0 = stay * f0[k] + rt0 * prior[k]
                g1 = stay * f1[k] + rt1 * prior[k]
                v0 = g0 * p_ops[b, j + 1, k, 0, 0] + g1 * p_ops[b, j + 1, k, 1, 0]
                v1 = g0 * p_ops[b, j + 1, k, 0, 1] + g1 * p_ops[b, j + 1, k, 1, 1]
                f0[k] = v0
                f1[k] = v1
                z += v0 + v1
            if z <= 1e-200 or not math.isfinite(z):
                return ev, False
            inv_z = 1.0 / z
            normal += math.log(z)
            for k in range(k_count):
                f0[k] *= inv_z
                f1[k] *= inv_z
        ev[b] = normal
    return ev, True


@njit(cache=True, nogil=True)
def _phase_evidence_log(operators, prior, phase_initial, resets):
    b_count, s_count, k_count = operators.shape[:3]
    lp = np.log(prior)
    p0 = phase_initial[0]
    p1 = phase_initial[1]
    n_res = len(resets)
    log_stay = np.empty(n_res)
    log_red = np.empty(n_res)
    for j in range(n_res):
        r = resets[j]
        log_stay[j] = math.log1p(-r) if r < 1.0 else -np.inf
        log_red[j] = math.log(r) if r > 0.0 else -np.inf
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
        for j in range(n_res):
            ls = log_stay[j]
            lr = log_red[j]
            tot0 = _lse(f0)
            tot1 = _lse(f1)
            for k in range(k_count):
                g0 = _lae(ls + f0[k], lr + lp[k] + tot0)
                g1 = _lae(ls + f1[k], lr + lp[k] + tot1)
                f0[k] = _lae(
                    g0 + operators[b, j + 1, k, 0, 0],
                    g1 + operators[b, j + 1, k, 1, 0],
                )
                f1[k] = _lae(
                    g0 + operators[b, j + 1, k, 0, 1],
                    g1 + operators[b, j + 1, k, 1, 1],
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
def phase_evidence(operators, prior, phase_initial, resets):
    p0 = math.exp(phase_initial[0]) if phase_initial[0] > -700.0 else 0.0
    p1 = math.exp(phase_initial[1]) if phase_initial[1] > -700.0 else 0.0
    if p0 > 0.0 or p1 > 0.0:
        p_ops, scale_sum = _prep_linear_ops(operators)
        ev, ok = _phase_evidence_linear(p_ops, scale_sum, prior, p0, p1, resets)
        if ok:
            return ev
    return _phase_evidence_log(operators, prior, phase_initial, resets)


@njit(cache=True, nogil=True)
def _phase_evidence_upper_bound_linear(p_ops, scale_sum, prior, p0, p1):
    b_count, s_count, k_count = p_ops.shape[:3]
    result = np.empty(b_count)
    f0 = np.empty(k_count)
    f1 = np.empty(k_count)
    for b in range(b_count):
        if scale_sum[b] == -np.inf:
            return result, False
        z = 0.0
        for k in range(k_count):
            i0 = prior[k] * p0
            i1 = prior[k] * p1
            v0 = i0 * p_ops[b, 0, k, 0, 0] + i1 * p_ops[b, 0, k, 1, 0]
            v1 = i0 * p_ops[b, 0, k, 0, 1] + i1 * p_ops[b, 0, k, 1, 1]
            f0[k] = v0
            f1[k] = v1
            z += v0 + v1
        if z <= 1e-200 or not math.isfinite(z):
            return result, False
        inv_z = 1.0 / z
        normal = scale_sum[b] + math.log(z)
        for k in range(k_count):
            f0[k] *= inv_z
            f1[k] *= inv_z
        for j in range(1, s_count):
            tot0 = 0.0
            tot1 = 0.0
            for k in range(k_count):
                tot0 += f0[k]
                tot1 += f1[k]
            z = 0.0
            for k in range(k_count):
                alt0 = prior[k] * tot0
                g0 = f0[k] if f0[k] >= alt0 else alt0
                alt1 = prior[k] * tot1
                g1 = f1[k] if f1[k] >= alt1 else alt1
                v0 = g0 * p_ops[b, j, k, 0, 0] + g1 * p_ops[b, j, k, 1, 0]
                v1 = g0 * p_ops[b, j, k, 0, 1] + g1 * p_ops[b, j, k, 1, 1]
                f0[k] = v0
                f1[k] = v1
                z += v0 + v1
            if z <= 1e-200 or not math.isfinite(z):
                return result, False
            inv_z = 1.0 / z
            normal += math.log(z)
            for k in range(k_count):
                f0[k] *= inv_z
                f1[k] *= inv_z
        result[b] = normal
    return result, True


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
    the bound. This relaxes shared resets, without changing the phase model.
    """
    p0 = math.exp(phase_initial[0]) if phase_initial[0] > -700.0 else 0.0
    p1 = math.exp(phase_initial[1]) if phase_initial[1] > -700.0 else 0.0
    if p0 > 0.0 or p1 > 0.0:
        p_ops, scale_sum = _prep_linear_ops(operators)
        res, ok = _phase_evidence_upper_bound_linear(p_ops, scale_sum, prior, p0, p1)
        if ok:
            return res
    return _phase_evidence_upper_bound_log(operators, prior, phase_initial)


@njit(cache=True, nogil=True)
def _backward_into(operators, lp, resets, back0, back1, b0, b1, v0, v1):
    """Right messages before the CN transition, reused by scalar updates."""
    b_count, s_count, k_count = operators.shape[:3]
    n_res = s_count - 1
    log_stay = np.empty(n_res)
    log_red = np.empty(n_res)
    for j in range(n_res):
        r = resets[j]
        log_stay[j] = math.log1p(-r) if r < 1.0 else -np.inf
        log_red[j] = math.log(r) if r > 0.0 else -np.inf
    for b in range(b_count):
        for k in range(k_count):
            b0[k] = 0.0
            b1[k] = 0.0
        for j in range(n_res - 1, -1, -1):
            for k in range(k_count):
                r0 = _lae(
                    operators[b, j + 1, k, 0, 0] + b0[k],
                    operators[b, j + 1, k, 0, 1] + b1[k],
                )
                r1 = _lae(
                    operators[b, j + 1, k, 1, 0] + b0[k],
                    operators[b, j + 1, k, 1, 1] + b1[k],
                )
                back0[b, j, k] = r0
                back1[b, j, k] = r1
                v0[k] = r0
                v1[k] = r1
            ls = log_stay[j]
            lr = log_red[j]
            red0 = _logdot(lp, v0) + lr
            red1 = _logdot(lp, v1) + lr
            for k in range(k_count):
                b0[k] = _lae(ls + v0[k], red0)
                b1[k] = _lae(ls + v1[k], red1)
            z = _lse2(b0, b1)
            if z > -np.inf:
                for k in range(k_count):
                    b0[k] -= z
                    b1[k] -= z


@njit(cache=True, nogil=True)
def _coordinate_fit_linear(
    p_ops,
    scale_sum,
    prior,
    p0,
    p1,
    initial,
    alpha,
    beta,
    tolerance,
    score_tolerance,
    max_iterations,
):
    b_count, s_count, k_count = p_ops.shape[:3]
    count = s_count - 1
    resets = initial.copy()
    evidence, ok = _phase_evidence_linear(p_ops, scale_sum, prior, p0, p1, resets)
    if not ok:
        return resets, evidence, False, 0, False
    previous = evidence.sum() + reset_log_prior(resets, alpha, beta)

    back0 = np.empty((b_count, count, k_count))
    back1 = np.empty((b_count, count, k_count))
    fwd0 = np.empty((b_count, k_count))
    fwd1 = np.empty((b_count, k_count))
    b0 = np.empty(k_count)
    b1 = np.empty(k_count)
    v0 = np.empty(k_count)
    v1 = np.empty(k_count)
    keep = np.empty(b_count)
    redraw = np.empty(b_count)
    a_act = np.empty(b_count)
    d_act = np.empty(b_count)

    for iteration in range(1, max_iterations + 1):
        for b in range(b_count):
            for k in range(k_count):
                b0[k] = 1.0
                b1[k] = 1.0
            for j in range(count - 1, -1, -1):
                r = resets[j]
                stay = 1.0 - r
                red0 = 0.0
                red1 = 0.0
                for k in range(k_count):
                    r0 = (
                        p_ops[b, j + 1, k, 0, 0] * b0[k]
                        + p_ops[b, j + 1, k, 0, 1] * b1[k]
                    )
                    r1 = (
                        p_ops[b, j + 1, k, 1, 0] * b0[k]
                        + p_ops[b, j + 1, k, 1, 1] * b1[k]
                    )
                    back0[b, j, k] = r0
                    back1[b, j, k] = r1
                    v0[k] = r0
                    v1[k] = r1
                    red0 += prior[k] * r0
                    red1 += prior[k] * r1
                red0 *= r
                red1 *= r
                z = 0.0
                for k in range(k_count):
                    nb0 = stay * v0[k] + red0
                    nb1 = stay * v1[k] + red1
                    b0[k] = nb0
                    b1[k] = nb1
                    z += nb0 + nb1
                if z <= 1e-200 or not math.isfinite(z):
                    return resets, evidence, False, 0, False
                inv_z = 1.0 / z
                for k in range(k_count):
                    b0[k] *= inv_z
                    b1[k] *= inv_z

        normal = 0.0
        for b in range(b_count):
            z = 0.0
            for k in range(k_count):
                i0 = prior[k] * p0
                i1 = prior[k] * p1
                u0 = i0 * p_ops[b, 0, k, 0, 0] + i1 * p_ops[b, 0, k, 1, 0]
                u1 = i0 * p_ops[b, 0, k, 0, 1] + i1 * p_ops[b, 0, k, 1, 1]
                fwd0[b, k] = u0
                fwd1[b, k] = u1
                z += u0 + u1
            if z <= 1e-200 or not math.isfinite(z):
                return resets, evidence, False, 0, False
            inv_z = 1.0 / z
            ev_b = scale_sum[b] + math.log(z)
            evidence[b] = ev_b
            normal += ev_b
            for k in range(k_count):
                fwd0[b, k] *= inv_z
                fwd1[b, k] *= inv_z

        change = 0.0
        for j in range(count):
            for b in range(b_count):
                a = 0.0
                tot0 = 0.0
                tot1 = 0.0
                pb0 = 0.0
                pb1 = 0.0
                for k in range(k_count):
                    fk0 = fwd0[b, k]
                    fk1 = fwd1[b, k]
                    bk0 = back0[b, j, k]
                    bk1 = back1[b, j, k]
                    a += fk0 * bk0 + fk1 * bk1
                    tot0 += fk0
                    tot1 += fk1
                    pb0 += prior[k] * bk0
                    pb1 += prior[k] * bk1
                c = tot0 * pb0 + tot1 * pb1
                scale = a if a >= c else c
                if scale <= 1e-200 or not math.isfinite(scale):
                    return resets, evidence, False, 0, False
                if abs(a - c) < 1e-12 * scale:
                    keep[b] = 1.0
                    redraw[b] = 1.0
                else:
                    inv_s = 1.0 / scale
                    keep[b] = a * inv_s
                    redraw[b] = c * inv_s
            r = _best_reset_buf(keep, redraw, alpha, beta, a_act, d_act)
            diff_r = abs(r - resets[j])
            if diff_r > change:
                change = diff_r
            resets[j] = r
            stay = 1.0 - r
            for b in range(b_count):
                tot0 = 0.0
                tot1 = 0.0
                for k in range(k_count):
                    tot0 += fwd0[b, k]
                    tot1 += fwd1[b, k]
                rt0 = r * tot0
                rt1 = r * tot1
                z = 0.0
                for k in range(k_count):
                    g0 = stay * fwd0[b, k] + rt0 * prior[k]
                    g1 = stay * fwd1[b, k] + rt1 * prior[k]
                    u0 = g0 * p_ops[b, j + 1, k, 0, 0] + g1 * p_ops[b, j + 1, k, 1, 0]
                    u1 = g0 * p_ops[b, j + 1, k, 0, 1] + g1 * p_ops[b, j + 1, k, 1, 1]
                    fwd0[b, k] = u0
                    fwd1[b, k] = u1
                    z += u0 + u1
                if z <= 1e-200 or not math.isfinite(z):
                    return resets, evidence, False, 0, False
                inv_z = 1.0 / z
                lz = math.log(z)
                evidence[b] += lz
                normal += lz
                for k in range(k_count):
                    fwd0[b, k] *= inv_z
                    fwd1[b, k] *= inv_z
        score = normal + reset_log_prior(resets, alpha, beta)
        if count == 1:
            return resets, evidence, True, iteration, True
        if change <= tolerance or abs(score - previous) <= score_tolerance:
            return resets, evidence, True, iteration, True
        previous = score
    return resets, evidence, False, max_iterations, True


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
    b_count, s_count, k_count = operators.shape[:3]
    count = s_count - 1
    resets = initial.copy()
    lp = np.log(prior)
    p0 = phase_initial[0]
    p1 = phase_initial[1]
    evidence = _phase_evidence_log(operators, prior, phase_initial, resets)
    previous = evidence.sum() + reset_log_prior(resets, alpha, beta)

    back0 = np.empty((b_count, count, k_count))
    back1 = np.empty((b_count, count, k_count))
    fwd0 = np.empty((b_count, k_count))
    fwd1 = np.empty((b_count, k_count))
    b0 = np.empty(k_count)
    b1 = np.empty(k_count)
    v0 = np.empty(k_count)
    v1 = np.empty(k_count)
    keep = np.empty(b_count)
    redraw = np.empty(b_count)
    a_act = np.empty(b_count)
    d_act = np.empty(b_count)

    for iteration in range(1, max_iterations + 1):
        _backward_into(operators, lp, resets, back0, back1, b0, b1, v0, v1)
        normal = 0.0
        for b in range(b_count):
            for k in range(k_count):
                i0 = lp[k] + p0
                i1 = lp[k] + p1
                fwd0[b, k] = _lae(
                    i0 + operators[b, 0, k, 0, 0],
                    i1 + operators[b, 0, k, 1, 0],
                )
                fwd1[b, k] = _lae(
                    i0 + operators[b, 0, k, 0, 1],
                    i1 + operators[b, 0, k, 1, 1],
                )
            z = _lse2(fwd0[b], fwd1[b])
            evidence[b] = z
            normal += z
            if z > -np.inf:
                for k in range(k_count):
                    fwd0[b, k] -= z
                    fwd1[b, k] -= z

        change = 0.0
        for j in range(count):
            for b in range(b_count):
                a = _logdot2(fwd0[b], fwd1[b], back0[b, j], back1[b, j])
                m0 = _lse(fwd0[b]) + _logdot(lp, back0[b, j])
                m1 = _lse(fwd1[b]) + _logdot(lp, back1[b, j])
                c = _lae(m0, m1)
                if abs(a - c) < 1e-12:
                    keep[b] = 1.0
                    redraw[b] = 1.0
                else:
                    scale = a if a >= c else c
                    keep[b] = math.exp(a - scale) if (a - scale) > -700.0 else 0.0
                    redraw[b] = math.exp(c - scale) if (c - scale) > -700.0 else 0.0
            r = _best_reset_buf(keep, redraw, alpha, beta, a_act, d_act)
            diff_r = abs(r - resets[j])
            if diff_r > change:
                change = diff_r
            resets[j] = r
            ls = math.log1p(-r) if r < 1.0 else -np.inf
            lr = math.log(r) if r > 0.0 else -np.inf
            for b in range(b_count):
                tot0 = _lse(fwd0[b])
                tot1 = _lse(fwd1[b])
                for k in range(k_count):
                    g0 = _lae(ls + fwd0[b, k], lr + lp[k] + tot0)
                    g1 = _lae(ls + fwd1[b, k], lr + lp[k] + tot1)
                    fwd0[b, k] = _lae(
                        g0 + operators[b, j + 1, k, 0, 0],
                        g1 + operators[b, j + 1, k, 1, 0],
                    )
                    fwd1[b, k] = _lae(
                        g0 + operators[b, j + 1, k, 0, 1],
                        g1 + operators[b, j + 1, k, 1, 1],
                    )
                z = _lse2(fwd0[b], fwd1[b])
                evidence[b] += z
                normal += z
                if z > -np.inf:
                    for k in range(k_count):
                        fwd0[b, k] -= z
                        fwd1[b, k] -= z
        score = normal + reset_log_prior(resets, alpha, beta)
        if count == 1:
            return resets, evidence, True, iteration
        if change <= tolerance or abs(score - previous) <= score_tolerance:
            return resets, evidence, True, iteration
        previous = score
    return resets, evidence, False, max_iterations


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
    if count == 1:
        starts = [np.full(count, options.reset_probability)]
    else:
        starts = [np.full(count, options.reset_probability), np.full(count, 0.8)]
        if initial is not None:
            starts.append(np.asarray(initial, dtype=float))
    p0 = math.exp(phase_initial[0]) if phase_initial[0] > -700.0 else 0.0
    p1 = math.exp(phase_initial[1]) if phase_initial[1] > -700.0 else 0.0
    use_linear = p0 > 0.0 or p1 > 0.0
    p_ops = scale_sum = None
    if use_linear:
        p_ops, scale_sum = _prep_linear_ops(operators)
    for start in starts:
        ok = False
        if use_linear:
            resets, evidence, converged, iterations, ok = _coordinate_fit_linear(
                p_ops,
                scale_sum,
                prior,
                p0,
                p1,
                start,
                alpha,
                beta,
                options.reset_tolerance,
                options.reset_score_tolerance,
                options.reset_max_iterations,
            )
        if not ok:
            resets, evidence, converged, iterations = _coordinate_fit(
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
        log_prior = float(reset_log_prior(resets, alpha, beta))
        value = float(evidence.sum()) + log_prior
        if best is None or value > score + 1e-10:
            best = TransitionFit(evidence, resets, log_prior, converged, iterations)
            score = value
    return best
