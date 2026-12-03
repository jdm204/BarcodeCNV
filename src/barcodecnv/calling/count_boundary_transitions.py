"""Profile shared reset strengths without pooling barcode CN states.

For a fixed partition, coordinate ascent maximizes the integrated barcode
likelihood plus independent Beta log densities, relative to their modes.
Each scalar update is a concave problem solved by bisection. The joint problem
need not be concave; two deterministic starts are used, not a global guarantee.
"""

import math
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


@njit(cache=True, nogil=True)
def _lae(a: float, b: float) -> float:
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    if a > b:
        d = b - a
        return a if d < -45.0 else a + math.log1p(math.exp(d))
    d = a - b
    return b if d < -45.0 else b + math.log1p(math.exp(d))


@njit(cache=True, nogil=True)
def _lse(x):
    m = -np.inf
    for i in range(len(x)):
        if x[i] > m:
            m = x[i]
    if m == -np.inf:
        return m
    total = 0.0
    for i in range(len(x)):
        d = x[i] - m
        if d == 0.0:
            total += 1.0
        elif d > -45.0:
            total += math.exp(d)
    return m + math.log(total)


@njit(cache=True, nogil=True)
def state_evidence(emission, prior, resets):
    """Integrate barcode chains under a common or segment-specific state prior."""
    b_count, s_count, k_count = emission.shape
    result = np.empty(b_count)
    lp = np.log(prior)
    is_1d = prior.ndim == 1
    n_res = len(resets)
    log_stay = np.empty(n_res)
    log_red = np.empty(n_res)
    for j in range(n_res):
        r = resets[j]
        log_stay[j] = math.log1p(-r) if r < 1.0 else -np.inf
        log_red[j] = math.log(r) if r > 0.0 else -np.inf
    forward = np.empty(k_count)
    for b in range(b_count):
        for k in range(k_count):
            p0 = lp[k] if is_1d else lp[0, k]
            forward[k] = p0 + emission[b, 0, k]
        for j in range(n_res):
            normal = _lse(forward)
            ls = log_stay[j]
            lr = log_red[j]
            for k in range(k_count):
                pk = lp[k] if is_1d else lp[j + 1, k]
                forward[k] = (
                    _lae(ls + forward[k], lr + pk + normal) + emission[b, j + 1, k]
                )
        result[b] = _lse(forward)
    return result


@njit(cache=True, nogil=True)
def state_evidence_upper_bound(emission, prior):
    """Relax each reset mixture to its larger component, entry by entry."""
    b_count, s_count, k_count = emission.shape
    result = np.empty(b_count)
    lp = np.log(prior)
    forward = np.empty(k_count)
    for b in range(b_count):
        for k in range(k_count):
            forward[k] = lp[k] + emission[b, 0, k]
        for j in range(1, s_count):
            normal = _lse(forward)
            for k in range(k_count):
                alt = lp[k] + normal
                v = forward[k] if forward[k] >= alt else alt
                forward[k] = v + emission[b, j, k]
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
    b_count, segments, k_count = emission.shape
    result = np.empty(b_count)
    lp = np.log(prior)
    best = np.empty(segments + 1)
    run = np.empty(k_count)
    for b in range(b_count):
        best[0] = 0.0
        for stop in range(1, segments + 1):
            b_val = -np.inf
            for k in range(k_count):
                run[k] = lp[k]
            for start in range(stop - 1, -1, -1):
                for k in range(k_count):
                    run[k] += emission[b, start, k]
                value = best[start] + _lse(run)
                if value > b_val:
                    b_val = value
            best[stop] = b_val
        result[b] = best[segments]
    return result


@njit(cache=True, nogil=True)
def reset_log_prior(resets, alpha, beta):
    """Beta log density relative to its maximum; no extra per-cut constant."""
    a, b = alpha - 1.0, beta - 1.0
    mode = a / (a + b) if (a + b) != 0.0 else 0.5
    log_mode = math.log(mode) if a != 0.0 else 0.0
    log_1m_mode = math.log1p(-mode) if b != 0.0 else 0.0
    value = 0.0
    for i in range(len(resets)):
        r = resets[i]
        if a != 0.0:
            value += a * (math.log(r) - log_mode)
        if b != 0.0:
            value += b * (math.log1p(-r) - log_1m_mode)
    return value


@njit(cache=True, nogil=True)
def _deriv_and_hess(r, a_arr, d_arr, n_act, alpha, beta):
    if r <= 0.0 and alpha > 1.0:
        return np.inf, -np.inf
    if r >= 1.0 and beta > 1.0:
        return -np.inf, -np.inf
    fp = 0.0
    fpp = 0.0
    for i in range(n_act):
        d = d_arr[i]
        den = a_arr[i] + r * d
        if den <= 0.0:
            return (np.inf if d > 0.0 else -np.inf), -np.inf
        q = d / den
        fp += q
        fpp -= q * q
    if alpha > 1.0:
        inv_r = 1.0 / r
        fp += (alpha - 1.0) * inv_r
        fpp -= (alpha - 1.0) * inv_r * inv_r
    if beta > 1.0:
        inv_1mr = 1.0 / (1.0 - r)
        fp -= (beta - 1.0) * inv_1mr
        fpp -= (beta - 1.0) * inv_1mr * inv_1mr
    return fp, fpp


@njit(cache=True, nogil=True)
def _derivative(r, keep, redraw, alpha, beta):
    if r == 0.0 and alpha > 1.0:
        return np.inf
    if r == 1.0 and beta > 1.0:
        return -np.inf
    value = 0.0
    for i in range(len(keep)):
        a = keep[i]
        d = redraw[i] - a
        if d == 0.0:
            continue
        den = a + r * d
        if den == 0.0:
            return np.inf if d > 0.0 else -np.inf
        value += d / den
    if alpha > 1.0:
        value += (alpha - 1.0) / r
    if beta > 1.0:
        value -= (beta - 1.0) / (1.0 - r)
    return value


@njit(cache=True, nogil=True)
def _deriv_only(r, a_arr, d_arr, n_act, alpha, beta):
    if r <= 0.0 and alpha > 1.0:
        return np.inf
    if r >= 1.0 and beta > 1.0:
        return -np.inf
    fp = 0.0
    for i in range(n_act):
        d = d_arr[i]
        den = a_arr[i] + r * d
        if den <= 0.0:
            return np.inf if d > 0.0 else -np.inf
        fp += d / den
    if alpha > 1.0:
        fp += (alpha - 1.0) / r
    if beta > 1.0:
        fp -= (beta - 1.0) / (1.0 - r)
    return fp


@njit(cache=True, nogil=True)
def _best_reset_buf(keep, redraw, alpha, beta, a_act, d_act):
    n = len(keep)
    n_act = 0
    for i in range(n):
        d = redraw[i] - keep[i]
        if d != 0.0:
            a_act[n_act] = keep[i]
            d_act[n_act] = d
            n_act += 1

    # Boundary checks
    if alpha <= 1.0:
        fp0 = 0.0
        for i in range(n_act):
            a = a_act[i]
            d = d_act[i]
            if a == 0.0:
                fp0 = np.inf if d > 0.0 else -np.inf
                break
            fp0 += d / a
        if beta > 1.0:
            fp0 -= beta - 1.0
        if fp0 <= 0.0:
            return 0.0
    if beta <= 1.0:
        fp1 = 0.0
        for i in range(n_act):
            c = a_act[i] + d_act[i]
            d = d_act[i]
            if c == 0.0:
                fp1 = np.inf if d > 0.0 else -np.inf
                break
            fp1 += d / c
        if alpha > 1.0:
            fp1 += alpha - 1.0
        if fp1 >= 0.0:
            return 1.0

    # Safeguarded bracket-verified Newton-Raphson (RTSAFE) on strictly concave objective.
    # Never terminates on a tiny Newton step without verifying a sign change across a
    # <= 2e-13 bracket (prevents premature exit near high-curvature poles at 0 or 1).
    lo = 0.0
    hi = 1.0
    r = 0.5 if (alpha <= 1.0 or beta <= 1.0) else (alpha - 1.0) / (alpha + beta - 2.0)
    if r <= 1e-6 or r >= 1.0 - 1e-6:
        r = 0.5
    prev_step = 1.0
    newton_streak = 0
    for _ in range(80):
        fp, fpp = _deriv_and_hess(r, a_act, d_act, n_act, alpha, beta)
        if fp == 0.0:
            return r
        if fp > 0.0:
            lo = r
        else:
            hi = r
        span = hi - lo
        if span <= 1e-13:
            return 0.5 * (lo + hi)
        if np.isfinite(fp) and np.isfinite(fpp) and fpp < 0.0:
            step = fp / fpp
            abs_step = abs(step)
            cand = r - step
            if abs_step <= 1e-13 and lo <= cand <= hi:
                # Verify a true sign change within 1e-13 before declaring convergence.
                if fp > 0.0:
                    probe = cand + 1e-13
                    if probe > hi:
                        probe = hi
                    if _deriv_only(probe, a_act, d_act, n_act, alpha, beta) <= 0.0:
                        hi = probe
                        return 0.5 * (lo + hi)
                    lo = probe
                else:
                    probe = cand - 1e-13
                    if probe < lo:
                        probe = lo
                    if _deriv_only(probe, a_act, d_act, n_act, alpha, beta) >= 0.0:
                        lo = probe
                        return 0.5 * (lo + hi)
                    hi = probe
                # Pole-induced tiny step without sign flip: bisect immediately.
                r = 0.5 * (lo + hi)
                prev_step = hi - lo
                newton_streak = 0
                continue
            # Require Newton to stay strictly inside the bracket and shrink step/bracket.
            if lo < cand < hi and (newton_streak < 2 or abs_step < 0.5 * prev_step):
                r = cand
                prev_step = abs_step
                newton_streak += 1
                continue
        r = 0.5 * (lo + hi)
        prev_step = span
        newton_streak = 0
    return 0.5 * (lo + hi)


@njit(cache=True, nogil=True)
def _best_reset(keep, redraw, alpha, beta):
    n = len(keep)
    a_act = np.empty(n)
    d_act = np.empty(n)
    return _best_reset_buf(keep, redraw, alpha, beta, a_act, d_act)


@njit(cache=True, nogil=True)
def _backward_into(emission, lp, resets, back, tmp):
    b_count, s_count, k_count = emission.shape
    n_res = len(resets)
    log_stay = np.empty(n_res)
    log_red = np.empty(n_res)
    for j in range(n_res):
        r = resets[j]
        log_stay[j] = math.log1p(-r) if r < 1.0 else -np.inf
        log_red[j] = math.log(r) if r > 0.0 else -np.inf
    for b in range(b_count):
        for k in range(k_count):
            back[b, n_res, k] = 0.0
        for j in range(n_res - 1, -1, -1):
            ls = log_stay[j]
            lr = log_red[j]
            mx_lpv = -np.inf
            for k in range(k_count):
                v = emission[b, j + 1, k] + back[b, j + 1, k]
                tmp[k] = v
                lv = lp[k] + v
                if lv > mx_lpv:
                    mx_lpv = lv
            if mx_lpv == -np.inf:
                lse_lpv = -np.inf
            else:
                ss = 0.0
                for k in range(k_count):
                    d = lp[k] + tmp[k] - mx_lpv
                    if d == 0.0:
                        ss += 1.0
                    elif d > -45.0:
                        ss += math.exp(d)
                lse_lpv = mx_lpv + math.log(ss)
            redraw = lr + lse_lpv
            mx_val = -np.inf
            for k in range(k_count):
                val = _lae(ls + tmp[k], redraw)
                tmp[k] = val
                if val > mx_val:
                    mx_val = val
            if mx_val == -np.inf:
                scale = -np.inf
            else:
                ss = 0.0
                for k in range(k_count):
                    d = tmp[k] - mx_val
                    if d == 0.0:
                        ss += 1.0
                    elif d > -45.0:
                        ss += math.exp(d)
                scale = mx_val + math.log(ss)
            for k in range(k_count):
                back[b, j, k] = tmp[k] - scale


@njit(cache=True, nogil=True)
def _coordinate_fit(
    emission, prior, initial, alpha, beta, tolerance, score_tolerance, max_iterations
):
    b_count, s_count, k_count = emission.shape
    count = s_count - 1
    resets = initial.copy()
    lp = np.log(prior)
    evidence = state_evidence(emission, prior, resets)
    previous = evidence.sum() + reset_log_prior(resets, alpha, beta)
    back = np.empty((b_count, s_count, k_count))
    forward = np.empty((b_count, k_count))
    keep = np.empty(b_count)
    redraw = np.empty(b_count)
    a_act = np.empty(b_count)
    d_act = np.empty(b_count)
    tmp = np.empty(k_count)
    right = np.empty(k_count)

    for iteration in range(1, max_iterations + 1):
        _backward_into(emission, lp, resets, back, tmp)
        normal = 0.0
        for b in range(b_count):
            mx = -np.inf
            for k in range(k_count):
                v = emission[b, 0, k] + lp[k]
                forward[b, k] = v
                if v > mx:
                    mx = v
            if mx == -np.inf:
                scale = -np.inf
            else:
                ss = 0.0
                for k in range(k_count):
                    d = forward[b, k] - mx
                    if d == 0.0:
                        ss += 1.0
                    elif d > -45.0:
                        ss += math.exp(d)
                scale = mx + math.log(ss)
            evidence[b] = scale
            normal += scale
            for k in range(k_count):
                forward[b, k] -= scale

        change = 0.0
        for j in range(count):
            for b in range(b_count):
                mx_a = -np.inf
                mx_c = -np.inf
                for k in range(k_count):
                    rk = emission[b, j + 1, k] + back[b, j + 1, k]
                    right[k] = rk
                    va = forward[b, k] + rk
                    if va > mx_a:
                        mx_a = va
                    vc = lp[k] + rk
                    if vc > mx_c:
                        mx_c = vc
                if mx_a == -np.inf:
                    a = -np.inf
                else:
                    sa = 0.0
                    for k in range(k_count):
                        d = forward[b, k] + right[k] - mx_a
                        if d == 0.0:
                            sa += 1.0
                        elif d > -45.0:
                            sa += math.exp(d)
                    a = mx_a + math.log(sa)
                if mx_c == -np.inf:
                    c = -np.inf
                else:
                    sc = 0.0
                    for k in range(k_count):
                        d = lp[k] + right[k] - mx_c
                        if d == 0.0:
                            sc += 1.0
                        elif d > -45.0:
                            sc += math.exp(d)
                    c = mx_c + math.log(sc)
                # A completely flat barcode must contribute zero to the
                # reset fit, rather than numerical noise or a pseudocount.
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
                mx = -np.inf
                for k in range(k_count):
                    v = _lae(ls + forward[b, k], lr + lp[k]) + emission[b, j + 1, k]
                    tmp[k] = v
                    if v > mx:
                        mx = v
                if mx == -np.inf:
                    scale = -np.inf
                else:
                    ss = 0.0
                    for k in range(k_count):
                        d = tmp[k] - mx
                        if d == 0.0:
                            ss += 1.0
                        elif d > -45.0:
                            ss += math.exp(d)
                    scale = mx + math.log(ss)
                evidence[b] += scale
                normal += scale
                for k in range(k_count):
                    forward[b, k] = tmp[k] - scale
        score = normal + reset_log_prior(resets, alpha, beta)
        # Single-cut reset optimization is strictly concave in 1D; the first
        # exact scalar update reaches the unique global optimum immediately.
        if count == 1:
            return resets, evidence, True, iteration
        # Strengths can trade off along a flat likelihood ridge. Stable
        # evidence is then the relevant check for comparing partitions.
        if change <= tolerance or abs(score - previous) <= score_tolerance:
            return resets, evidence, True, iteration
        previous = score
    return resets, evidence, False, max_iterations


@njit(cache=True, nogil=True)
def _prep_linear_em(emission, prior):
    """Scale each (barcode, segment) emission by its max and prove no multi-segment underflow.

    Returns ``safe = True`` only when the cumulative finite log-spread across all segments
    and the state prior is <= 450 nats, guaranteeing (with transition spread <= 150 nats)
    that no surviving finite path can ever underflow to 0 in IEEE-754 float64.
    """
    b_count, s_count, k_count = emission.shape
    p_em = np.empty((b_count, s_count, k_count))
    scale_sum = np.zeros(b_count)
    lp_max = -np.inf
    lp_min = np.inf
    for k in range(k_count):
        if prior[k] > 0.0:
            v = math.log(prior[k])
            if v > lp_max:
                lp_max = v
            if v < lp_min:
                lp_min = v
    prior_spread = (lp_max - lp_min) * s_count if lp_max > -np.inf else np.inf
    if prior_spread > 450.0:
        return p_em, scale_sum, False
    for b in range(b_count):
        s_acc = 0.0
        range_sum = prior_spread
        for s in range(s_count):
            mx = -np.inf
            mn_fin = np.inf
            for k in range(k_count):
                v = emission[b, s, k]
                if v > mx:
                    mx = v
                if v > -np.inf and v < mn_fin:
                    mn_fin = v
            if mx == -np.inf:
                return p_em, scale_sum, False
            range_sum += mx - mn_fin
            if range_sum > 450.0:
                return p_em, scale_sum, False
            s_acc += mx
            for k in range(k_count):
                v = emission[b, s, k]
                p_em[b, s, k] = math.exp(v - mx) if v > -np.inf else 0.0
        scale_sum[b] = s_acc
    return p_em, scale_sum, True


@njit(cache=True, nogil=True)
def _resets_safe_linear(resets):
    """Ensure transition factors cannot add > 150 nats of cumulative log-spread."""
    spread = 0.0
    for j in range(len(resets)):
        r = resets[j]
        if 0.0 < r < 1.0:
            s0 = -math.log(r)
            s1 = -math.log1p(-r)
            spread += s0 if s0 >= s1 else s1
            if spread > 150.0:
                return False
    return True


@njit(cache=True, nogil=True)
def _state_evidence_linear(p_em, scale_sum, prior, resets):
    b_count, s_count, k_count = p_em.shape
    n_res = len(resets)
    ev = np.empty(b_count)
    fwd = np.empty(k_count)
    for b in range(b_count):
        if scale_sum[b] == -np.inf:
            return ev, False
        z = 0.0
        for k in range(k_count):
            v = prior[k] * p_em[b, 0, k]
            fwd[k] = v
            z += v
        if z <= 1e-200 or not math.isfinite(z):
            return ev, False
        inv_z = 1.0 / z
        normal = scale_sum[b] + math.log(z)
        for k in range(k_count):
            fwd[k] *= inv_z
        for j in range(n_res):
            r = resets[j]
            stay = 1.0 - r
            z = 0.0
            for k in range(k_count):
                v = (stay * fwd[k] + r * prior[k]) * p_em[b, j + 1, k]
                fwd[k] = v
                z += v
            if z <= 1e-200 or not math.isfinite(z):
                return ev, False
            inv_z = 1.0 / z
            normal += math.log(z)
            for k in range(k_count):
                fwd[k] *= inv_z
        ev[b] = normal
    return ev, True


@njit(cache=True, nogil=True)
def _coordinate_fit_linear(
    p_em,
    scale_sum,
    prior,
    initial,
    alpha,
    beta,
    tolerance,
    score_tolerance,
    max_iterations,
):
    b_count, s_count, k_count = p_em.shape
    count = s_count - 1
    resets = initial.copy()
    if not _resets_safe_linear(resets):
        return resets, np.empty(b_count), False, 0, False
    evidence, ok = _state_evidence_linear(p_em, scale_sum, prior, resets)
    if not ok:
        return resets, evidence, False, 0, False
    previous = evidence.sum() + reset_log_prior(resets, alpha, beta)

    back = np.empty((b_count, s_count, k_count))
    forward = np.empty((b_count, k_count))
    keep = np.empty(b_count)
    redraw = np.empty(b_count)
    a_act = np.empty(b_count)
    d_act = np.empty(b_count)
    tmp = np.empty(k_count)

    for iteration in range(1, max_iterations + 1):
        for b in range(b_count):
            for k in range(k_count):
                back[b, count, k] = 1.0
            for j in range(count - 1, -1, -1):
                r = resets[j]
                stay = 1.0 - r
                red = 0.0
                for k in range(k_count):
                    v = p_em[b, j + 1, k] * back[b, j + 1, k]
                    tmp[k] = v
                    red += prior[k] * v
                red *= r
                z = 0.0
                for k in range(k_count):
                    nb = stay * tmp[k] + red
                    tmp[k] = nb
                    z += nb
                if z <= 1e-200 or not math.isfinite(z):
                    return resets, evidence, False, 0, False
                inv_z = 1.0 / z
                for k in range(k_count):
                    back[b, j, k] = tmp[k] * inv_z

        normal = 0.0
        for b in range(b_count):
            z = 0.0
            for k in range(k_count):
                v = prior[k] * p_em[b, 0, k]
                forward[b, k] = v
                z += v
            if z <= 1e-200 or not math.isfinite(z):
                return resets, evidence, False, 0, False
            inv_z = 1.0 / z
            ev_b = scale_sum[b] + math.log(z)
            evidence[b] = ev_b
            normal += ev_b
            for k in range(k_count):
                forward[b, k] *= inv_z

        change = 0.0
        for j in range(count):
            for b in range(b_count):
                a = 0.0
                c = 0.0
                for k in range(k_count):
                    rk = p_em[b, j + 1, k] * back[b, j + 1, k]
                    a += forward[b, k] * rk
                    c += prior[k] * rk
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
            if not _resets_safe_linear(resets):
                return resets, evidence, False, 0, False
            stay = 1.0 - r
            for b in range(b_count):
                z = 0.0
                for k in range(k_count):
                    v = (stay * forward[b, k] + r * prior[k]) * p_em[b, j + 1, k]
                    forward[b, k] = v
                    z += v
                if z <= 1e-200 or not math.isfinite(z):
                    return resets, evidence, False, 0, False
                inv_z = 1.0 / z
                lz = math.log(z)
                evidence[b] += lz
                normal += lz
                for k in range(k_count):
                    forward[b, k] *= inv_z
        score = normal + reset_log_prior(resets, alpha, beta)
        if count == 1:
            return resets, evidence, True, iteration, True
        if change <= tolerance or abs(score - previous) <= score_tolerance:
            return resets, evidence, True, iteration, True
        previous = score
    return resets, evidence, False, max_iterations, True


def fit_transitions(emission, prior, options, *, initial=None):
    count = emission.shape[1] - 1
    if not options.learn_reset_probabilities or not count:
        resets = np.full(count, options.reset_probability)
        return TransitionFit(
            state_evidence(emission, prior, resets), resets, 0.0, True, 0
        )
    alpha, beta = options.reset_prior
    best, score = None, -np.inf
    if count == 1:
        starts = [np.full(count, options.reset_probability)]
    else:
        starts = [np.full(count, options.reset_probability), np.full(count, 0.8)]
        if initial is not None:
            starts.append(np.asarray(initial, dtype=float))
    p_em, scale_sum, linear_safe = _prep_linear_em(emission, prior)
    for start in starts:
        ok = False
        if linear_safe:
            resets, evidence, converged, iterations, ok = _coordinate_fit_linear(
                p_em,
                scale_sum,
                prior,
                start,
                alpha,
                beta,
                options.reset_tolerance,
                options.reset_score_tolerance,
                options.reset_max_iterations,
            )
        if not ok:
            resets, evidence, converged, iterations = _coordinate_fit(
                emission,
                prior,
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
