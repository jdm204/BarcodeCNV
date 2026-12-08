"""Batched mode-scaled PLN integration with trapezoidal fast path and GK fallback.

Integrate the same infinite-domain density as QUADPACK: first try a zero-allocation
nested trapezoidal rule exploiting the mode/curvature scaling (where smoothness
gives rapid convergence in ~15-25 scalar evaluations with an embedded 2h error
check and one half-step refinement), then fall back to adaptive 7/15-point
Gauss-Kronrod on t -> (1-t)/t when needed. Failed estimates are returned as NaN
to the caller for the reference QUADPACK fallback.
"""

import math

import numpy as np
from numba import njit, prange

_X = np.array(
    [
        0.9914553711208126,
        0.9491079123427585,
        0.8648644233597691,
        0.7415311855993945,
        0.5860872354676911,
        0.4058451513773972,
        0.2077849550078985,
        0.0,
    ]
)
_K = np.array(
    [
        0.02293532201052922,
        0.06309209262997855,
        0.1047900103222502,
        0.1406532597155259,
        0.1690047266392679,
        0.1903505780647854,
        0.2044329400752989,
        0.2094821410847278,
    ]
)
_G = np.array(
    [0.1294849661688697, 0.2797053914892767, 0.3818300505051189, 0.4179591836734694]
)
_EPS_FLOOR = 50.0 * float(np.finfo(np.float64).eps)


@njit(cache=True)
def _eval_f_exact(delta, mode, inv_2var):
    """Evaluate exp(-mode * (expm1(delta) - delta) - delta^2 / (2*variance)) safely."""
    if delta > 700.0:
        return 0.0
    exponent = -mode * (math.expm1(delta) - delta) - delta * delta * inv_2var
    if exponent < -745.0:
        return 0.0
    return math.exp(exponent)


@njit(cache=True, inline="always")
def _trap_mul_tail(step_exp, dstep_signed, mode, inv_2var, cut):
    """Accumulate one trapezoidal tail via multiplicative exp(delta) recurrence."""
    sum_even = 0.0
    sum_odd = 0.0
    ed = 1.0
    delta = 0.0
    for k in range(1, 65):
        delta += dstep_signed
        if delta > 700.0:
            break
        ed *= step_exp
        exponent = -mode * ((ed - 1.0) - delta) - delta * delta * inv_2var
        val = math.exp(exponent) if exponent >= -745.0 else 0.0
        if k & 1:
            sum_odd += val
        else:
            sum_even += val
        if val < cut and k >= 6:
            break
    return sum_even, sum_odd


@njit(cache=True, inline="always")
def _trap_exact_tail(dstep_signed, mode, inv_2var, cut):
    """Accumulate one trapezoidal tail using exact math.expm1."""
    sum_even = 0.0
    sum_odd = 0.0
    for k in range(1, 65):
        val = _eval_f_exact(k * dstep_signed, mode, inv_2var)
        if k & 1:
            sum_odd += val
        else:
            sum_even += val
        if val < cut and k >= 6:
            break
    return sum_even, sum_odd


@njit(cache=True, inline="always")
def _trap_refine_tail(dstep2_signed, mode, inv_2var, cut):
    """Accumulate odd midpoint samples for a half-step nested refinement."""
    sum_odd = 0.0
    k = 1
    while k <= 128:
        val = _eval_f_exact(k * dstep2_signed, mode, inv_2var)
        sum_odd += val
        if val < cut and k >= 12:
            break
        k += 2
    return sum_odd


@njit(cache=True)
def _trap_fast(mode, width, variance, tolerance):
    """Fast nested trapezoidal integration with embedded 2h error check."""
    h = 0.6
    dstep = width * h
    inv_2var = 0.5 / variance
    cut = max(1e-16, min(1e-14, 0.01 * tolerance))

    sum_even = 1.0
    sum_odd = 0.0
    if mode > 0.0 and 0.05 <= dstep < 5.0:
        step_p = math.exp(dstep)
        ep, op = _trap_mul_tail(step_p, dstep, mode, inv_2var, cut)
        en, on = _trap_mul_tail(1.0 / step_p, -dstep, mode, inv_2var, cut)
    else:
        ep, op = _trap_exact_tail(dstep, mode, inv_2var, cut)
        en, on = _trap_exact_tail(-dstep, mode, inv_2var, cut)
    sum_even += ep + en
    sum_odd += op + on

    t_2h = 2.0 * h * sum_even
    t_h = h * (sum_even + sum_odd)
    if math.isfinite(t_h) and t_h > 0.0 and abs(t_h - t_2h) <= 0.05 * tolerance * t_h:
        return t_h

    h2 = 0.5 * h
    dstep2 = 0.5 * dstep
    sum_odd2 = _trap_refine_tail(dstep2, mode, inv_2var, cut) + _trap_refine_tail(
        -dstep2, mode, inv_2var, cut
    )
    t_h2 = 0.5 * t_h + h2 * sum_odd2
    if (
        math.isfinite(t_h2)
        and t_h2 > 0.0
        and abs(t_h2 - t_h) <= 0.05 * tolerance * t_h2
    ):
        return t_h2
    return np.nan


@njit(cache=True)
def _kernel(t, mode, width, variance):
    z = (1.0 - t) / t
    value = 0.0
    for sign in (-1.0, 1.0):
        delta = sign * width * z
        if delta > 700.0:
            continue
        exponent = -mode * (math.expm1(delta) - delta) - delta * delta / (
            2.0 * variance
        )
        if exponent >= -745.0:
            value += math.exp(exponent)
    return value / (t * t)


@njit(cache=True)
def _rule(a, b, mode, width, variance, vals):
    middle = 0.5 * (a + b)
    half = 0.5 * (b - a)
    fc = _kernel(middle, mode, width, variance)
    kronrod = _K[7] * fc
    gauss = _G[3] * fc
    for j in range(7):
        v0 = _kernel(middle - half * _X[j], mode, width, variance)
        v1 = _kernel(middle + half * _X[j], mode, width, variance)
        vals[2 * j] = v0
        vals[2 * j + 1] = v1
        kronrod += _K[j] * (v0 + v1)
        if j % 2 == 1:
            gauss += _G[j // 2] * (v0 + v1)
    mean = 0.5 * kronrod
    asc = _K[7] * abs(fc - mean)
    for j in range(7):
        asc += _K[j] * (abs(vals[2 * j] - mean) + abs(vals[2 * j + 1] - mean))
    asc *= half
    error = abs((kronrod - gauss) * half)
    if asc > 0.0 and error > 0.0:
        error = asc * min(1.0, (200.0 * error / asc) ** 1.5)
    integral = kronrod * half
    return integral, max(error, _EPS_FLOOR * abs(integral))


@njit(cache=True)
def _integral(mode, width, variance, tolerance):
    limit = 128
    left = np.empty(limit)
    right = np.empty(limit)
    values = np.empty(limit)
    errors = np.empty(limit)
    vals = np.empty(14)
    left[0] = 0.0
    right[0] = 1.0
    values[0], errors[0] = _rule(0.0, 1.0, mode, width, variance, vals)
    total = values[0]
    error = errors[0]
    n = 1
    while not (math.isfinite(total) and total > 0.0 and error <= tolerance * total):
        if n == limit or not math.isfinite(total + error):
            return np.nan
        j = np.argmax(errors[:n])
        mid = 0.5 * (left[j] + right[j])
        v1, e1 = _rule(left[j], mid, mode, width, variance, vals)
        v2, e2 = _rule(mid, right[j], mode, width, variance, vals)
        total += v1 + v2 - values[j]
        error += e1 + e2 - errors[j]
        left[n] = mid
        right[n] = right[j]
        values[n] = v2
        errors[n] = e2
        right[j] = mid
        values[j] = v1
        errors[j] = e1
        n += 1
    return total


@njit(cache=True)
def _integrate_one(mode, width, variance, tolerance):
    fast = _trap_fast(mode, width, variance, tolerance)
    if math.isfinite(fast):
        return fast
    return _integral(mode, width, variance, tolerance)


@njit(cache=True, nogil=True)
def integrate_serial(mode, width, variance, tolerance=1e-9):
    result = np.empty(len(mode))
    for i in range(len(mode)):
        result[i] = _integrate_one(mode[i], width[i], variance, tolerance)
    return result


@njit(cache=True, nogil=True, parallel=True)
def integrate_parallel(mode, width, variance, tolerance=1e-9):
    result = np.empty(len(mode))
    for i in prange(len(mode)):
        result[i] = _integrate_one(mode[i], width[i], variance, tolerance)
    return result


@njit(cache=True, inline="always")
def _horner_table_lookup(ki, u, coeffs, u_min, du, inv_du, n_int):
    """Evaluate 1D cubic spline table at integer count ``ki`` and log-rate ``u``."""
    seg = int((u - u_min) * inv_du)
    if seg < 0:
        seg = 0
    elif seg >= n_int:
        seg = n_int - 1
    dx = u - (u_min + seg * du)
    return (
        (coeffs[ki, seg, 0] * dx + coeffs[ki, seg, 1]) * dx + coeffs[ki, seg, 2]
    ) * dx + coeffs[ki, seg, 3]


@njit(cache=True, nogil=True)
def eval_table_serial(y, rate, keep, coeffs, u_min, u_max, du, inv_du, result):
    """Evaluate cached PLN cubic table across ``keep`` indices (serial)."""
    k_cap = coeffs.shape[0]
    n_int = coeffs.shape[1]
    miss = np.zeros(len(keep), dtype=np.uint8)
    for idx in range(len(keep)):
        i = keep[idx]
        yi = y[i]
        if yi < k_cap:
            u = math.log(rate[i])
            if u_min <= u < u_max:
                result[i] = _horner_table_lookup(
                    int(yi), u, coeffs, u_min, du, inv_du, n_int
                )
                continue
        miss[idx] = 1
    return miss


@njit(cache=True, nogil=True, parallel=True)
def eval_table_parallel(y, rate, keep, coeffs, u_min, u_max, du, inv_du, result):
    """Evaluate cached PLN cubic table across ``keep`` indices (parallel)."""
    k_cap = coeffs.shape[0]
    n_int = coeffs.shape[1]
    miss = np.zeros(len(keep), dtype=np.uint8)
    for idx in prange(len(keep)):
        i = keep[idx]
        yi = y[i]
        if yi < k_cap:
            u = math.log(rate[i])
            if u_min <= u < u_max:
                result[i] = _horner_table_lookup(
                    int(yi), u, coeffs, u_min, du, inv_du, n_int
                )
                continue
        miss[idx] = 1
    return miss
