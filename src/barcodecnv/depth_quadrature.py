"""Batched adaptive Gauss–Kronrod integration of the mode-scaled PLN kernel.

Integrate the same infinite-domain density as QUADPACK, using t -> (1-t)/t
on both tails. Embedded 7/15-point rules estimate error; the largest-error
interval is bisected until the relative error target is met. Failed estimates
are returned to the caller for the reference QUADPACK fallback.
"""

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


@njit(cache=True)
def _kernel(t, mode, width, variance):
    z = (1 - t) / t
    value = 0.0
    for sign in (-1.0, 1.0):
        delta = sign * width * z
        if delta > 700:
            continue
        exponent = -mode * (np.expm1(delta) - delta) - delta * delta / (2 * variance)
        value += np.exp(exponent)
    return value / (t * t)


@njit(cache=True)
def _rule(a, b, mode, width, variance):
    middle = (a + b) / 2
    half = (b - a) / 2
    fc = _kernel(middle, mode, width, variance)
    kronrod = _K[7] * fc
    gauss = _G[3] * fc
    vals = np.empty((7, 2))
    for j in range(7):
        vals[j, 0] = _kernel(middle - half * _X[j], mode, width, variance)
        vals[j, 1] = _kernel(middle + half * _X[j], mode, width, variance)
        kronrod += _K[j] * (vals[j, 0] + vals[j, 1])
        if j % 2 == 1:
            gauss += _G[j // 2] * (vals[j, 0] + vals[j, 1])
    mean = kronrod / 2
    asc = _K[7] * abs(fc - mean)
    for j in range(7):
        asc += _K[j] * (abs(vals[j, 0] - mean) + abs(vals[j, 1] - mean))
    asc *= half
    error = abs((kronrod - gauss) * half)
    if asc > 0 and error > 0:
        error = asc * min(1.0, (200 * error / asc) ** 1.5)
    integral = kronrod * half
    return integral, max(error, 50 * np.finfo(np.float64).eps * abs(integral))


@njit(cache=True)
def _integral(mode, width, variance, tolerance):
    limit = 128
    left = np.empty(limit)
    right = np.empty(limit)
    values = np.empty(limit)
    errors = np.empty(limit)
    left[0] = 0.0
    right[0] = 1.0
    values[0], errors[0] = _rule(0.0, 1.0, mode, width, variance)
    total = values[0]
    error = errors[0]
    n = 1
    while not (np.isfinite(total) and total > 0 and error <= tolerance * total):
        if n == limit or not np.isfinite(total + error):
            return np.nan
        j = np.argmax(errors[:n])
        mid = (left[j] + right[j]) / 2
        v1, e1 = _rule(left[j], mid, mode, width, variance)
        v2, e2 = _rule(mid, right[j], mode, width, variance)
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


@njit(cache=True, nogil=True)
def integrate_serial(mode, width, variance, tolerance=1e-9):
    result = np.empty(len(mode))
    for i in range(len(mode)):
        result[i] = _integral(mode[i], width[i], variance, tolerance)
    return result


@njit(cache=True, nogil=True, parallel=True)
def integrate_parallel(mode, width, variance, tolerance=1e-9):
    result = np.empty(len(mode))
    for i in prange(len(mode)):
        result[i] = _integral(mode[i], width[i], variance, tolerance)
    return result
