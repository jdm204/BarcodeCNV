"""Reuse PLN log probabilities across gene-scale integration nodes.

On each unit interval of log median, interpolate the smooth log probability
at fixed count and dispersion. Check each polynomial on interleaved nodes.
Intervals failing the absolute error check use the adaptive PLN integrator.
"""

from functools import lru_cache

import numpy as np
from numba import njit
from scipy.fft import dct

from .depth import poilog_logpmf

_ORDER = 16
_NODES = np.cos(np.pi * (np.arange(_ORDER) + 0.5) / _ORDER)
_CHECK = np.cos(np.pi * np.arange(_ORDER + 1) / _ORDER)


@lru_cache(maxsize=8192)
def _coefficients(count, tile, sigma):
    x = np.r_[_NODES, _CHECK]
    # The raw routine's usual relative tolerance exceeds the interpolation
    # error budget. Build the reusable table against a tighter integral.
    truth = poilog_logpmf(
        count, np.exp(tile + (x + 1) / 2), sigma, threads=1, relative_tolerance=1e-12
    )
    coefficients = dct(truth[:_ORDER], type=2) / _ORDER
    coefficients[0] /= 2
    error = np.max(
        np.abs(np.polynomial.chebyshev.chebval(_CHECK, coefficients) - truth[_ORDER:])
    )
    return coefficients if error <= 1e-10 else np.full(_ORDER, np.nan)


# Dense indices cover common RNA counts and log rates. Other values use
# the same checked polynomial through the sparse cache. The four dense tables
# together require about 4 MiB. Only requested entries are populated.
@lru_cache(maxsize=4)
def _dense_table(sigma):
    return np.empty((64, 128, _ORDER)), np.zeros((64, 128), dtype=np.bool_)


@njit(cache=True)
def _chebyshev(x, coeff):
    a, b = 0.0, 0.0
    for k in range(len(coeff) - 1, 0, -1):
        a, b = 2 * x * a - b + coeff[k], a
    return x * a - b + coeff[0]


@njit(cache=True)
def _dense_values(y, t, table, ready):
    result = np.empty(len(t))
    missing = 0
    for i, value in enumerate(t):
        tile = int(np.floor(value))
        row, col = y[i], tile + 64
        if 0 <= row < ready.shape[0] and 0 <= col < ready.shape[1] and ready[row, col]:
            result[i] = _chebyshev(2 * (value - tile) - 1, table[row, col])
        else:
            result[i] = np.nan
        if not np.isfinite(result[i]):
            missing += 1
    return result, missing


@njit(cache=True, nogil=True)
def _evaluate(x, indices, coefficients):
    values = np.empty(len(x))
    for j, v in enumerate(x):
        c = coefficients[indices[j]]
        values[j] = _chebyshev(v, c)
    return values


def reference_pln(count, log_median, sigma, threads):
    if sigma == 0:
        return poilog_logpmf(count, np.exp(log_median), sigma, threads=threads)
    y, t = np.broadcast_arrays(count, log_median)
    y, shape = y.astype(np.int64, copy=False).ravel(), t.shape
    t = t.ravel()
    table, ready = _dense_table(sigma)
    values, missing_count = _dense_values(y, t, table, ready)
    if not missing_count:
        return values.reshape(shape)
    needed = ~np.isfinite(values)
    y, t = y[needed], t[needed]
    tile = np.floor(t).astype(np.int64)
    width, first = int(np.ptp(tile)) + 1, tile.min()
    keys, indices = np.unique(y * width + (tile - first), return_inverse=True)
    coeff = np.stack(
        [_coefficients(int(k // width), int(first + k % width), sigma) for k in keys]
    )
    for key, c in zip(keys, coeff):
        row, col = int(key // width), int(first + key % width) + 64
        if (
            0 <= row < ready.shape[0]
            and 0 <= col < ready.shape[1]
            and not ready[row, col]
        ):
            table[row, col] = c
            ready[row, col] = True
    result = _evaluate(2 * (t - tile) - 1, indices, coeff)
    missing = ~np.isfinite(result)
    if np.any(missing):
        result[missing] = poilog_logpmf(
            y[missing], np.exp(t[missing]), sigma, threads=threads
        )
    values[needed] = result
    return values.reshape(shape)
