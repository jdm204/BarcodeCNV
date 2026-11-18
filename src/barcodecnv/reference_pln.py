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
    truth = poilog_logpmf(count, np.exp(tile + (x + 1) / 2), sigma, threads=1)
    coefficients = dct(truth[:_ORDER], type=2) / _ORDER
    coefficients[0] /= 2
    error = np.max(
        np.abs(np.polynomial.chebyshev.chebval(_CHECK, coefficients) - truth[_ORDER:])
    )
    return coefficients if error <= 1e-10 else np.full(_ORDER, np.nan)


@njit(cache=True, nogil=True)
def _evaluate(x, indices, coefficients):
    values = np.empty(len(x))
    for j, v in enumerate(x):
        c = coefficients[indices[j]]
        a, b = 0.0, 0.0
        for k in range(len(c) - 1, 0, -1):
            a, b = 2 * v * a - b + c[k], a
        values[j] = v * a - b + c[0]
    return values


def reference_pln(count, log_median, sigma, threads):
    if sigma == 0:
        return poilog_logpmf(count, np.exp(log_median), sigma, threads=threads)
    y, t = np.broadcast_arrays(count, log_median)
    y, shape = y.astype(np.int64, copy=False).ravel(), t.shape
    t = t.ravel()
    tile = np.floor(t).astype(np.int64)
    width, first = int(np.ptp(tile)) + 1, tile.min()
    keys, indices = np.unique(y * width + (tile - first), return_inverse=True)
    coeff = np.stack(
        [_coefficients(int(k // width), int(first + k % width), sigma) for k in keys]
    )
    result = _evaluate(2 * (t - tile) - 1, indices, coeff)
    missing = ~np.isfinite(result)
    if np.any(missing):
        result[missing] = poilog_logpmf(
            y[missing], np.exp(t[missing]), sigma, threads=threads
        )
    return result.reshape(shape)
