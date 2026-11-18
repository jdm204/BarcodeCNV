"""Reuse PLN log probabilities across gene-scale integration nodes.

On each unit interval of log median, interpolate the smooth log probability
at fixed count and dispersion. Check each polynomial on interleaved nodes.
Intervals failing the absolute error check use the adaptive PLN integrator.
"""

from functools import lru_cache

import numpy as np
from numba import njit
from scipy.fft import dct
from scipy.special import gammaln, wrightomega, xlogy

from .depth import poilog_logpmf
from .depth_quadrature import integrate_serial

_ORDER = 16
_NODES = np.cos(np.pi * (np.arange(_ORDER) + 0.5) / _ORDER)
_CHECK = np.cos(np.pi * np.arange(_ORDER + 1) / _ORDER)


@lru_cache(maxsize=512)
def _mode_correction(tile, variance):
    """Log integral in curvature units as a function of log mode rate alone."""
    x = np.r_[_NODES, _CHECK]
    mode = np.exp(tile + (x + 1) / 2)
    width = 1 / np.sqrt(mode + 1 / variance)
    values = np.log(integrate_serial(mode, width, variance, 1e-12))
    coeff = dct(values[:_ORDER], type=2) / _ORDER
    coeff[0] /= 2
    error = np.abs(np.polynomial.chebyshev.chebval(_CHECK, coeff) - values[_ORDER:])
    return coeff if np.all(error <= 2e-12) else np.full(_ORDER, np.nan)


def _fixed_count_pln(count, log_rates, sigma):
    """Evaluate one count on a grid of rates for translated-curve construction.

    At fixed dispersion the mode-centred integral in depth.poilog_logpmf has
    no further dependence on the observed count or the median. Evaluate that
    integral on checked log-mode intervals shared by every count. The
    count-specific log probability at the mode is still evaluated directly.
    """
    rates = log_rates.ravel()
    if sigma == 0:
        return poilog_logpmf(count, np.exp(log_rates), sigma, threads=1)
    variance = sigma**2
    mode = wrightomega(np.log(variance) + rates + variance * count) / variance
    with np.errstate(divide="ignore", invalid="ignore"):
        log_mode = np.log(mode)
    # Keep both the centre and all interval check points in exponential range.
    usable = np.isfinite(log_mode) & (np.abs(log_mode) < 700)
    ll = np.full(len(rates), np.nan)
    if usable.any():
        x = log_mode[usable]
        tile = np.floor(x).astype(int)
        keys, ix = np.unique(tile, return_inverse=True)
        coeff = np.stack([_mode_correction(int(k), variance) for k in keys])
        correction = _evaluate(2 * (x - tile) - 1, ix, coeff)
        m = mode[usable]
        ll[usable] = (
            xlogy(count, m)
            - gammaln(count + 1)
            - m
            - (x - rates[usable]) ** 2 / (2 * variance)
            - 0.5 * np.log1p(variance * m)
            - 0.5 * np.log(2 * np.pi)
            + correction
        )
    missing = ~np.isfinite(ll)
    if missing.any():
        ll[missing] = poilog_logpmf(
            count, np.exp(rates[missing]), sigma, threads=1, relative_tolerance=1e-12
        )
    return ll.reshape(log_rates.shape)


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
