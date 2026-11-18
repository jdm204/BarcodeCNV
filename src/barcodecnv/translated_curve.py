"""Reuse count-specific likelihood polynomials across barcode exposures and genes.

For a scale tile j and log rate a, let t/h = j + .5 + x and
a/h = m + .5 + d. Both x and d lie in [-.5,.5]. The log likelihood at t+a
is a polynomial in x+d on a checked interval for (count, j+m). Expanding
(x+d)^n lets the quadrature use one scalar polynomial per tile, and lets its
weighted moments recover each barcode's expected log likelihood. Tiles which
fail interpolation or lie outside the prepared range use the original terms.
"""

from functools import lru_cache
from math import comb

import numpy as np
from numba import njit
from scipy.fft import dct

from .reference_pln import reference_pln

_ORDER = 16
_WIDTH = 0.25
_X = np.cos(np.pi * (np.arange(_ORDER) + 0.5) / _ORDER)
_CHECK = np.cos(np.pi * np.arange(_ORDER + 1) / _ORDER)
_SAMPLES = np.r_[_X, _CHECK]
_BINOMIAL = np.array(
    [[comb(n, k) if k <= n else 0 for k in range(_ORDER)] for n in range(_ORDER)], float
)
_TO_POWER = np.zeros((_ORDER, _ORDER))
for _k in range(_ORDER):
    _TO_POWER[_k, : _k + 1] = np.polynomial.chebyshev.cheb2poly(np.eye(_ORDER)[_k])


# Pack neighboring intervals together so a high-count gene cannot evict the
# common-count coefficients one tile at a time. The table payload is <=64 MiB.
_BLOCK = 16
_CHECK_POWERS = _CHECK[:, None] ** np.arange(_ORDER)


@lru_cache(maxsize=32768)
def _rate_block(count, block, sigma, tail_sigma, eps):
    tiles = block * _BLOCK + np.arange(_BLOCK)
    log_rate = _WIDTH * (tiles[:, None] + 1 + _SAMPLES)
    truth = reference_pln(count, log_rate, sigma, 1)
    if eps:
        tail = reference_pln(count, log_rate, tail_sigma, 1)
        truth = np.logaddexp(np.log1p(-eps) + truth, np.log(eps) + tail)
    coef = dct(truth[:, :_ORDER], type=2, axis=1) / _ORDER
    coef[:, 0] /= 2
    powers = coef @ _TO_POWER
    checks = truth[:, _ORDER:]
    error = np.abs(powers @ _CHECK_POWERS.T - checks)
    rejected = ~np.isfinite(error) | (error > 2e-11 + 2e-14 * np.abs(checks))
    powers[np.any(rejected, axis=1)] = np.nan
    return powers


@njit(cache=True)
def _translate(values, index, factors, binomial):
    # Sum the shifted polynomials against moments in one variable, yielding
    # coefficients in the other. Swapping tiles and keys gives the adjoint.
    result = np.zeros((index.shape[0], factors.shape[1]))
    for i in range(index.shape[0]):
        for j in range(index.shape[1]):
            c = values[index[i, j]]
            for n in range(len(c)):
                for k in range(n + 1):
                    result[i, k] += c[n] * binomial[n, k] * factors[j, n - k]
    return result


@njit(cache=True)
def _evaluate(nodes, start, coefficients):
    result = np.empty(len(nodes))
    for i, t in enumerate(nodes):
        unit = t / _WIDTH
        floor = int(np.floor(unit))
        ix = floor - start
        if ix < 0 or ix >= len(coefficients):
            result[i] = np.nan
            continue
        value = 0.0
        for k in range(_ORDER - 1, -1, -1):
            value = value * (unit - floor - 0.5) + coefficients[ix, k]
        result[i] = value
    return result


class TranslatedCurve:
    def __init__(self, raw, y, log_rates, state_fold, centres, sigma, tail_sigma, eps):
        self.raw, self.state_fold = raw, state_fold
        self.shape = log_rates.shape
        units = log_rates.ravel() / _WIDTH
        floors = np.floor(units).astype(int)
        delta = units - floors - 0.5
        self.powers = delta[:, None] ** np.arange(_ORDER)
        counts = np.broadcast_to(y[:, None], log_rates.shape).ravel()
        keys, self.group = np.unique(
            np.column_stack((counts, floors)), axis=0, return_inverse=True
        )
        self.group = self.group.ravel()
        self.start = int(np.floor((min(centres) - 8) / _WIDTH))
        end = int(np.floor((max(centres) + 8) / _WIDTH)) + 1
        tiles = np.arange(self.start, end)
        locations = tiles[:, None] + keys[:, 1]
        width = int(np.ptp(locations)) + 1
        first = int(locations.min())
        unique, index = np.unique(
            keys[:, 0] * width + locations - first, return_inverse=True
        )
        self.index = index.reshape(locations.shape)
        counts, rate_tiles = unique // width, unique % width + first
        blocks, rows = np.unique(
            np.column_stack((counts, rate_tiles // _BLOCK)), axis=0, return_inverse=True
        )
        table = np.stack(
            [_rate_block(int(y), int(j), sigma, tail_sigma, eps) for y, j in blocks]
        )
        self.values = table[rows.ravel(), rate_tiles % _BLOCK]
        self.valid = np.isfinite(self.values[:, 0])[self.index].all(axis=1)
        self.values = np.nan_to_num(self.values)

    @property
    def nbytes(self):
        return sum(
            a.nbytes
            for a in (self.powers, self.group, self.index, self.values, self.valid)
        )

    def functions(self, weights):
        compact = np.zeros(self.shape)
        for state, fold in enumerate(self.state_fold):
            compact[:, fold] += weights[:, state]
        factors = np.zeros((self.index.shape[1], _ORDER))
        np.add.at(factors, self.group, compact.ravel()[:, None] * self.powers)
        coef = _translate(self.values, self.index, factors, _BINOMIAL)
        coef[~self.valid] = np.nan

        def average(t):
            t = np.asarray(t)
            nodes = t.ravel()
            value = _evaluate(nodes, self.start, coef)
            missing = ~np.isfinite(value)
            if missing.any():
                value[missing] = np.einsum(
                    "nbk,bk->n", self.raw(nodes[missing]), weights
                )
            return value.reshape(t.shape)

        def integrate(nodes, mass):
            units = nodes / _WIDTH
            floors = np.floor(units).astype(int)
            ix = floors - self.start
            inside = (ix >= 0) & (ix < len(self.valid))
            inside[inside] &= self.valid[ix[inside]]
            powers = np.zeros((len(self.valid), _ORDER))
            np.add.at(
                powers,
                ix[inside],
                mass[inside, None]
                * (units[inside] - floors[inside] - 0.5)[:, None] ** np.arange(_ORDER),
            )
            coef = _translate(self.values, self.index.T, powers, _BINOMIAL)
            value = np.einsum("ik,ik->i", coef[self.group], self.powers)
            result = value.reshape(self.shape)[:, self.state_fold]
            if np.any(~inside):
                result += np.einsum(
                    "q,qbk->bk", mass[~inside], self.raw(nodes[~inside])
                )
            return result

        return average, integrate
