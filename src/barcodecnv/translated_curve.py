"""Reuse count-specific likelihood polynomials across barcode exposures and genes.

For a scale tile j and log rate a, let t/h = j + .5 + x and
a/h = m + .5 + d. Both x and d lie in [-.5,.5]. The log likelihood at t+a
is a polynomial in x+d on a checked interval for (count, j+m). Expanding
(x+d)^n lets the quadrature use one scalar polynomial per tile, and lets its
weighted moments recover each barcode's expected log likelihood. A failed
interval is checked on four smaller intervals. Unresolved or out-of-range
values use the original likelihood.
"""

from functools import lru_cache
from math import comb

import numpy as np
from numba import njit
from scipy.fft import dct

from .reference_pln import _fixed_count_pln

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
# common-count coefficients one tile at a time. The process-wide table payload
# is bounded by 256 MiB and is allocated only for encountered keys.
_BLOCK = 16
_CHECK_POWERS = _CHECK[:, None] ** np.arange(_ORDER)


@lru_cache(maxsize=131072)
def _rate_block(count, block, sigma, tail_sigma, eps, width):
    tiles = block * _BLOCK + np.arange(_BLOCK)
    log_rate = width * (tiles[:, None] + 1 + _SAMPLES)
    truth = _fixed_count_pln(count, log_rate, sigma)
    if eps:
        tail = _fixed_count_pln(count, log_rate, tail_sigma)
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
def _weight_powers(weights, group, delta, nkeys):
    factors = np.zeros((nkeys, _ORDER))
    for i, w in enumerate(weights):
        for k in range(_ORDER):
            factors[group[i], k] += w
            w *= delta[i]
    return factors


@njit(cache=True)
def _at_offsets(coef, group, delta):
    result = np.empty(len(group))
    for i, x in enumerate(delta):
        v = 0.0
        for k in range(_ORDER - 1, -1, -1):
            v = v * x + coef[group[i], k]
        result[i] = v
    return result


@njit(cache=True)
def _evaluate(nodes, start, rows, left, widths, coefficients):
    result = np.empty(len(nodes))
    for i, t in enumerate(nodes):
        tile = int(np.floor(t / (_WIDTH / 4))) - start
        row = rows[tile] if 0 <= tile < len(rows) else -1
        if row < 0:
            result[i] = np.nan
            continue
        x = (t - left[row]) / widths[row] - 0.5
        value = 0.0
        for k in range(_ORDER - 1, -1, -1):
            value = value * x + coefficients[row, k]
        result[i] = value
    return result


class _RateTiles:
    """Translated coefficients on the selected scale tiles of one width."""

    def __init__(self, y, log_rates, tiles, width, sigma, tail_sigma, eps):
        units = log_rates.ravel() / width
        floors = np.floor(units).astype(int)
        self.delta = units - floors - 0.5
        counts = np.broadcast_to(y[:, None], log_rates.shape).ravel()
        keys, group = np.unique(
            np.column_stack((counts, floors)), axis=0, return_inverse=True
        )
        self.group = group.ravel()
        locations = tiles[:, None] + keys[:, 1]
        blocks = locations // _BLOCK
        first = blocks.min()
        span = int(np.ptp(blocks)) + 1
        unique, index = np.unique(
            keys[:, 0] * span + blocks - first, return_inverse=True
        )
        # Keep only integer addresses. The count-specific coefficient blocks
        # are shared across genes and loaded from the bounded global cache.
        self.blocks = np.column_stack((unique // span, unique % span + first))
        self.params = (sigma, tail_sigma, eps, width)
        index = index.reshape(locations.shape) * _BLOCK + locations % _BLOCK
        values = self.coefficient_table()
        self.valid = np.isfinite(values[:, 0])[index].all(axis=1)
        self.tiles = tiles[self.valid]
        self.index = index[self.valid].astype(np.min_scalar_type(len(values) - 1))

    def coefficient_table(self):
        return np.stack(
            [
                _rate_block(int(count), int(block), *self.params)
                for count, block in self.blocks
            ]
        ).reshape(-1, _ORDER)

    @property
    def nbytes(self):
        return sum(
            a.nbytes
            for a in (
                self.delta,
                self.group,
                self.index,
                self.blocks,
                self.valid,
                self.tiles,
            )
        )

    def coefficients(self, compact, table):
        factors = _weight_powers(
            compact.ravel(), self.group, self.delta, self.index.shape[1]
        )
        return _translate(table, self.index, factors, _BINOMIAL)

    def expectations(self, powers, table):
        # Only occupied tiles can contribute posterior mass. This also avoids
        # summing over the many remote tail intervals on a refined grid.
        active = np.flatnonzero(powers[:, 0] > 0)
        coef = _translate(table, self.index[active].T, powers[active], _BINOMIAL)
        return _at_offsets(coef, self.group, self.delta)


class TranslatedCurve:
    def __init__(self, raw, y, log_rates, state_fold, centres, sigma, tail_sigma, eps):
        self.raw, self.state_fold = raw, state_fold
        self.shape = log_rates.shape
        start = int(np.floor((min(centres) - 8) / _WIDTH))
        stop = int(np.floor((max(centres) + 8) / _WIDTH)) + 1
        tiles = np.arange(start, stop)
        self.first = 4 * start
        self.rows = np.full(4 * len(tiles), -1, int)
        self.layers = []
        left, widths = [], []
        offset = 0
        for subdivisions in (1, 4):
            width = _WIDTH / subdivisions
            layer = _RateTiles(y, log_rates, tiles, width, sigma, tail_sigma, eps)
            self.layers.append(layer)
            left.append(layer.tiles * width)
            widths.append(np.full(len(layer.tiles), width))
            step = 4 // subdivisions
            cells = layer.tiles[:, None] * step + np.arange(step) - self.first
            self.rows[cells] = offset + np.arange(len(layer.tiles))[:, None]
            offset += len(layer.tiles)
            rejected = tiles[~layer.valid]
            if not len(rejected) or subdivisions == 4:
                break
            if 4 * len(rejected) * log_rates.size * 8 > 32 * 1024**2:
                break
            tiles = (4 * rejected[:, None] + np.arange(4)).ravel()
        self.left, self.widths = np.concatenate(left), np.concatenate(widths)

    @property
    def nbytes(self):
        return (
            self.rows.nbytes
            + self.left.nbytes
            + self.widths.nbytes
            + sum(layer.nbytes for layer in self.layers)
        )

    def functions(self, weights):
        compact = np.zeros(self.shape)
        for state, fold in enumerate(self.state_fold):
            compact[:, fold] += weights[:, state]
        tables = [layer.coefficient_table() for layer in self.layers]
        coef = np.concatenate(
            [
                layer.coefficients(compact, table)
                for layer, table in zip(self.layers, tables)
            ]
        )

        def average(t):
            t = np.asarray(t)
            nodes = t.ravel()
            value = _evaluate(
                nodes, self.first, self.rows, self.left, self.widths, coef
            )
            missing = ~np.isfinite(value)
            if missing.any():
                value[missing] = np.einsum(
                    "nbk,bk->n", self.raw(nodes[missing]), weights
                )
            return value.reshape(t.shape)

        def integrate(nodes, mass):
            tiles = np.floor(nodes / (_WIDTH / 4)).astype(int) - self.first
            rows = np.full(len(nodes), -1, int)
            inside = (tiles >= 0) & (tiles < len(self.rows))
            rows[inside] = self.rows[tiles[inside]]
            inside = rows >= 0
            ix = rows[inside]
            x = (nodes[inside] - self.left[ix]) / self.widths[ix] - 0.5
            powers = np.zeros((len(self.left), _ORDER))
            np.add.at(powers, ix, mass[inside, None] * x[:, None] ** np.arange(_ORDER))
            value = np.zeros(compact.size)
            lo = 0
            for layer, table in zip(self.layers, tables):
                hi = lo + len(layer.tiles)
                value += layer.expectations(powers[lo:hi], table)
                lo = hi
            result = value.reshape(self.shape)[:, self.state_fold]
            missing = ~inside & (mass > 0)
            if np.any(missing):
                result += np.einsum(
                    "q,qbk->bk", mass[missing], self.raw(nodes[missing])
                )
            return result

        return average, integrate
