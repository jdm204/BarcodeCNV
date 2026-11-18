"""Reuse the continuous log likelihood for each barcode and distinct dosage.

Only the CN weights multiplying these functions change during gene-scale
updates. On checked intervals their weighted sum can be evaluated as one
polynomial, regardless of the number of barcodes. Unchecked intervals and
out-of-range nodes always evaluate the original likelihood.
"""

import numpy as np
from numba import njit
from scipy.fft import dct

_ORDER = 16
_NODES = np.cos(np.pi * (np.arange(_ORDER) + 0.5) / _ORDER)
_CHECK = np.cos(np.pi * np.arange(_ORDER + 1) / _ORDER)


@njit(cache=True)
def _evaluate(nodes, first, coeff, tile_rows, starts, widths):
    values = np.empty((len(nodes), coeff.shape[2]))
    for j, node in enumerate(nodes):
        tile = int(np.floor(16 * (node - first)))
        row = tile_rows[tile] if 0 <= tile < len(tile_rows) else -1
        if row < 0:
            values[j] = np.nan
            continue
        x = 2 * (node - starts[row]) / widths[row] - 1
        for k in range(coeff.shape[2]):
            a, b = 0.0, 0.0
            for i in range(coeff.shape[1] - 1, 0, -1):
                a, b = 2 * x * a - b + coeff[row, i, k], a
            values[j, k] = x * a - b + coeff[row, 0, k]
    return values


class GeneScaleCurve:
    def __init__(self, raw, centres, folds, barcodes, max_bytes=16 * 1024**2):
        self.raw = raw
        _, self.first_state, self.state_fold = np.unique(
            folds, return_index=True, return_inverse=True
        )
        self.shape = (barcodes, len(self.first_state))
        self.first = int(np.floor(np.min(centres))) - 8
        stop = int(np.ceil(np.max(centres))) + 8
        tiles = stop - self.first
        max_rows = max_bytes // (_ORDER * np.prod(self.shape) * 8)
        if tiles > 4096 or not max_rows:
            tiles = 0
        self.tile_rows = np.full(16 * tiles, -1, int)
        rows, starts, widths = [], [], []
        check_basis = np.polynomial.chebyshev.chebvander(_CHECK, _ORDER - 1)
        offsets = (1 + np.r_[_NODES, _CHECK]) / 2

        attempts = 0

        def fit(left, width):
            nonlocal attempts
            if len(rows) >= max_rows or attempts >= 3 * max_rows:
                return
            attempts += 1
            values = self.compact(left + width * offsets)
            coeff = dct(values[:_ORDER], type=2, axis=0) / _ORDER
            coeff[0] /= 2
            truth = values[_ORDER:]
            if np.all(
                np.abs(check_basis @ coeff - truth) <= 2e-11 + 2e-14 * np.abs(truth)
            ):
                index = int((left - self.first) * 16)
                self.tile_rows[index : index + int(16 * width)] = len(rows)
                rows.append(coeff)
                starts.append(left)
                widths.append(width)
            elif width > 1 / 16:
                for j in range(4):
                    fit(left + j * width / 4, width / 4)

        # Spend the fixed budget near the data first. All other nodes use raw terms.
        centre = np.median(centres)
        for j in np.argsort(np.abs(self.first + np.arange(tiles) + 0.5 - centre)):
            fit(self.first + j, 1)
        self.coeff = np.asarray(rows).reshape(-1, _ORDER, np.prod(self.shape))
        self.starts, self.widths = np.array(starts), np.array(widths)

    def compact(self, t):
        return self.raw(t)[..., self.first_state].reshape(len(t), -1)

    def functions(self, weights):
        compact_weights = np.zeros(self.shape)
        for k, fold in enumerate(self.state_fold):
            compact_weights[:, fold] += weights[:, k]
        w = compact_weights.ravel()
        weighted_coeff = (self.coeff @ w)[..., None]

        def average(t):
            t = np.asarray(t)
            nodes = t.ravel()
            value = _evaluate(
                nodes,
                self.first,
                weighted_coeff,
                self.tile_rows,
                self.starts,
                self.widths,
            )[:, 0]
            missing = np.isnan(value)
            if np.any(missing):
                value[missing] = self.compact(nodes[missing]) @ w
            return value.reshape(t.shape)

        def moments(t):
            nodes = np.asarray(t).ravel()
            value = _evaluate(
                nodes, self.first, self.coeff, self.tile_rows, self.starts, self.widths
            )
            missing = np.isnan(value[:, 0])
            if np.any(missing):
                value[missing] = self.compact(nodes[missing])
            return value.reshape(len(t), *self.shape)[..., self.state_fold]

        return average, moments
