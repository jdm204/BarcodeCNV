"""Shared reference-offset integration for F81 tree comparisons.

A pilot stores one RNA curve per distinct dosage and adds allele evidence
only on expansion. Every structural comparison uses a single change of
variables covering the full bounded reference domain for both trees.
"""

import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.special import logsumexp

from .clone_tree_kernels import numba_threads
from .quadrature_rules import _truncated_gaussian_log_z
from .segment_evidence_kernels import packed_rna, slice_rna_spline
from .segment_grid import SegmentGrid
from .tree_scoring import postorder_arrays

MAX_PILOT_SPACING = 0.01
SEARCH_NODES = 31
COMPARISON_NODES = 51


@dataclass(frozen=True)
class OffsetRule:
    nodes: np.ndarray
    log_weights: np.ndarray
    left: np.ndarray
    coefficients: np.ndarray

    def project(self, pooled):
        """Interpolate clone sums directly, without expanding barcodes."""
        r, q, k, s = pooled.shape
        return _project(
            pooled.reshape(r, q, k * s), self.left, self.coefficients
        ).reshape(r, -1, k, s)


def pilot_grid(bound):
    """Keep zero and both endpoints, with enough resolution for cubic interpolation."""
    intervals = max(50, math.ceil(bound / MAX_PILOT_SPACING))
    return np.linspace(-bound, bound, 2 * intervals + 1)


def adaptive_rule(x, profile, count, sd):
    """Transform Legendre nodes through a smoothed pilot CDF.

    Deposit tempered pilot mass on a half-step mesh. This resolves the
    inverse CDF even for a single occupied knot without evaluating more
    RNA likelihoods. Reserve one fifth of the mass for the full domain.
    """
    mesh = np.linspace(x[0], x[-1], 2 * len(x) - 1)
    mass = np.zeros((len(mesh), profile.shape[1]))
    mass[::2] = np.exp(0.2 * profile)
    density = gaussian_filter1d(mass, 2.5, axis=0)
    density = density / density.mean(axis=0) + 0.25
    cdf = cumulative_trapezoid(density, mesh, axis=0, initial=0)
    cdf /= cdf[-1:]
    t, w = np.polynomial.legendre.leggauss(count)
    # Reduce the endpoint clustering of the standard Legendre nodes.
    a = 0.96
    y = 0.5 + 0.5 * np.arcsin(a * t) / np.arcsin(a)
    dy = 0.5 * a / (np.arcsin(a) * np.sqrt(1 - (a * t) ** 2))
    inverse = [CubicSpline(c, mesh) for c in cdf.T]
    nodes = np.stack([f(y) for f in inverse], axis=1)
    jac = np.stack([f(y, 1) for f in inverse], axis=1)
    if not (
        np.all(jac > 0)
        and np.all(np.diff(nodes, axis=0) > 0)
        and np.all(np.abs(nodes) <= x[-1])
    ):
        raise ValueError("Non-monotone reference quadrature map")
    lw = np.log(jac * (w * dy)[:, None]) - 0.5 * (nodes / sd) ** 2
    # Likelihood-adapted nodes need not resolve the prior in isolation.
    # Use its exact integral so absolute scores agree across different grids.
    lw -= _truncated_gaussian_log_z(sd, x[-1])
    # Cubic Lagrange basis on the nearest four consecutive pilot knots.
    u = (nodes.T - x[0]) / ((x[-1] - x[0]) / (len(x) - 1))
    i = np.clip(np.floor(u).astype(np.int64) - 1, 0, len(x) - 4)
    d = u - i
    coeff = np.stack(
        [
            -(d - 1) * (d - 2) * (d - 3) / 6,
            d * (d - 2) * (d - 3) / 2,
            -d * (d - 1) * (d - 3) / 2,
            d * (d - 1) * (d - 2) / 6,
        ],
        axis=-1,
    )
    return OffsetRule(nodes, lw, i, coeff)


@njit(cache=True, parallel=True)
def _project(values, left, coeff):
    regions, nodes = left.shape
    out = np.empty((regions, nodes, values.shape[2]))
    for r in prange(regions):
        for q in range(nodes):
            i = left[r, q]
            for j in range(values.shape[2]):
                value = 0.0
                for t in range(4):
                    value += coeff[r, q, t] * values[r, i + t, j]
                out[r, q, j] = value
    return out


@njit(cache=True, parallel=True)
def _expand(values, lookup, alleles, members, left, coeff):
    regions, nodes = left.shape
    states = alleles.shape[-1]
    out = np.empty((len(members), regions, nodes, states))
    for j in prange(len(members)):
        b = members[j]
        for r in range(regions):
            for q in range(nodes):
                i = left[r, q]
                for s in range(states):
                    value = 0.0
                    for t in range(4):
                        value += coeff[r, q, t] * values[b, r, lookup[r, i + t, s]]
                    out[j, r, q, s] = value + alleles[b, r, s]
    return out


@njit(cache=True, parallel=True)
def _tree_profile(pool, parents, children, root, n_nodes, prior):
    """Pilot pruning at a fixed reset probability, solely for node placement."""
    regions, nodes, k, states = pool.shape
    out = np.empty((nodes, regions))
    for r in prange(regions):
        y = np.empty((n_nodes, states))
        for q in range(nodes):
            y[:k] = pool[r, q]
            y[k:] = 0.0
            for e in range(len(parents) + 1):
                child = root if e == len(parents) else children[e]
                top = np.max(y[child])
                total = 0.0
                for s in range(states):
                    total += prior[s] * math.exp(y[child, s] - top)
                marginal = top + math.log(total)
                if e == len(parents):
                    out[q, r] = marginal
                else:
                    for s in range(states):
                        y[parents[e], s] += np.logaddexp(
                            math.log(0.98) + y[child, s], math.log(0.02) + marginal
                        )
    return out


@njit(cache=True)
def _sum_members(values, members):
    """Avoid a full copy of the compact pilot for a single-clone start."""
    total = np.zeros(values.shape[1:])
    for b in members:
        for r in range(values.shape[1]):
            for i in range(values.shape[2]):
                total[r, i] += values[b, r, i]
    return total


def _packed_pilot(grid, x):
    """Allow different fold catalogues by region, including haploid Y."""
    b, r, s = grid.alleles.shape
    hap = np.zeros(r, dtype=bool)
    if grid.haploid is not None and grid.haploid_mask is not None:
        hap = grid.haploid_mask
    blocks = [
        (np.flatnonzero(mask), dosage)
        for mask, dosage in ((~hap, grid.dosage), (hap, grid.haploid))
        if mask.any()
    ]
    width = max(
        len(x) * len(d.log_folds) - (len(x) - 1) * np.count_nonzero(d.zero_cn)
        for _, d in blocks
    )
    values = np.zeros((b, r, width))
    lookup = np.empty((r, len(x), s), dtype=np.int64)
    for regions, d in blocks:
        for start in range(0, len(regions), 32):
            ix = regions[start : start + 32]
            pack, index = packed_rna(
                slice_rna_spline(grid.spline, ix),
                x,
                d.log_folds,
                math.log(grid.ploidy_ratio),
                grid.drift,
                grid.drift_weights(ix),
                grid.xi[0],
                grid.xi[-1],
                d.zero_cn,
                grid.threads,
            )
            values[:, ix, : pack.shape[-1]] = pack
            lookup[ix] = index[:, d.inverse]
    return values, lookup


@dataclass(frozen=True)
class TreePilot:
    values: np.ndarray
    lookup: np.ndarray
    alleles: np.ndarray
    shift: np.ndarray
    prior: np.ndarray
    x: np.ndarray
    sd: float
    envelope: np.ndarray
    minimum_nodes: int

    @classmethod
    def build(cls, grid: SegmentGrid, prior):
        x = pilot_grid(grid.ref_bound)
        values, lookup = _packed_pilot(grid, x)
        shift = np.empty(grid.alleles.shape[:2])
        envelope = np.empty((len(x), len(lookup)))
        lp = np.log(prior)
        for r, ix in enumerate(lookup):
            raw = values[:, r][:, ix] + grid.alleles[:, r, None, :]
            shift[:, r] = raw.max(axis=(1, 2))
            raw -= shift[:, r, None, None]
            profiles = np.stack(
                [
                    logsumexp(raw.sum(0) + lp, axis=-1),
                    logsumexp(raw + lp, axis=-1).sum(0),
                    logsumexp(raw, axis=-1).sum(0),
                ]
            )
            profiles -= 0.5 * (x / grid.ref_sd) ** 2
            envelope[:, r] = (profiles - profiles.max(1, keepdims=True)).max(0)
        return cls(
            values,
            lookup,
            grid.alleles - shift[:, :, None],
            shift,
            prior,
            x,
            grid.ref_sd,
            envelope,
            grid.ref_nodes,
        )

    def rule(self, profile, *, final=False):
        count = COMPARISON_NODES if final else SEARCH_NODES
        return adaptive_rule(self.x, profile, max(count, self.minimum_nodes), self.sd)

    def expand(self, rule, members=None):
        if members is None:
            members = np.arange(len(self.values))
        return _expand(
            self.values,
            self.lookup,
            self.alleles,
            members,
            rule.left,
            rule.coefficients,
        )

    def summed(self, members):
        values = _sum_members(self.values, members)
        return (
            np.take_along_axis(values[:, None, :], self.lookup, axis=2)
            + self.alleles[members].sum(0)[:, None, :]
        )

    def pool(self, z):
        return np.stack(
            [self.summed(np.flatnonzero(z == j)) for j in range(int(z.max()) + 1)],
            axis=2,
        )

    def profile(self, pool, edges, n_nodes):
        if not edges:
            return self.envelope
        y = _tree_profile(pool, *postorder_arrays(edges, n_nodes), n_nodes, self.prior)
        y -= 0.5 * (self.x[:, None] / self.sd) ** 2
        return np.maximum(self.envelope, y - y.max(0))

    def final_grid(self, z, edges, n_nodes, threads):
        with numba_threads(threads):
            rule = self.rule(self.profile(self.pool(z), edges, n_nodes), final=True)
            raw = self.expand(rule).transpose(2, 0, 1, 3)
        normalized, shift = SegmentGrid.normalize(raw)
        return normalized, self.shift + shift, rule
