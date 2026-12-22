"""Shared reference-offset integration for F81 tree comparisons.

A pilot stores one RNA curve per distinct dosage and adds allele evidence
only on expansion. Every structural comparison uses a single change of
variables covering the full bounded reference domain for both trees.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit, prange
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import gaussian_filter1d
from scipy.special import logsumexp

from .clone_tree_kernels import _scale_observations, numba_threads
from .logmath import lse_add
from .quadrature_rules import _truncated_gaussian_log_z
from .segment_evidence_kernels import packed_rna, slice_rna_spline
from .segment_grid import SegmentGrid
from .tree_scoring import postorder_arrays

MAX_PILOT_SPACING = 0.01
SEARCH_NODES = 31
COMPARISON_NODES = 51
_PILOT_RESET = 0.02


@dataclass(frozen=True)
class MergedPool:
    """Read two clone columns as their sum, omitting the second column.

    Both pilot pruning and interpolation can use the incumbent's array
    directly. Only the much smaller projected grid needs materialising.
    """

    parent: np.ndarray
    first: int
    second: int

    def __post_init__(self):
        if not 0 <= self.first < self.second < self.parent.shape[2]:
            raise ValueError("Expected two ordered clone indices in the parent pool")


def _pool_args(pool):
    if isinstance(pool, MergedPool):
        return pool.parent, (pool.first, pool.second)
    return pool, None


@dataclass(frozen=True)
class OffsetRule:
    nodes: np.ndarray
    log_weights: np.ndarray
    left: np.ndarray
    coefficients: np.ndarray

    def project(self, pooled):
        """Interpolate clone sums directly, without expanding barcodes."""
        pooled, merge = _pool_args(pooled)
        return _project(pooled, self.left, self.coefficients, merge)


def pilot_grid(bound):
    """Keep zero and both endpoints, with enough resolution for cubic interpolation."""
    intervals = max(50, math.ceil(bound / MAX_PILOT_SPACING))
    return np.linspace(-bound, bound, 2 * intervals + 1)


@lru_cache(maxsize=16)
def _legendre_rule(count):
    t, w = np.polynomial.legendre.leggauss(count)
    # Reduce the endpoint clustering of the standard Legendre nodes.
    a = 0.96
    y = 0.5 + 0.5 * np.arcsin(a * t) / np.arcsin(a)
    dy = 0.5 * a / (np.arcsin(a) * np.sqrt(1 - (a * t) ** 2))
    return y, w * dy


@njit(cache=True)
def _not_a_knot_curvatures(h, slope):
    """Second derivatives for a cubic spline with at least four knots.

    At each end the adjacent intervals share a third derivative. Eliminate
    the endpoint curvatures using this condition, leaving a strictly
    diagonally dominant tridiagonal system for the interior knots.
    """
    n = len(h) + 1
    curvature = np.empty(n)
    upper = np.empty(n)
    for i in range(1, n - 1):
        a, b = h[i - 1], h[i]
        below, diag, above = a, 2 * (a + b), b
        rhs = 6 * (slope[i] - slope[i - 1])
        if i == 1:
            diag, above = a + 2 * b, b - a
            rhs *= b / (a + b)
        elif i == n - 2:
            below, diag = a - b, 2 * a + b
            rhs *= a / (a + b)

        if i > 1:
            diag -= below * upper[i - 1]
            rhs -= below * curvature[i - 1]
        curvature[i] = rhs / diag
        upper[i] = above / diag
    for i in range(n - 3, 0, -1):
        curvature[i] -= upper[i] * curvature[i + 1]
    curvature[0] = curvature[1] + h[0] / h[1] * (curvature[1] - curvature[2])
    curvature[-1] = curvature[-2] + h[-1] / h[-2] * (curvature[-2] - curvature[-3])
    return curvature


@njit(cache=True, parallel=True)
def _invert_cdfs(cdf, mesh, targets):
    """Batch inverse CubicSpline values and derivatives at ordered targets."""
    n, regions = cdf.shape
    nodes = np.empty((len(targets), regions))
    jac = np.empty_like(nodes)
    for r in prange(regions):
        _invert_column(cdf[:, r], mesh, targets, nodes[:, r], jac[:, r])
    return nodes, jac


@njit(cache=True, nogil=True)
def _invert_column(x, mesh, targets, nodes, jac):
    n = len(mesh)
    dy = np.diff(mesh)
    h = x[1:] - x[:-1]
    slope = dy / h
    curvature = _not_a_knot_curvatures(h, slope)

    # Targets are ordered. Only form coefficients on visited intervals.
    i = 0
    for j, y in enumerate(targets):
        while i < n - 2 and x[i + 1] <= y:
            i += 1
        u = y - x[i]
        c = slope[i] - h[i] * (2 * curvature[i] + curvature[i + 1]) / 6
        b = curvature[i] / 2
        a = (curvature[i + 1] - curvature[i]) / (6 * h[i])
        nodes[j] = mesh[i] + u * (c + u * (b + u * a))
        jac[j] = c + u * (2 * b + 3 * u * a)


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
    y, weights = _legendre_rule(count)
    if cdf.shape[1] == 1:
        nodes = np.empty((len(y), 1))
        jac = np.empty_like(nodes)
        _invert_column(cdf[:, 0], mesh, y, nodes[:, 0], jac[:, 0])
    else:
        nodes, jac = _invert_cdfs(cdf, mesh, y)
    if not (
        np.all(jac > 0)
        and np.all(np.diff(nodes, axis=0) > 0)
        and np.all(np.abs(nodes) <= x[-1])
    ):
        raise ValueError("Non-monotone reference quadrature map")
    lw = np.log(jac * weights[:, None]) - 0.5 * (nodes / sd) ** 2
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


@njit(cache=True, inline="always")
def _pooled_value(pool, r, q, j, s, merge):
    """Read the reduced clone axis, summing before interpolation as in a dense merge."""
    if merge is not None:
        first, second = merge
        if j == first:
            return pool[r, q, first, s] + pool[r, q, second, s]
        if j >= second:
            return pool[r, q, j + 1, s]
    return pool[r, q, j, s]


@njit(cache=True, parallel=True)
def _project(values, left, coeff, merge):
    regions, nodes = left.shape
    states = values.shape[3]
    k = values.shape[2] - (merge is not None)
    out = np.empty((regions, nodes, k, states))
    for r in prange(regions):
        for q in range(nodes):
            i = left[r, q]
            for j in range(k):
                for s in range(states):
                    value = 0.0
                    for t in range(4):
                        value += coeff[r, q, t] * _pooled_value(
                            values, r, i + t, j, s, merge
                        )
                    out[r, q, j, s] = value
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


@njit(cache=True, inline="always")
def _load_observations(y, pool, r, q, k, merge):
    for j in range(k):
        for s in range(y.shape[1]):
            y[j, s] = _pooled_value(pool, r, q, j, s, merge)


@njit(cache=True)
def _log_prune(y, parents, children, root, log_prior):
    """Log-space pilot pruning for slices with conflicting observations."""
    for e in range(len(parents)):
        child, parent = children[e], parents[e]
        reset = math.log(_PILOT_RESET) + lse_add(y[child], log_prior)
        for s in range(len(log_prior)):
            keep = math.log(1 - _PILOT_RESET) + y[child, s]
            y[parent, s] += np.logaddexp(keep, reset)
    return lse_add(y[root], log_prior)


@njit(cache=True, parallel=True)
def _tree_profile(pool, parents, children, root, n_nodes, prior, merge):
    """Pilot pruning at a fixed reset probability, solely for node placement."""
    regions, nodes, k, states = pool.shape
    k -= merge is not None
    out = np.empty((nodes, regions))
    log_prior = np.log(prior)
    for r in prange(regions):
        y = np.empty((n_nodes, states))
        for q in range(nodes):
            _load_observations(y, pool, r, q, k, merge)
            scale = _scale_observations(y, k)
            y[k:] = 1.0
            for e in range(len(parents)):
                child, parent = children[e], parents[e]
                marginal = 0.0
                for s in range(states):
                    marginal += prior[s] * y[child, s]
                reset = _PILOT_RESET * marginal
                for s in range(states):
                    y[parent, s] *= (1 - _PILOT_RESET) * y[child, s] + reset
            total = 0.0
            for s in range(states):
                total += prior[s] * y[root, s]

            # All factors are at most one. Replay tiny products well before
            # underflow can affect the relative accuracy of the root sum.
            if total > 1e-100 and math.isfinite(scale):
                out[q, r] = scale + math.log(total)
            else:
                _load_observations(y, pool, r, q, k, merge)
                y[k:] = 0.0
                out[q, r] = _log_prune(y, parents, children, root, log_prior)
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
        pool, merge = _pool_args(pool)
        y = _tree_profile(
            pool, *postorder_arrays(edges, n_nodes), n_nodes, self.prior, merge
        )
        y -= 0.5 * (self.x[:, None] / self.sd) ** 2
        return np.maximum(self.envelope, y - y.max(0))

    def final_grid(self, z, edges, n_nodes, threads):
        with numba_threads(threads):
            rule = self.rule(self.profile(self.pool(z), edges, n_nodes), final=True)
            raw = self.expand(rule).transpose(2, 0, 1, 3)
        normalized, shift = SegmentGrid.normalize(raw)
        return normalized, self.shift + shift, rule
