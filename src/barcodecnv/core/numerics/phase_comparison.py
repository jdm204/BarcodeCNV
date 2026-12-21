"""Paired split versus merge marginals, conditional on the ordinary VB rates."""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import logsumexp as lse

from .clone_tree_kernels import f81_vb_fit_rates
from .logmath import lae
from .phase_guides import alleles
from .regulatory_screen import _offset_sum, log_partition
from .shared_phase import PhaseTree, _draw, _exact_paths, _Guides, _initialize, _replace
from .tree_scoring import (
    VB_MAX_ITERATIONS,
    VB_TOLERANCE,
    postorder_arrays,
    tree_partition_prior,
)


@dataclass(frozen=True)
class ComparisonFit:
    grid: np.ndarray
    weights: np.ndarray
    membership: np.ndarray
    log_prior: np.ndarray
    parents: np.ndarray
    children: np.ndarray
    root: int
    reset: np.ndarray
    stay: np.ndarray
    score: float

    @classmethod
    def fit(cls, grid, weights, membership, edges, prior, options):
        pa, ch, root = postorder_arrays(edges, len(edges) + 1)
        lp = np.log(prior)
        score, reset, stay = f81_vb_fit_rates(
            grid,
            weights,
            lp,
            pa,
            ch,
            len(pa),
            len(pa) + 1,
            root,
            options.edge_prior_alpha,
            options.edge_prior_beta,
            VB_MAX_ITERATIONS,
            VB_TOLERANCE,
        )
        score += tree_partition_prior(
            membership, options.concentration, options.size_prior_weight
        )
        return cls(grid, weights, membership, lp, pa, ch, root, reset, stay, score)

    def oriented(self, groups):
        rates = np.exp(self.reset - np.logaddexp(self.reset, self.stay))
        return PhaseTree.build(
            np.exp(self.log_prior),
            groups,
            np.column_stack((self.parents, self.children)),
            rates,
            self.root,
        )

    def segment(self, r, model, record, independent):
        """Factor out the additive term and the state-independent VB normalisation."""
        grid = self.grid[r]
        af = np.zeros(grid.shape[1:])
        np.add.at(af, self.membership, independent)
        normal = np.logaddexp(self.reset, self.stay)
        base = log_partition(
            grid,
            self.weights[r],
            self.log_prior,
            self.parents,
            self.children,
            self.root,
            self.reset - normal,
            self.stay - normal,
            np.zeros_like(af),
        )
        rna = (grid.transpose(1, 0, 2) - af[:, None, :])[:, :, model.mapping]
        inputs = (
            record.pooled(self.membership, len(af)),
            record.transitions,
            record.starts,
            record.ends,
            record.epsilon,
            record.outliers,
        )
        return Segment(model, rna, self.weights[r], af, inputs, base)


@njit(cache=True, nogil=True)
def _integral(grid, weights, prior, edges, rates, root, values, path_weights):
    """Upward messages only. No state, placement or edge tables during selection."""
    scratch = np.empty(len(weights))
    total = -np.inf
    for j in range(len(values)):
        score = _offset_sum(
            grid,
            weights,
            prior,
            edges[:, 0],
            edges[:, 1],
            root,
            rates,
            1 - rates,
            values[j],
            scratch,
            True,
        )
        total = lae(total, path_weights[j] + score)
    return total


@dataclass(frozen=True)
class Segment:
    model: PhaseTree
    rna: np.ndarray
    weights: np.ndarray
    independent: np.ndarray
    inputs: tuple
    base: float

    def integrate(self, values, log_weights):
        return _integral(
            self.rna.transpose(1, 0, 2),
            self.weights,
            np.exp(self.model.log_prior),
            self.model.edges,
            self.model.rates,
            self.model.root,
            values,
            log_weights,
        )

    def guides(self, rng):
        return _initialize(
            self.model, self.rna, self.weights, self.independent, self.inputs, rng
        )

    def corrected(self, values, weights, guides, likelihood):
        total = self.integrate(values, weights)
        mult = np.log(1.0 + (self.model.flip[guides.states] != guides.states).any(1))
        sampled = (
            lse(guides.rna, axis=1)
            + mult
            + lse(likelihood + weights[:, None, None], axis=(0, 2))
            - np.log(2)
        )
        return _replace(total, lse(sampled), lse(guides.scores + mult)) - self.base


def paired_correction(split, merged, record, join, seed, draws=128):
    """Return the split-minus-merge change relative to the additive score.

    Both proposals live on the finer partition. Draw once, then re-pool the
    same phase trajectories and apply each tree's own exact guide correction.
    """
    if not len(record.starts):
        return 0.0
    if len(record.transitions) <= 4:
        paths, wt = _exact_paths(record)

        def exact(side):
            pooled = side.inputs[0]
            vals = np.stack(
                [alleles(paths, np.arange(len(record.transitions)), e) for e in pooled],
                axis=1,
            )
            return side.integrate(vals, wt) - side.base

        return exact(split) - exact(merged)
    rng = np.random.default_rng(seed)
    left = split.guides(rng)
    right = merged.guides(rng)
    y = np.vstack((left.states, right.states[:, join]))
    norm = np.concatenate([left.normalizers, right.normalizers])
    mix = np.concatenate([g.scores - lse(g.scores) for g in (left, right)])
    joint = _Guides(y, norm, (mix - norm)[:, None], np.empty((len(y), 0)))
    v, paths, wt, ll = _draw(joint, split.model, split.inputs, draws, rng)
    _, first, rev = np.unique(paths, axis=0, return_index=True, return_inverse=True)
    weights = np.full(len(first), -np.inf)
    np.logaddexp.at(weights, rev.ravel(), wt)
    v = v[first]
    other = np.zeros((len(v), len(merged.rna), v.shape[-1]))
    for i, j in enumerate(join):
        other[:, j] += v[:, i]
    likelihood = np.stack(np.split(ll[first], 2, axis=1), axis=-1)
    n = len(left.states)
    return split.corrected(v, weights, left, likelihood[:, :n]) - merged.corrected(
        other, weights, right, likelihood[:, n:]
    )
