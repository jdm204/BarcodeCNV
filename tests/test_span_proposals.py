"""Genome-wide split proposals. Only the full tree can accept them."""

from itertools import combinations

import numpy as np

from barcodecnv.core.numerics.tree_scoring import (
    ranked_span_splits,
    tree_partition_prior,
)


def test_only_adjacent_evidence_on_same_chromosome_pools():
    grid = np.zeros((4, 2, 1, 2))
    grid[:, :, 0, 1] = [[1, 1], [1, 1], [-3, -3], [-3, -3]]

    def sides(chrom):
        return list(
            ranked_span_splits(
                grid, chrom, np.zeros((1, 2)), np.log([0.5, 0.5]), 0.2, 1.0
            )
        )

    assert not sides(("a", "b"))
    np.testing.assert_array_equal(sides(("a", "a")), [[True, True, False, False]])


def test_ranked_spans_match_exhaustive_state_and_subset_search():
    rng = np.random.default_rng(33)
    b, r, q, s = 6, 5, 3, 4
    grid = rng.normal(size=(b, r, q, s)) * 3
    original = grid.copy()
    prior = np.log(rng.dirichlet(np.ones(s)))
    weights = np.log(rng.dirichlet(np.ones(q), r)).T
    chrom = "aabbb"
    parent = [
        max(
            (grid[:, i, j, k].sum() + prior[k] + weights[j, i], j, k)
            for j in range(q)
            for k in range(s)
        )[1:]
        for i in range(r)
    ]
    conc = 0.2
    strength = 0.8
    expected = {}
    base = tree_partition_prior(np.zeros(b, dtype=int), conc, strength)
    for start in range(r):
        for end in range(start, r):
            if chrom[start] != chrom[end]:
                break
            best = 0
            key = None
            for n in range(1, b):
                for group in combinations(range(b), n):
                    mask = np.isin(np.arange(b), group)
                    cost = tree_partition_prior(mask.astype(int), conc, strength) - base
                    for k in range(s):
                        gain = cost
                        for i in range(start, end + 1):
                            j, p = parent[i]
                            gain += (grid[mask, i, j, k] - grid[mask, i, j, p]).sum()
                        if gain > best:
                            best, key = gain, group
            if key:
                expected[key] = max(best, expected.get(key, 0))
    actual = [
        tuple(np.flatnonzero(side))
        for side in ranked_span_splits(grid, chrom, weights, prior, conc, strength)
    ]
    assert actual == sorted(expected, key=expected.get, reverse=True)
    np.testing.assert_array_equal(original, grid)
