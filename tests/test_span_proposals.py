"""Genome-wide split proposals. Only the full tree can accept them."""

from itertools import combinations

import numpy as np
import pytest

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


def test_fixed_grid_span_can_escape_a_single_clone_optimum():
    from barcodecnv import SubclonalMixtureOptions
    from barcodecnv.grouping.clone_tree import fit_f81_clone_tree

    # No individual segment seeds an accepted split. Pooling across the six does.
    rng = np.random.default_rng(22)
    grid = np.zeros((1, 10, 6, 2))
    shift = np.where(np.arange(10) < 4, 1.5, -2.0)
    grid[0, :, :, 1] = rng.normal(0, 2, (10, 6)) + shift[:, None]
    args = grid, np.zeros(1), np.array([0.8, 0.2]), SubclonalMixtureOptions(threads=1)
    separate = fit_f81_clone_tree(*args, chromosomes=tuple("abcdef"))
    together = fit_f81_clone_tree(*args, chromosomes=("a",) * 6)
    assert len(np.unique(separate.membership)) == 1
    assert len(np.unique(together.membership)) == 2
    assert together.score > separate.score + 0.5


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"reference_bias_sd": 0.0},
        {"reference_nodes": 1},
        {"reference_bias_bound": None},
    ],
)
def test_reference_quadrature_keeps_terminal_span_search(monkeypatch, settings):
    from dataclasses import replace
    from unittest.mock import Mock

    from _helpers import _synthetic_subclonal_dual_calls

    from barcodecnv import SubclonalMixtureOptions, group_clones
    from barcodecnv.grouping import clone_tree

    calls = _synthetic_subclonal_dual_calls()
    options = SubclonalMixtureOptions(threads=1, restarts=1, clonal_anchor=False)
    options = replace(options, nuisance=replace(options.nuisance, **settings))
    spans = Mock(wraps=clone_tree.span_proposals)
    monkeypatch.setattr(clone_tree, "span_proposals", spans)
    group_clones(calls, options=options)
    spans.assert_called_once()
    assert len(spans.call_args.args[1]) == len(calls.segments)
