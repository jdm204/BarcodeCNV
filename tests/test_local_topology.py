"""Regression checks for shared-phase topology and contraction comparisons."""

from itertools import product

import numpy as np
import pytest
from scipy.special import logsumexp

from barcodecnv.core.numerics.phase_comparison import ContractionBatch
from barcodecnv.core.numerics.shared_phase import PhaseTree
from barcodecnv.grouping.clone_tree import TreeCandidate, normalize_tree
from barcodecnv.grouping.local_topology import _splits, local_topologies
from barcodecnv.grouping.regulatory import _choose


def test_branch_can_cross_a_hidden_fork_without_moving_barcodes():
    z = np.array([0, 1, 1, 2, 3, 0])
    edges = [(0, 1), (0, 4), (4, 2), (4, 3)]
    expected = _splits([(0, 1), (0, 3), (1, 2)], 4)
    results = []
    for root in range(5):
        t = TreeCandidate(z, *normalize_tree(edges, 4, root=root))
        variants = list(local_topologies(t))
        assert variants[0] is t
        assert all(v.z is z for v in variants)
        ids = {_splits(normalize_tree(v.edges, 4)[0], 4) for v in variants}
        assert len(ids) == len(variants)
        assert expected in ids
        results.append(ids)
    assert all(ids == results[0] for ids in results)


def test_slide_can_add_a_hidden_node_and_leaves_two_clones_alone():
    t = TreeCandidate(np.arange(3), [(0, 1), (0, 2)], 3)
    assert sorted(v.n_nodes for v in local_topologies(t)) == [3, 3, 3, 4]
    pair = TreeCandidate(np.arange(2), [(0, 1)], 2)
    assert list(local_topologies(pair)) == [pair]


@pytest.mark.parametrize("extra", [0, 2])
def test_compare_best_topology_on_both_sides(extra):
    trees = [TreeCandidate(np.arange(3), [], 3) for _ in range(4)]
    history = []
    winner = _choose(
        trees,
        [None, None, (0, 2), (0, 2)],
        np.array([0.0, -0.3, -3.0, -4.0]),
        np.array([0.0, 6.0, 7.0, 9.0 + extra]),
        history,
    )
    assert winner is trees[3 if extra else 1]
    (row,) = history
    assert row["groups"] == [1, 3]
    assert row["accepted"] == bool(extra)
    assert row["original"] == pytest.approx(3.7)
    assert row["paired"] == pytest.approx(0.7 - extra)


def test_mixed_batch_with_larger_hidden_tree_matches_enumeration():
    def model(edges):
        return PhaseTree.build(
            np.array([0.25, 0.75]), [[0], [1]], edges, [0.2] * len(edges), 0
        )

    models = [
        model([(0, 1), (0, 2)]),
        model([(3, 1), (3, 2), (0, 3)]),
        model([(0, 1)]),
    ]
    batch = ContractionBatch.build(models, [None, (0, 2)], 3)
    states = np.array(list(product(range(2), repeat=3)))
    expected = np.full((3, len(states)), -np.inf)
    for i, m in enumerate(models):
        for s in product(range(2), repeat=1 + len(m.edges)):
            score = m.log_prior[s[0]]
            for (a, b), rate in zip(m.edges, m.rates):
                score += np.log(
                    (1 - rate) * (s[a] == s[b]) + rate * np.exp(m.log_prior[s[b]])
                )
            observed = (s[0], s[1], s[0]) if i == 2 else s[:3]
            j = np.ravel_multi_index(observed, (2, 2, 2))
            expected[i, j] = np.logaddexp(expected[i, j], score)
    np.testing.assert_allclose(batch.guide_priors(states), expected, atol=1e-12)
    x = np.random.default_rng(42).normal(size=(3, 1, 2))
    ll = x[np.arange(3), 0, states].sum(axis=1)
    actual = batch.integrate(x, np.zeros(1), np.zeros((1, 3, 2)), np.zeros(1))
    np.testing.assert_allclose(actual, logsumexp(expected + ll, axis=1), atol=1e-12)


def test_daughter_forks_preserve_existing_hidden_nodes_and_membership():
    from barcodecnv.grouping.local_topology import daughter_forks

    # Parent 1 has both an observed neighbour and a hidden neighbour.
    z = np.arange(5)
    edges = [(0, 1), (1, 5), (5, 2), (5, 3), (1, 4)]
    expected = {
        _splits(
            normalize_tree([(0, 6), (6, 1), (6, 4), (1, 5), (5, 2), (5, 3)], 5)[0], 5
        ),
        _splits(
            normalize_tree([(0, 1), (1, 6), (6, 4), (6, 5), (5, 2), (5, 3)], 5)[0], 5
        ),
    }
    for root in range(6):
        tree = TreeCandidate(z, *normalize_tree(edges, 5, root=root))
        forks = list(daughter_forks(tree, 1))
        assert len(forks) == 2
        assert all(t.z is z and t.n_nodes == 7 for t in forks)
        assert {_splits(t.edges, 5) for t in forks} == expected
