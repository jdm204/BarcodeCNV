"""Regression checks for unresolved assignments and held-out regional evidence."""

import itertools

import numpy as np
from partition import partition
from scan import scan


def test_complete_and_partial_constraints():
    # The first two barcodes agree everywhere; the last has no evidence.
    sides = [[-1, -1, 1, 0, 0], [-1, -1, 0, 1, 0], [0, 0, -1, 1, 0]]
    fit = partition(sides, 5)
    assert fit["minimum"] == 3 and fit["edges"] == 5
    assert fit["possible"][0] == fit["possible"][1]
    assert len(fit["possible"][-1]) == 3
    assert partition([], 3)["possible"] == [[], [], []]


def test_minimum_can_exceed_clique_size():
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
    sides = np.zeros((len(edges), 5), int)
    for row, (a, b) in zip(sides, edges):
        row[a], row[b] = -1, 1
    fit = partition(sides, 5)
    assert fit["minimum"] == 3 and len(fit["anchors"]) == 2
    # Compare the reported ambiguity against all admissible anchored colorings.
    colors = [
        z
        for z in itertools.product(range(1, 4), repeat=5)
        if all(z[a] != z[b] for a, b in edges)
        and all(z[v] == i + 1 for i, v in enumerate(fit["anchors"]))
    ]
    assert [sorted({z[i] for z in colors}) for i in range(5)] == fit["possible"]


def test_planted_singleton_and_collective_against_clonal_segments():
    rng = np.random.default_rng(1358)
    labels = np.repeat(np.arange(8), 24)
    fold = np.tile([0, 1], len(labels) // 2)
    w = np.ones((12, 2, len(labels)))
    x = rng.normal(0, 0.15, w.shape)
    x[0, :, labels == 0] += 3
    x[1, :, (labels == 1) | (labels == 2)] += 3
    x[2, 0, labels == 3] += 8  # lineage-specific artifact confined to one gene panel
    x[3] += 6  # clonal gain
    scores, sides = scan(x, w, labels, fold, 8)
    high = scores > 5
    assert set(np.flatnonzero(high) % 12) == {0, 1}
    fit = partition(sides[high], 8)
    predicted = [v[0] for v in fit["possible"] if len(v) == 1]
    assert len(predicted) == 8 and fit["minimum"] == 3
    assert predicted[1] == predicted[2] and len(set(predicted[3:])) == 1


def test_no_heldout_or_zero_evidence_cannot_place_barcode():
    labels = np.repeat(np.arange(4), 10)
    fold = np.tile([0, 1], 20)
    fold[labels == 3] = 0
    w = np.ones((1, 2, len(labels)))
    x = np.where(labels == 0, 5.0, -1.0) * w
    w[:, :, labels == 2] = 0
    x[:, :, labels == 2] = 0
    score, side = scan(x, w, labels, fold, 4)
    assert score.max() > 0 and np.all(side[:, 2:] == 0)
