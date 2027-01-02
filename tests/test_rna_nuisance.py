"""Numerical and interval alignment tests for conditional RNA diagnostics."""

from types import SimpleNamespace

import numpy as np

from barcodecnv.core.numerics.rna_nuisance import (
    condition_dosage,
    segment_shifts,
)
from barcodecnv.grouping.nuisance import _pieces


def test_nuisance_means_match_joint_enumeration():
    """One shared offset, two barcode-specific drifts and two uncertain states."""
    from itertools import product

    from barcodecnv.core.numerics.segment_evidence_kernels import build_rna_spline
    from barcodecnv.core.numerics.segment_grid import Dosage, SegmentGrid

    xi = np.linspace(-2, 2, 21)
    signal = np.array([0.2, 0.7])
    ll = -10 * (xi - signal[:, None, None]) ** 2
    offsets = np.array([-0.2, 0.2])
    drift = np.array([-0.1, 0.1])
    folds = np.array([1.0, 1.5])
    prior = np.array([0.8, 0.2])
    weights = np.array([0.3, 0.7])
    grid = SegmentGrid(
        alleles=np.zeros((2, 1, 2)),
        dosage=Dosage(np.log(folds), np.arange(2), np.zeros(2, bool)),
        haploid=None,
        haploid_mask=None,
        ploidy_ratio=1,
        xi=xi,
        exact=None,
        spline=build_rna_spline(xi, ll),
        drift=drift,
        drift_log_weights=np.log([0.5, 0.5]),
        offsets=offsets,
        ref_sd=0.2,
        ref_bound=None,
        ref_nodes=2,
    )
    shift = segment_shifts(grid, prior, np.log(weights))
    total = 0
    expected = np.zeros(2)
    for q, a, b, i, j in product(range(2), repeat=5):
        bias = offsets[q] + drift[[i, j]]
        cn = folds[[a, b]]
        probability = weights[q] * prior[a] * prior[b] / 4
        probability *= np.exp(-10 * np.sum((signal - bias - np.log(cn)) ** 2))
        total += probability
        expected += probability * bias
    np.testing.assert_allclose(shift[:, 0], expected / total)

    # A clonal CN4 call outside this catalogue must not become available
    # to the unassigned barcode. The fixed fold still informs the shared shift.

    extended, conditioned = condition_dosage(grid, prior, np.array([[4], [-1]]), 2)
    np.testing.assert_allclose(conditioned[:, 0], [[0, 0, 1], [0.8, 0.2, 0]])
    shift = segment_shifts(extended, conditioned, np.log(weights))
    total = 0.0
    expected[:] = 0.0
    for q, b, i, j in product(range(2), repeat=4):
        bias = offsets[q] + drift[[i, j]]
        cn = np.array([2.0, folds[b]])
        probability = weights[q] * prior[b] / 4
        probability *= np.exp(-10 * np.sum((signal - bias - np.log(cn)) ** 2))
        total += probability
        expected += probability * bias
    np.testing.assert_allclose(shift[:, 0], expected / total)


def test_nuisance_pieces_split_reference_and_clone_boundaries():
    import pandas as pd

    grid = SimpleNamespace(start=np.array([75, 95, 96, 100, 101, 120]))
    segments = pd.DataFrame(
        [dict(chromosome="chr2", start=74, end=120, marker_indices=tuple(range(6)))]
    )
    calls = SimpleNamespace(
        segments=segments, prepared=SimpleNamespace(bundle=SimpleNamespace(grid=grid))
    )
    anchor = dict(chromosome="2", start=95, end=120)
    result = SimpleNamespace(
        calls=calls,
        groups=np.array([1, 2, 0]),
        metadata={"self_reference_clonal_anchors": [anchor]},
    )
    table = pd.DataFrame(
        [dict(chromosome="chr2", start=100, end=120, group=1, state="2+1")]
    )
    pieces, fixed = _pieces(result, [0], table, 2)
    assert pieces.start.tolist() == [74, 95, 100]
    assert pieces.marker_indices.tolist() == [(0, 1), (2, 3), (4, 5)]
    np.testing.assert_array_equal(fixed, [[-1, -1, 3], [-1, -1, -1], [-1, -1, -1]])
    assert len(calls.segments) == 1
