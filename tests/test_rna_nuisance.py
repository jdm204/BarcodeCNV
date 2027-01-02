"""Check RNA adjustment against exact joint enumeration."""

import numpy as np

from barcodecnv.core.numerics.rna_nuisance import segment_shifts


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
