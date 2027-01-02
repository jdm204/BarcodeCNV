"""The HF display changes orientation, never inferred states or read depth."""

from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from barcodecnv.core.numerics.hf_orientation import peer_flips
from barcodecnv.grouping.hf_tracks import haplotype_tracks
from barcodecnv.io.data import Loci


def test_peer_orientation_excludes_own_fold_and_preserves_gene_units():
    depth = np.full((20, 6), 20.0)
    h1 = np.full_like(depth, 18.0)
    h1[:10] = 2.0
    pos = np.arange(20) * 100_000
    starts = np.arange(0, 20, 2)
    switch = np.zeros(19)
    switch[9] = 0.5
    folds = np.arange(6) % 5
    original = peer_flips(h1, depth, pos, starts, switch, folds)
    assert original[:10].all()
    assert not original[10:].any()
    # Even a dominant held-out barcode and its fold mate have no influence.
    depth[:, folds == 0] = 1e6
    h1[:, folds == 0] = 1e6
    altered = peer_flips(h1, depth, pos, starts, switch, folds)
    np.testing.assert_array_equal(altered[:, folds == 0], original[:, folds == 0])
    assert not peer_flips(h1[:, :1], depth[:, :1], pos, starts, switch, folds[:1]).any()


def test_hf_bins_keep_own_counts_and_empty_coverage():
    # One phase switch inside the first bin, followed by a single-site chromosome.
    pos = np.r_[1 + np.arange(20) * 100_000, 1]
    depth = np.full((21, 5), 20.0)
    h1 = np.full_like(depth, 18.0)
    h1[:10] = 2.0
    h1[:20, 0] = np.repeat([6.0, 14.0], 10)
    h1[-1, 1] = depth[-1, 1] = 0.0
    bundle = SimpleNamespace(
        barcodes=tuple("abcde"),
        cell_ids=tuple("abcde"),
        membership=np.arange(5),
        loci=Loci(np.arange(21), pos, np.zeros(21)),
        grid=SimpleNamespace(chrom=("chr1",) * 20 + ("chr2",)),
        h1=csr_matrix(h1),
        h2=csr_matrix(depth - h1),
        het=np.ones(21),
    )
    transitions = np.zeros((20, 2, 2))
    transitions[:, 0, 1] = -np.inf
    transitions[9, 0, 1] = np.log(0.5)
    calls = SimpleNamespace(
        _require_prepared=lambda _: SimpleNamespace(bundle=bundle),
        model=SimpleNamespace(phase_transitions=lambda _: transitions),
        shared_phase=None,
    )
    tracks = haplotype_tracks(SimpleNamespace(calls=calls, gene_islands=None))
    assert tracks.depth.shape == (5, 2)
    np.testing.assert_allclose(tracks.depth[:, 0], 400.0)
    np.testing.assert_allclose(tracks.observed[:, 0], 0.5)
    np.testing.assert_allclose(tracks.adjusted[:, 0], [0.7, 0.9, 0.9, 0.9, 0.9])
    assert np.isnan(tracks.observed[1, 1]) and np.isnan(tracks.adjusted[1, 1])
    assert not np.any(tracks.starts)
