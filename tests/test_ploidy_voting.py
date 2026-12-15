"""HF voting accounting, identifiable peaks, sparse input and persistence."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from _helpers import constant_bundle
from scipy.sparse import csc_matrix

from barcodecnv import api
from barcodecnv.prep.evidence import prepared_from_bundle
from barcodecnv.prep.ploidy import PloidyEstimate, _vote_bins, vote_ploidy


def observations(hf=1 / 3):
    return pd.DataFrame(
        dict(
            barcode=["a", "b", "a", "b"],
            chrom=["chr1"] * 4,
            start=[0, 0, 5_000_000, 5_000_000],
            end=[5_000_000, 5_000_000, 10_000_000, 10_000_000],
            hf=[hf] * 4,
            effective_reads=[200.0] * 4,
        )
    )


@pytest.mark.parametrize("hf, expected", [(0.5, 2), (1 / 3, 3), (0.25, 4)])
def test_identifiable_peaks_and_phase_orientation(hf, expected):
    result = vote_ploidy(observations(hf))
    flipped = vote_ploidy(observations(1 - hf))
    assert result.suggested_ploidy == expected
    np.testing.assert_allclose(
        list(result.votes.values()), list(flipped.votes.values()), atol=1e-5
    )
    assert sum(result.votes.values()) == pytest.approx(1)
    assert result.bins.covered_bp.sum() == 10_000_000


def test_soft_vote_accounting():
    bins = pd.DataFrame(
        {
            "covered_bp": [1.0, 2.0],
            "2N": [0.0, 1.0],
            "3N": [0.55, 0.0],
            "4N": [0.45, 0.0],
            "abstain": [0.0, 0.0],
        }
    )
    result = PloidyEstimate(pd.DataFrame(), bins, {})
    np.testing.assert_allclose(
        list(result.votes.values()), [2 / 3, 0.55 / 3, 0.45 / 3, 0]
    )


def test_boundary_windows_and_overlaps_do_not_double_count_span():
    d = observations()
    bins = _vote_bins(d, 100.0, 3_000_000)
    assert bins.covered_bp.sum() == 10_000_000
    assert bins.covered_bp.max() <= 3_000_000
    np.testing.assert_allclose(bins[["2N", "3N", "4N", "abstain"]].sum(axis=1), 1)


def test_kernel_matches_integer_beta_binomial_ratios():
    from scipy.stats import betabinom

    d = observations(0.25)
    from barcodecnv.core.numerics.ploidy import PEAKS, peak_log_likelihoods

    got = peak_log_likelihoods(d.hf.to_numpy(), d.effective_reads.to_numpy(), 100.0)

    expected = np.logaddexp(
        betabinom.logpmf(50, 200, 100 * PEAKS, 100 * (1 - PEAKS)),
        betabinom.logpmf(150, 200, 100 * PEAKS, 100 * (1 - PEAKS)),
    ) - np.log(2)
    # Omitted combinatorial term is common to all hypotheses, including background.
    np.testing.assert_allclose(
        got[0, :4] - got[0, 4], expected - betabinom.logpmf(50, 200, 1, 1)
    )


def test_empty_and_low_depth_are_unresolved_and_exportable(tmp_path):
    d = observations()
    d.effective_reads = 0
    result = vote_ploidy(d)
    assert result.suggested_ploidy is None
    assert result.votes["abstain"] == 1
    result.save(tmp_path / "empty")
    assert (tmp_path / "empty/ploidy.png").is_file()


def test_prepared_roundtrip_and_recompute(tmp_path):
    prepared = prepared_from_bundle(constant_bundle(dual=True))
    result = api.estimate_ploidy(prepared, bootstraps=8)
    assert result.metadata["bin_width"] == 100_000_000
    assert np.isfinite(result.observations.hf).all()
    assert (result.observations.effective_reads <= result.observations.reads).all()
    prepared.ploidy = result
    prepared.save(tmp_path / "prepared")
    restored = api.load_prepared(tmp_path / "prepared")
    assert restored.ploidy.metadata == result.metadata
    np.testing.assert_allclose(
        list(restored.ploidy.votes.values()), list(result.votes.values())
    )
    pd.testing.assert_frame_equal(restored.ploidy.bins, result.bins, check_exact=False)
    copy = result.bins_table()
    copy["2N"] = 0
    assert result.bins["2N"].sum() > 0
    with pytest.raises(TypeError):
        api.estimate_ploidy(prepared.counts)


@pytest.mark.parametrize("width", [0, -1, True, 1.5])
def test_invalid_bin_width(width):
    with pytest.raises(ValueError):
        vote_ploidy(observations(), bin_width=width)


def test_cell_heterogeneity_reduces_effective_allele_depth():

    b = constant_bundle(dual=True)
    a, z = b.h1.toarray(), b.h2.toarray()
    # Keep within-cell loci coherent: sampling cells then has much more variance
    # than treating all reads as independent, despite identical total read depth.
    for group in range(4):
        cells = np.flatnonzero(b.membership == group)
        a[:20, cells] = 10
        a[:20, cells[::4]] = 0
        z[:20, cells] = 10 - a[:20, cells]
    result = api.estimate_ploidy(
        prepared_from_bundle(replace(b, h1=csc_matrix(a), h2=csc_matrix(z))),
        bootstraps=128,
    )
    selected = result.observations.query("chrom == 'chr1'")
    assert not selected.empty
    assert (selected.effective_reads < selected.reads / 2).any()


def test_window_emissions_match_dense_beta_binomial():
    from scipy.stats import betabinom

    from barcodecnv.core.numerics.ploidy import _AF_GRID, _window_emissions

    h1 = np.array([[0, 1, 0, 3], [3, 1, 0, 0], [2, 3, 4, 1]])
    h2 = np.array([[0, 0, 1, 2], [2, 0, 1, 0], [3, 2, 0, 1]])
    het = np.array([0.0, 0.7, 1.0])
    concentration = 17.0
    expected = np.stack(
        [
            betabinom.logpmf(
                h[:, :, None],
                (h1 + h2)[:, :, None],
                concentration * _AF_GRID,
                concentration * (1 - _AF_GRID),
            )
            for h in (h1, h2)
        ],
        axis=-1,
    )
    actual = _window_emissions(h1, h2, het, concentration)
    np.testing.assert_array_equal(actual, expected * het[:, None, None, None])
