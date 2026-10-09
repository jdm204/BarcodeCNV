"""Ploidy diagnostics preserve observed allele ratios and missing evidence."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from test_discovery import constant_bundle
from test_event_evidence import discovery


def test_counts_distributions_use_all_windows_and_do_not_invent_hf():
    d = discovery()
    a = d.ploidy_diagnostics(min_genes=1)
    empty_selection = replace(d, regions=()).ploidy_diagnostics(min_genes=1)
    pd.testing.assert_frame_equal(
        a.observations_table(), empty_selection.observations_table()
    )
    assert a.observations.self_expression.notna().any()
    assert a.observations.minor_fraction.isna().all()
    table = a.observations_table()
    table.loc[:, "self_expression"] = 999
    assert not (a.observations.self_expression == 999).any()
    fig = a.plot()
    assert len(fig.axes) == 4
    import matplotlib.pyplot as plt

    plt.close(fig)
    with pytest.raises(ValueError, match="barcode"):
        a.plot(barcode="missing")


def test_folded_hf_invariant_to_phase_reversal_and_masks_uncertain_phase():
    d = discovery(constant_bundle(dual=True), dual=True)
    a = d.ploidy_diagnostics(min_genes=1, min_alleles=1)
    flip = replace(d, shared_phase=1 - d.shared_phase).ploidy_diagnostics(
        min_genes=1, min_alleles=1
    )
    np.testing.assert_allclose(
        a.observations.minor_fraction, flip.observations.minor_fraction, equal_nan=True
    )
    np.testing.assert_allclose(
        a.observations.haplotype_fraction,
        1 - flip.observations.haplotype_fraction,
        equal_nan=True,
    )
    assert a.observations.minor_fraction.notna().any()
    # Known 9:1 counts must remain 0.1, and 5:5 remain 0.5 after pooling.
    observed = a.observations
    np.testing.assert_allclose(
        observed.loc[
            (observed.chrom == "chr1")
            & observed.barcode.isin(["00", "01", "02", "03"]),
            "minor_fraction",
        ],
        0.1,
    )
    np.testing.assert_allclose(
        observed.loc[observed.chrom != "chr1", "minor_fraction"], 0.5
    )
    uncertain = replace(
        d, shared_phase=np.full_like(d.shared_phase, 0.5)
    ).ploidy_diagnostics(min_genes=1, min_alleles=1)
    assert uncertain.observations.minor_fraction.isna().all()
    assert (uncertain.observations.allele_depth == 0).all()
    high = d.ploidy_diagnostics(min_alleles=10**9)
    assert high.observations.minor_fraction.isna().all()


@pytest.mark.parametrize(
    "kwargs", [{"min_alleles": 0}, {"min_genes": True}, {"min_phase_confidence": 0.2}]
)
def test_invalid_diagnostic_options(kwargs):
    with pytest.raises(ValueError):
        discovery().ploidy_diagnostics(**kwargs)
