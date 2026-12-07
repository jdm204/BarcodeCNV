"""Data informativeness must not inherit prior certainty or erase missingness."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from _helpers import example_bundle
from _helpers import sample_region_evidence as evidence

from barcodecnv import api
from barcodecnv.calling.depth_controls import DepthOptions
from barcodecnv.calling.workspaces import DepthParameters
from barcodecnv.prep.evidence import prepared_from_bundle


def test_flat_and_decisive_likelihoods_and_additive_invariance():
    x = np.array([[[0.0, 0.0, 0.0]], [[0.0, -np.inf, -np.inf]], [[0.0, -2.0, -4.0]]])
    e = evidence(x)
    assert e.informativeness[0, 0] == pytest.approx(0)
    assert e.informativeness[1, 0] == pytest.approx(1)
    np.testing.assert_allclose(
        e.informativeness, evidence(x + 1234).informativeness, atol=1e-13
    )
    assert not e.informativeness.flags.writeable
    assert not e.likelihood_probabilities.flags.writeable
    table = e.informativeness_table()
    table.loc[0, "informativeness"] = 1
    assert e.informativeness_table().informativeness.iloc[0] == pytest.approx(0)
    expanded = e.marker_informativeness(3)
    assert np.isnan(expanded[:, 1:]).all()
    with pytest.raises(ValueError, match="marker axis"):
        e.marker_informativeness(0)


def test_prior_changes_posterior_but_not_data_informativeness(tmp_path):
    prepared = prepared_from_bundle(example_bundle())
    model = api.TotalCNModel3States(depth_family="nb")
    a = api.fit_shared_boundaries(
        prepared,
        regions=(("chr1", 0, 10_000_001),),
        model=model,
        parameters=DepthParameters(0.1),
        depth_options=DepthOptions(0),
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    b = api.fit_shared_boundaries(
        prepared,
        regions=(("chr1", 0, 10_000_001),),
        model=replace(model, baseline_probability=0.5),
        parameters=DepthParameters(0.1),
        depth_options=DepthOptions(0),
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    np.testing.assert_allclose(
        a.assess_regions().informativeness, b.assess_regions().informativeness
    )
    assert not np.allclose(
        a.probabilities[:, a.assessed], b.probabilities[:, b.assessed]
    )
    before = a.probabilities.copy()
    for mode in ["posterior", "informativeness"]:
        plt.close(a.plot_summary(region_filter="all", cn_opacity=mode))
    plt.close(a.plot_informativeness())
    np.testing.assert_equal(a.probabilities, before)
    table = a.informativeness_table()
    assert {"posterior_support", "likelihood_support", "informativeness"} <= set(
        table.columns
    )
    a.save(tmp_path / "calls")
    assert (tmp_path / "calls/informativeness.tsv").exists()
    assert (tmp_path / "calls/region_evidence.tsv").exists()
    with pytest.raises(ValueError, match="cn_opacity"):
        a.plot_summary(cn_opacity="missing")


def test_empty_regions_are_reportable():
    prepared = prepared_from_bundle(example_bundle())
    a = api.fit_shared_boundaries(prepared, regions=(), model=api.TotalCNModel3States())
    assert a.informativeness_table().empty
    plt.close(a.plot_informativeness())
    plt.close(a.assess_regions().plot_informativeness())


def test_zero_information_fades_assessed_calls_but_preserves_missing_regions():
    from barcodecnv.calling.region_states import RegionStateEvidence

    prepared = prepared_from_bundle(example_bundle())
    calls = api.fit_shared_boundaries(
        prepared,
        regions=(("chr1", 0, 10_000_001),),
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
        depth_options=DepthOptions(0),
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    e = calls.assess_regions()
    calls = replace(
        calls,
        state_evidence=replace(e, log_likelihoods=np.zeros_like(e.log_likelihoods)),
    )
    assert isinstance(calls.state_evidence, RegionStateEvidence)
    fig = calls.plot_summary(
        region_filter="all", cn_opacity="informativeness", regions_only=False
    )
    try:
        fig.canvas.draw()
        colours = np.concatenate(
            [
                c.get_facecolors()
                for c in fig.axes[0].collections
                if c.__class__.__name__ == "QuadMesh"
            ]
        )
        assert np.any(np.all(np.isclose(colours[:, :3], 1), axis=1))
        assert np.any(np.all(np.isclose(colours[:, :3], 0.87), axis=1))
        assert np.all(
            np.all(np.isclose(colours[:, :3], 1), axis=1)
            | np.all(np.isclose(colours[:, :3], 0.87), axis=1)
        )
    finally:
        plt.close(fig)
