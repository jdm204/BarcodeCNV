"""Scientific invariants of interchangeable selectors and groupers."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from test_regional import discovery

from barcodecnv import api
from barcodecnv.grouping_profile import fit, objective
from barcodecnv.workspaces import DepthParameters


def partitions(n):
    if n == 0:
        yield []
        return
    for p in partitions(n - 1):
        for g in range(max(p, default=-1) + 2):
            yield p + [g]


@pytest.mark.parametrize("size_prior_weight", [0.0, 0.5, 1.0])
def test_profile_search_matches_enumeration_and_allows_singletons(size_prior_weight):
    # Includes LOH vs balanced with identical total CN: no collapse to broad gain.
    x = np.array(
        [
            [[0.0, -30, -30]],
            [[0.0, -30, -30]],
            [[-30.0, 0, -30]],
            [[-30.0, 0, -30]],
            [[-30.0, -30, 0]],
        ]
    )
    prior = np.array([0.2, 0.6, 0.2])
    options = api.CloneProfileOptions(restarts=0, size_prior_weight=size_prior_weight)
    result = fit(x, prior, options)
    exact = max(
        objective(x, np.array(p), prior, size_prior_weight=size_prior_weight)
        for p in partitions(len(x))
    )
    assert result["score"] == pytest.approx(exact)
    z = result["z"]
    assert z[0] == z[1] and z[2] == z[3]
    assert len(set(z)) == 3 and sum(z == z[4]) == 1
    np.testing.assert_array_equal(fit(x, prior, options)["z"], z)
    # Uninformative data supply no evidence for a split.
    assert len(set(fit(np.zeros_like(x), prior, options)["z"])) == 1
    assert fit(x[:1], prior, options)["z"].tolist() == [0]


def test_profile_size_reward_and_conditional_membership():
    # With no evidence, scores are just the partition prior. Five joined
    # barcodes have Gamma(5)=24 versus Gamma(4)=6 after a singleton split.
    x = np.zeros((5, 1, 2))
    prior = np.array([0.5, 0.5])
    options = api.CloneProfileOptions(restarts=0)
    result = fit(x, prior, options)
    assert result["score"] == pytest.approx(0.5 * np.log(24))
    # Half-strength odds are sqrt(24/6)=2; original odds were 4.
    np.testing.assert_allclose(result["conditional"][:, 0], 2 / 3)
    original = fit(x, prior, replace(options, size_prior_weight=1.0))
    np.testing.assert_allclose(original["conditional"][:, 0], 4 / 5)


@pytest.mark.parametrize("weight", [-1, np.nan, np.inf])
def test_profile_rejects_invalid_size_prior_weight(weight):
    with pytest.raises(ValueError, match="size_prior_weight"):
        api.CloneProfileOptions(size_prior_weight=weight)


def assessment(dual=True):
    n = 12
    d = discovery(
        dual=dual,
        regions=tuple(
            api.SubclonalRegion("chr1", (i + 1) * 1_000_000, (i + 2) * 1_000_000)
            for i in range(n)
        ),
    )
    # Six weak and six strong coherent expression events. LOH needs no expression.
    m = pd.DataFrame(
        dict(
            region_id=[f"r{i}" for i in range(n)],
            expression_score=[-2.0, -1, 0, 1, 2, np.nan, 200, 210, 220, 230, 240, 250],
            expression_spatial_cosine=[0.01] * 6 + [0.95] * 6,
            shuffle_drop=[0.0] * 6 + [100.0] * 6,
            expression_remove_top2_retention=[np.nan] * 6 + [0.9] * 6,
            hf_score=[0.0, 0, 0, 0, 0, 80.0] + [0.0] * 6,
            hf_spatial_cosine=[0.8] * n,
            hf_bins=[2] * n,
            hf_shuffle_drop_q05=[1.0] * n,
            hf_effective_barcodes=[3.0] * n,
        )
    )
    cls = api.DualEventEvidenceResult if dual else api.CountsEventEvidenceResult
    return cls(
        discovery=d,
        metrics=m,
        templates=np.zeros((n, 2 * len(d.prepared.bundle.barcodes))),
        barcodes=d.prepared.bundle.barcodes,
        metadata={},
    )


def test_two_routes_preserve_expression_selection_and_rescue_loh():
    a = assessment()
    expr = api.select_events(
        a,
        method="metric_mixture",
        options=api.MetricMixtureOptions(features="expression_shuffle"),
    )
    both = api.select_events(a, method="expression_plus_hf")
    assert set(expr.region_ids) == {f"r{i}" for i in range(6, 12)}
    assert set(both.region_ids) == set(expr.region_ids) | {"r5"}
    assert np.isnan(a.metrics.expression_score.iloc[5])
    assert len(a.discovery.regions) == 12 and len(both.discovery.regions) == 7
    assert both.discovery.metadata["event_selection"]["method"] == "expression_plus_hf"
    json.dumps(both.metadata, allow_nan=False)
    # Missing multi-bin shuffle evidence is not positive evidence.
    a.metrics.loc[5, "hf_shuffle_drop_q05"] = np.nan
    assert not api.select_events(a, method="hf_only").region_ids
    # A single-bin event requires a higher score, not an impossible shuffle.
    a.metrics.loc[5, "hf_bins"] = 1
    a.metrics.loc[5, "hf_score"] = 19.0
    assert not api.select_events(a, method="hf_only").region_ids
    a.metrics.loc[5, "hf_score"] = 20.0
    assert api.select_events(a, method="hf_only").region_ids == ("r5",)


def test_selector_representatives_no_separation_and_counts():
    a = assessment(False)
    a.metadata["extent_families"] = [{"representative": f"r{i}"} for i in range(6)]
    # All is intentionally unfiltered; other methods operate on family reps.
    assert len(api.select_events(a).region_ids) == 12
    a.metrics.loc[:, "expression_score"] = 1.0
    a.metrics.loc[:, "expression_spatial_cosine"] = 0.1
    a.metrics.loc[:, "shuffle_drop"] = 0.0
    assert not api.select_events(a, method="expression_plus_hf").region_ids
    with pytest.raises(ValueError, match="dual"):
        api.select_events(a, method="hf_only")


def test_profile_uses_likelihoods_filters_regions_and_keeps_scores_uncalibrated():
    calls = api.call_regions(
        discovery(),
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
    )
    e = calls.assess_regions()
    x = np.zeros_like(e.log_likelihoods)
    # First region shared; second supports a singleton. Do not depend on HMM MAP.
    x[:, 0, 0] = 40.0
    x[:, 1, 1] = 40.0
    x[0, 1] = [40.0, 0, 0]
    calls = replace(calls, state_evidence=replace(e, log_likelihoods=x))
    grouped = api.group_clones(
        calls,
        method="clone_profile",
        region_filter="all",
        options=api.CloneProfileOptions(restarts=0),
    )
    assert len(set(grouped.groups)) == 2
    assert grouped.groups[0] != grouped.groups[1]
    assert np.isnan(grouped.support).all()
    assert grouped.metadata["support_kind"] == "unavailable"
    assert len(grouped.metadata["assigned_conditional_probability"]) == len(x)
    json.dumps(grouped.metadata, allow_nan=False)
    # Default supported filter drops shared first region without changing partition.
    filtered = api.group_clones(
        calls, method="clone_profile", options=api.CloneProfileOptions(restarts=0)
    )
    np.testing.assert_array_equal(filtered.groups, grouped.groups)
    assert filtered.metadata["selected_regions"] == [1]
    flat = replace(calls, state_evidence=replace(e, log_likelihoods=np.zeros_like(x)))
    assert not api.group_clones(flat, method="clone_profile").groups.any()
    assert (
        len(
            set(
                api.group_clones(
                    flat, method="clone_profile", region_filter="all"
                ).groups
            )
        )
        == 1
    )


def test_method_specific_settings_rejected_instead_of_ignored():
    with pytest.raises(TypeError, match="CloneProfileOptions"):
        api.InferenceOptions(grouping_options=api.WGECOptions())
    with pytest.raises(TypeError, match="max_groups"):
        api.InferenceOptions(clone_method="clone_profile", max_groups=3)
    with pytest.raises(TypeError, match="DualRouteSelectionOptions"):
        api.InferenceOptions(
            selection_method="expression_plus_hf",
            selection_options=api.HFSelectionOptions(),
        )
    with pytest.raises(ValueError):
        api.CloneProfileOptions(restarts=-1)


def test_pipeline_retains_selection_and_default_skips_assessment(monkeypatch, tmp_path):
    a = assessment(False)
    d = a.discovery
    monkeypatch.setattr(api, "discover_subclonal", lambda *args, **kwargs: d)
    monkeypatch.setattr(api, "extend_regions", lambda *args, **kwargs: d)
    assessed = []

    def assess(*args, **kwargs):
        assessed.append(True)
        return a

    monkeypatch.setattr(api, "assess_events", assess)
    caller = api.call_regions

    def call(discovery, **kwargs):
        return caller(
            discovery,
            model=api.TotalCNModel3States(depth_family="nb"),
            parameters=DepthParameters(0.1),
        )

    monkeypatch.setattr(api, "call_regions", call)
    default = api.infer(d.prepared)
    assert not assessed and default.selection is None
    result = api.infer(
        d.prepared,
        options=api.InferenceOptions(
            selection_method="expression_plus_hf",
            clone_method="clone_profile",
            grouping_options=api.CloneProfileOptions(restarts=0),
        ),
    )
    assert assessed and result.selection is not None
    assert len(result.calls.discovery.regions) == 6
    assert len(result.selection.assessment.discovery.regions) == 12
    assert result.calls.discovery.regions == result.selection.discovery.regions
    result.save(tmp_path / "result")
    assert (tmp_path / "result/selection/selection.json").exists()
    saved = json.loads((tmp_path / "result/grouping.json").read_text())
    assert saved["metadata"]["method_options"]["restarts"] == 0


def test_profile_retains_dual_loh_states():
    from barcodecnv.model import Parameters

    calls = api.call_regions(discovery(dual=True), parameters=Parameters(0.1))
    e = calls.assess_regions()
    x = np.full_like(e.log_likelihoods, -40.0)
    balanced = e.state_labels.index("1+1")
    loh = e.state_labels.index("2+0")
    x[:4, :, balanced] = 0
    x[4:, :, loh] = 0
    calls = replace(calls, state_evidence=replace(e, log_likelihoods=x))
    grouped = api.group_clones(
        calls, method="clone_profile", options=api.CloneProfileOptions(restarts=0)
    )
    assert len(set(grouped.groups)) == 2
    assert len(set(grouped.groups[:4])) == len(set(grouped.groups[4:])) == 1
    assert grouped.groups[0] != grouped.groups[-1]


def test_empty_assessment_selects_nothing_for_each_method():
    a = assessment()
    a = replace(
        a,
        discovery=replace(a.discovery, regions=()),
        metrics=a.metrics.iloc[:0],
        templates=a.templates[:0],
    )
    for method in api.SELECTION_METHODS:
        result = api.select_events(a, method=method)
        assert not result.region_ids
        assert not result.discovery.regions
        json.dumps(result.metadata, allow_nan=False)


def test_two_gene_requirement_filters_expression_without_refitting_or_vetoing_hf():
    a = assessment()
    before = api.select_events(a, method="expression_plus_hf")
    a.metrics.loc[6, "expression_remove_top2_retention"] = -0.01
    a.metrics.loc[7, "expression_remove_top2_retention"] = np.nan
    a.metrics.loc[8, "expression_remove_top2_retention"] = 0.0
    a.metrics.loc[9, "expression_remove_top2_retention"] = np.inf
    result = api.select_events(a, method="expression_plus_hf")
    assert set(result.region_ids) == {"r5", "r8", "r10", "r11"}
    details = result.metadata["diagnostics"]["mixture"]
    assert details["clusters"] == before.metadata["diagnostics"]["mixture"]["clusters"]
    assert details["robustness_rejected"] == {
        "r6": "negative_two_gene_retention",
        "r7": "undefined_two_gene_retention",
        "r9": "undefined_two_gene_retention",
    }
    a.metrics.loc[6, "hf_score"] = 80
    assert "r6" in api.select_events(a, method="expression_plus_hf").region_ids
    # Counts-only route applies the same requirement. Old saved assessments
    # cannot silently bypass it, but independent HF evidence remains usable.
    old = assessment()
    old.metrics = old.metrics.drop(columns="expression_remove_top2_retention")
    assert api.select_events(old, method="expression_plus_hf").region_ids == ("r5",)
    assert not api.select_events(old, method="metric_mixture").region_ids
    assert len(api.select_events(old, method="all").region_ids) == 12
    counts = assessment(False)
    counts.metrics.loc[6, "expression_remove_top2_retention"] = -1
    assert "r6" not in api.select_events(counts, method="expression_plus_hf").region_ids


@pytest.mark.parametrize("method", ["hierarchical", "depth_spectral"])
def test_retired_groupers_are_rejected(method):
    assert api.GROUPING_METHODS == (
        "clone_profile",
        "genomic_profile",
        "wgec_allow1bcclone",
    )
    with pytest.raises(ValueError, match="unknown clone_method"):
        api.InferenceOptions(clone_method=method)
