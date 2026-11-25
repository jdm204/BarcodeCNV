"""Scientific invariants of the clone-profile grouper."""

import json
from dataclasses import replace

import numpy as np
import pytest
from test_ploidy_voting import constant_bundle

from barcodecnv import api
from barcodecnv.evidence import prepared_from_bundle
from barcodecnv.grouping_profile import fit, objective
from barcodecnv.model import Parameters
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
    x = np.zeros((5, 1, 2))
    prior = np.array([0.5, 0.5])
    options = api.CloneProfileOptions(restarts=0)
    result = fit(x, prior, options)
    assert result["score"] == pytest.approx(0.5 * np.log(24))
    np.testing.assert_allclose(result["conditional"][:, 0], 2 / 3)
    original = fit(x, prior, replace(options, size_prior_weight=1.0))
    np.testing.assert_allclose(original["conditional"][:, 0], 4 / 5)


@pytest.mark.parametrize("weight", [-1, np.nan, np.inf])
def test_profile_rejects_invalid_size_prior_weight(weight):
    with pytest.raises(ValueError, match="size_prior_weight"):
        api.CloneProfileOptions(size_prior_weight=weight)


def test_profile_uses_likelihoods_filters_regions_and_keeps_scores_uncalibrated():
    calls = api.fit_shared_boundaries(
        prepared_from_bundle(constant_bundle()),
        regions=(("chr1", 0, 10_000_001), ("chr2", 0, 10_000_001)),
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    e = calls.assess_regions()
    x = np.zeros_like(e.log_likelihoods)
    # First segment shared; second supports a singleton.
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
    mixed = x.copy()
    mixed[-1] = np.array([[-31.0], [-8.0]])
    partly_flat = replace(calls, state_evidence=replace(e, log_likelihoods=mixed))
    partial = api.group_clones(
        partly_flat,
        method="clone_profile",
        region_filter="all",
        options=api.CloneProfileOptions(restarts=0),
    )
    assert partial.groups[-1] == 0 and np.all(partial.groups[:-1] > 0)
    assert partial.metadata["assigned_conditional_probability"][-1] is None
    assert partial.metadata["unresolved_barcodes"] == [e.barcodes[-1]]
    # The unresolved row carries no size-prior reward or likelihood offset.
    independent = fit(
        mixed[:-1],
        prior=np.array(grouped.metadata["state_prior"]),
        options=api.CloneProfileOptions(restarts=0),
    )
    assert partial.metadata["objective"] == pytest.approx(independent["score"])
    json.dumps(partial.metadata, allow_nan=False)
    # Default supported filter drops shared first segment without changing partition.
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


def test_profile_retains_dual_loh_states():
    calls = api.fit_shared_boundaries(
        prepared_from_bundle(constant_bundle(dual=True), kind="dual"),
        regions=(("chr1", 0, 10_000_001),),
        parameters=Parameters(0.1),
        options=api.SharedBoundaryOptions(centromeres=()),
    )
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


@pytest.mark.parametrize(
    "method",
    ["hierarchical", "depth_spectral", "genomic_profile", "wgec_allow1bcclone"],
)
def test_retired_groupers_are_rejected(method):
    assert api.GROUPING_METHODS == ("subclonal_mixture", "clone_profile")
    with pytest.raises(ValueError, match="unknown clone_method"):
        api.InferenceOptions(clone_method=method)
