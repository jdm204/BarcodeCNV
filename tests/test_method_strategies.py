"""Scientific invariants of cohort partition search and production grouping API."""

from dataclasses import replace

import numpy as np
import pytest
from test_ploidy_voting import constant_bundle

from barcodecnv import api
from barcodecnv.evidence import prepared_from_bundle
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


def test_production_grouping_uses_subclonal_mixture_and_skips_region_mask(monkeypatch):
    calls = api.fit_shared_boundaries(
        prepared_from_bundle(constant_bundle()),
        regions=(("chr1", 0, 10_000_001), ("chr2", 0, 10_000_001)),
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
        options=api.SharedBoundaryOptions(centromeres=()),
    )

    def forbidden(*args, **kwargs):
        pytest.fail("production grouping must not compute unused region_mask")

    monkeypatch.setattr(type(calls), "region_mask", forbidden)
    grouped = api.group_clones(calls, options=api.SubclonalMixtureOptions(restarts=1))
    assert grouped.method == "subclonal_mixture"
    assert grouped.metadata["grouping_scope"] == "all_nuclear_segments"
    assert np.isnan(grouped.support).all()
    assert grouped.metadata["support_kind"] == "unavailable"


def test_retired_grouping_selectors_and_placement_api_are_removed():
    assert not hasattr(api, "GROUPING_METHODS")
    assert not hasattr(api, "place_constraint_barcodes")
    assert not hasattr(api, "BarcodePlacementResult")
    for legacy_kwarg in (
        {"clone_method": "clone_profile"},
        {"region_filter": "supported"},
        {"root_divergence": 0.03},
    ):
        with pytest.raises(TypeError):
            api.InferenceOptions(**legacy_kwarg)
    with pytest.raises(TypeError, match="SubclonalMixtureOptions"):
        api.InferenceOptions(grouping_options=api.CloneProfileOptions())
