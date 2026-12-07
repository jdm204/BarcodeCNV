"""Production grouping API contract and retired surface checks."""

import numpy as np
import pytest
from test_ploidy_voting import constant_bundle

from barcodecnv import api
from barcodecnv.calling.workspaces import DepthParameters
from barcodecnv.prep.evidence import prepared_from_bundle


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
    table = grouped.groups_table()
    assert {
        "barcode",
        "group",
        "cells",
        "fit_group",
        "status",
        "clade",
        "log_margin",
        "clade_log_margin",
    }.issubset(table.columns)
    assert "support" not in table.columns
    assert list(grouped.tree_edges_table().columns) == [
        "parent",
        "child",
        "parent_is_observed",
        "child_is_observed",
        "expected_events",
        "reset_probability",
        "n_diff_segments",
        "n_supported_segments",
        "n_rna_only_segments",
        "n_opposed_segments",
        "allele_log_bf",
        "allele_support",
    ]


def test_retired_grouping_selectors_and_cohort_api_are_removed():
    import barcodecnv

    for expected in (
        "infer",
        "run_pipeline",
        "preprocess",
        "from_anndata",
        "from_10x",
        "with_reference",
        "group_clones",
        "call_clone_states",
        "InferenceOptions",
        "SubclonalMixtureOptions",
    ):
        assert hasattr(barcodecnv, expected), f"missing top-level export: {expected}"
    for removed in (
        "GROUPING_METHODS",
        "place_constraint_barcodes",
        "BarcodePlacementResult",
        "infer_cohort",
        "CohortInferenceOptions",
        "CohortCloneResult",
        "CloneProfileOptions",
        "iter_cohort_boundary_fits",
        "group_cohort_fits",
        "cohort_boundary_locations",
        "group_cohort_locations",
        "review_cohort_region",
        "cohort_gene_calls",
        "refit_cohort_reference",
        "calibrate_cohort_depth",
        "CloneBorrowingResult",
        "CloneSummaryResult",
        "group_subclonal_mixture",
        "with_self_reference",
        "prepare",
    ):
        assert not hasattr(api, removed), f"retired symbol still exported: {removed}"
    for legacy_kwarg in (
        {"clone_method": "clone_profile"},
        {"region_filter": "supported"},
        {"root_divergence": 0.03},
        {"depth_reference_error_sd": 0.2},
        {"rescue_zero_reference": True},
    ):
        with pytest.raises(TypeError):
            api.InferenceOptions(**legacy_kwarg)
    with pytest.raises(TypeError, match="SubclonalMixtureOptions"):
        api.InferenceOptions(grouping_options="invalid")
