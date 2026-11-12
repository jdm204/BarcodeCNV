from dataclasses import replace

import numpy as np
import pytest
from test_discovery import constant_bundle
from test_event_evidence import discovery, small_options

from barcodecnv import api


def fixture(dual=False):
    a = discovery(
        constant_bundle(dual=True) if dual else None, dual=dual
    ).assess_events(options=small_options())
    a.metrics.loc[:, "expression_ab"] = 2.0
    a.metrics.loc[:, "expression_ba"] = 1.0
    a.metrics.loc[:, "expression_remove_top2_retention"] = 0.0
    a.metrics.loc[:, "expression_remove_top3_retention"] = 0.25
    return a


@pytest.mark.parametrize(
    "column,value,status",
    [
        ("expression_ab", 0.0, "fail"),
        ("expression_ba", -1.0, "fail"),
        ("expression_ab", np.nan, "unassessable"),
        ("expression_remove_top2_retention", -0.1, "fail"),
        ("expression_remove_top2_retention", np.nan, "unassessable"),
        ("expression_remove_top3_retention", 0.249, "fail"),
        ("expression_remove_top3_retention", np.nan, "unassessable"),
        ("expression_remove_top3_retention", np.inf, "unassessable"),
    ],
)
def test_expression_gates(column, value, status):
    a = fixture()
    rid = a.metrics.region_id.iloc[0]
    a.metrics.loc[0, column] = value
    s = api.select_events(a, method="event_filters")
    assert rid not in s.region_ids
    assert (
        s.metadata["diagnostics"]["decisions"][rid]["criteria"][column]["status"]
        == status
    )
    assert (
        a.metrics.region_id.iloc[1] in s.region_ids
    )  # Top-two zero and top-three threshold equality pass.


@pytest.mark.parametrize(
    "column", ["expression_remove_top2_retention", "expression_remove_top3_retention"]
)
def test_missing_retention_fails_closed_and_hf_can_rescue(column):
    a = fixture(dual=True)
    a.metrics = a.metrics.drop(columns=[column])
    a.metrics.loc[:, "hf_score"] = 100.0
    a.metrics.loc[:, "hf_bins"] = 1
    a.metrics.loc[:, "hf_spatial_cosine"] = 1.0
    a.metrics.loc[:, "hf_effective_barcodes"] = 3.0
    assert len(api.select_events(a, method="event_filters").region_ids) == 2
    assert not api.select_events(
        a, method="event_filters", options=api.EventFilterOptions(include_hf=False)
    ).region_ids


def test_candidate_pool_and_family_invariance_and_roundtrip(tmp_path):
    a = fixture()
    rid = a.metrics.region_id.iloc[0]
    # Family representatives are population-dependent and must not gate this method.
    a.metadata["extent_families"] = [{"representative": a.metrics.region_id.iloc[1]}]
    original = api.select_events(a, method="event_filters")
    assert rid in original.region_ids
    a = replace(
        a,
        metrics=a.metrics.iloc[::-1].reset_index(drop=True),
        templates=a.templates[::-1],
        discovery=replace(a.discovery, regions=a.discovery.regions[::-1]),
    )
    a.metrics.loc[a.metrics.region_id != rid, "expression_ab"] = -1e9
    changed = api.select_events(a, method="event_filters")
    assert (
        changed.metadata["diagnostics"]["decisions"][rid]
        == original.metadata["diagnostics"]["decisions"][rid]
    )
    single = replace(
        a,
        metrics=a.metrics[a.metrics.region_id == rid].copy(),
        templates=a.templates[1:2],
        discovery=replace(a.discovery, regions=(a.discovery.regions[1],)),
    )
    assert api.select_events(single, method="event_filters").region_ids == (rid,)
    changed.save(tmp_path / "selection")
    loaded = api.load_result(tmp_path / "selection")
    assert loaded.metadata == changed.metadata


@pytest.mark.parametrize("value", [-1, np.nan, np.inf, True])
@pytest.mark.parametrize("name", ["min_expression_score", "min_top3_retention"])
def test_invalid_threshold(value, name):
    with pytest.raises(ValueError):
        api.EventFilterOptions(**{name: value})


def test_large_expression_score_cannot_override_gene_removal_collapse():
    a = fixture()
    rid = a.metrics.region_id.iloc[0]
    a.metrics.loc[0, ["expression_ab", "expression_ba"]] = 1e6
    a.metrics.loc[0, "expression_remove_top3_retention"] = 0.024
    assert rid not in api.select_events(a, method="event_filters").region_ids
    relaxed = api.select_events(
        a,
        method="event_filters",
        options=api.EventFilterOptions(min_top3_retention=0.0),
    )
    assert rid in relaxed.region_ids
    assert (
        relaxed.metadata["diagnostics"]["decisions"][rid]["criteria"][
            "expression_remove_top3_retention"
        ]["threshold"]
        == 0.0
    )
