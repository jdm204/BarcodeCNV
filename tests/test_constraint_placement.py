import numpy as np
import pandas as pd
import pytest
from test_region_states import evidence, sample_calls

from barcodecnv import api


def edges(*pairs):
    return pd.DataFrame(pairs, columns=["barcode1", "barcode2"])


def test_anchors_only_choose_informative_regions_and_preserve_abstentions():
    x = np.array(
        [
            [[0.0, -20.0], [-20.0, 0.0]],
            [[-20.0, 0.0], [-20.0, 0.0]],
            [[-10.0, 0.0], [0.0, -99.0]],
            [[0.0, 0.0], [0.0, -99.0]],
        ]
    )
    pairs = edges(("B0", "B1"), ("B1", "B2")).assign(accepted=[True, False])
    r = api.place_constraint_barcodes(evidence(x), pairs)
    assert r.minimum_groups == 2
    assert r.placements.status.tolist() == ["anchor", "anchor", "placed", "unresolved"]
    assert r.placements.group.tolist()[:3] == [1, 2, 2]
    assert pd.isna(r.placements.group.iloc[3])
    assert r.placements.allowed_groups.iloc[2] == (1, 2)
    assert r.panels.region_indices.to_list() == [(0,)]
    assert r.comparisons.log_predictive_ratio.iloc[0] == pytest.approx(-10.0, abs=0.001)
    assert r.comparisons.log_predictive_ratio.iloc[1] == pytest.approx(0.0)


def test_incompatible_proposals_are_withheld_together():
    x = np.array([[[0.0, -20.0]], [[-20.0, 0.0]], [[0.0, -20.0]], [[0.0, -20.0]]])
    r = api.place_constraint_barcodes(evidence(x), edges(("B0", "B1"), ("B2", "B3")))
    assert r.placements.status.tolist() == [
        "anchor",
        "anchor",
        "joint_conflict",
        "joint_conflict",
    ]
    assert r.placements.group.isna().sum() == 2


def test_counts_stage_and_empty_constraints(tmp_path):
    calls = sample_calls()
    result = api.place_constraint_barcodes(calls, edges())
    assert result.placements.barcode.tolist() == list(calls.barcodes)
    assert result.placements.group.isna().all()
    assert result.comparisons.empty
    assert isinstance(result.grouping, api.CountsCloneGroupingResult)
    result.grouping.save(tmp_path / "placed")
    restored = api.load_result(tmp_path / "placed")
    np.testing.assert_array_equal(restored.groups, result.grouping.groups)
    assert restored.method == "constraint_placement"
    assert restored.metadata["placement_status"] == result.placements.status.tolist()
    with pytest.raises(ValueError, match="invalid separation"):
        api.place_constraint_barcodes(calls, edges(("missing", "missing")))
    with pytest.raises(ValueError, match="boolean column"):
        api.place_constraint_barcodes(
            calls, edges(("a", "b")).assign(accepted=["False"])
        )
