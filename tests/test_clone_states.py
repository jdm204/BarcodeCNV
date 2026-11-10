"""Shared clone calls must expose, rather than erase, local contradictions."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp, softmax
from test_discovery import constant_bundle
from test_regional import discovery

from barcodecnv import api
from barcodecnv.grouping_profile import cluster_score
from barcodecnv.model import Parameters
from barcodecnv.workspaces import DepthParameters


def grouping(dual=True, empty=False):
    calls = api.call_regions(
        discovery(constant_bundle(dual=dual), dual=dual, regions=() if empty else None),
        model=api.HaplotypeCNModelLarge(depth_family="nb")
        if dual
        else api.TotalCNModel3States(depth_family="nb"),
        parameters=Parameters(0.1) if dual else DepthParameters(0.1),
    )
    e = calls.assess_regions()
    a = e.state_labels.index("3+0" if dual else "3")
    b = e.state_labels.index("2+1" if dual else "2")
    x = np.full_like(e.log_likelihoods, -40.0)
    x[:, :, a] = 0
    if not empty:
        x[4, -1, a] = -40
        x[4, -1, b] = 0
        x[5] = 0  # no information, not a conflicting vote
    calls = replace(calls, state_evidence=replace(e, log_likelihoods=x))
    cls = api.DualCloneGroupingResult if dual else api.CountsCloneGroupingResult
    return cls(
        calls=calls,
        groups=np.array([1] * 6 + [2, 0]),
        support=np.ones(8),
        method="clone_profile",
        metadata={"selected_regions": [0] if not empty else []},
    )


@pytest.mark.parametrize("dual", [False, True])
def test_exact_shared_likelihood_and_local_conflict(dual):
    g = grouping(dual)
    original = g.calls.probabilities.copy()
    result = g.call_clone_states()
    e = g.calls.assess_regions()
    x = e.log_likelihoods[:6]
    lp = np.log(result.state_prior)
    np.testing.assert_allclose(result.probabilities[0], softmax(x.sum(0) + lp, axis=-1))
    assert cluster_score(x, result.state_prior) == pytest.approx(
        logsumexp(x.sum(0) + lp, axis=-1).sum()
    )
    conflicts = result.conflicts_table()
    assert conflicts.barcode.tolist() == [e.barcodes[4]]
    assert not conflicts.used_for_grouping.any()  # excluded region remains visible
    assert conflicts.individual_state.iloc[0] == ("2+1" if dual else "2")
    assert conflicts.clone_state.iloc[0] == ("3+0" if dual else "3")
    flat = result.members_table().query("barcode == @e.barcodes[5]")
    np.testing.assert_allclose(flat.leave_one_out_split_log_bf, 0, atol=1e-12)
    m = result.members_table()
    assert m.loc[m.group.isin([0, 2]), "leave_one_out_split_log_bf"].isna().all()
    np.testing.assert_allclose(
        result.probabilities[1], softmax(e.log_likelihoods[6] + lp, axis=-1)
    )
    np.testing.assert_equal(g.calls.probabilities, original)
    np.testing.assert_equal(g.groups, [1] * 6 + [2, 0])
    assert not result.probabilities.flags.writeable
    t = result.table()
    t.loc[:, "state"] = "changed"
    assert "changed" not in result.table().state.tolist()


@pytest.mark.parametrize("dual", [False, True])
def test_save_load(dual, tmp_path):
    result = grouping(dual).call_clone_states(out=tmp_path)
    loaded = api.CloneStateCallResult.load(tmp_path)
    assert isinstance(api.load_result(tmp_path), api.CloneStateCallResult)
    np.testing.assert_array_equal(loaded.probabilities, result.probabilities)
    np.testing.assert_array_equal(loaded.original.groups, result.original.groups)
    pd.testing.assert_frame_equal(loaded.table(), result.table())
    pd.testing.assert_frame_equal(loaded.members_table(), result.members_table())
    assert loaded.metadata == result.metadata


def test_empty_and_unassigned():
    g = grouping(empty=True)
    result = g.call_clone_states()
    assert result.table().empty and result.conflicts_table().empty
    g = replace(grouping(), groups=np.zeros(8, dtype=int))
    result = g.call_clone_states()
    assert result.table().empty and result.conflicts_table().empty
    assert result.members_table().clone_state.isna().all()


def test_invalid_or_reused_input():
    g = grouping()
    with pytest.raises(TypeError):
        api.call_clone_states(g.calls)
    for bad in [0, 1, np.nan, np.inf]:
        with pytest.raises(ValueError, match="conflict_bf"):
            g.call_clone_states(conflict_bf=bad)
    borrowed = replace(g, calls=replace(g.calls, metadata={"clone_borrowing": {}}))
    with pytest.raises(ValueError, match="unborrowed"):
        borrowed.call_clone_states()
    e = g.calls.assess_regions()
    x = np.full_like(e.log_likelihoods, -np.inf)
    x[:4, :, 0] = 0
    x[4:, :, 1] = 0
    impossible = replace(
        g, calls=replace(g.calls, state_evidence=replace(e, log_likelihoods=x))
    )
    with pytest.raises(ValueError, match="no possible shared state"):
        impossible.call_clone_states()
