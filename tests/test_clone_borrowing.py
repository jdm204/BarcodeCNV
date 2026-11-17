"""Borrow missing information without circular peer votes or forced consensus."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.special import softmax
from test_ploidy_voting import constant_bundle

from barcodecnv import api
from barcodecnv.clone_borrowing import _conditional_states
from barcodecnv.evidence import prepared_from_bundle
from barcodecnv.model import Parameters
from barcodecnv.workspaces import DepthParameters


def test_target_exclusion_flat_peers_and_singletons():
    prior = np.array([0.8, 0.1, 0.1])
    x = np.zeros((8, 1, 3))
    x[:5, 0] = [-20, 0, -20]
    x[6, 0] = [20, 0, -20]
    groups = np.array([1] * 7 + [2])
    post, peer = _conditional_states(x, groups, prior, 0.1)
    assert post[5, 0, 1] > 0.9
    assert post[6, 0, 0] > 0.99
    np.testing.assert_allclose(post[7, 0], prior)
    changed = x.copy()
    changed[5, 0] = [-1e3, 0, 0]
    _, new_peer = _conditional_states(changed, groups, prior, 0.1)
    np.testing.assert_allclose(new_peer[5], peer[5], atol=1e-12)
    augmented = np.concatenate([x, np.zeros((10, 1, 3))])
    p2, _ = _conditional_states(augmented, np.r_[groups, np.ones(10)], prior, 0.1)
    np.testing.assert_allclose(p2[:8], post)
    single, _ = _conditional_states(x[6:7], np.array([1]), prior, 0.1)
    np.testing.assert_allclose(single[0, 0], softmax(x[6, 0] + np.log(prior)))


@pytest.mark.parametrize("dual", [False, True])
def test_optional_result_preserves_original_and_blocks_opposition(dual, tmp_path):
    prepared = prepared_from_bundle(
        constant_bundle(dual=dual), kind="dual" if dual else "counts"
    )
    calls = api.fit_shared_boundaries(
        prepared,
        regions=(("chr1", 0, 10_000_001), ("chr2", 0, 10_000_001)),
        model=api.HaplotypeCNModelLarge(depth_family="nb")
        if dual
        else api.TotalCNModel3States(depth_family="nb"),
        parameters=Parameters(0.1) if dual else DepthParameters(0.1),
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    e = calls.assess_regions()
    gain = e.state_labels.index("2+1" if dual else "3")
    baseline = e.state_labels.index("1+1" if dual else "2")
    x = np.full_like(e.log_likelihoods, -30)
    x[:5, :, gain] = 0
    x[5] = 0  # Missing local information: can inherit gain.
    x[6:, :, baseline] = 0  # Confident disagreement must survive.
    calls = replace(calls, state_evidence=replace(e, log_likelihoods=x))
    cls = api.DualCloneGroupingResult if dual else api.CountsCloneGroupingResult
    result = cls(
        calls=calls, groups=np.array([1] * 7 + [0]), support=np.ones(8), method="test"
    )
    original = calls.probabilities.copy()
    borrowed = result.borrow_clone_states()
    assert isinstance(borrowed, api.CloneBorrowingResult)
    assert borrowed.applied[5].all()
    assert not borrowed.applied[6:].any()
    np.testing.assert_equal(borrowed.calls.probabilities[6:], original[6:])
    np.testing.assert_equal(result.calls.probabilities, original)
    for r, (a, z) in enumerate(zip(e.marker_starts, e.marker_stops)):
        keys = [
            f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}" if dual else str(s.total_cn)
            for s in calls.model.states
        ]
        for k, label in enumerate(e.state_labels):
            np.testing.assert_allclose(
                borrowed.calls.probabilities[5, a:z][:, np.array(keys) == label].sum(
                    -1
                ),
                borrowed.probabilities[5, r, k],
            )
    assert np.isnan(borrowed.calls.probabilities[:, ~calls.assessed]).all()
    assert {
        "applied",
        "original_state",
        "conditional_state",
        "log_bf_against_peer",
    } <= set(borrowed.table())
    assert not result.borrow_clone_states(
        membership_support=np.full(8, np.nan)
    ).applied.any()
    assert not result.borrow_clone_states(
        membership_support=np.zeros((8, len(e.starts)))
    ).applied.any()
    plt.close(borrowed.plot_summary(region_filter="all"))
    with pytest.raises(ValueError, match="previously borrowed"):
        borrowed.grouping.borrow_clone_states()
    with pytest.raises(ValueError, match="membership_support"):
        result.borrow_clone_states(membership_support=np.ones(2))
    if not dual:
        borrowed.save(tmp_path)
        assert (tmp_path / "clone_borrowing.tsv").exists()
        assert (tmp_path / "original/calls/posterior.npz").exists()
        assert (tmp_path / "borrowed/calls/posterior.npz").exists()


def test_empty_regions():
    prepared = prepared_from_bundle(constant_bundle(dual=False))
    calls = api.fit_shared_boundaries(
        prepared, regions=(), model=api.TotalCNModel3States()
    )
    result = api.CountsCloneGroupingResult(
        calls=calls, groups=np.ones(8, int), support=np.ones(8), method="test"
    )
    borrowed = result.borrow_clone_states()
    assert borrowed.table().empty
    np.testing.assert_equal(borrowed.calls.probabilities, calls.probabilities)
    plt.close(borrowed.plot_summary())
    plt.close(borrowed.plot_signals())
