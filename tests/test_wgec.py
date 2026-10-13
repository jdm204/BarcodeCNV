"""WGEC scientific boundaries and singleton membership, without real fixtures."""

from dataclasses import replace

import numpy as np
import pytest
from test_regional import discovery

from barcodecnv import api
from barcodecnv.clone_calling import _assess_distances, _membership
from barcodecnv.grouping_wgec import fit
from barcodecnv.grouping_wgec_null import calibrate
from barcodecnv.workspaces import DepthParameters


def test_singleton_can_remain_assigned_without_disabling_compatibility():
    n = 5
    d = np.full((n, n, 32), 1.0)
    d[:4, :4] = 0.1
    for i in range(n):
        d[i, i] = 0.01
    groups = np.array([1, 1, 1, 1, 2])
    cells = np.array([10, 10, 10, 10, 1000])
    anchor, _ = _membership(d, cells, groups, allow_singletons=True)
    assert anchor[-1] == 2
    z, _, _ = _assess_distances(
        d,
        d,
        d.mean(2)[:, :, None],
        cells,
        anchor,
        baseline="profile_q95",
        allow_singletons=True,
    )
    assert z.tolist() == groups.tolist()
    # A noisy singleton is not automatically accepted just because it owns a group.
    noisy = d.copy()
    noisy[-1, -1] = 0.9
    z, _, _ = _assess_distances(
        noisy,
        noisy,
        d.mean(2)[:, :, None],
        cells,
        anchor,
        baseline="profile_q95",
        allow_singletons=True,
    )
    assert z[-1] == 0
    # Legacy behaviour is unchanged unless singleton support is requested.
    old, _ = _membership(d, cells, groups)
    assert old[-1] == 0


def test_no_variation_has_no_forced_split_and_null_is_deterministic():
    x = np.tile(np.linspace(-1, 1, 30)[:, None], (1, 6))
    boot = np.tile(x, (20, 1, 1))
    cells = np.ones(6, int) * 10
    z, _ = fit(x, boot, cells, api.WGECOptions(bootstraps=20, null_repeats=20))
    assert len(set(z)) == 1
    d = np.zeros((6, 6, 20))
    a, meta = calibrate(x, d, cells, repeats=20)
    b, other = calibrate(x, d, cells, repeats=20)
    assert a == b and meta == other


def test_api_ignores_hmm_states_and_region_filter_for_wgec(monkeypatch, tmp_path):
    calls = api.call_regions(
        discovery(),
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("regional filter must not determine WGEC features")

    monkeypatch.setattr(type(calls), "region_mask", forbidden)
    options = api.WGECOptions(bootstraps=20, null_repeats=20, window_length=3)
    a = api.group_clones(calls, method="wgec_allow1bcclone", options=options)
    p = calls.probabilities.copy()
    p[:, calls.assessed] = p[:, calls.assessed, ::-1]
    b = api.group_clones(
        replace(calls, probabilities=p),
        method="wgec_allow1bcclone",
        options=options,
        region_filter="all",
    )
    np.testing.assert_array_equal(a.groups, b.groups)
    assert a.metadata["uses_hmm_calls"] is False
    assert a.metadata["grouping_scope"] == "whole_genome"
    assert np.isnan(a.support).all()
    monkeypatch.undo()
    a.save(tmp_path / "wgec")
    assert (tmp_path / "wgec" / "grouping.json").exists()


@pytest.mark.parametrize(
    "kwargs",
    [{"bootstraps": 19}, {"null_repeats": 0}, {"window_length": 2}, {"seed": -1}],
)
def test_options_validate(kwargs):
    with pytest.raises(ValueError):
        api.WGECOptions(**kwargs)
