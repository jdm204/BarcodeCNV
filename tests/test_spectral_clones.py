"""Physical weighting, degenerate inputs and spectral workflow boundaries."""

import json

import h5py
import numpy as np
import pytest
from test_cli import example_bundle
from whole_genome_fixture import WholeGenomeOptions, whole_genome_result

from barcodecnv import Grid, workflow
from barcodecnv.clone_calling import call_clones
from barcodecnv.spectral_clones import _bin_probabilities


def test_bins_weight_physical_distance_and_do_not_bridge_chromosomes():
    # Separate chromosomes must stay separate, with no extrapolation at ends.
    grid = Grid(
        ("chr1", "chr1", "chr2"),
        [1, 2_000_001, 10_000_001],
        [1, 2_000_001, 10_000_001],
    )
    p = np.eye(4)[[0, 1, 2]][None, :]
    # The last chr1 marker ends at 2,000,001: no extrapolation to 5 Mb.
    binned = _bin_probabilities(p, grid)
    np.testing.assert_allclose(binned[0, 0], [0.5, 0.5, 0, 0])
    np.testing.assert_array_equal(binned[0, 1], [0, 0, 1, 0])
    # Put the far marker on chr1: the first marker now occupies 1 Mb and the
    # second 4 Mb of the first bin. Gene averaging would incorrectly give 50:50.
    extended = Grid(
        ("chr1",) * 3, [1, 2_000_001, 10_000_001], [1, 2_000_001, 10_000_001]
    )
    weighted = _bin_probabilities(p, extended)
    np.testing.assert_allclose(
        weighted[0, 0], [1_000_000.5 / 5_000_000, 3_999_999.5 / 5_000_000, 0, 0]
    )


@pytest.mark.parametrize("groups", [2, 3])
def test_spectral_discovery_and_stopping_have_distinct_meanings(groups):
    rng = np.random.default_rng(52)
    p = np.full((groups * 6, 30, 4), 0.02)
    p[:, :, 0] = 0.94
    for g in range(groups):
        p[g * 6 : (g + 1) * 6, g * 10 : (g + 1) * 10, 0] = 0.04
        p[g * 6 : (g + 1) * 6, g * 10 : (g + 1) * 10, g + 1] = 0.92
    p += rng.uniform(0, 0.015, p.shape)
    p /= p.sum(2, keepdims=True)
    original = p.copy()
    positions = np.arange(30) * 5_000_000 + 1
    grid = Grid(("chr1",) * 30, positions, positions)
    cells = np.tile([100, 80, 60, 20, 10, 4], groups)
    calls = call_clones(None, p, cells, method="depth_spectral", grid=grid)
    assert np.all(calls.groups > 0)
    expected = np.repeat(np.arange(groups), 6)
    core = np.array(calls.feature_info["core_indices"])
    proposed = calls.discovered[core]
    assert len(set(proposed)) >= 2
    if groups == 2:
        # A near rank-one signal becomes two directions after normalization.
        # The Gaussian reference can reproduce this even for real clones:
        # stopping means "undivided", not confident evidence of one clone.
        assert calls.feature_info["status"] == "undivided"
        assert np.all(calls.groups == 1) and np.all(calls.anchors == 0)
        assert all(
            row["reason"] == "no_excess_spectral_structure" for row in calls.membership
        )
    else:
        np.testing.assert_array_equal(
            calls.groups[:, None] == calls.groups,
            expected[:, None] == expected,
        )
    order = rng.permutation(len(p))
    reordered = call_clones(
        None, p[order], cells[order], method="depth_spectral", grid=grid
    ).groups[np.argsort(order)]
    np.testing.assert_array_equal(
        calls.groups[:, None] == calls.groups,
        reordered[:, None] == reordered,
    )
    np.testing.assert_array_equal(p, original)
    assert np.isnan(calls.stability).all()
    # A discovery query must not supply its own evidence in its target centroid.
    assert all(
        row["barcode_index"] not in row.get("reference_members", [])
        for row in calls.membership
    )


@pytest.mark.parametrize("cells", [np.ones(8), np.arange(1, 9)])
def test_flat_profiles_do_not_amplify_roundoff_into_clones(cells):
    grid = Grid(("chr1",) * 2, [1, 10_000_001], [1, 10_000_001])
    p = np.tile([0.9, 0.06, 0.03, 0.01], (8, 2, 1))
    calls = call_clones(None, p, cells, method="depth_spectral", grid=grid)
    assert np.all(calls.groups == 0)
    assert calls.feature_info["status"] == "no_residual_variation"
    assert np.isnan(calls.stability).all()


def test_too_few_discovery_barcodes_are_unresolved():
    grid = Grid(("chr1",), [1], [1])
    p = np.eye(4)[:3, None, :]
    calls = call_clones(None, p, np.ones(3), method="depth_spectral", grid=grid)
    assert np.all(calls.groups == 0)
    assert calls.feature_info["status"] == "insufficient_discovery_barcodes"
    with pytest.raises(ValueError, match="full marker Grid"):
        call_clones(None, p, np.ones(3), method="depth_spectral")


def test_workflow_uses_full_cn_grid_without_path_sampling_and_saves_evidence(
    tmp_path, monkeypatch
):
    def forbidden(*args, **kwargs):
        raise AssertionError(
            "spectral grouping must not require sampled path distances"
        )

    monkeypatch.setattr(workflow, "path_distances", forbidden)
    result = whole_genome_result(
        example_bundle(),
        options=WholeGenomeOptions(
            bootstraps=20,
            draws=16,
            skip_signal=True,
            hf_refinement=False,
            clone_method="depth_spectral",
        ),
    )
    assert result.distances is None
    assert result.clone_calls.evidence == "depth_adjusted_cn"
    table = result.clone_membership_table()
    assert table.barcode.tolist() == list(result.bundle.barcodes)
    assert "preference_margin" in table
    assert np.isnan(result.groups_table().clone_membership_support).all()
    out = result.save(tmp_path / "spectral")
    metadata = json.loads((out / "run.json").read_text())["clone_calling"]
    assert metadata["method"] == "depth_spectral"
    stopping = metadata["feature_info"]["stopping_rule"]
    assert stopping["status"] == "assessed"
    assert stopping["draws"] == len(stopping["reference_scores"]) == 255
    assert stopping["split_supported"] == (
        stopping["tail_fraction"] <= stopping["cutoff"]
    )
    with h5py.File(out / "result.h5") as f:
        assert "broad_cn_distances" not in f
        np.testing.assert_array_equal(
            f["clone_calling/groups"][:], result.clone_calls.groups
        )
        assert (
            json.loads(f["clone_calling"].attrs["feature_info"])
            == result.clone_calls.feature_info
        )
