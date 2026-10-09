"""Distinguish resampling abstention, switching, merges and group-label changes."""

from dataclasses import replace

import h5py
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from scipy.sparse import csc_matrix
from test_cli import example_bundle
from whole_genome_fixture import WholeGenomeOptions, whole_genome_result

from barcodecnv import api, workflow
from barcodecnv.evidence import prepared_from_bundle
from barcodecnv.grouping_stability import (
    GroupingStability,
    expression_grouping_stability,
)


def test_matching_excludes_self_and_separates_switches_abstentions_and_merges():
    original = np.array([1] * 4 + [2] * 4 + [0, 0])
    samples = np.array(
        [
            [7, 7, 7, 7, 9, 9, 9, 9, 0, 0],
            [7, 7, 7, 0, 9, 9, 9, 9, 7, 0],
            [7, 7, 7, 9, 9, 9, 9, 9, 0, 0],
            [5, 5, 5, 5, 5, 5, 5, 5, 0, 0],
        ]
    )
    result = GroupingStability(
        tuple(map(str, range(10))), original, samples, "self_expression", 42, 20, 0.6
    )
    assert result.assignment_rate[3] == 0.75
    assert result.membership_stability[3] == 0.25
    assert result.switching_rate[3] == 0.25
    assert result.unmatched_assignment_rate[3] == 0.25
    assert result.co_grouping[0, 3] == 0.5
    assert result.conditional_co_grouping[0, 3] == pytest.approx(2 / 3)
    assert np.all(result.co_grouping[9] == 0)  # Unresolved never forms a clone.
    assert np.isnan(result.conditional_co_grouping[9]).all()
    assert np.isnan(
        result.membership_stability[8]
    )  # Never promote initial abstentions.
    np.testing.assert_array_equal(result.groups, [1, 1, 1, 0, 2, 2, 2, 2, 0, 0])
    assert result.table().grouping_status[3] == "low_membership_stability"
    # Renumber each bootstrap partition independently: no group-ID matching.
    renamed = np.where(samples > 0, samples + np.arange(4)[:, None] * 20 + 50, 0)
    other = replace(result, replicate_groups=renamed)
    np.testing.assert_array_equal(other.matched_groups, result.matched_groups)
    np.testing.assert_array_equal(other.co_grouping, result.co_grouping)
    samples[:] = 0
    assert result.assignment_rate[3] == 0.75  # Own the stored resamples.


def test_unstable_peers_cannot_leave_a_singleton_reporting_group():
    result = GroupingStability(
        ("a", "b", "c", "d"),
        np.ones(4, dtype=int),
        np.array([[1, 0, 1, 1], [2, 2, 0, 2], [3, 3, 3, 0]]),
        "self_expression",
        1,
        20,
        0.9,
    )
    np.testing.assert_allclose(result.membership_stability, [1, 2 / 3, 2 / 3, 2 / 3])
    assert np.all(result.groups == 0)
    assert result.table().grouping_status[0] == "singleton_after_stability_filter"
    np.testing.assert_array_equal(replace(result, minimum_membership=0).groups, [1] * 4)


def test_real_regrouping_rebuilds_features_and_is_worker_independent():
    bundle = example_bundle()
    # Identical cells within a lineage: sampling cannot change its profile.
    counts = np.full(bundle.expression.shape, 20)
    counts[:20, bundle.membership < 4] = 80
    counts[20:40, bundle.membership >= 4] = 80
    bundle = replace(bundle, expression=csc_matrix(counts))
    original = np.repeat([1, 2], 4)
    kwargs = dict(method="self_expression", replicates=20, inner_replicates=20, seed=23)
    serial = expression_grouping_stability(bundle, original, workers=1, **kwargs)
    parallel = expression_grouping_stability(bundle, original, workers=2, **kwargs)
    np.testing.assert_array_equal(serial.replicate_groups, parallel.replicate_groups)
    np.testing.assert_array_equal(
        serial.co_grouping, original[:, None] == original[None, :]
    )
    np.testing.assert_array_equal(serial.membership_stability, np.ones(8))


def test_filter_precedes_group_pseudobulk_and_exports_stored_uncertainty(
    tmp_path, monkeypatch
):
    bundle = example_bundle()
    captured = {}

    def resample(data, labels, **kwargs):
        samples = np.tile(labels, (20, 1))
        samples[:8, 0] = 0
        result = GroupingStability(
            data.barcodes,
            labels,
            samples,
            "self_expression",
            kwargs["seed"],
            kwargs["inner_replicates"],
            0.9,
        )
        captured["stability"] = result
        return result

    monkeypatch.setattr(workflow, "expression_grouping_stability", resample)
    result = whole_genome_result(
        prepared_from_bundle(bundle, kind="counts"),
        model=api.TotalCNModel3States(),
        options=WholeGenomeOptions(bootstraps=20, draws=16, skip_signal=True),
    )
    assert result.grouping_stability is captured["stability"]
    assert result.groups[0] == 0
    assert result.groups_table().grouping_status[0] == "low_membership_stability"
    for group, count in zip(result.group_calls.groups, result.group_calls.cells):
        assert count == result.cells[result.groups == group].sum()
    assert result.group_calls.cells.sum() == 140  # One 20-cell lineage excluded.
    assert result.probabilities.shape[0] == 8  # Its individual CN calls remain.

    def forbidden(*args, **kwargs):
        pytest.fail("plot/save reran grouping or inference")

    monkeypatch.setattr(workflow, "expression_grouping_stability", forbidden)
    monkeypatch.setattr(workflow, "run_pbpc", forbidden)
    fig = result.plot_summary()
    try:
        for ax in fig.axes[1:6:2]:
            observed = ax.images[0].get_array()
            np.testing.assert_allclose(
                observed[:, 1],
                result.grouping_stability.membership_stability[result.order],
            )
    finally:
        plt.close(fig)
    result.save(tmp_path / "report")
    saved = pd.read_csv(tmp_path / "report/groups.csv")
    assert saved.membership_stability[0] == 0.6
    with h5py.File(tmp_path / "report/result.h5") as f:
        np.testing.assert_array_equal(
            f["grouping_stability/replicate_groups"][:],
            result.grouping_stability.replicate_groups,
        )
        np.testing.assert_allclose(
            f["grouping_stability/co_grouping"][:],
            result.grouping_stability.co_grouping,
        )
    assert (tmp_path / "report/grouping_stability.png").exists()


@pytest.mark.parametrize(
    "options",
    [
        dict(grouping_bootstraps=19),
        dict(grouping_bootstraps=-1),
        dict(min_membership_stability=float("nan")),
        dict(grouping_workers=0),
    ],
)
def test_invalid_stability_options(options):
    with pytest.raises(TypeError):
        api.InferenceOptions(**options)


def test_unsupported_regrouping_rejected_before_output(tmp_path):
    with pytest.raises(TypeError, match="grouping_bootstraps"):
        api.infer(
            prepared_from_bundle(example_bundle(), kind="counts"),
            options=api.InferenceOptions(
                clone_method="mean_profile", grouping_bootstraps=20
            ),
            out=tmp_path / "unused",
        )
    assert not (tmp_path / "unused").exists()
