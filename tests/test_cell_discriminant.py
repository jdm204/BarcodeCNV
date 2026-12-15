"""Discriminative assignment: gradients, fold isolation, priors and persistence."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _helpers import cell_assignment_grouping as grouping
from _helpers import cell_assignment_targets as targets
from scipy.optimize import check_grad

from barcodecnv import api
from barcodecnv.cells.cell_assignment_anndata import _json_default
from barcodecnv.cells.cell_discriminant import features as discriminant_features
from barcodecnv.cells.cell_evidence import PreparedCellEvidence
from barcodecnv.core.numerics.discriminant import objective


def test_weighted_multinomial_gradient():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(13, 4))
    labels = rng.integers(0, 3, 13)
    weights = rng.uniform(size=13)
    weights /= weights.sum()
    theta = rng.normal(size=15)
    args = (x, labels, weights, 0.17, 3)
    error = check_grad(
        lambda t: objective(t, *args)[0], lambda t: objective(t, *args)[1], theta
    )
    assert error < 1e-6


@pytest.mark.parametrize("channel", ["expression", "allele", "joint"])
def test_logistic_recovers_clones_and_saved_scores(channel, tmp_path):
    g = grouping()
    options = api.CellAssignmentOptions(
        method="logistic", channel=channel, prior="cell_frequency"
    )
    model = g.fit_cell_assigner(options=options)
    result = model.predict(targets(g), decision="maximum_score")
    truth = np.where(g.calls.prepared.bundle.membership < 4, 2, 7)
    assert np.mean(result.table().group == truth) > 0.95
    scores = result.scores_table()
    np.testing.assert_allclose(
        scores.expression_score
        + scores.allele_score
        + scores.intercept_score
        + scores.prior_log_odds,
        scores.score,
    )
    assert model.parameters["classifier_gradient_max"] < 1e-5
    result.save(tmp_path)
    loaded = api.CellAssignmentResult.load(tmp_path)
    reproduced = loaded.model.predict(loaded.observations, decision=loaded.decision)
    np.testing.assert_array_equal(reproduced.scores, result.scores)
    pd.testing.assert_frame_equal(reproduced.table(), result.table())


def test_logistic_training_isolated_and_prior_not_counted_twice():
    g = replace(grouping(), groups=np.array([2] + [7] * 7))
    options = api.CellAssignmentOptions(method="logistic")
    d = api.prepare_cell_assignment(g, options=options)
    training = d.observations.cell_ids[:140]
    held = d.observations.cell_ids[140:]
    a = d.fit(training_cells=training)
    y = d.observations.expression.copy()
    y[140:] *= 100
    changed = replace(d, observations=replace(d.observations, expression=y)).fit(
        training_cells=training
    )
    for k in a.parameters:
        np.testing.assert_array_equal(a.parameters[k], changed.parameters[k])
    b = d.fit(training_cells=training, options=replace(options, prior="cell_frequency"))
    np.testing.assert_array_equal(
        a.parameters["classifier_intercept"], b.parameters["classifier_intercept"]
    )
    np.testing.assert_allclose(b.clone_prior, [1 / 7, 6 / 7])
    obs = d.observations.subset(held)
    np.testing.assert_allclose(
        b.predict(obs).scores - a.predict(obs).scores,
        np.tile(np.log(np.array([1 / 7, 6 / 7]) * 2), (20, 1)),
    )


def test_logistic_no_data_gives_only_prior_not_intercept():
    g = replace(grouping(), groups=np.array([2] + [7] * 7))
    model = g.fit_cell_assigner(
        options=api.CellAssignmentOptions(method="logistic", prior="cell_frequency")
    )
    obs = model.project(targets(g))
    obs = replace(
        obs,
        expression=obs.expression * 0,
        haplotype=obs.haplotype * 0,
        allele_total=obs.allele_total * 0,
    )
    result = model.predict(obs, decision="maximum_score")
    assert set(result.table().reason) == {"prior_only"}
    np.testing.assert_allclose(
        result.score_weights, np.tile(model.clone_prior, (160, 1))
    )
    assert (result.scores_table().intercept_score == 0).all()
    assert (model.predict(obs).table().group == 0).all()


def test_logistic_barcode_weighting_invariant_to_lineage_replication():
    d = api.prepare_cell_assignment(
        grouping(), options=api.CellAssignmentOptions(method="logistic")
    )
    o = d.observations
    # Duplicate every observation of one lineage with new cell IDs. Its total
    # effective training weight remains equal to that of peer lineages.
    ix = np.r_[np.arange(len(o.cell_ids)), np.arange(20)]
    more = replace(
        o,
        cell_ids=o.cell_ids + tuple("copy-" + c for c in o.cell_ids[:20]),
        libraries=o.libraries[ix],
        expression=o.expression[ix],
        haplotype=o.haplotype[ix],
        allele_total=o.allele_total[ix],
    )
    duplicate = replace(
        d,
        observations=more,
        groups=d.groups[ix],
        barcodes=tuple(np.array(d.barcodes)[ix]),
    )
    a, b = d.fit(), duplicate.fit()
    for key in (
        "classifier_expression_mean",
        "classifier_expression_scale",
        "classifier_expression_weights",
        "classifier_allele_weights",
        "classifier_intercept",
    ):
        np.testing.assert_allclose(a.parameters[key], b.parameters[key], atol=1e-7)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_discriminant_penalty(value):
    with pytest.raises(ValueError, match="discriminant_l2"):
        api.CellAssignmentOptions(method="logistic", discriminant_l2=value)


def test_counts_only_collection_to_grouping_assignment(tmp_path):
    """The selected workflow needs neither target barcodes nor a target BAM."""
    g = grouping(dual=False)
    target = targets(g)
    evidence = api.collect_cell_evidence(target.expression, out=tmp_path / "evidence")
    assert evidence.expression.barcode_labels is None
    options = api.CellAssignmentOptions(
        method="logistic", channel="expression", prior="uniform"
    )
    selected = target.cell_ids[::-3]
    result = g.assign_cells(
        PreparedCellEvidence.load(tmp_path / "evidence"),
        cells=selected,
        options=options,
        decision="maximum_score",
        out=tmp_path / "assignment",
    )
    assert tuple(result.table().cell_id) == selected
    assert result.table().group.isin(g.groups).all()
    truth = dict(zip(target.cell_ids, g.groups[g.calls.prepared.bundle.membership]))
    assert np.mean(result.table().group == result.table().cell_id.map(truth)) > 0.95
    restored = api.CellAssignmentResult.load(tmp_path / "assignment")
    repeated = api.assign_cells(
        g, evidence, cells=selected, options=options, decision="maximum_score"
    )
    np.testing.assert_array_equal(restored.scores, repeated.scores)
    pd.testing.assert_frame_equal(restored.table(), repeated.table())


def test_cell_discriminant_features_zeroes_unused_bins_and_anndata_numpy_json():
    obs = SimpleNamespace(
        expression=np.array([[0.0, 50.0], [10.0, 50.0]]),
        libraries=np.array([100.0, 100.0]),
        haplotype=np.zeros((2, 2)),
        allele_total=np.zeros((2, 2)),
        expression_available=np.array([True, True]),
        allele_available=np.array([False, False]),
    )
    params = {
        "expression_use": np.array([True, False]),
        "allele_use": np.array([False, False]),
        "classifier_expression_mean": np.array([2.0, 2.0]),
        "classifier_expression_scale": np.array([1.0, 1.0]),
        "classifier_allele_background": np.array([0.5, 0.5]),
        "classifier_allele_scale": np.array([0.1, 0.1]),
    }
    x, _ = discriminant_features(obs, params)
    # Row 0 has 0 counts in the only used bin (bin 0), so its feature vector must be zeroed.
    np.testing.assert_array_equal(x[0], np.zeros(2))
    assert x[1, 0] != 0.0
    assert x[1, 1] == 0.0

    encoded = json.dumps(
        {
            "i": np.int64(3),
            "f": np.float64(1.5),
            "b": np.bool_(True),
            "a": np.array([1, 2]),
        },
        default=_json_default,
    )
    assert json.loads(encoded) == {"i": 3, "f": 1.5, "b": True, "a": [1, 2]}


def test_cell_discriminant_avoids_matrix_doubling(monkeypatch):
    """cell_discriminant.fit uses (N, n_bins) directly for single-channel fits."""
    from _helpers import cell_assignment_grouping as grouping

    from barcodecnv import api
    from barcodecnv.core.numerics import discriminant as cd

    seen_shapes = []
    orig_min = cd.minimize

    def spy_min(fun, x0, args=(), **kwargs):
        seen_shapes.append(args[0].shape)
        return orig_min(fun, x0, args=args, **kwargs)

    monkeypatch.setattr(cd, "minimize", spy_min)
    g = grouping()
    m = g.fit_cell_assigner(
        options=api.CellAssignmentOptions(channel="expression", method="logistic")
    )
    n_bins = len(m.schema.regions)
    assert len(seen_shapes) == 1
    assert seen_shapes[0][1] == n_bins
    assert np.all(m.parameters["classifier_allele_weights"] == 0.0)
