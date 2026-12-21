"""Assignment is conditional, target-independent and allowed to abstain."""

from dataclasses import replace

import h5py
import numpy as np
import pandas as pd
import pytest
from _helpers import cell_assignment_grouping as grouping
from _helpers import cell_assignment_targets as targets
from scipy import sparse
from scipy.stats import nbinom

from barcodecnv import api


@pytest.mark.parametrize("dual", [False, True])
def test_recovery_abstention_and_no_source_mutation(dual):
    g = grouping(dual=dual)
    original = g.groups.copy()
    options = api.CellAssignmentOptions(method="logistic")
    model = g.fit_cell_assigner(options=options)
    result = model.predict(targets(g))
    truth = np.where(g.calls.prepared.bundle.membership < 4, 2, 7)
    assert (result.table().preference.to_numpy() == truth).mean() > 0.95
    assert (result.table().group == 0).all()
    assert set(result.table().reason) == {"uncalibrated"}
    np.testing.assert_allclose(result.score_weights.sum(1), 1)
    policy = api.CellAssignmentCalibration(model.signature, {2: 0, 7: 0})
    assigned = g.assign_cells(targets(g), options=options, calibration=policy)
    np.testing.assert_array_equal(assigned.table().group, assigned.table().preference)
    np.testing.assert_array_equal(g.groups, original)


def test_ood_deviance_matches_nb_distribution():
    g = grouping()
    model = g.fit_cell_assigner()
    r = model.predict(targets(g), decision="maximum_score")
    p = model.parameters
    o = r.observations
    tbl = r.table()
    clone_to_idx = {c: idx for idx, c in enumerate(model.clones)}
    ci = np.array([clone_to_idx[c] for c in tbl["preference"]], dtype=int)

    eu = p["expression_use"]
    y = o.expression[:, eu]
    mu = p["rate"][ci][:, eu] * o.libraries[:, None]
    size = 1.0 / p["phi"][ci][:, eu]
    ll = nbinom.logpmf(y, size, size / (size + mu))
    p_sat = np.where(y > 0, size / (size + y), 1.0)
    ll_sat = nbinom.logpmf(y, size, p_sat)
    expected_expr_dev = np.mean(2.0 * np.maximum(ll_sat - ll, 0.0), axis=1)
    np.testing.assert_allclose(tbl["expression_deviance"], expected_expr_dev, rtol=1e-9)


def test_folds_exclude_cells_and_require_all_clones():
    g = grouping()
    d = api.prepare_cell_assignment(g)
    cells = d.observations.cell_ids
    with pytest.raises(ValueError, match="overlap"):
        d.fit().predict(d.observations)
    with pytest.raises(ValueError, match="every established clone"):
        d.fit(training_cells=cells[:80])
    training = cells[:60] + cells[80:140]
    held = cells[60:80] + cells[140:]
    m = d.fit(training_cells=training)
    r = m.predict(d.observations.subset(held))
    assert len(r.table()) == 40
    # Changing held-out values must not change fitted parameters.
    y = d.observations.expression.copy()
    y[[cells.index(c) for c in held]] *= 100
    changed = replace(d, observations=replace(d.observations, expression=y)).fit(
        training_cells=training
    )
    for k in m.parameters:
        np.testing.assert_array_equal(m.parameters[k], changed.parameters[k])


def test_missing_data_and_equal_templates_always_abstain():
    g = grouping()
    m = g.fit_cell_assigner()
    o = m.project(targets(g))
    empty = replace(o, expression=o.expression * 0)
    policy = api.CellAssignmentCalibration(m.signature, {2: 0, 7: 0})
    r = m.predict(empty, calibration=policy)
    assert (r.table().group == 0).all() and (r.table().preference == 0).all()
    assert (r.table().reason == "no_informative_observations").all()
    parameters = {k: v.copy() for k, v in m.parameters.items()}
    weights = parameters["classifier_expression_weights"]
    weights[:, 1] = weights[:, 0]
    parameters["classifier_intercept"][1] = parameters["classifier_intercept"][0]
    same = replace(m, parameters=parameters).predict(o, calibration=policy)
    assert (same.table().group == 0).all() and (same.table().reason == "tied").all()


def test_gene_and_cell_order_and_genome_validation():
    g = grouping()
    m = g.fit_cell_assigner()
    target = targets(g)
    expected = m.project(target)
    # Arbitrary row and column orders do not change evidence.
    ix = np.arange(len(target.genes))[::-1]
    ci = np.arange(len(target.cells))[::-1]
    reordered = api.ExpressionInput(
        target.counts[ix][:, ci],
        tuple(target.genes[i] for i in ix),
        tuple(target.cells[i] for i in ci),
        target.libraries[ci],
    )
    observed = m.project(reordered, cells=target.cells)
    np.testing.assert_array_equal(observed.expression, expected.expression)
    with pytest.raises(ValueError, match="genome"):
        m.project(replace(target, metadata={"genome": "mm10"}))


def test_5mb_subdivision_has_unique_genes():
    g = grouping()
    a = api.prepare_cell_assignment(g)
    assert len(a.schema.regions) >= 8
    assert len(a.schema.genes) == len(set(a.schema.genes))


def test_calibration_ties_and_unsupported_clones():
    m = grouping().fit_cell_assigner()
    table = pd.DataFrame(
        dict(
            cell_id=list("abcdefgh"),
            preference=[2] * 6 + [7] * 2,
            margin=[8, 8, 7, 6, 5, 4, 9, 9],
            informative=True,
            true_group=[2, 2, 2, 2, 7, 7, 7, 7],
            barcode=["a", "b", "a", "b", "c", "d", "e", "e"],
        )
    )
    policy = api.calibrate_cell_assignment(
        m, table, max_error=0, min_cells=3, min_barcodes=2
    )
    assert policy.thresholds == {2: 6}
    assert policy.metadata["per_clone"] == [
        dict(clone=2, threshold=6, cells=4, errors=0, correct_barcodes=2)
    ]
    with pytest.raises(ValueError, match="different"):
        replace(m, options=replace(m.options, discriminant_l2=0.5)).predict(
            targets(grouping()), calibration=policy
        )
    with pytest.raises(ValueError, match="unique"):
        api.calibrate_cell_assignment(m, pd.concat([table, table]))


def test_saved_result_reproduces_scores_and_verifies_integrity(tmp_path):
    g = grouping()
    m = g.fit_cell_assigner()
    r = m.predict(
        targets(g), calibration=api.CellAssignmentCalibration(m.signature, {2: 2, 7: 3})
    )
    r.save(tmp_path)
    restored = api.CellAssignmentResult.load(tmp_path)
    pd.testing.assert_frame_equal(restored.table(), r.table())
    np.testing.assert_array_equal(restored.scores, r.scores)
    reproduced = restored.model.predict(
        restored.observations, calibration=restored.calibration
    )
    pd.testing.assert_frame_equal(reproduced.table(), r.table())
    with pytest.raises(FileExistsError):
        r.save(tmp_path)
    with h5py.File(tmp_path / "assignment.h5", "a") as f:
        f["array_0"][0] += 1
    with pytest.raises(ValueError, match="integrity"):
        api.CellAssignmentResult.load(tmp_path)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "unknown"},
        {"method": "predictive"},
        {"method": "centroid"},
        {"pooling": "clone"},
        {"min_genes": 0},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        api.CellAssignmentOptions(**kwargs)


def test_incomplete_target_schema_keeps_scores_but_not_calibrated_decisions():
    g = grouping()
    m = g.fit_cell_assigner()
    target = targets(g)
    target = replace(target, counts=target.counts[1:], genes=target.genes[1:])
    assert not m.project(target).expression_available[0]
    policy = api.CellAssignmentCalibration(m.signature, {2: 0, 7: 0})
    r = m.predict(target, calibration=policy)
    assert (r.table().preference > 0).all()
    assert (r.table().group == 0).all()
    assert set(r.table().reason) == {"incomplete_features"}


def test_group_zero_cells_are_never_used_as_a_template():
    g = grouping()
    g = replace(g, groups=np.array([0, 2, 2, 2, 7, 7, 7, 7]))
    m = g.fit_cell_assigner()
    assert m.clones == (2, 7)
    assert len(m.training_cells) == 140
    assert set(m.metadata["training_groups"]) == {2, 7}


def test_fractional_or_inconsistent_observations_fail():
    m = grouping().fit_cell_assigner()
    o = m.project(targets(grouping()))
    with pytest.raises(ValueError, match="expression"):
        replace(o, expression=o.expression + 0.1)
    with pytest.raises(ValueError, match="availability"):
        replace(o, expression_available=o.expression_available[1:])


def test_calibration_rejects_ambiguous_or_unknown_clone_keys():
    m = grouping().fit_cell_assigner()
    for thresholds in ({"2": 1}, {2.5: 1}, {True: 1}):
        with pytest.raises(ValueError, match="thresholds"):
            api.CellAssignmentCalibration(m.signature, thresholds)
    policy = api.CellAssignmentCalibration(m.signature, {99: 1})
    with pytest.raises(ValueError, match="unknown clone"):
        m.predict(targets(grouping()), calibration=policy)


def test_cell_frequency_prior_counts_cells_and_adds_log_odds():
    g = replace(grouping(), groups=np.array([2] + [7] * 7))
    d = api.prepare_cell_assignment(g)
    uniform = d.fit()
    options = replace(d.options, prior="cell_frequency")
    model = d.fit(options=options)
    np.testing.assert_allclose(model.clone_prior, [1 / 8, 7 / 8])
    a = uniform.predict(targets(g))
    b = model.predict(targets(g))
    np.testing.assert_allclose(
        b.scores - a.scores, np.tile(np.log([0.25, 1.75]), (160, 1))
    )
    # Prior estimation follows the training fold, not the complete labelled set.
    fold = d.fit(training_cells=d.observations.cell_ids[:140], options=options)
    np.testing.assert_allclose(fold.clone_prior, [1 / 7, 6 / 7])
    assert model.signature != uniform.signature


def test_full_assignment_has_no_acceptance_gate_and_preserves_prior_only(tmp_path):
    g = replace(grouping(), groups=np.array([2] + [7] * 7))
    options = api.CellAssignmentOptions(prior="cell_frequency")
    m = g.fit_cell_assigner(options=options)
    o = m.project(targets(g))
    empty = replace(o, expression=o.expression * 0)
    assert (m.predict(empty).table().group == 0).all()
    r = m.predict(empty, decision="maximum_score")
    assert (r.table().group == 7).all()
    assert set(r.table().reason) == {"prior_only"}
    np.testing.assert_allclose(r.score_weights, np.tile([1 / 8, 7 / 8], (160, 1)))
    r.save(tmp_path)
    loaded = api.CellAssignmentResult.load(tmp_path)
    assert loaded.decision == "maximum_score"
    reproduced = loaded.model.predict(loaded.observations, decision=loaded.decision)
    pd.testing.assert_frame_equal(reproduced.table(), r.table())
    result = api.assign_cells(g, targets(g), options=options, decision="maximum_score")
    assert (result.table().group > 0).all()
    with pytest.raises(ValueError, match="calibration"):
        m.predict(
            o,
            decision="maximum_score",
            calibration=api.CellAssignmentCalibration(m.signature, {2: 0}),
        )
    with pytest.raises(ValueError, match="decision"):
        m.predict(o, decision="invalid")


def test_uniform_full_assignment_ties_are_explicit():
    m = grouping().fit_cell_assigner()
    o = m.project(targets(grouping()))
    empty = replace(o, expression=o.expression * 0)
    r = m.predict(empty, decision="maximum_score")
    assert (r.table().group == 2).all()
    assert set(r.table().reason) == {"no_information_tie"}
    with pytest.raises(ValueError, match="prior"):
        api.CellAssignmentOptions(prior="barcodes")


def _heldout_barcode_oof(design, g):
    """Strict 2-fold barcode-level OOF predictions with zero barcode/cell leakage."""
    b = g.calls.prepared.bundle
    cell_ids = design.observations.cell_ids
    barcodes = np.asarray(design.barcodes)
    truth = np.where(b.membership < 4, 2, 7)
    unique_bcs = list(b.barcodes)
    # 4 barcodes per clone -> 2 barcodes per fold per clone
    folds = (
        {unique_bcs[0], unique_bcs[1], unique_bcs[4], unique_bcs[5]},
        {unique_bcs[2], unique_bcs[3], unique_bcs[6], unique_bcs[7]},
    )
    parts = []
    for val_bcs in folds:
        tr_idx = [i for i, bc_id in enumerate(barcodes) if bc_id not in val_bcs]
        va_idx = [i for i, bc_id in enumerate(barcodes) if bc_id in val_bcs]
        m_f = design.fit(training_cells=[cell_ids[i] for i in tr_idx])
        t_f = m_f.predict(
            design.observations.subset([cell_ids[i] for i in va_idx]),
            decision="maximum_score",
        ).table()
        t_f["true_group"] = truth[va_idx]
        t_f["barcode"] = barcodes[va_idx]
        parts.append(t_f)
    return pd.concat(parts, ignore_index=True)


def test_ood_calibration_rejects_expression_outliers(tmp_path):
    g = grouping(dual=True)
    options = api.CellAssignmentOptions(method="logistic")
    design = api.prepare_cell_assignment(g, options=options)
    oof = _heldout_barcode_oof(design, g)

    model = design.fit()
    obs = model.project(targets(g))

    cal_auto = api.calibrate_cell_assignment(
        model, oof, max_error=0.05, min_cells=10, min_barcodes=2, ood_quantile=0.95
    )
    assert set(cal_auto.ood_thresholds) == {
        "expression_deviance",
        "expression_chi2",
    }

    # In-distribution cells mostly accepted
    res_id = model.predict(obs, calibration=cal_auto)
    assert (res_id.table().group > 0).mean() > 0.85

    # Strongly perturbed expression profile (foreign cell) rejected as ood_expression
    expr_ood = obs.expression.copy()
    expr_ood[:, 0] = expr_ood[:, 0] * 12 + 200
    obs_expr_ood = replace(obs, expression=expr_ood)
    res_e = model.predict(obs_expr_ood, calibration=cal_auto)
    assert (res_e.table().group == 0).all()
    assert set(res_e.table().reason) == {"ood_expression"}

    # chrom_fit mode calibrates only expression_max_chrom_z; none disables OOD gate
    cal_chr = api.calibrate_cell_assignment(
        model,
        oof,
        max_error=0.05,
        min_cells=10,
        min_barcodes=2,
        ood_mode="chrom_fit",
        ood_quantile=0.95,
    )
    assert set(cal_chr.ood_thresholds) == {"expression_max_chrom_z"}

    cal_none = api.calibrate_cell_assignment(
        model,
        oof,
        max_error=0.05,
        min_cells=10,
        min_barcodes=2,
        ood_mode="none",
    )
    assert cal_none.ood_thresholds == {}

    # Save & load roundtrip preserves ood_thresholds and exact table
    res_e.save(tmp_path / "ood_saved")
    loaded = api.CellAssignmentResult.load(tmp_path / "ood_saved")
    assert loaded.calibration.ood_thresholds == cal_auto.ood_thresholds
    pd.testing.assert_frame_equal(loaded.table(), res_e.table())


def test_ood_gate_is_monotonic_relative_to_margin_only_calibration():
    """Enabling OOD gating must never loosen clone margins or admit extra cells."""
    g = grouping(dual=False)
    options = api.CellAssignmentOptions(method="logistic")
    design = api.prepare_cell_assignment(g, options=options)
    oof = _heldout_barcode_oof(design, g)

    # Introduce an OOD-failing misclassified cell at low margin in OOF:
    # margin thresholds must still match margin-only calibration identically.
    noisy_oof = oof.copy()
    bad_rows = noisy_oof.index[:6]
    noisy_oof.loc[bad_rows, "true_group"] = np.where(
        noisy_oof.loc[bad_rows, "preference"] == 2, 7, 2
    )
    noisy_oof.loc[bad_rows, "expression_deviance"] = 50.0
    noisy_oof.loc[bad_rows, "expression_chi2"] = 20.0

    model = design.fit()
    cal_none = api.calibrate_cell_assignment(
        model, noisy_oof, max_error=0.05, min_cells=10, min_barcodes=2, ood_mode="none"
    )
    cal_auto = api.calibrate_cell_assignment(
        model,
        noisy_oof,
        max_error=0.05,
        min_cells=10,
        min_barcodes=2,
        ood_mode="auto",
        ood_quantile=0.90,
    )
    assert cal_auto.thresholds == cal_none.thresholds

    obs = model.project(targets(g))
    acc_none = model.predict(obs, calibration=cal_none).table().group.to_numpy() > 0
    acc_auto = model.predict(obs, calibration=cal_auto).table().group.to_numpy() > 0
    assert np.all(acc_auto <= acc_none)


def test_ood_calibration_backward_compatible_with_legacy_prediction_table():
    g = grouping(dual=False)
    options = api.CellAssignmentOptions(method="logistic")
    design = api.prepare_cell_assignment(g, options=options)
    oof = _heldout_barcode_oof(design, g)
    model = design.fit()
    legacy = oof[
        ["cell_id", "preference", "margin", "informative", "true_group", "barcode"]
    ].copy()

    cal = api.calibrate_cell_assignment(
        model, legacy, max_error=0.05, min_cells=10, min_barcodes=2
    )
    assert cal.ood_thresholds == {}
    with pytest.raises(ValueError, match="diagnostic columns"):
        api.calibrate_cell_assignment(
            model,
            legacy,
            max_error=0.05,
            min_cells=10,
            min_barcodes=2,
            ood_mode="expression_fit",
        )


def test_ood_calibration_validation_rejects_invalid_args():
    g = grouping(dual=False)
    options = api.CellAssignmentOptions(method="logistic")
    design = api.prepare_cell_assignment(g, options=options)
    oof = _heldout_barcode_oof(design, g)
    model = design.fit()

    with pytest.raises(ValueError, match="ood_mode"):
        api.calibrate_cell_assignment(model, oof, ood_mode="bad_mode")
    for bad_q in (0.0, 1.0, -0.1, True):
        with pytest.raises(ValueError, match="ood_quantile"):
            api.calibrate_cell_assignment(model, oof, ood_quantile=bad_q)
    with pytest.raises(ValueError, match="ood_thresholds"):
        api.CellAssignmentCalibration(
            model.signature, {2: 0.0}, ood_thresholds={"unknown_metric": 1.0}
        )
    with pytest.raises(ValueError, match="ood_thresholds"):
        api.CellAssignmentCalibration(
            model.signature, {2: 0.0}, ood_thresholds={"expression_deviance": -1.0}
        )


def test_uninformative_cells_have_no_evidence_preference():
    g = replace(grouping(), groups=np.array([2] + [7] * 7))
    m = g.fit_cell_assigner(options=api.CellAssignmentOptions(prior="cell_frequency"))
    o = m.project(targets(g))
    empty = replace(o, expression=o.expression * 0)
    tbl = m.predict(empty, decision="selective").table()
    assert (tbl["preference"] == 0).all()
    assert (tbl["evidence_preference"] == 0).all()
    assert (tbl["runner_up"] == 0).all()
    assert (~tbl["prior_changed_preference"]).all()


def test_calibration_scales_to_large_cohorts():
    from time import perf_counter

    m = grouping().fit_cell_assigner()
    rng = np.random.default_rng(7)
    n_cells = 50_000
    margins = rng.uniform(0.05, 10.0, size=n_cells)
    true_grp = np.where(margins > 1.5, 2, 7)
    df_big = pd.DataFrame(
        {
            "cell_id": [f"c{i}" for i in range(n_cells)],
            "preference": np.full(n_cells, 2, dtype=int),
            "margin": margins,
            "informative": np.ones(n_cells, dtype=bool),
            "true_group": true_grp,
            "barcode": np.where(np.arange(n_cells) % 2 == 0, "B0", "B1"),
        }
    )
    t0 = perf_counter()
    cal = api.calibrate_cell_assignment(
        m, df_big, max_error=0.05, min_cells=20, min_barcodes=2, ood_mode="none"
    )
    elapsed = perf_counter() - t0
    assert elapsed < 3.0, f"calibration took too long: {elapsed:.2f}s"
    assert 2 in cal.thresholds
    assert 0.5 < cal.thresholds[2] < 2.0


def test_design_calibrate_and_assign_cells_calibrate_flag():
    g = grouping(dual=True)
    design = api.prepare_cell_assignment(g)

    # Stratified K-fold OOF and exact leave-one-barcode-out (n_folds=None)
    oof_k = design.out_of_fold_predictions(n_folds=4, seed=7)
    oof_loo = design.out_of_fold_predictions(n_folds=None)
    for oof in (oof_k, oof_loo):
        assert len(oof) == len(design.observations.cell_ids)
        assert not oof["cell_id"].duplicated().any()
        assert (oof["true_group"] == oof["preference"]).mean() > 0.90

    # Single-barcode clone stays in training across folds and is omitted from OOF
    g_one_bc = replace(g, groups=np.array([2, 0, 0, 0, 7, 7, 7, 7]))
    d_one = api.prepare_cell_assignment(g_one_bc)
    oof_one = d_one.out_of_fold_predictions(n_folds=2)
    assert set(oof_one["true_group"]) == {7}
    assert len(oof_one) == 80

    # No multi-barcode clones -> clear ValueError
    g_singletons = replace(g, groups=np.array([2, 0, 0, 0, 7, 0, 0, 0]))
    with pytest.raises(ValueError, match="multiple barcodes"):
        api.prepare_cell_assignment(g_singletons).out_of_fold_predictions()

    # Invalid n_folds guards
    for bad in (1, True):
        with pytest.raises(ValueError, match="n_folds"):
            design.out_of_fold_predictions(n_folds=bad)

    # Built-in design.calibrate() + one-step assign_cells(..., calibrate=True)
    cal = design.calibrate(max_error=0.05, min_cells=10, min_barcodes=2)
    model = design.fit()
    assert cal.signature == model.signature
    assert set(cal.ood_thresholds) == {
        "expression_deviance",
        "expression_chi2",
    }
    res_cal = model.predict(targets(g), calibration=cal)
    assert (res_cal.table().group > 0).mean() > 0.85

    res_method = g.assign_cells(
        targets(g), calibrate=True, min_cells=10, min_barcodes=2
    )
    res_func = api.assign_cells(
        g, targets(g), calibrate=True, min_cells=10, min_barcodes=2
    )
    pd.testing.assert_frame_equal(res_method.table(), res_cal.table())
    pd.testing.assert_frame_equal(res_func.table(), res_cal.table())

    with pytest.raises(ValueError, match="not both"):
        g.assign_cells(targets(g), calibrate=True, calibration=cal)
    with pytest.raises(ValueError, match="selective"):
        g.assign_cells(targets(g), calibrate=True, decision="maximum_score")


def _write_run(g, path):
    g.calls.prepared.write(path / "preprocessing/prepared.h5")
    g.save(path / "inference", plots=False)
    return path


def _assign_cli(run, out, *args):
    from barcodecnv.cli import main

    return main(
        ["assign-cells", "--results", str(run), "--out", str(out), *map(str, args)]
    )


def _write_cohort(path, bundle, query):
    import anndata as ad

    counts = sparse.hstack([bundle.expression, query.counts], format="csc")
    cells = (*bundle.cell_ids, *query.cells)
    ad.AnnData(
        X=counts.T.tocsr(),
        obs=pd.DataFrame(
            {"total": np.r_[bundle.libraries, query.libraries]}, index=list(cells)
        ),
        var=pd.DataFrame(index=list(bundle.gene_ids)),
    ).write_h5ad(path)
    return path


def test_assign_cells_cli_selective_maximum_score_and_anndata(tmp_path):
    import anndata as ad

    g = grouping(dual=False)
    b = g.calls.prepared.bundle
    tgt = targets(g)
    truth = dict(zip(tgt.cells, np.where(b.membership < 4, 2, 7)))

    h5ad_in = _write_cohort(tmp_path / "cohort.h5ad", b, tgt)

    run_dir = _write_run(g, tmp_path / "run")
    source = ["--anndata", h5ad_in, "--library-size-key", "total"]
    inference = run_dir / "inference"
    prepared = run_dir / "preprocessing/prepared.h5"
    sel_out = tmp_path / "cli_selective"
    assert (
        _assign_cli(
            inference, sel_out, "--prepared", prepared, *source, "--min-cells", 10
        )
        == 0
    )
    assert (sel_out / "assignment.h5").is_file()
    assert (sel_out / "assignments.tsv").is_file()
    loaded = api.CellAssignmentResult.load(sel_out)
    assert loaded.decision == "selective"
    assert loaded.calibration is not None
    tbl = loaded.table()
    assert not set(tbl["cell_id"]).intersection(b.cell_ids)
    assert len(tbl) == len(tgt.cells)
    assert (tbl["group"] > 0).mean() > 0.85
    acc = (
        tbl.loc[tbl["group"] > 0, "group"]
        == tbl.loc[tbl["group"] > 0, "cell_id"].map(truth)
    ).mean()
    assert acc > 0.90

    # Discover the prepared bundle and annotate a subset of the original cohort.
    subset_cells = list(tgt.cells[:25])
    cells_file = tmp_path / "subset.txt"
    cells_file.write_text("\n".join(subset_cells) + "\n", encoding="utf-8")

    h5ad_out = tmp_path / "cohort_assigned.h5ad"

    max_out = tmp_path / "cli_max"
    assert (
        _assign_cli(
            run_dir,
            max_out,
            *source,
            "--cells",
            cells_file,
            "--decision",
            "maximum_score",
            "--anndata-out",
            h5ad_out,
        )
        == 0
    )
    max_tbl = pd.read_csv(max_out / "assignments.tsv", sep="\t")
    assert list(max_tbl["cell_id"]) == subset_cells
    annotated = ad.read_h5ad(h5ad_out)
    assert "barcodecnv_clone" in annotated.obs.columns
    assert int((annotated.obs["barcodecnv_source"] == "inferred").sum()) == 25
    assert int(
        (annotated.obs["barcodecnv_source"] == "barcode_reference").sum()
    ) == len(b.cell_ids)

    assert _assign_cli(inference, tmp_path / "missing_prepared", *source) == 1
    assert (
        _assign_cli(
            run_dir,
            tmp_path / "missing_anndata",
            "--matrix",
            tmp_path,
            "--anndata-out",
            tmp_path / "err.h5ad",
        )
        == 1
    )
    assert (
        _assign_cli(
            run_dir, tmp_path / "existing_output", *source, "--anndata-out", h5ad_out
        )
        == 1
    )
    assert _assign_cli(run_dir, tmp_path / "bad_folds", *source, "--n-folds", 1) == 1


def test_assign_cells_cli_atomic_anndata_export(tmp_path):
    g = grouping(dual=False)
    h5ad_in = _write_cohort(
        tmp_path / "cohort.h5ad", g.calls.prepared.bundle, targets(g)
    )
    run = _write_run(g, tmp_path / "run")
    out = tmp_path / "assignment"
    h5ad_out = tmp_path / "assigned.h5ad"

    def assign(source, annotated):
        return _assign_cli(
            run,
            out,
            "--anndata",
            source,
            "--library-size-key",
            "total",
            "--min-cells",
            10,
            "--anndata-out",
            annotated,
        )

    assert assign(h5ad_in, out / "assignment.h5") == 1
    assert not (out / "assignment.h5").exists()
    assert assign(tmp_path / "missing.h5ad", h5ad_out) == 1
    assert not (out / "assignment.h5").exists()
    assert not (out / "assignments.tsv").exists()
    assert assign(h5ad_in, h5ad_out) == 0
    assert (out / "assignment.h5").is_file()
    assert h5ad_out.is_file()


def test_assign_cells_cli_includes_group_zero_targets(tmp_path):
    g = replace(grouping(dual=False), groups=np.array([0, 2, 2, 2, 7, 7, 7, 7]))
    b = g.calls.prepared.bundle
    target = targets(g)
    cohort = _write_cohort(tmp_path / "cohort.h5ad", b, target)
    run = _write_run(g, tmp_path / "run")
    out = tmp_path / "assignment"
    assert _assign_cli(run, out, "--anndata", cohort, "--min-cells", 10) == 0
    assigned = pd.read_csv(out / "assignments.tsv", sep="\t")
    group_zero = [cid for cid, mem in zip(b.cell_ids, b.membership) if mem == 0]
    assert list(assigned["cell_id"]) == group_zero + list(target.cells)


def test_assign_cells_output_guards_and_anndata_staging_recovery(tmp_path, monkeypatch):
    import anndata as ad

    g = grouping(dual=False)
    b = g.calls.prepared.bundle
    tgt = targets(g)
    h5ad_in = _write_cohort(tmp_path / "cohort.h5ad", b, tgt)

    run = _write_run(g, tmp_path / "run")

    def _run_cli(out_dir, *, anndata_out=None):
        args = ["--anndata", h5ad_in, "--library-size-key", "total", "--min-cells", 10]
        if anndata_out is not None:
            args.extend(["--anndata-out", anndata_out])
        return _assign_cli(run, out_dir, *args)

    # 1. Parent of --anndata-out is a regular file -> fails cleanly, retry with same --out succeeds.
    file_parent = tmp_path / "not_a_dir"
    file_parent.write_text("blocker\n", encoding="utf-8")
    out_parent_fail = tmp_path / "out_parent_fail"
    assert _run_cli(out_parent_fail, anndata_out=file_parent / "assigned.h5ad") == 1
    assert not out_parent_fail.exists()

    fixed_h5ad = tmp_path / "fixed_assigned.h5ad"
    assert _run_cli(out_parent_fail, anndata_out=fixed_h5ad) == 0
    assert (out_parent_fail / "assignment.h5").is_file()
    assert (out_parent_fail / "assignments.tsv").is_file()
    assert fixed_h5ad.is_file()

    # 2. Simulated write_h5ad failure (even when --anndata-out is nested inside --out) leaves --out clean.
    out_write_fail = tmp_path / "out_write_fail"
    nested_h5ad = out_write_fail / "sub" / "assigned.h5ad"

    def _boom_write_h5ad(self, filename, *args, **kwargs):
        raise OSError("disk full during write_h5ad")

    with monkeypatch.context() as mp:
        mp.setattr(ad.AnnData, "write_h5ad", _boom_write_h5ad)
        assert _run_cli(out_write_fail, anndata_out=nested_h5ad) == 1
    assert not out_write_fail.exists()
    assert _run_cli(out_write_fail, anndata_out=nested_h5ad) == 0
    assert (out_write_fail / "assignment.h5").is_file()
    assert (out_write_fail / "assignments.tsv").is_file()
    assert nested_h5ad.is_file()

    # 3. Simulated publish_staged_file failure after result.save(out) rolls back assignment outputs.
    out_pub_fail = tmp_path / "out_pub_fail"
    pub_h5ad = tmp_path / "pub_assigned.h5ad"

    def _boom_publish(staged, target, *, label="file", fsync=True):
        raise OSError("failed to link AnnData")

    with monkeypatch.context() as mp:
        mp.setattr("barcodecnv.cli.publish_staged_file", _boom_publish)
        assert _run_cli(out_pub_fail, anndata_out=pub_h5ad) == 1
    assert not out_pub_fail.exists()
    assert not pub_h5ad.exists()
    assert _run_cli(out_pub_fail, anndata_out=pub_h5ad) == 0
    assert (out_pub_fail / "assignment.h5").is_file()
    assert (out_pub_fail / "assignments.tsv").is_file()
    assert pub_h5ad.is_file()

    # 4. Existing assignments.tsv or non-empty directory is rejected without overwriting.
    tsv_only_dir = tmp_path / "tsv_only"
    tsv_only_dir.mkdir()
    tsv_only_file = tsv_only_dir / "assignments.tsv"
    tsv_only_file.write_text("sentinel\n", encoding="utf-8")

    res = api.assign_cells(g, tgt, calibrate=True, min_cells=10, min_barcodes=2)
    with pytest.raises(FileExistsError):
        res.save(tsv_only_dir)
    assert tsv_only_file.read_text(encoding="utf-8") == "sentinel\n"
    assert not (tsv_only_dir / "assignment.h5").exists()

    assert _run_cli(tsv_only_dir) == 1
    assert tsv_only_file.read_text(encoding="utf-8") == "sentinel\n"
    assert not (tsv_only_dir / "assignment.h5").exists()

    other_dir = tmp_path / "other_nonempty"
    other_dir.mkdir()
    note = other_dir / "notes.txt"
    note.write_text("keep\n", encoding="utf-8")
    assert _run_cli(other_dir) == 1
    assert note.read_text(encoding="utf-8") == "keep\n"
    assert not (other_dir / "assignment.h5").exists()
    assert not (other_dir / "assignments.tsv").exists()


def test_assign_cells_skips_training_cells_and_rejects_explicit_overlap():
    g = grouping()
    expression = g.calls.prepared.to_expression()
    with pytest.raises(ValueError, match="overlap"):
        g.assign_cells(expression)
    g = replace(g, groups=np.array([0, 2, 2, 2, 7, 7, 7, 7]))
    result = g.assign_cells(expression, decision="maximum_score")
    assert tuple(result.table().cell_id) == expression.cells[:20]
    with pytest.raises(ValueError, match="overlap"):
        g.assign_cells(expression, cells=expression.cells)


@pytest.mark.parametrize("source", ["--matrix", "--outs"])
def test_assign_cells_cli_10x_without_bam(tmp_path, source):
    from scipy.io import mmwrite

    g = grouping()
    run = _write_run(g, tmp_path / "run")
    target = targets(g)
    matrix = tmp_path / "filtered_feature_bc_matrix"
    matrix.mkdir()
    mmwrite(matrix / "matrix.mtx", target.counts)
    (matrix / "features.tsv").write_text(
        "".join(f"{gene}\t{gene}\tGene Expression\n" for gene in target.genes)
    )
    (matrix / "barcodes.tsv").write_text("".join(f"{cell}\n" for cell in target.cells))
    out = tmp_path / "assigned"
    cells = tmp_path / "cells"
    args = [
        source,
        matrix if source == "--matrix" else tmp_path,
        "--cells",
        cells,
        "--decision",
        "maximum_score",
    ]
    cells.write_text("unknown\n")
    assert _assign_cli(run, out, *args) == 1
    assert not out.exists()
    cells.write_text("\n".join(target.cells[::-1]))
    assert _assign_cli(run, out, *args) == 0
    expected = g.assign_cells(
        api.from_10x(matrix), cells=target.cells[::-1], decision="maximum_score"
    )
    pd.testing.assert_frame_equal(
        api.CellAssignmentResult.load(out).table(), expected.table()
    )
