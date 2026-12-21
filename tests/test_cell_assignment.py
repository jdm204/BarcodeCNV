"""Assignment is conditional, target-independent and allowed to abstain."""

from dataclasses import replace

import h5py
import numpy as np
import pandas as pd
import pytest
from _helpers import cell_assignment_grouping as grouping
from _helpers import cell_assignment_targets as targets
from scipy import sparse
from scipy.stats import betabinom, nbinom

from barcodecnv import api
from barcodecnv.prep.evidence import prepared_from_bundle
from barcodecnv.prep.measured_alleles import DerivedAlleles


@pytest.mark.parametrize("channel", ["expression", "allele", "joint"])
def test_recovery_abstention_and_no_source_mutation(channel):
    g = grouping()
    original = g.groups.copy()
    options = api.CellAssignmentOptions(method="logistic", channel=channel)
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


def test_ood_deviance_matches_nb_and_betabinom_distributions():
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

    au = p["allele_use"]
    n = o.allele_total[:, au]
    a = o.haplotype[:, au]
    prob = p["fraction"][ci][:, au]
    conc = np.maximum(1.0 / p["rho"][ci][:, au] - 1.0, 1e-3)
    ll_al = betabinom.logpmf(a, n, prob * conc, (1.0 - prob) * conc)
    p_hat = np.clip(np.divide(a, np.maximum(n, 1.0)), 1e-6, 1.0 - 1e-6)
    ll_al_sat = betabinom.logpmf(a, n, p_hat * conc, (1.0 - p_hat) * conc)
    has_reads = n > 0
    expected_al_dev = np.where(has_reads, 2.0 * np.maximum(ll_al_sat - ll_al, 0.0), 0.0)
    expected_al_dev = expected_al_dev.sum(axis=1) / has_reads.sum(axis=1)
    np.testing.assert_allclose(tbl["allele_deviance"], expected_al_dev, atol=1e-9)


def test_channel_auto_resolves_for_counts_only_and_dual_and_explicit_fails_closed():
    g_counts = grouping(False)
    m_counts = g_counts.fit_cell_assigner()
    assert m_counts.options.method == "logistic"
    assert m_counts.options.channel == "expression"
    assert (m_counts.predict(targets(g_counts)).table().preference > 0).all()

    g_dual = grouping(True)
    m_dual = g_dual.fit_cell_assigner()
    assert m_dual.options.channel == "joint"

    for explicit in ("allele", "joint"):
        with pytest.raises(ValueError, match="raw variant"):
            g_counts.fit_cell_assigner(
                options=api.CellAssignmentOptions(channel=explicit)
            )

    counts_target = replace(targets(g_dual), measured_alleles=None)
    auto_res = api.assign_cells(
        g_dual,
        counts_target,
        calibrate=True,
        min_cells=10,
        min_barcodes=2,
    )
    assert auto_res.model.options.channel == "expression"
    assert (auto_res.table().group > 0).mean() > 0.85

    explicit_res = g_dual.assign_cells(
        counts_target,
        options=api.CellAssignmentOptions(channel="joint"),
        calibrate=True,
        min_cells=10,
        min_barcodes=2,
    )
    assert set(explicit_res.table().reason) == {"incomplete_features"}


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
    empty = replace(
        o,
        expression=o.expression * 0,
        haplotype=o.haplotype * 0,
        allele_total=o.allele_total * 0,
    )
    policy = api.CellAssignmentCalibration(m.signature, {2: 0, 7: 0})
    r = m.predict(empty, calibration=policy)
    assert (r.table().group == 0).all() and (r.table().preference == 0).all()
    assert (r.table().reason == "no_informative_observations").all()
    parameters = {k: v.copy() for k, v in m.parameters.items()}
    for k in ("classifier_expression_weights", "classifier_allele_weights"):
        parameters[k][:, 1] = parameters[k][:, 0]
    parameters["classifier_intercept"][1] = parameters["classifier_intercept"][0]
    same = replace(m, parameters=parameters).predict(o, calibration=policy)
    assert (same.table().group == 0).all() and (same.table().reason == "tied").all()


def test_exact_identity_orientation_missing_features_and_cell_order():
    g = grouping()
    m = g.fit_cell_assigner()
    target = targets(g)
    expected = m.project(target)
    # Arbitrary row and column orders do not change evidence.
    ix = np.arange(len(target.expression.genes))[::-1]
    ci = np.arange(len(target.cell_ids))[::-1]
    ex = target.expression
    ex = api.ExpressionInput(
        ex.counts[ix][:, ci],
        tuple(ex.genes[i] for i in ix),
        tuple(ex.cells[i] for i in ci),
        ex.libraries[ci],
    )
    raw = target.measured_alleles
    vi = np.arange(len(raw.records))[::-1]
    raw = replace(
        raw,
        cell_ids=ex.cells,
        records=tuple(raw.records[i] for i in vi),
        ref=raw.ref[vi][:, ci],
        alt=raw.alt[vi][:, ci],
    )
    reordered = replace(target, expression=ex, measured_alleles=raw)
    observed = m.project(reordered, cells=target.cell_ids)
    for k in ("expression", "haplotype", "allele_total"):
        np.testing.assert_array_equal(getattr(expected, k), getattr(observed, k))
    # Wrong REF/ALT at the same coordinate disables the affected allele feature.
    records = list(target.measured_alleles.records)
    r = list(records[0])
    r[3] = "C"
    records[0] = tuple(r)
    wrong = replace(
        target,
        measured_alleles=replace(target.measured_alleles, records=tuple(records)),
    )
    assert not m.project(wrong).allele_available[0]
    # Missing gene disables its complete regional feature, not a fake zero.
    ex = target.expression
    missing = api.ExpressionInput(ex.counts[1:], ex.genes[1:], ex.cells, ex.libraries)
    assert not m.project(replace(target, expression=missing)).expression_available[0]
    # Target phase is deliberately irrelevant; source orientation is authoritative.
    opposite = DerivedAlleles(
        np.arange(60), np.ones(60, bool), np.ones(60), ("test",) * 60
    )
    np.testing.assert_array_equal(
        m.project(replace(target, allele_derivation=opposite)).haplotype,
        expected.haplotype,
    )


def test_phase_flips_are_applied_to_both_source_and_target():
    g = grouping()
    other = replace(
        g, calls=replace(g.calls, shared_phase=np.zeros_like(g.calls.shared_phase))
    )
    a = api.prepare_cell_assignment(g)
    b = api.prepare_cell_assignment(other)
    np.testing.assert_array_equal(
        b.observations.haplotype, a.observations.allele_total - a.observations.haplotype
    )
    np.testing.assert_array_equal(
        b.schema.project(targets(g)).haplotype, b.observations.haplotype
    )
    np.testing.assert_allclose(
        a.fit().predict(targets(g)).scores,
        b.fit().predict(targets(g)).scores,
        atol=1e-8,
    )


def test_5mb_subdivision_has_unique_genes_and_variants():
    g = grouping()
    a = api.prepare_cell_assignment(g)
    assert len(a.schema.regions) >= 8
    assert len(a.schema.genes) == len(set(a.schema.genes))
    assert len(a.schema.variants) == len(set(a.schema.variants))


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
    assert 7 not in policy.thresholds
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
        {"channel": "cn"},
        {"pooling": "clone"},
        {"min_genes": 0},
        {"min_source_alleles": True},
        {"phase_confidence": 0.5},
        {"min_het": float("nan")},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        api.CellAssignmentOptions(**kwargs)


def test_incomplete_target_schema_keeps_scores_but_not_calibrated_decisions():
    g = grouping()
    m = g.fit_cell_assigner()
    target = replace(targets(g), measured_alleles=None)
    policy = api.CellAssignmentCalibration(m.signature, {2: 0, 7: 0})
    r = m.predict(target, calibration=policy)
    assert (r.table().preference > 0).all()
    assert (r.table().group == 0).all()
    assert set(r.table().reason) == {"incomplete_features"}
    expression = g.fit_cell_assigner(
        options=api.CellAssignmentOptions(channel="expression")
    )
    policy = api.CellAssignmentCalibration(expression.signature, {2: 0, 7: 0})
    assert (expression.predict(target, calibration=policy).table().group > 0).all()


def test_expression_policy_compatible_with_joint_feature_design():
    g = grouping()
    options = api.CellAssignmentOptions(channel="expression")
    design = api.prepare_cell_assignment(g)
    a = design.fit(options=options)
    b = g.fit_cell_assigner(options=options)
    assert a.signature == b.signature
    np.testing.assert_array_equal(
        a.predict(targets(g)).scores, b.predict(targets(g)).scores
    )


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
    with pytest.raises(ValueError, match="exceed"):
        replace(o, haplotype=o.allele_total + 1)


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
    empty = replace(
        o,
        expression=o.expression * 0,
        haplotype=o.haplotype * 0,
        allele_total=o.allele_total * 0,
    )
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
    empty = replace(
        o,
        expression=o.expression * 0,
        haplotype=o.haplotype * 0,
        allele_total=o.allele_total * 0,
    )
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


def test_ood_calibration_rejects_expression_and_allele_outliers(tmp_path):
    g = grouping(dual=True)
    options = api.CellAssignmentOptions(method="logistic", channel="joint")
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
        "allele_deviance",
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

    # Strongly flipped alleles (foreign donor / discordant BAF) rejected as ood_allele
    obs_al_ood = replace(obs, haplotype=obs.allele_total - obs.haplotype)
    res_a = model.predict(obs_al_ood, calibration=cal_auto)
    assert (res_a.table().group == 0).all()
    assert "ood_allele" in set(res_a.table().reason)

    # Simultaneously perturbed expression + alleles -> ood_joint
    obs_both_ood = replace(obs_expr_ood, haplotype=obs.allele_total - obs.haplotype)
    res_b = model.predict(obs_both_ood, calibration=cal_auto)
    assert (res_b.table().group == 0).all()
    assert "ood_joint" in set(res_b.table().reason)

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
    options = api.CellAssignmentOptions(method="logistic", channel="expression")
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


def test_measured_zero_expression_with_valid_library_triggers_ood_expression():
    """Zero observed counts across measured features with valid library must be scored."""
    g = grouping(dual=True)
    options = api.CellAssignmentOptions(method="logistic", channel="joint")
    design = api.prepare_cell_assignment(g, options=options)
    oof = _heldout_barcode_oof(design, g)
    model = design.fit()
    cal = api.calibrate_cell_assignment(
        model, oof, max_error=0.05, min_cells=10, min_barcodes=2, ood_quantile=0.95
    )

    obs = model.project(targets(g))
    # Zero counts across measured expression features, valid library > 0, strong alleles
    zero_expr = replace(obs, expression=obs.expression * 0)
    res_zero = model.predict(zero_expr, calibration=cal)
    tbl_zero = res_zero.table()
    assert np.isfinite(tbl_zero["expression_deviance"]).all()
    assert (
        tbl_zero["expression_deviance"] > cal.ood_thresholds["expression_deviance"]
    ).all()
    assert (tbl_zero["group"] == 0).all()
    assert set(tbl_zero["reason"]) == {"ood_expression"}

    # Unknown/zero library size keeps expression_deviance NaN (does not fabricate deviance)
    zero_lib = replace(zero_expr, libraries=obs.libraries * 0)
    tbl_zlib = model.predict(zero_lib, calibration=cal).table()
    assert tbl_zlib["expression_deviance"].isna().all()


def test_ood_calibration_backward_compatible_with_legacy_prediction_table():
    g = grouping(dual=False)
    options = api.CellAssignmentOptions(method="logistic", channel="expression")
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
    options = api.CellAssignmentOptions(method="logistic", channel="expression")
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


def test_missing_shared_phase_does_not_cancel_opposite_oriented_snps():
    """physical_phase_used alone must not fabricate phase=1.0 across opposite-oriented SNPs."""
    g = grouping(dual=True)
    p = g.calls.prepared
    b = p.bundle
    # Flip half of the SNPs in every bin so raw orientation cancels imbalance without phase
    flip = np.arange(60) % 2 == 1
    h1_flipped = b.h1.toarray()
    h2_flipped = b.h2.toarray()
    h1_new = np.where(flip[:, None], h2_flipped, h1_flipped)
    h2_new = np.where(flip[:, None], h1_flipped, h2_flipped)
    m_flipped = replace(
        p.measured_alleles,
        ref=sparse.csc_matrix(h1_new),
        alt=sparse.csc_matrix(h2_new),
    )
    b_flipped = replace(b, h1=sparse.csc_matrix(h1_new), h2=sparse.csc_matrix(h2_new))
    p_flipped = replace(
        prepared_from_bundle(b_flipped, kind="dual"),
        measured_alleles=m_flipped,
        allele_derivation=p.allele_derivation,
    )

    # With genuine per-locus shared_phase (0 for flipped, 1 for unflipped) -> 100% accuracy
    true_phase = np.where(flip, 0.0, 1.0)
    g_phased = replace(
        g, calls=replace(g.calls, prepared=p_flipped, shared_phase=true_phase)
    )
    opts = api.CellAssignmentOptions(channel="allele")
    m = g_phased.fit_cell_assigner(options=opts)
    r = m.predict(targets(g_phased), decision="maximum_score")
    truth = np.where(b.membership < 4, 2, 7)
    assert (r.table().preference.to_numpy() == truth).mean() == 1.0

    # Without shared_phase (even if physical_phase_used=True) -> explicit allele fails, auto falls back to expression
    g_unphased = replace(
        g,
        calls=replace(
            g.calls,
            prepared=p_flipped,
            shared_phase=None,
            phase_paths=None,
            metadata={**g.calls.metadata, "physical_phase_used": True},
        ),
    )
    with pytest.raises(ValueError, match="raw variant"):
        api.prepare_cell_assignment(g_unphased, options=opts)
    assert api.prepare_cell_assignment(g_unphased).options.channel == "expression"


def test_scalability_uninformative_cells_and_phase_frontier_cap():
    """Covers O(N log N) calibration, uninformative cell zero-leaks, and frontier-capped elimination."""
    from dataclasses import replace
    from time import perf_counter

    from barcodecnv import api
    from barcodecnv.cells.cell_assignment import calibrate_cell_assignment
    from barcodecnv.prep.molecule_counting import eliminate

    # 1. Physical phase elimination caps frontier on pathological 26-SNP spliced alignment (no OOM!)
    n_sites = 28
    prior = np.tile(np.log([0.99, 0.01]), (n_sites - 1, 1))
    # One ultra-long spliced factor spanning 26 SNPs + local adjacent factors
    long_pat = tuple((i, 0) for i in range(0, 26))
    local_pats = [(((i, 0), (i + 1, 0)), 5) for i in range(n_sites - 1)]
    post, max_f = eliminate(prior, [(long_pat, 1), *local_pats], max_frontier=12)
    assert post.shape == (n_sites - 1, 2)
    assert np.isfinite(post).all()
    assert max_f <= 12

    # 2. Uninformative zero-count cells do not leak clones[0] into evidence_preference / runner_up / prior_changed
    g = replace(grouping(), groups=np.array([2] + [7] * 7))
    m = g.fit_cell_assigner(options=api.CellAssignmentOptions(prior="cell_frequency"))
    o = m.project(targets(g))
    empty = replace(
        o,
        expression=o.expression * 0,
        haplotype=o.haplotype * 0,
        allele_total=o.allele_total * 0,
    )
    tbl = m.predict(empty, decision="selective").table()
    assert (tbl["preference"] == 0).all()
    assert (tbl["evidence_preference"] == 0).all()
    assert (tbl["runner_up"] == 0).all()
    assert (~tbl["prior_changed_preference"]).all()

    # 3. O(N log N) calibrate_cell_assignment handles 50,000 cells in < 1 second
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
    cal = calibrate_cell_assignment(
        m, df_big, max_error=0.05, min_cells=20, min_barcodes=2, ood_mode="none"
    )
    elapsed = perf_counter() - t0
    assert elapsed < 3.0, f"calibration took too long: {elapsed:.2f}s"
    assert 2 in cal.thresholds
    assert 0.5 < cal.thresholds[2] < 2.0


def test_design_calibrate_and_assign_cells_calibrate_flag():
    g = grouping(dual=True)
    design = api.prepare_cell_assignment(g)
    assert design.options.channel == "joint"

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
        "allele_deviance",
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


def test_assign_cells_cli_selective_maximum_score_and_anndata(tmp_path):
    import anndata as ad

    from barcodecnv.cells.cell_evidence import PreparedCellEvidence
    from barcodecnv.cli import main

    g = grouping(dual=False)
    b = g.calls.prepared.bundle
    tgt = targets(g)
    truth = dict(zip(tgt.cell_ids, np.where(b.membership < 4, 2, 7)))

    combined_counts = sparse.hstack([b.expression, tgt.expression.counts], format="csc")
    combined_cells = (*b.cell_ids, *tgt.expression.cells)
    combined_libs = np.r_[b.libraries, tgt.expression.libraries]
    ce_dir = tmp_path / "cell_evidence"
    PreparedCellEvidence(
        api.ExpressionInput(combined_counts, b.gene_ids, combined_cells, combined_libs)
    ).write(ce_dir)

    run_dir = tmp_path / "run_out"
    prep_path = run_dir / "preprocessing/prepared.h5"
    g.calls.prepared.write(prep_path)
    g.save(run_dir / "inference", plots=False)

    # 1. Standalone infer dir + explicit --prepared with default selective calibration
    sel_out = tmp_path / "cli_selective"
    rc = main(
        [
            "assign-cells",
            "--results",
            str(run_dir / "inference"),
            "--prepared",
            str(prep_path),
            "--cell-evidence",
            str(ce_dir),
            "--min-cells",
            "10",
            "--min-barcodes",
            "2",
            "--out",
            str(sel_out),
        ]
    )
    assert rc == 0
    assert (sel_out / "assignment.h5").is_file()
    assert (sel_out / "assignments.tsv").is_file()
    loaded = api.CellAssignmentResult.load(sel_out)
    assert loaded.decision == "selective"
    assert loaded.calibration is not None
    assert loaded.model.options.channel == "expression"
    tbl = loaded.table()
    assert not set(tbl["cell_id"]).intersection(b.cell_ids)
    assert len(tbl) == len(tgt.cell_ids)
    assert (tbl["group"] > 0).mean() > 0.85
    acc = (
        tbl.loc[tbl["group"] > 0, "group"]
        == tbl.loc[tbl["group"] > 0, "cell_id"].map(truth)
    ).mean()
    assert acc > 0.90

    # 2. run_dir auto-discovery + --cells subset + --decision maximum_score + AnnData annotation
    subset_cells = list(tgt.cell_ids[:25])
    cells_file = tmp_path / "subset.txt"
    cells_file.write_text("\n".join(subset_cells) + "\n", encoding="utf-8")

    h5ad_in = tmp_path / "cohort.h5ad"
    h5ad_out = tmp_path / "cohort_assigned.h5ad"
    ad.AnnData(
        X=combined_counts.T.tocsr(),
        obs=pd.DataFrame(index=list(combined_cells)),
        var=pd.DataFrame(index=list(b.gene_ids)),
    ).write_h5ad(h5ad_in)

    max_out = tmp_path / "cli_max"
    rc2 = main(
        [
            "assign-cells",
            "--results",
            str(run_dir),
            "--cell-evidence",
            str(ce_dir),
            "--cells",
            str(cells_file),
            "--decision",
            "maximum_score",
            "--anndata-in",
            str(h5ad_in),
            "--anndata-out",
            str(h5ad_out),
            "--out",
            str(max_out),
        ]
    )
    assert rc2 == 0
    max_tbl = pd.read_csv(max_out / "assignments.tsv", sep="\t")
    assert list(max_tbl["cell_id"]) == subset_cells
    annotated = ad.read_h5ad(h5ad_out)
    assert "barcodecnv_clone" in annotated.obs.columns
    assert int((annotated.obs["barcodecnv_source"] == "inferred").sum()) == 25
    assert int(
        (annotated.obs["barcodecnv_source"] == "barcode_reference").sum()
    ) == len(b.cell_ids)

    # 3. Validation errors return exit code 1
    assert (
        main(
            [
                "assign-cells",
                "--results",
                str(run_dir / "inference"),
                "--cell-evidence",
                str(ce_dir),
                "--out",
                str(tmp_path / "err1"),
            ]
        )
        == 1
    )
    assert (
        main(
            [
                "assign-cells",
                "--results",
                str(run_dir),
                "--cell-evidence",
                str(ce_dir),
                "--anndata-in",
                str(h5ad_in),
                "--out",
                str(tmp_path / "err2"),
            ]
        )
        == 1
    )
    assert (
        main(
            [
                "assign-cells",
                "--results",
                str(run_dir),
                "--cell-evidence",
                str(ce_dir),
                "--anndata-in",
                str(h5ad_in),
                "--anndata-out",
                str(h5ad_out),
                "--out",
                str(tmp_path / "err3"),
            ]
        )
        == 1
    )
    assert (
        main(
            [
                "assign-cells",
                "--results",
                str(run_dir),
                "--cell-evidence",
                str(ce_dir),
                "--n-folds",
                "1",
                "--out",
                str(tmp_path / "err4"),
            ]
        )
        == 1
    )


def test_auto_channel_falls_back_on_incompatible_snp_catalogue_and_reuses_calibration():
    g = grouping(dual=True)
    tgt = targets(g)
    joint_ref = api.assign_cells(g, tgt, calibrate=True, min_cells=10, min_barcodes=2)
    assert joint_ref.model.options.channel == "joint"
    assert (joint_ref.table()["group"] > 0).mean() > 0.85

    # Finding #1a: Changing just one required source SNP identity triggers expression fallback under auto
    from barcodecnv.prep.preprocessing_io import variant_key

    allele_use = joint_ref.model.parameters["allele_use"]
    required_snps = {
        v
        for v, vb in zip(
            joint_ref.model.schema.variants, joint_ref.model.schema.variant_bins
        )
        if allele_use[vb]
    }
    bad_idx = next(
        i
        for i, rec in enumerate(tgt.measured_alleles.records)
        if variant_key(rec) in required_snps
    )
    bad_records = list(tgt.measured_alleles.records)
    req_rec = list(bad_records[bad_idx])
    req_rec[3] = "T" if req_rec[3] != "T" else "C"
    bad_records[bad_idx] = tuple(req_rec)
    bad_snp_tgt = replace(
        tgt,
        measured_alleles=replace(tgt.measured_alleles, records=tuple(bad_records)),
    )
    res_bad = api.assign_cells(
        g, bad_snp_tgt, calibrate=True, min_cells=10, min_barcodes=2
    )
    assert res_bad.model.options.channel == "expression"
    assert (res_bad.table()["group"] > 0).mean() > 0.85

    # Finding #1b: Fully disjoint catalogue also falls back to expression under auto
    disjoint_records = tuple(
        (rec[0], str(int(rec[1]) + 50_000_000), *rec[2:])
        for rec in tgt.measured_alleles.records
    )
    disjoint_tgt = replace(
        tgt,
        measured_alleles=replace(tgt.measured_alleles, records=disjoint_records),
    )
    res_disjoint = api.assign_cells(
        g, disjoint_tgt, calibrate=True, min_cells=10, min_barcodes=2
    )
    assert res_disjoint.model.options.channel == "expression"
    assert (res_disjoint.table()["group"] > 0).mean() > 0.85

    # Finding #1c: Explicit channel="joint" keeps strict incomplete_features guard
    res_explicit = api.assign_cells(
        g,
        bad_snp_tgt,
        options=api.CellAssignmentOptions(channel="joint"),
        calibrate=True,
        min_cells=10,
        min_barcodes=2,
    )
    assert set(res_explicit.table()["reason"]) == {"incomplete_features"}

    # Finding #1d: Matched catalogue with zero reads on one cell stays joint (catalogue decides)
    zero_cell_ref = tgt.measured_alleles.ref.toarray()
    zero_cell_alt = tgt.measured_alleles.alt.toarray()
    zero_cell_ref[:, 0] = 0
    zero_cell_alt[:, 0] = 0
    zero_cell_tgt = replace(
        tgt,
        measured_alleles=replace(
            tgt.measured_alleles,
            ref=sparse.csc_matrix(zero_cell_ref),
            alt=sparse.csc_matrix(zero_cell_alt),
        ),
    )
    res_zero_cell = api.assign_cells(
        g, zero_cell_tgt, calibrate=True, min_cells=10, min_barcodes=2
    )
    assert res_zero_cell.model.options.channel == "joint"

    # Finding #2: Auto calibration can be reused directly on the same target (counts-only and bad catalogue)
    counts_tgt = replace(tgt, measured_alleles=None)
    first_counts = api.assign_cells(
        g, counts_tgt, calibrate=True, min_cells=10, min_barcodes=2
    )
    reused_counts = api.assign_cells(
        g, counts_tgt, calibration=first_counts.calibration
    )
    pd.testing.assert_frame_equal(reused_counts.table(), first_counts.table())

    reused_bad = api.assign_cells(g, bad_snp_tgt, calibration=res_bad.calibration)
    pd.testing.assert_frame_equal(reused_bad.table(), res_bad.table())

    with pytest.raises(ValueError, match="different"):
        api.assign_cells(g, counts_tgt, calibration=joint_ref.calibration)


def test_assign_cells_cli_atomic_anndata_export_and_group_zero_targets(tmp_path):
    import anndata as ad

    from barcodecnv.cells.cell_evidence import PreparedCellEvidence
    from barcodecnv.cli import main

    g = grouping(dual=False)
    b = g.calls.prepared.bundle
    tgt = targets(g)
    combined_counts = sparse.hstack([b.expression, tgt.expression.counts], format="csc")
    combined_cells = (*b.cell_ids, *tgt.expression.cells)
    combined_libs = np.r_[b.libraries, tgt.expression.libraries]
    ce_dir = tmp_path / "ce_atomic"
    PreparedCellEvidence(
        api.ExpressionInput(combined_counts, b.gene_ids, combined_cells, combined_libs)
    ).write(ce_dir)

    run_dir = tmp_path / "run_atomic"
    g.calls.prepared.write(run_dir / "preprocessing/prepared.h5")
    g.save(run_dir / "inference", plots=False)

    h5ad_in = tmp_path / "cohort.h5ad"
    ad.AnnData(
        X=combined_counts.T.tocsr(),
        obs=pd.DataFrame(index=list(combined_cells)),
        var=pd.DataFrame(index=list(b.gene_ids)),
    ).write_h5ad(h5ad_in)

    # Finding #3a: Overlapping --anndata-out <out>/assignment.h5 is rejected before writing anything
    out_overlap = tmp_path / "out_overlap"
    assert (
        main(
            [
                "assign-cells",
                "--results",
                str(run_dir),
                "--cell-evidence",
                str(ce_dir),
                "--min-cells",
                "10",
                "--min-barcodes",
                "2",
                "--anndata-in",
                str(h5ad_in),
                "--anndata-out",
                str(out_overlap / "assignment.h5"),
                "--out",
                str(out_overlap),
            ]
        )
        == 1
    )
    assert not (out_overlap / "assignment.h5").exists()

    # Finding #3b: Missing --anndata-in fails cleanly without writing assignment.h5, so retry succeeds
    out_retry = tmp_path / "out_retry"
    h5ad_out = tmp_path / "cohort_assigned.h5ad"
    assert (
        main(
            [
                "assign-cells",
                "--results",
                str(run_dir),
                "--cell-evidence",
                str(ce_dir),
                "--min-cells",
                "10",
                "--min-barcodes",
                "2",
                "--anndata-in",
                str(tmp_path / "missing.h5ad"),
                "--anndata-out",
                str(h5ad_out),
                "--out",
                str(out_retry),
            ]
        )
        == 1
    )
    assert not (out_retry / "assignment.h5").exists()
    assert not (out_retry / "assignments.tsv").exists()
    assert (
        main(
            [
                "assign-cells",
                "--results",
                str(run_dir),
                "--cell-evidence",
                str(ce_dir),
                "--min-cells",
                "10",
                "--min-barcodes",
                "2",
                "--anndata-in",
                str(h5ad_in),
                "--anndata-out",
                str(h5ad_out),
                "--out",
                str(out_retry),
            ]
        )
        == 0
    )
    assert (out_retry / "assignment.h5").is_file()
    assert h5ad_out.is_file()

    # Finding #5: Group-0 source barcode cells are NOT training cells and are scored by default
    g_zero = replace(g, groups=np.array([0, 2, 2, 2, 7, 7, 7, 7]))
    gz_run = tmp_path / "gz_run"
    g_zero.calls.prepared.write(gz_run / "preprocessing/prepared.h5")
    g_zero.save(gz_run / "inference", plots=False)
    ce_source_only = tmp_path / "ce_source_only"
    PreparedCellEvidence.from_prepared(g_zero.calls.prepared).write(ce_source_only)

    gz_out = tmp_path / "gz_assign"
    assert (
        main(
            [
                "assign-cells",
                "--results",
                str(gz_run),
                "--cell-evidence",
                str(ce_source_only),
                "--min-cells",
                "10",
                "--min-barcodes",
                "2",
                "--out",
                str(gz_out),
            ]
        )
        == 0
    )
    gz_tbl = pd.read_csv(gz_out / "assignments.tsv", sep="\t")
    expected_gz_cells = [cid for cid, mem in zip(b.cell_ids, b.membership) if mem == 0]
    assert list(gz_tbl["cell_id"]) == expected_gz_cells
    assert len(gz_tbl) == 20


def test_assign_cells_output_guards_and_anndata_staging_recovery(tmp_path, monkeypatch):
    import anndata as ad

    from barcodecnv.cells.cell_evidence import PreparedCellEvidence
    from barcodecnv.cli import main

    g = grouping(dual=False)
    b = g.calls.prepared.bundle
    tgt = targets(g)
    combined_counts = sparse.hstack([b.expression, tgt.expression.counts], format="csc")
    combined_cells = (*b.cell_ids, *tgt.expression.cells)
    combined_libs = np.r_[b.libraries, tgt.expression.libraries]
    ce_dir = tmp_path / "ce_guard"
    PreparedCellEvidence(
        api.ExpressionInput(combined_counts, b.gene_ids, combined_cells, combined_libs)
    ).write(ce_dir)

    run_dir = tmp_path / "run_guard"
    g.calls.prepared.write(run_dir / "preprocessing/prepared.h5")
    g.save(run_dir / "inference", plots=False)

    h5ad_in = tmp_path / "cohort.h5ad"
    ad.AnnData(
        X=combined_counts.T.tocsr(),
        obs=pd.DataFrame(index=list(combined_cells)),
        var=pd.DataFrame(index=list(b.gene_ids)),
    ).write_h5ad(h5ad_in)

    def _run_cli(out_dir, *, anndata_out=None):
        argv = [
            "assign-cells",
            "--results",
            str(run_dir),
            "--cell-evidence",
            str(ce_dir),
            "--min-cells",
            "10",
            "--min-barcodes",
            "2",
            "--out",
            str(out_dir),
        ]
        if anndata_out is not None:
            argv.extend(
                ["--anndata-in", str(h5ad_in), "--anndata-out", str(anndata_out)]
            )
        return main(argv)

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


def test_dual_infer_prepares_joint_features_without_boundary_phase():
    result = api.infer(grouping().calls.prepared)
    assert result.calls.shared_phase is None and result.calls.phase_paths is None
    assert result.metadata["shared_phase"] is not None
    auto = api.prepare_cell_assignment(result)
    assert auto.options.channel == "joint"
    assert auto.schema.variants
    for ch in ("joint", "allele"):
        design = api.prepare_cell_assignment(
            result, options=api.CellAssignmentOptions(channel=ch)
        )
        assert design.schema == auto.schema
        projected = design.schema.project(targets(result))
        np.testing.assert_array_equal(
            projected.haplotype, design.observations.haplotype
        )
        np.testing.assert_array_equal(
            projected.allele_total, design.observations.allele_total
        )


def test_relative_phase_composes_masked_links_and_resets_per_feature():
    from barcodecnv.core.numerics.cell_profiles import relative_phase

    switch = np.array([0.01, 0.99, 0.05, 0.50, 0.50, 0.01])
    transitions = np.log(
        np.array([[1 - switch, switch], [switch, 1 - switch]]).transpose(2, 0, 1)
    )
    probs = relative_phase(
        transitions,
        np.array([0, 0, 0, 0, 0, 1, 1]),
        np.array([True, False, True, True, True, True, True]),
        np.array([1, 100, 10, 2, 3, 5, 1]),
    )
    np.testing.assert_allclose(
        probs[[0, 2, 3, 4, 5, 6]], [0.0198, 1, 0.95, 0.5, 1, 0.99]
    )


def test_clone_shared_physical_switches_align_source_and_target():
    g = grouping()
    p = g.calls.prepared
    b = p.bundle
    # Adjacent SNPs have opposite source orientations within each chromosome.
    tr = np.tile(np.log([[0.001, 0.999], [0.999, 0.001]]), (59, 1, 1))
    tr[[19, 39]] = np.log(0.5)
    loci = replace(b.loci, physical_transitions=tr)
    flip = np.arange(60) % 2 == 1
    h1 = sparse.csc_matrix(np.where(flip[:, None], b.h2.toarray(), b.h1.toarray()))
    h2 = b.h1 + b.h2 - h1
    prep = replace(
        prepared_from_bundle(replace(b, loci=loci, h1=h1, h2=h2), kind="dual"),
        allele_derivation=p.allele_derivation,
        measured_alleles=replace(p.measured_alleles, ref=h1, alt=h2),
    )
    result = replace(
        g,
        calls=replace(g.calls, prepared=prep, shared_phase=None),
        metadata={**g.metadata, "shared_phase": {"segment_indices": [0, 1]}},
    )
    opts = api.CellAssignmentOptions(channel="allele")
    fit = result.fit_cell_assigner(options=opts)
    pred = fit.predict(targets(result), decision="maximum_score")
    np.testing.assert_array_equal(pred.table().preference, g.groups[b.membership])
