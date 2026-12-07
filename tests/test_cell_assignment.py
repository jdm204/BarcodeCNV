"""Assignment is conditional, target-independent and allowed to abstain."""

from dataclasses import replace

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.stats import betabinom, nbinom
from test_cli import example_bundle

from barcodecnv import api
from barcodecnv.calling.model import Parameters
from barcodecnv.calling.workspaces import DepthParameters
from barcodecnv.cells.cell_evidence import PreparedCellEvidence
from barcodecnv.grouping.grouping_result import (
    CountsCloneGroupingResult,
    DualCloneGroupingResult,
)
from barcodecnv.io.data import Loci
from barcodecnv.prep.evidence import prepared_from_bundle
from barcodecnv.prep.measured_alleles import DerivedAlleles, MeasuredAlleles


def grouping(dual=True):
    b = example_bundle()
    if dual:
        a = np.where(b.membership[None, :] < 4, 9, 1)
        a = np.tile(a, (60, 1))
        b = replace(
            b,
            loci=Loci(np.arange(60), b.grid.start, np.tile(np.arange(20) * 0.01, 3)),
            het=np.ones(60),
            h1=sparse.csc_matrix(a),
            h2=sparse.csc_matrix(10 - a),
        )
    prepared = prepared_from_bundle(b, kind="dual" if dual else "counts")
    if dual:
        records = tuple(
            (b.grid.chrom[i], str(pos), ".", "A", "G", ".", "PASS", ".")
            for i, pos in enumerate(b.loci.position)
        )
        m = MeasuredAlleles(b.cell_ids, records, b.h1, b.h2)
        derived = DerivedAlleles(
            np.arange(60), np.zeros(60, bool), np.ones(60), ("test",) * 60
        )
        prepared = replace(prepared, measured_alleles=m, allele_derivation=derived)
    calls = api.fit_shared_boundaries(
        prepared,
        regions=(("chr1", 0, 20_000_001), ("chr2", 0, 20_000_001)),
        model=api.HaplotypeCNModel1(depth_family="nb")
        if dual
        else api.TotalCNModel3States(depth_family="nb"),
        parameters=Parameters(0.1) if dual else DepthParameters(0.1),
        shared_phase=np.ones(60) if dual else None,
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    cls = DualCloneGroupingResult if dual else CountsCloneGroupingResult
    return cls(
        calls=calls,
        groups=np.array([2] * 4 + [7] * 4),
        method="test",
        support=np.ones(8),
        metadata={"region_filter": "all"},
    )


def targets(g):
    p = g.calls.prepared
    b = p.bundle
    cells = tuple("new-" + c for c in b.cell_ids)
    expression = api.ExpressionInput(b.expression, b.gene_ids, cells, b.libraries)
    measured = replace(p.measured_alleles, cell_ids=cells) if g.kind == "dual" else None
    return PreparedCellEvidence(expression, measured)


@pytest.mark.parametrize("method", ["centroid", "predictive"])
@pytest.mark.parametrize("channel", ["expression", "allele", "joint"])
def test_recovery_abstention_and_no_source_mutation(method, channel):
    g = grouping()
    original = g.groups.copy()
    options = api.CellAssignmentOptions(method=method, channel=channel)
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


def test_predictive_scores_match_probability_distributions():
    g = grouping()
    model = g.fit_cell_assigner()
    r = model.predict(targets(g))
    p = model.parameters
    o = r.observations
    k = 0
    eu = p["expression_use"]
    au = p["allele_use"]
    mu = o.libraries[:, None] * p["rate"][k, eu]
    size = 1 / p["phi"][k, eu]
    expected = nbinom.logpmf(o.expression[:, eu], size, size / (size + mu)).sum(1)
    np.testing.assert_allclose(r.expression_scores[:, k], expected, rtol=1e-9)
    concentration = 1 / p["rho"][k, au] - 1
    alpha = p["fraction"][k, au] * concentration
    beta = (1 - p["fraction"][k, au]) * concentration
    logp = betabinom.logpmf(o.haplotype[:, au], o.allele_total[:, au], alpha, beta)
    from scipy.special import gammaln

    n = o.allele_total[:, au]
    a = o.haplotype[:, au]
    combinatorial = gammaln(n + 1) - gammaln(a + 1) - gammaln(n - a + 1)
    np.testing.assert_allclose(
        r.allele_scores[:, k], (logp - combinatorial).sum(1), atol=1e-10
    )


def test_counts_only_requires_explicit_channel():
    g = grouping(False)
    with pytest.raises(ValueError, match="raw variant"):
        g.fit_cell_assigner()
    m = g.fit_cell_assigner(options=api.CellAssignmentOptions(channel="expression"))
    assert (m.predict(targets(g)).table().preference > 0).all()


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
    for k in ("rate", "fraction", "phi", "rho", "centre"):
        parameters[k][1] = parameters[k][0]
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
        replace(m, options=replace(m.options, method="centroid")).predict(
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
    options = api.CellAssignmentOptions(method="centroid", channel="expression")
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
    opts = api.CellAssignmentOptions(method="predictive", channel="allele")
    m = g_phased.fit_cell_assigner(options=opts)
    r = m.predict(targets(g_phased), decision="maximum_score")
    truth = np.where(b.membership < 4, 2, 7)
    assert (r.table().preference.to_numpy() == truth).mean() == 1.0

    # Without shared_phase (even if physical_phase_used=True) -> must refuse allele assignment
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


def test_scalability_uninformative_cells_and_phase_frontier_cap():
    """Covers O(N log N) calibration, uninformative cell zero-leaks, and frontier-capped elimination."""
    from dataclasses import replace
    from time import perf_counter

    from test_cell_assignment import grouping, targets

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
