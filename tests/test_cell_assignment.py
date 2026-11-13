"""Assignment is conditional, target-independent and allowed to abstain."""

from dataclasses import replace

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.stats import betabinom, nbinom
from test_cli import example_bundle
from test_regional import discovery

from barcodecnv import api
from barcodecnv.data import Loci
from barcodecnv.model import Parameters
from barcodecnv.workspaces import DepthParameters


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
    regions = tuple(api.SubclonalRegion(c, 0, 20_000_000) for c in ("chr1", "chr2"))
    d = discovery(b, regions=regions, dual=dual)
    windows = pd.DataFrame(
        [
            (c, s, s + 5_000_000)
            for c in ("chr1", "chr2")
            for s in range(0, 20_000_000, 5_000_000)
        ],
        columns=["chrom", "start", "end"],
    )
    if dual:
        records = tuple(
            (b.grid.chrom[i], str(pos), ".", "A", "G", ".", "PASS", ".")
            for i, pos in enumerate(b.loci.position)
        )
        m = api.MeasuredAlleles(b.cell_ids, records, b.h1, b.h2)
        derived = api.DerivedAlleles(
            np.arange(60), np.zeros(60, bool), np.ones(60), ("test",) * 60
        )
        p = replace(d.prepared, measured_alleles=m, allele_derivation=derived)
        d = replace(d, prepared=p, shared_phase=np.ones(60), windows=windows)
    else:
        d = replace(d, windows=windows)
    calls = api.call_regions(
        d,
        model=api.HaplotypeCNModel1(depth_family="nb")
        if dual
        else api.TotalCNModel3States(depth_family="nb"),
        parameters=Parameters(0.1) if dual else DepthParameters(0.1),
    )
    cls = api.DualCloneGroupingResult if dual else api.CountsCloneGroupingResult
    return cls(
        calls=calls,
        groups=np.array([2] * 4 + [7] * 4),
        method="test",
        support=np.ones(8),
    )


def targets(g):
    p = g.calls.discovery.prepared
    b = p.bundle
    cells = tuple("new-" + c for c in b.cell_ids)
    expression = api.ExpressionInput(b.expression, b.gene_ids, cells, b.libraries)
    measured = replace(p.measured_alleles, cell_ids=cells) if g.kind == "dual" else None
    return api.PreparedCellEvidence(expression, measured)


@pytest.mark.parametrize("method", ["centroid", "predictive"])
@pytest.mark.parametrize("channel", ["expression", "allele", "joint"])
def test_recovery_abstention_and_no_source_mutation(method, channel):
    g = grouping()
    original = g.groups.copy()
    options = api.CellAssignmentOptions(method=method, channel=channel)
    model = g.fit_cell_assigner(options=options)
    result = model.predict(targets(g))
    truth = np.where(g.calls.discovery.prepared.bundle.membership < 4, 2, 7)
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
    opposite = api.DerivedAlleles(
        np.arange(60), np.ones(60, bool), np.ones(60), ("test",) * 60
    )
    np.testing.assert_array_equal(
        m.project(replace(target, allele_derivation=opposite)).haplotype,
        expected.haplotype,
    )


def test_phase_flips_are_applied_to_both_source_and_target():
    g = grouping()
    d = g.calls.discovery
    flipped = replace(d, shared_phase=np.zeros_like(d.shared_phase))
    other = replace(g, calls=replace(g.calls, discovery=flipped))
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


def test_overlap_union_and_window_resets():
    g = grouping()
    d = g.calls.discovery
    nested = replace(
        d, regions=d.regions + (api.SubclonalRegion("chr1", 5_000_000, 10_000_000),)
    )
    a = api.prepare_cell_assignment(g)
    b = api.prepare_cell_assignment(
        replace(g, calls=replace(g.calls, discovery=nested))
    )
    assert a.schema == b.schema
    assert len(a.schema.regions) == 8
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
