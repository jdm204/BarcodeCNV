"""Independent CN/phase enumeration and channel-specific boundary recovery."""

from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from scipy.sparse import csc_matrix
from scipy.special import logsumexp
from test_count_boundaries import prepared

from barcodecnv import api
from barcodecnv.calling.boundary_evidence import (
    CountsBoundaryEvidence,
    DualBoundaryEvidence,
)
from barcodecnv.calling.depth_controls import DepthOptions
from barcodecnv.calling.model import Parameters
from barcodecnv.calling.phase_paths import PhasePathPosterior
from barcodecnv.calling.shared_boundaries import _BoundarySearch
from barcodecnv.calling.workspaces import DepthParameters
from barcodecnv.io.data import Loci


def enumerate_joint(emission, phase, initial, prior, cuts, resets):
    n, k, _ = emission.shape
    states, phases, values = [], [], []
    cn = (1 - resets[:, None, None]) * np.eye(k) + resets[:, None, None] * prior
    with np.errstate(divide="ignore"):
        cn = np.log(cn)
    for path in product(range(k), repeat=len(cuts) - 1):
        markers = np.repeat(path, np.diff(cuts))
        for orientation in product(range(2), repeat=n):
            value = np.log(prior[path[0]]) + initial[orientation[0]]
            value += sum(emission[i, markers[i], orientation[i]] for i in range(n))
            value += sum(
                phase[i, orientation[i], orientation[i + 1]] for i in range(n - 1)
            )
            value += sum(cn[i, path[i], path[i + 1]] for i in range(len(path) - 1))
            states.append(path)
            phases.append(orientation)
            values.append(value)
    return np.array(states), np.array(phases), np.array(values)


def phase_priors(phase, initial):
    rows = [initial]
    for tr in phase:
        rows.append(logsumexp(rows[-1][:, None] + tr, axis=0))
    return np.array(rows)


@pytest.mark.parametrize("hard", [False, True])
@pytest.mark.parametrize("resets", [[0.2, 0.7], [0.0, 1.0]])
def test_dual_segment_scores_marginals_events_and_local_evidence_match_enumeration(
    hard, resets
):
    rng = np.random.default_rng(401)
    e = rng.normal(size=(2, 4, 2, 2))
    phase = np.array(
        [[[0.9, 0.1], [0.2, 0.8]], [[0.3, 0.7], [0.6, 0.4]], [[0.8, 0.2], [0.1, 0.9]]]
    )
    initial = np.array([0.7, 0.3])
    if hard:
        phase = np.array([np.eye(2), np.eye(2)[::-1], np.eye(2)])
        initial = np.array([1.0, 0.0])
    with np.errstate(divide="ignore"):
        phase, initial = np.log(phase), np.log(initial)
    prior = np.array([0.4, 0.6])
    cuts = (0, 1, 3, 4)
    resets = np.array(resets)
    scorer = DualBoundaryEvidence(e, prior, phase, phase_priors(phase, initial))
    from barcodecnv.calling.boundary_phase import phase_evidence

    scores = phase_evidence(scorer.operators(cuts), prior, initial, resets)
    chains = scorer.chains(cuts, resets)
    for b, chain in enumerate(chains):
        paths, _, values = enumerate_joint(
            scorer.emission[b], phase, initial, prior, cuts, resets
        )
        normal = logsumexp(values)
        weights = np.exp(values - normal)
        assert scores[b] == pytest.approx(normal, abs=1e-12)
        expected = [
            [weights[paths[:, j] == s].sum() for s in range(2)] for j in range(3)
        ]
        np.testing.assert_allclose(chain.probabilities, expected, atol=1e-12)
        np.testing.assert_allclose(
            chain.change_probability(),
            [weights[paths[:, j] != paths[:, j + 1]].sum() for j in range(2)],
            atol=1e-12,
        )
        for a, z, s in [(0, 1, 0), (1, 3, 1), (0, 3, 1)]:
            hit = (paths[:, a:z] == s).all(1)
            if a:
                hit &= paths[:, a - 1] != s
            if z < 3:
                hit &= paths[:, z] != s
            assert chain.event_probability(a, z, [s]) == pytest.approx(
                weights[hit].sum(), abs=1e-12
            )
        # The local score begins at its own prior, without conditioning on
        # observations outside this interval or applying its entry step twice.
        a, z = 1, 4
        local = scorer.local_evidence(a, z)[b]
        pp = phase_priors(phase, initial)[a]
        for s in range(2):
            values = []
            for q in product(range(2), repeat=z - a):
                values.append(
                    pp[q[0]]
                    + sum(scorer.emission[b, a + j, s, q[j]] for j in range(z - a))
                    + sum(phase[a + j, q[j], q[j + 1]] for j in range(z - a - 1))
                )
            assert local[s] == pytest.approx(logsumexp(values), abs=1e-12)


def test_learned_dual_strength_matches_independent_scalar_optimization():
    rng = np.random.default_rng(20)
    e = rng.normal(0, 2, (3, 4, 2, 2))
    phase = np.log(np.array([[[0.9, 0.1], [0.1, 0.9]]] * 3))
    initial = np.log([0.8, 0.2])
    prior = np.array([0.4, 0.6])
    cuts = (0, 2, 4)
    options = api.SharedBoundaryOptions(reset_prior=(1.2, 1.5), reset_tolerance=1e-9)
    scorer = DualBoundaryEvidence(e, prior, phase, phase_priors(phase, initial))
    fitted = scorer.fit(cuts, options)
    mode = 0.2 / 0.7

    def objective(r):
        value = sum(
            logsumexp(enumerate_joint(v, phase, initial, prior, cuts, np.array([r]))[2])
            for v in scorer.emission
        )
        return -(value + 0.2 * np.log(r / mode) + 0.5 * np.log((1 - r) / (1 - mode)))

    independent = minimize_scalar(
        objective, bounds=(1e-9, 1 - 1e-9), method="bounded", options={"xatol": 1e-12}
    )
    assert fitted.converged
    assert fitted.evidence.sum() + fitted.log_prior == pytest.approx(
        -independent.fun, abs=1e-9
    )
    assert fitted.resets[0] == pytest.approx(independent.x, abs=1e-7)


@pytest.mark.parametrize("learn", [False, True])
def test_phase_uninformative_dual_reduces_to_counts_with_same_state_prior(learn):
    y = np.full((3, 14), 2.0)
    y[:2, 4:10] = 1
    emission = -4 * (y[..., None] - np.array([1, 2, 3])) ** 2
    prior = np.array([0.1, 0.8, 0.1])
    phase = np.log(np.array([[[0.7, 0.3], [0.2, 0.8]]] * 13))
    pi = phase_priors(phase, np.log([0.6, 0.4]))
    dual = DualBoundaryEvidence(
        np.repeat(emission[..., None], 2, axis=3), prior, phase, pi
    )
    counts = CountsBoundaryEvidence(emission, prior)
    options = api.SharedBoundaryOptions(learn_reset_probabilities=learn, centromeres=())
    a, b = (_BoundarySearch(s, prior, options) for s in (counts, dual))
    assert a.fit()[0] == b.fit()[0] == (0, 4, 10, 14)
    cuts = a.fit()[0]
    assert a.score(cuts) == pytest.approx(b.score(cuts), abs=1e-9)
    np.testing.assert_allclose(
        a.transitions(cuts).resets, b.transitions(cuts).resets, atol=1e-8
    )
    for ac, bc in zip(
        counts.chains(cuts, a.transitions(cuts).resets),
        dual.chains(cuts, b.transitions(cuts).resets),
    ):
        np.testing.assert_allclose(ac.probabilities, bc.probabilities, atol=1e-10)


def dual_prepared(cn, h1, h2, *, reference=None, exposure=200):
    source = prepared(cn, exposure=exposure)
    b = source.bundle
    n = len(b.grid)
    if reference is not None:
        b = replace(b, reference_fractions=np.asarray(reference))
    return api.prepared_from_bundle(
        replace(
            b,
            loci=Loci(np.arange(n), b.grid.start, np.arange(n) * 1e-5),
            h1=csc_matrix(np.asarray(h1).T),
            h2=csc_matrix(np.asarray(h2).T),
            het=np.ones(n),
        ),
        kind="dual",
    )


def fit_dual(source, **kwargs):
    return api.fit_shared_boundaries(
        source,
        model=api.HaplotypeCNModel1(depth_family="nb"),
        parameters=Parameters(0),
        depth_options=DepthOptions(0),
        options=kwargs.pop("options", api.SharedBoundaryOptions(centromeres=())),
        **kwargs,
    )


@pytest.mark.parametrize("learn", [False, True])
def test_hf_only_loh_locates_boundaries_without_depth_change(learn):
    cn = np.full((3, 18), 2.0)
    h1 = np.full(cn.shape, 100)
    h2 = h1.copy()
    h1[:2, 5:12] = 190
    h2[:2, 5:12] = 10
    source = dual_prepared(cn, h1, h2)
    options = api.SharedBoundaryOptions(centromeres=(), learn_reset_probabilities=learn)
    result = fit_dual(source, options=options)
    assert result.search.iloc[-1].cuts == (0, 5, 12, 18)
    event = result.events.query("state_label == '2+0'").iloc[0]
    assert event.copy_number == 2 and event.carriers == ("b0", "b1")
    assert event.major_copy_number == 2 and event.minor_copy_number == 0
    counts = api.fit_shared_boundaries(
        source.counts,
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0),
        depth_options=DepthOptions(0),
        options=options,
    )
    assert counts.events.empty
    assert set(counts.boundaries.kind) == {"assessment_limit"}


def test_dual_observation_union_finds_count_and_allele_boundaries_in_different_regions():
    cn = np.full((3, 20), 2.0)
    cn[0, 3:7] = 3
    h1 = np.zeros(cn.shape, int)
    h2 = h1.copy()
    h1[:, 10:] = 100
    h2[:, 10:] = 100
    h1[1, 13:17] = 190
    h2[1, 13:17] = 10
    reference = np.r_[np.full(10, 0.001), np.zeros(10)]
    source = dual_prepared(cn, h1, h2, reference=reference)
    result = fit_dual(source)
    assert result.assessed.all()  # count-only left, allele-only right
    assert result.search.iloc[-1].cuts == (0, 3, 7, 13, 17, 20)
    assert any(
        r.carriers == ("b0",) and r.copy_number == 3 for r in result.events.itertuples()
    )
    # With no reference depth here the allele channel localizes the event,
    # but cannot distinguish deletion from copy-neutral LOH. Do not manufacture
    # a confident absolute CN assignment from allele imbalance alone.
    event = result.events.query("start == 134999 and end == 174999").iloc[0]
    assignments = result.assignments[result.assignments.event_id == event.event_id]
    assert assignments.query("barcode == 'b1'").iloc[0].status == "unresolved"
    assert set(assignments.query("barcode != 'b1'").status) == {"absent"}


def test_two_weak_channels_jointly_support_one_cut():
    one = np.zeros((1, 8, 2))
    one[:, :4, 1] = -1
    one[:, 4:, 0] = -1
    prior = np.array([0.5, 0.5])
    options = api.SharedBoundaryOptions(
        boundary_penalty=5,
        reset_probability=0.5,
        learn_reset_probabilities=False,
        centromeres=(),
    )
    phase = np.log(np.full((7, 2, 2), 0.5))
    pi = np.log(np.full((8, 2), 0.5))
    for e in (one, one.copy()):
        assert _BoundarySearch(CountsBoundaryEvidence(e, prior), prior, options).fit()[
            0
        ] == (0, 8)
    combined = DualBoundaryEvidence(
        np.repeat((one + one)[..., None], 2, axis=3), prior, phase, pi
    )
    assert _BoundarySearch(combined, prior, options).fit()[0] == (0, 4, 8)


def test_phase_switch_is_not_a_cn_boundary_and_survives_roundtrip(
    tmp_path, monkeypatch
):
    cn = np.full((2, 14), 2.0)
    h1 = np.full(cn.shape, 190)
    h2 = np.full(cn.shape, 10)
    h1[:, 7:] = 10
    h2[:, 7:] = 190
    source = dual_prepared(cn, h1, h2)
    q = np.zeros((14, 2))
    q[:7, 0] = 1
    q[7:, 1] = 1
    tr = np.broadcast_to(np.eye(2), (13, 2, 2)).copy()
    tr[6] = np.eye(2)[::-1]
    with np.errstate(divide="ignore"):
        paths = PhasePathPosterior(np.log(q), np.log(tr))
    result = fit_dual(source, phase_paths=paths)
    assert set(result.boundaries.kind) == {"assessment_limit"}
    (event,) = result.events.itertuples(index=False)
    assert event.state_label == "2+0" and event.carriers == ("b0", "b1")
    result.save(tmp_path / "dual")
    monkeypatch.setattr(
        "barcodecnv.calling.shared_boundaries.fit_shared_boundaries",
        lambda *a, **k: pytest.fail("load refitted"),
    )
    loaded = api.SharedBoundaryResult.load(tmp_path / "dual")
    assert loaded.kind == "dual"
    np.testing.assert_array_equal(loaded.probabilities, result.probabilities)
    np.testing.assert_array_equal(
        loaded.phase_paths.log_transitions, paths.log_transitions
    )
    for name in [
        "boundaries",
        "profiles",
        "segments",
        "events",
        "assignments",
        "search",
    ]:
        pd.testing.assert_frame_equal(getattr(result, name), getattr(loaded, name))


def test_flat_barcode_does_not_change_learned_dual_boundaries_or_strengths():
    rng = np.random.default_rng(31)
    e = rng.normal(0, 0.2, (2, 10, 2, 2))
    e[:, :5, 1] -= 8
    e[:, 5:, 0] -= 8
    prior = np.array([0.6, 0.4])
    phase = np.log(np.array([[[0.9, 0.1], [0.1, 0.9]]] * 9))
    pi = phase_priors(phase, np.log([0.7, 0.3]))
    options = api.SharedBoundaryOptions()
    searches = [
        _BoundarySearch(DualBoundaryEvidence(v, prior, phase, pi), prior, options)
        for v in (e, np.concatenate((e, np.zeros((1, 10, 2, 2)))))
    ]
    a, b = searches
    cuts = a.fit()[0]
    assert b.fit()[0] == cuts == (0, 5, 10)
    np.testing.assert_allclose(
        a.transitions(cuts).resets, b.transitions(cuts).resets, atol=1e-10
    )
    assert a.score(cuts) == pytest.approx(b.score(cuts), abs=1e-10)


def test_allele_only_input_calibration_has_no_depth_to_fit():
    cn = np.full((2, 12), 2.0)
    h1 = np.full(cn.shape, 100)
    h2 = h1.copy()
    h1[:, 4:8], h2[:, 4:8] = 190, 10
    source = dual_prepared(cn, h1, h2, reference=np.zeros(12))
    result = api.fit_shared_boundaries(
        source, options=api.SharedBoundaryOptions(centromeres=())
    )
    assert result.search.iloc[-1].cuts == (0, 4, 8, 12)
    assert result.metadata["calibration_diagnostics"]["status"] == "no_depth_evidence"
    assert result.assessed.all()


@pytest.mark.parametrize("converged", [False, True])
def test_dual_calibrates_once_on_whole_sample_with_phase_inputs(monkeypatch, converged):
    from barcodecnv.calling.fitting import DispersionFit

    source = dual_prepared(
        np.full((2, 12), 2.0), np.full((2, 12), 100), np.full((2, 12), 100)
    )
    q = np.full(12, 0.5)
    calls = []

    def calibrate(data, model, **kwargs):
        calls.append((data, kwargs))
        p = Parameters(0.01)
        return DispersionFit(p, p, converged, False, 0.0, ())

    monkeypatch.setattr("barcodecnv.calling.joint.fit_joint_depth", calibrate)
    kwargs = dict(shared_phase=q, regions=(("chr1", 30000, 90000),))
    if not converged:
        with pytest.raises(RuntimeError, match="calibration did not converge"):
            api.fit_shared_boundaries(source, **kwargs)
    else:
        result = api.fit_shared_boundaries(source, **kwargs)
        assert result.metadata["calibration_scope"] == "whole_sample"
    assert len(calls) == 1 and len(calls[0][0].grid) == 12
    np.testing.assert_array_equal(calls[0][1]["shared_phase"], q)


def test_supplied_phase_information_at_unobserved_locus_is_not_dropped():
    from barcodecnv.calling.joint import JointWorkspace

    cn = np.full((2, 4), 2.0)
    h1, h2 = np.full(cn.shape, 190), np.full(cn.shape, 10)
    h1[:, 1] = h2[:, 1] = 0
    source = dual_prepared(cn, h1, h2, reference=np.zeros(4))
    q = np.array([np.nan, 0.98, np.nan, np.nan])
    result = fit_dual(
        source,
        shared_phase=q,
        options=api.SharedBoundaryOptions(boundary_penalty=1e6, centromeres=()),
    )
    assert result.assessed.all()
    w = JointWorkspace(
        source.bundle.prepared(),
        result.model,
        result.parameters,
        depth_options=DepthOptions(0),
        shared_phase=q,
    )
    e = np.stack(list(w.emissions(result.parameters)))
    scorer = DualBoundaryEvidence(
        e, result.model.initial, w.phase_transitions, w.phase_initial
    )
    assert result.search.iloc[-1].score == pytest.approx(
        scorer.evidence((0, 4), 0.1).sum(), abs=1e-9
    )


def test_dual_centromere_blocks_and_empty_assessment_are_censored(tmp_path):
    cn = np.full((2, 12), 2.0)
    source = dual_prepared(cn, np.full(cn.shape, 190), np.full(cn.shape, 10))
    r = fit_dual(
        source,
        options=api.SharedBoundaryOptions(
            centromeres=(("chr1", 40000, 80000),), centromere_policy="split"
        ),
    )
    assert set(r.boundaries.kind) == {"assessment_limit"}
    assert r.segments.block.nunique() == 2
    assert not r.assessed[4:8].any()
    assert r.events.left_censored.all() and r.events.right_censored.all()
    legacy_options = dict(r.metadata["options"])
    legacy_options.pop("centromere_policy")
    legacy = replace(r, metadata=dict(r.metadata, options=legacy_options))
    legacy.save(tmp_path / "legacy")
    restored = api.load_result(tmp_path / "legacy")
    assert restored.metadata["options"]["centromere_policy"] == "split"
    np.testing.assert_array_equal(restored.probabilities, r.probabilities)
    empty = fit_dual(source, regions=())
    assert not empty.assessed.any() and empty.events.empty
    with pytest.raises(ValueError, match="SNP axis"):
        fit_dual(source, shared_phase=np.ones(3), regions=())


@pytest.mark.parametrize("dual", [False, True])
def test_centromere_genes_are_used_by_default_and_mask_is_saved(dual, tmp_path):
    cn = np.full((2, 12), 2.0)
    cn[:, 4:8] = 3
    source = (
        dual_prepared(cn, np.zeros_like(cn), np.zeros_like(cn))
        if dual
        else prepared(cn)
    )
    options = api.SharedBoundaryOptions(centromeres=(("chr1", 40_000, 80_000),))

    def call(options):
        if dual:
            return fit_dual(source, options=options)
        return api.fit_shared_boundaries(
            source,
            model=api.TotalCNModel3States(depth_family="nb"),
            parameters=DepthParameters(0),
            depth_options=DepthOptions(0),
            options=options,
        )

    included = call(options)
    assert included.assessed.all()
    assert included.search.iloc[-1].cuts == (0, 4, 8, 12)
    masked = call(replace(options, centromere_policy="mask"))
    assert masked.segments.block.nunique() == 1
    assert not masked.assessed[4:8].any()
    assert np.isnan(masked.probabilities[:, 4:8]).all()
    assert masked.events.empty  # The only gain evidence was inside the mask.
    masked.save(tmp_path / "masked")
    loaded = api.load_result(tmp_path / "masked")
    assert loaded.metadata["options"]["centromere_policy"] == "mask"
    np.testing.assert_array_equal(loaded.assessed, masked.assessed)


@pytest.mark.parametrize("dual", [False, True])
def test_mask_keeps_shared_event_continuity_without_using_masked_observations(dual):
    cn = np.full((2, 12), 2.0)
    h1, h2 = np.full(cn.shape, 100), np.full(cn.shape, 100)
    if dual:
        h1[:, :9], h2[:, :9] = 190, 10  # Allele-only copy-neutral LOH.
    else:
        cn[:, :9] = 3
    source = dual_prepared(cn, h1, h2) if dual else prepared(cn)
    options = api.SharedBoundaryOptions(
        centromeres=(("chr1", 40_000, 65_000), ("chr1", 60_000, 80_000)),
        centromere_policy="mask",
        max_gap_bp=15_000,
    )

    def call(source):
        if dual:
            return fit_dual(source, options=options)
        return api.fit_shared_boundaries(
            source,
            model=api.TotalCNModel3States(depth_family="nb"),
            parameters=DepthParameters(0),
            depth_options=DepthOptions(0),
            options=options,
        )

    result = call(source)
    assert result.segments.block.nunique() == 1
    assert result.search.iloc[-1].cuts == (0, 5, 8)
    assert result.events.iloc[0].left_censored
    assert not result.events.iloc[0].right_censored
    assert result.events.iloc[0].start < 40_000 < 80_000 < result.events.iloc[0].end
    b = source.bundle
    counts = b.expression.toarray()
    counts[4:8] = 10_000
    a1, a2 = b.h1.toarray(), b.h2.toarray()
    if dual:
        a1[4:8], a2[4:8] = 1, 10_000
    perturbed = api.prepared_from_bundle(
        replace(b, expression=csc_matrix(counts), h1=csc_matrix(a1), h2=csc_matrix(a2)),
        kind=source.kind,
    )
    again = call(perturbed)
    np.testing.assert_allclose(
        result.probabilities, again.probabilities, equal_nan=True
    )
    pd.testing.assert_frame_equal(result.events, again.events)


@pytest.mark.parametrize("policy", ["include", "mask"])
def test_centromere_continuity_keeps_other_gaps_and_requested_domains_separate(policy):
    from barcodecnv.calling.shared_boundaries import _blocks
    from barcodecnv.io.data import Grid

    b = prepared(np.full((1, 4), 2)).bundle
    pos = np.array([10, 110, 220, 230])
    source = api.prepared_from_bundle(replace(b, grid=Grid(b.grid.chrom, pos, pos)))
    options = api.SharedBoundaryOptions(
        centromeres=(("chr1", 20, 70), ("chr1", 50, 100), ("chr1", 130, 200)),
        centromere_policy=policy,
        max_gap_bp=25,
    )
    data = source.bundle.prepared()
    # First gap: 99 - 80 = 19 bp. Second gap: 109 - 70 = 39 bp.
    # Overlapping annotations must not subtract the same bases twice.
    assert [list(x) for x in _blocks(data, None, options)] == [[0, 1], [2, 3]]
    regions = (("chr1", 0, 50), ("chr1", 100, 240))
    assert [list(x) for x in _blocks(data, regions, options)] == [[0], [1], [2, 3]]


@pytest.mark.parametrize("value", [True, None, "ignore"])
def test_invalid_centromere_policy(value):
    with pytest.raises(ValueError, match="centromere_policy"):
        api.SharedBoundaryOptions(centromere_policy=value)


def test_sparse_dual_carrier_borrows_both_loh_endpoints_from_rich_barcodes():
    cn = np.full((3, 18), 2.0)
    h1, h2 = np.full(cn.shape, 100), np.full(cn.shape, 100)
    h1[:2, 5:12], h2[:2, 5:12] = 190, 10
    # Sparse barcode: neutral reads far outside the event, and imbalanced reads
    # only well inside it. No allele measurements at either breakpoint.
    h1[2] = h2[2] = 0
    h1[2, :3] = h2[2, :3] = 3
    h1[2, 15:] = h2[2, 15:] = 3
    h1[2, 8:10] = 12
    source = dual_prepared(cn, h1, h2, exposure=[200, 200, 10])
    result = fit_dual(source)
    assert result.search.iloc[-1].cuts == (0, 5, 12, 18)
    (event,) = result.events.itertuples(index=False)
    assert event.state_label == "2+0" and event.carriers == ("b0", "b1", "b2")
    sparse = result.assignments.query("barcode == 'b2'").iloc[0]
    assert sparse.status == "present" and sparse.event_probability > 0.99


def test_wide_counts_block_refines_pair_grid_without_inflating_narrow_blocks():
    from barcodecnv.calling.shared_boundaries import (
        CountsBoundaryEvidence,
        SharedBoundaryOptions,
        _BoundarySearch,
    )

    opts = SharedBoundaryOptions(pair_candidates=32, focal_candidates=0)
    prior = np.array([0.1, 0.8, 0.1])

    # Narrow block (400 markers <= 32 * 20): keeps exactly C(32, 2) = 496 pair proposals
    em_narrow = np.zeros((2, 400, 3), dtype=float)
    s_narrow = _BoundarySearch(CountsBoundaryEvidence(em_narrow, prior), prior, opts)
    pairs_narrow = [c for c, op in s_narrow.neighbors((0, 400)) if op == "add_pair"]
    assert len(pairs_narrow) == 32 * 31 // 2

    # Wide unsplit block (1400 markers > 64 * 20): refines up to 2 * 32 = 64 proposals
    em_wide = np.zeros((2, 1400, 3), dtype=float)
    s_wide = _BoundarySearch(CountsBoundaryEvidence(em_wide, prior), prior, opts)
    pairs_wide = [c for c, op in s_wide.neighbors((0, 1400)) if op == "add_pair"]
    assert len(pairs_wide) == 64 * 63 // 2

    # Once split into two 500-marker + 400-marker blocks, drops straight back to 32 each
    pairs_split = [
        c for c, op in s_wide.neighbors((0, 500, 1000, 1400)) if op == "add_pair"
    ]
    assert len(pairs_split) == 3 * (32 * 31 // 2)


def test_best_reset_newton_matches_bisection():
    from barcodecnv.calling.count_boundary_transitions import _best_reset, _derivative

    rng = np.random.default_rng(42)

    def bisection_ref(keep, redraw, alpha, beta):
        if _derivative(0.0, keep, redraw, alpha, beta) <= 0:
            return 0.0
        if _derivative(1.0, keep, redraw, alpha, beta) >= 0:
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _derivative(mid, keep, redraw, alpha, beta) > 0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    cases = [
        (np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 1.0]), 1.0, 1.0),
        (np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 1.0]), 1.5, 4.0),
        (np.array([1.0, 0.2, 0.0]), np.array([0.1, 1.0, 1.0]), 1.0, 2.0),
        (np.array([0.0, 1.0, 0.5]), np.array([1.0, 0.0, 0.5]), 2.0, 1.0),
    ]
    for _ in range(30):
        n = int(rng.integers(5, 80))
        a = rng.uniform(-10, 0, size=n)
        c = rng.uniform(-10, 0, size=n)
        scale = np.maximum(a, c)
        keep = np.exp(a - scale)
        redraw = np.exp(c - scale)
        alpha = float(rng.choice([1.0, 1.1, 2.0, 5.0]))
        beta = float(rng.choice([1.0, 1.5, 4.0, 12.0]))
        cases.append((keep, redraw, alpha, beta))

    for keep, redraw, alpha, beta in cases:
        got = float(_best_reset(keep, redraw, alpha, beta))
        ref = bisection_ref(keep, redraw, alpha, beta)
        assert got == pytest.approx(ref, abs=1e-11, rel=1e-11)


def test_fixed_phase_products_matches_tree_exact():
    from barcodecnv.calling.boundary_evidence import DualBoundaryEvidence
    from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions

    rng = np.random.default_rng(7)
    b, m, k = 8, 25, 6
    emission = rng.normal(0.0, 1.5, size=(b, m, k, 2))
    prior = np.array([0.05, 0.1, 0.5, 0.15, 0.1, 0.1])
    stay = rng.uniform(0.7, 0.99, size=m - 1)
    phase = np.log(
        np.stack([np.stack([stay, 1 - stay], -1), np.stack([1 - stay, stay], -1)], -2)
    )
    pi = np.log(np.full((m, 2), 0.5))
    # Include a 1-marker segment (10, 11) to exercise empty tail operators.
    cuts = (0, 4, 10, 11, 19, m)
    opts = SharedBoundaryOptions()

    tree_scorer = DualBoundaryEvidence(emission, prior, phase, pi)
    fixed_scorer = DualBoundaryEvidence(emission, prior, phase, pi, fixed_cuts=cuts)

    np.testing.assert_allclose(
        fixed_scorer.operators(cuts), tree_scorer.operators(cuts), atol=1e-12
    )
    for j in range(1, len(cuts) - 1):
        deleted = cuts[:j] + cuts[j + 1 :]
        np.testing.assert_allclose(
            fixed_scorer.operators(deleted), tree_scorer.operators(deleted), atol=1e-12
        )
    for a in range(len(cuts) - 1):
        for z in range(a + 1, len(cuts)):
            np.testing.assert_allclose(
                fixed_scorer.local_evidence(cuts[a], cuts[z]),
                tree_scorer.local_evidence(cuts[a], cuts[z]),
                atol=1e-12,
            )
    fit_tree = tree_scorer.fit(cuts, opts)
    fit_fixed = fixed_scorer.fit(cuts, opts)
    np.testing.assert_allclose(fit_fixed.resets, fit_tree.resets, atol=1e-11)
    np.testing.assert_allclose(fit_fixed.evidence, fit_tree.evidence, atol=1e-11)
    chains_tree = tree_scorer.chains(cuts, fit_tree.resets)
    chains_fixed = fixed_scorer.chains(cuts, fit_fixed.resets)
    for ct, cf in zip(chains_tree, chains_fixed):
        np.testing.assert_allclose(cf.probabilities, ct.probabilities, atol=1e-11)
        np.testing.assert_allclose(
            cf.change_probability(), ct.change_probability(), atol=1e-11
        )
        for a in range(len(cuts) - 1):
            for z in range(a + 1, len(cuts)):
                assert cf.event_probability(a, z, [2]) == pytest.approx(
                    ct.event_probability(a, z, [2]), abs=1e-11
                )


def test_linear_space_transition_fits_match_log_space_and_fallback_cleanly():
    from barcodecnv.calling.boundary_phase import (
        _coordinate_fit as phase_fit_log,
    )
    from barcodecnv.calling.boundary_phase import (
        _phase_evidence_log,
        _phase_evidence_upper_bound_log,
        fit_phase_transitions,
        phase_evidence,
        phase_evidence_upper_bound,
    )
    from barcodecnv.calling.count_boundary_transitions import (
        _coordinate_fit as counts_fit_log,
    )
    from barcodecnv.calling.count_boundary_transitions import (
        fit_transitions,
        reset_log_prior,
    )
    from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions

    rng = np.random.default_rng(99)
    opts = SharedBoundaryOptions(
        reset_tolerance=1e-12,
        reset_score_tolerance=1e-13,
        reset_max_iterations=200,
    )

    # Normal scale: linear path matches log-space to machine precision
    em = rng.normal(0.0, 2.5, size=(16, 4, 3))
    prior_c = np.array([0.1, 0.8, 0.1])
    fit_c = fit_transitions(em, prior_c, opts)
    best_log_ev = None
    best_log_r = None
    best_sc = -np.inf
    for st in (np.full(3, opts.reset_probability), np.full(3, 0.8)):
        r, ev, _, _ = counts_fit_log(
            em,
            prior_c,
            st,
            opts.reset_prior[0],
            opts.reset_prior[1],
            opts.reset_tolerance,
            opts.reset_score_tolerance,
            opts.reset_max_iterations,
        )
        sc = float(ev.sum()) + float(
            reset_log_prior(r, opts.reset_prior[0], opts.reset_prior[1])
        )
        if best_log_ev is None or sc > best_sc + 1e-10:
            best_log_ev, best_log_r, best_sc = ev, r, sc
    np.testing.assert_allclose(fit_c.resets, best_log_r, atol=1e-9)
    np.testing.assert_allclose(fit_c.evidence, best_log_ev, atol=1e-9)

    ops = rng.normal(0.0, 2.0, size=(12, 4, 5, 2, 2))
    prior_p = np.array([0.05, 0.1, 0.6, 0.15, 0.1])
    pi0 = np.log(np.array([0.5, 0.5]))
    resets = np.array([0.05, 0.3, 0.7])
    np.testing.assert_allclose(
        phase_evidence(ops, prior_p, pi0, resets),
        _phase_evidence_log(ops, prior_p, pi0, resets),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        phase_evidence_upper_bound(ops, prior_p, pi0),
        _phase_evidence_upper_bound_log(ops, prior_p, pi0),
        atol=1e-12,
    )
    fit_p = fit_phase_transitions(ops, prior_p, pi0, opts)
    best_p_ev = None
    best_p_r = None
    best_p_sc = -np.inf
    for st in (np.full(3, opts.reset_probability), np.full(3, 0.8)):
        r, ev, _, _ = phase_fit_log(
            ops,
            prior_p,
            pi0,
            st,
            opts.reset_prior[0],
            opts.reset_prior[1],
            opts.reset_tolerance,
            opts.reset_score_tolerance,
            opts.reset_max_iterations,
        )
        sc = float(ev.sum()) + float(
            reset_log_prior(r, opts.reset_prior[0], opts.reset_prior[1])
        )
        if best_p_ev is None or sc > best_p_sc + 1e-10:
            best_p_ev, best_p_r, best_p_sc = ev, r, sc
    np.testing.assert_allclose(fit_p.resets, best_p_r, atol=1e-9)
    np.testing.assert_allclose(fit_p.evidence, best_p_ev, atol=1e-9)

    # Extreme underflow / impossible paths trigger exact log-space fallback
    extreme_ops = ops.copy()
    extreme_ops[0, :, :, 1, :] = -np.inf
    extreme_ops[0, :, :, :, 1] = -np.inf
    extreme_ops[1, 1, 0, :, :] = -1200.0
    extreme_pi0 = np.array([0.0, -np.inf])
    np.testing.assert_allclose(
        phase_evidence(extreme_ops, prior_p, extreme_pi0, resets),
        _phase_evidence_log(extreme_ops, prior_p, extreme_pi0, resets),
        atol=1e-12,
    )
    fit_ext = fit_phase_transitions(extreme_ops, prior_p, extreme_pi0, opts)
    assert np.isfinite(fit_ext.evidence).all()
    assert np.isfinite(fit_ext.resets).all()


def test_reset_optimizer_near_zero_pole_matches_bisection():
    from barcodecnv.calling.count_boundary_transitions import (
        _best_reset,
        _derivative,
        fit_transitions,
    )
    from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions

    opts = SharedBoundaryOptions()
    prior = np.array([1.0 / 3.0 + 1e-8, 2.0 / 3.0 - 1e-8])
    em = np.zeros((9, 2, 2))
    em[:, :, 1] = -100.0
    em[0, 1, :] = [-100.0, 0.0]

    fit = fit_transitions(em, prior, opts)
    score = float(fit.evidence.sum()) + fit.log_prior
    assert fit.converged
    assert fit.resets[0] == pytest.approx(0.14174243, abs=1e-6)
    assert score == pytest.approx(-13.19367, abs=1e-4)

    # Also verify _best_reset directly against 60-step bisection on the same keep/redraw.
    keep = np.array([0.0] + [1.0] * 8)
    redraw = np.array([1.0] + [1.0 / 3.0 + 1e-8] * 8)
    alpha, beta = opts.reset_prior
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _derivative(mid, keep, redraw, alpha, beta) > 0:
            lo = mid
        else:
            hi = mid
    ref = 0.5 * (lo + hi)
    assert float(_best_reset(keep, redraw, alpha, beta)) == pytest.approx(
        ref, abs=1e-12
    )


def test_dual_phase_multi_segment_underflow_preserves_exact_bound_and_evidence():
    from barcodecnv.calling.boundary_evidence import DualBoundaryEvidence
    from barcodecnv.calling.boundary_phase import (
        _phase_evidence_log,
        _phase_evidence_upper_bound_log,
    )
    from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions

    em = np.zeros((1, 4, 2, 2))
    em[0, 0, :, 1] = -400.0
    em[0, 1, :, 1] = -400.0
    em[0, 2, :, 0] = -410.0
    em[0, 3, :, 0] = -410.0
    prior = np.array([0.4, 0.6])
    phase = np.tile(np.array([[0.0, -np.inf], [-np.inf, 0.0]]), (3, 1, 1))
    pi = np.log(np.full((4, 2), 0.5))
    cuts = (0, 1, 2, 3, 4)

    scorer = DualBoundaryEvidence(em, prior, phase, pi)
    ops = scorer.operators(cuts)
    opts = SharedBoundaryOptions()

    ub = float(scorer.upper_bound(cuts).sum())
    ub_log = float(_phase_evidence_upper_bound_log(ops, prior, pi[0]).sum())
    ev = float(scorer.evidence(cuts, opts.reset_probability).sum())
    ev_log = float(
        _phase_evidence_log(ops, prior, pi[0], np.full(3, opts.reset_probability)).sum()
    )
    fit = scorer.fit(cuts, opts)
    fit_score = float(fit.evidence.sum()) + fit.log_prior

    assert ub == pytest.approx(ub_log, abs=1e-11)
    assert ev == pytest.approx(ev_log, abs=1e-11)
    assert ub >= fit_score - 1e-10
    assert float(fit.evidence.sum()) == pytest.approx(-800.693147, abs=1e-4)


def test_reset_optimizer_near_one_endpoint_does_not_divide_by_zero():
    from barcodecnv.calling.count_boundary_transitions import fit_transitions
    from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions

    opts = SharedBoundaryOptions(reset_prior=(2.0, 1.0 + 1e-12))
    prior = np.array([0.5, 0.5])
    em = np.zeros((9, 2, 2))
    em[:, 0, 1] = -100.0
    em[:, 1, 0] = -100.0

    fit = fit_transitions(em, prior, opts)
    assert fit.converged
    assert np.isfinite(fit.resets).all()
    assert np.isfinite(fit.evidence).all()
    assert fit.resets[0] == pytest.approx(1.0, abs=1e-9)

    # Symmetric near-zero Beta prior endpoint: alpha = 1 + 1e-12, beta = 2.0
    opts0 = SharedBoundaryOptions(reset_prior=(1.0 + 1e-12, 2.0))
    em0 = np.zeros((9, 2, 2))
    em0[:, :, 1] = -100.0
    fit0 = fit_transitions(em0, prior, opts0)
    assert fit0.converged
    assert np.isfinite(fit0.resets).all()
    assert fit0.resets[0] == pytest.approx(0.0, abs=1e-9)


def test_linear_phase_precheck_accounts_for_repeated_cn_prior_redraws():
    from barcodecnv.calling.boundary_evidence import DualBoundaryEvidence
    from barcodecnv.calling.boundary_phase import _phase_evidence_log, _prep_linear_ops

    n_seg = 19
    em = np.full((1, n_seg, 2, 2), -np.inf)
    for t in range(n_seg):
        # Phase 0 requires rare state (k=1) at odd t < 9, common state (k=0) elsewhere.
        em[0, t, 1 if (t % 2 == 1 and t < 9) else 0, 0] = 0.0
        # Phase 1 requires rare state (k=1) at odd t >= 9, common state (k=0) elsewhere.
        em[0, t, 1 if (t % 2 == 1 and t >= 9) else 0, 1] = 0.0
    w_rare = np.exp(-200.0)
    prior = np.array([1.0 / (1.0 + w_rare), w_rare / (1.0 + w_rare)])
    phase = np.tile(np.array([[0.0, -np.inf], [-np.inf, 0.0]]), (n_seg - 1, 1, 1))
    pi = np.log(np.full((n_seg, 2), 0.5))
    cuts = tuple(range(n_seg + 1))

    scorer = DualBoundaryEvidence(em, prior, phase, pi)
    ops = scorer.operators(cuts)
    _, _, safe = _prep_linear_ops(ops, prior, pi[0])
    assert not safe

    resets = np.full(n_seg - 1, 0.1)
    ev = float(scorer.evidence(cuts, 0.1).sum())
    ev_log = float(_phase_evidence_log(ops, prior, pi[0], resets).sum())
    assert ev == pytest.approx(ev_log, abs=1e-11)


def test_dual_gene_units_match_marker_operators_and_exact_bridge_omission():
    from barcodecnv.calling.boundary_evidence import DualBoundaryEvidence

    rng = np.random.default_rng(123)
    b, m, k = 6, 20, 5
    emission = rng.normal(0.0, 1.2, size=(b, m, k, 2))
    prior = np.array([0.1, 0.1, 0.6, 0.1, 0.1])
    stay = rng.uniform(0.75, 0.99, size=m - 1)
    phase = np.log(
        np.stack([np.stack([stay, 1 - stay], -1), np.stack([1 - stay, stay], -1)], -2)
    )
    pi = np.log(np.full((m, 2), 0.5))

    # Mix multi-SNP gene units and 1-SNP intergenic units
    u_starts = np.array([0, 4, 5, 11, 12, 16], dtype=np.int64)
    u_ends = np.array([4, 5, 11, 12, 16, 20], dtype=np.int64)
    u_labels = ("G1", "", "G2", "", "G3", "G4")
    u_depths = np.array([50.0, 5.0, 200.0, 4.0, 60.0, 70.0])

    marker_scorer = DualBoundaryEvidence(emission, prior, phase, pi)
    unit_scorer = DualBoundaryEvidence(
        emission,
        prior,
        phase,
        pi,
        unit_bounds=(u_starts, u_ends),
        unit_labels=u_labels,
        unit_depths=u_depths,
    )

    u_cuts = (0, 2, 4, 6)
    m_cuts = unit_scorer.marker_cuts(u_cuts)
    assert m_cuts == (0, 5, 12, 20)
    np.testing.assert_allclose(
        unit_scorer.operators(u_cuts), marker_scorer.operators(m_cuts), atol=1e-12
    )
    for a in range(len(u_cuts) - 1):
        for z in range(a + 1, len(u_cuts)):
            np.testing.assert_allclose(
                unit_scorer.local_evidence(u_cuts[a], u_cuts[z]),
                marker_scorer.local_evidence(m_cuts[a], m_cuts[z]),
                atol=1e-12,
            )

    # Exact bridge omission must match zeroing that unit's emissions in marker space.
    for omit_u in range(len(u_starts)):
        em_zero = emission.copy()
        em_zero[:, u_starts[omit_u] : u_ends[omit_u]] = 0.0
        ref_scorer = DualBoundaryEvidence(em_zero, prior, phase, pi)
        np.testing.assert_allclose(
            unit_scorer.omitted_operators(u_cuts, omit_u),
            ref_scorer.operators(m_cuts),
            atol=1e-12,
        )


def test_allele_gene_units_and_logo_pruning_drop_single_gene_and_keep_multigene():
    from dataclasses import replace

    from barcodecnv.calling.shared_boundaries import (
        SharedBoundaryOptions,
        fit_shared_boundaries,
    )
    from barcodecnv.io.evidence import prepared_from_bundle

    # 24 SNPs grouped into 8 genes of 3 SNPs each (100 kb per gene, 200 kb spacing):
    # - G0..G1 (SNPs 0..5): balanced (1+1)
    # - G2 (SNPs 6..8): single high-depth ASE gene (strong 2+0 flip in all barcodes)
    # - G3..G4 (SNPs 9..14): balanced (1+1)
    # - G5..G7 (SNPs 15..23): genuine multi-gene 2+0 chromosomal segment
    n_bc, n_snps = 6, 24
    cn = np.full((n_bc, n_snps), 2, dtype=int)
    h1 = np.full((n_bc, n_snps), 8, dtype=int)
    h2 = np.full((n_bc, n_snps), 8, dtype=int)
    # Single-gene ASE outlier in G2 (SNPs 6..8): very deep monoallelic reads
    h1[:, 6:9] = 40
    h2[:, 6:9] = 0
    # True multi-gene haplotype imbalance in G5..G7 (SNPs 15..23)
    h1[:, 15:24] = 18
    h2[:, 15:24] = 0

    source = dual_prepared(cn, h1, h2, exposure=[100] * n_bc)
    b = source.bundle
    # Assign 8 disjoint gene spans (3 SNPs per gene, 1-based inclusive)
    starts = b.grid.start
    g_starts = np.array([int(starts[3 * (i // 3)]) for i in range(n_snps)], dtype=int)
    g_ends = np.array([int(starts[3 * (i // 3) + 2]) for i in range(n_snps)], dtype=int)
    # Allele-only bundle (reference_fractions = 0, mimicking Stage 1b)
    al_bundle = replace(
        b,
        reference_fractions=np.zeros_like(b.reference_fractions),
        gene_starts=g_starts,
        gene_ends=g_ends,
    )
    al_prep = prepared_from_bundle(al_bundle, kind="dual")

    opts = SharedBoundaryOptions(
        centromeres=(),
        boundary_penalty=5.0,
        search_threads=1,
    )
    model = api.HaplotypeCNModel1(depth_family="nb")
    params = Parameters(0.3)

    unpruned = fit_shared_boundaries(
        al_prep,
        model=model,
        parameters=params,
        options=opts,
        gene_units=True,
        prune_single_gene_cuts=False,
    )
    unpruned_ic = unpruned.boundaries[unpruned.boundaries["kind"] == "inferred_change"]
    # Without LOGO pruning, G2's single-gene ASE creates cuts bracketing SNPs 6..8
    assert len(unpruned_ic) >= 2
    assert (unpruned_ic["logo_removal_gain"] <= 0.0).any()

    pruned = fit_shared_boundaries(
        al_prep,
        model=model,
        parameters=params,
        options=opts,
        gene_units=True,
        prune_single_gene_cuts=True,
    )
    pruned_ic = pruned.boundaries[pruned.boundaries["kind"] == "inferred_change"]
    # Single-gene G2 cuts are pruned, while the multi-gene transition at SNP 15 survives
    assert len(pruned_ic) == 1
    assert pruned_ic.iloc[0]["gap_start"] >= int(starts[14])
    assert pruned_ic.iloc[0]["gap_end"] <= int(starts[15])
    assert (pruned.search["move"] == "prune_single_gene").any()
