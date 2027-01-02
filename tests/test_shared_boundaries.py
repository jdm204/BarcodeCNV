"""Independent CN/phase enumeration and channel-specific boundary recovery."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
import pytest
from _helpers import _synthetic_dual_bundle
from _helpers import count_boundary_prepared as prepared
from scipy.optimize import minimize_scalar
from scipy.sparse import csc_matrix
from scipy.special import logsumexp

from barcodecnv import (
    HaplotypeCNModelLarge,
    InferenceOptions,
    api,
    infer,
    with_reference,
)
from barcodecnv.calling.allele_genes import AlleleGenes
from barcodecnv.calling.boundary_evidence import (
    CountsBoundaryEvidence,
    DualBoundaryEvidence,
)
from barcodecnv.calling.depth_controls import DepthOptions
from barcodecnv.calling.focal_proposals import relocation_scores
from barcodecnv.calling.model import Parameters
from barcodecnv.calling.phase_paths import PhasePathPosterior
from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions, _BoundarySearch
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
    from barcodecnv.core.numerics.boundary_phase import phase_evidence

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
    fitted = scorer.fit_operators(scorer.operators(cuts), options)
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


@pytest.mark.parametrize("ploidy", [2, 3, 4])
def test_block_emissions_equal_full_workspace_with_gaps_and_shared_phase(ploidy):
    from barcodecnv.calling.joint import JointWorkspace

    cn = np.array([[2, 1, 2, 0, 3], [1, 1, 2, 3, 4]])
    source = dual_prepared(cn, cn * 2, cn[::-1])
    data = source.bundle.prepared()
    # Include both autosomal and non-PAR Y dosage under the XY diploid model.
    positions = np.array([10_000, 20_000, 30_000, 5_000_000, 6_000_000])
    grid = replace(
        data.grid, chrom=("chr1",) * 3 + ("chrY",) * 2, start=positions, end=positions
    )
    data = replace(
        data, grid=grid, loci=replace(data.loci, position=positions), sex_karyotype="XY"
    )
    model = api.HaplotypeCNModel1(baseline_ploidy=ploidy)
    params = Parameters(0.05)
    work = JointWorkspace(
        data, model, params, shared_phase=np.array([0.7, 0.3, np.nan, 0.95, 0.1])
    )
    variance = np.linspace(0, 0.4, len(data.genes.count))
    dense = np.stack(list(work.emissions(params, variance=variance)))
    depth = work.depth.block_depth(params, variance=variance)
    assert depth.values.shape[-1] == len(np.unique(model.depth_folds))
    np.testing.assert_array_equal(
        depth.expand(slice(None)), work.depth.emissions(params, variance=variance)
    )
    for markers in (np.array([0, 2]), np.array([3, 4]), np.array([1])):
        np.testing.assert_array_equal(
            work.block_emissions(depth, markers), dense[:, markers]
        )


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


def _reset_derivative(r, keep, redraw, alpha, beta):
    if r == 0.0 and alpha > 1.0:
        return np.inf
    if r == 1.0 and beta > 1.0:
        return -np.inf
    value = 0.0
    for i in range(len(keep)):
        a = keep[i]
        d = redraw[i] - a
        if d == 0.0:
            continue
        den = a + r * d
        if den == 0.0:
            return np.inf if d > 0.0 else -np.inf
        value += d / den
    if alpha > 1.0:
        value += (alpha - 1.0) / r
    if beta > 1.0:
        value -= (beta - 1.0) / (1.0 - r)
    return value


def _call_best_reset(keep, redraw, alpha, beta):
    from barcodecnv.core.numerics.boundary_transitions import _best_reset_buf

    a_act = np.empty(len(keep))
    d_act = np.empty(len(keep))
    return float(_best_reset_buf(keep, redraw, alpha, beta, a_act, d_act))


def test_best_reset_newton_matches_bisection():
    rng = np.random.default_rng(42)

    def bisection_ref(keep, redraw, alpha, beta):
        if _reset_derivative(0.0, keep, redraw, alpha, beta) <= 0:
            return 0.0
        if _reset_derivative(1.0, keep, redraw, alpha, beta) >= 0:
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _reset_derivative(mid, keep, redraw, alpha, beta) > 0:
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
        got = _call_best_reset(keep, redraw, alpha, beta)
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
    fit_tree = tree_scorer.fit_operators(tree_scorer.operators(cuts), opts)
    fit_fixed = fixed_scorer.fit_operators(fixed_scorer.operators(cuts), opts)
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
    from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions
    from barcodecnv.core.numerics.boundary_phase import (
        _coordinate_fit as phase_fit_log,
    )
    from barcodecnv.core.numerics.boundary_phase import (
        _phase_evidence_log,
        _phase_evidence_upper_bound_log,
        fit_phase_transitions,
        phase_evidence,
        phase_evidence_upper_bound,
    )
    from barcodecnv.core.numerics.boundary_transitions import (
        _coordinate_fit as counts_fit_log,
    )
    from barcodecnv.core.numerics.boundary_transitions import (
        fit_transitions,
        reset_log_prior,
    )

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


def test_counts_long_partition_uses_scaled_messages_and_matches_log(monkeypatch):
    from barcodecnv.core.numerics import boundary_transitions as bt

    # Each segment strongly disfavors one state, but every boundary allows
    # redraws. Summing all log spreads would wrongly exclude the fast path.
    prior = np.array([0.1, 0.8, 0.1])
    rng = np.random.default_rng(348)
    emission = rng.normal(size=(12, 16, 3))
    for j in range(16):
        emission[:, j, j % 3] -= 120.0
    options = SharedBoundaryOptions()
    with monkeypatch.context() as m:
        m.setattr(
            bt, "_coordinate_fit", lambda *args: pytest.fail("unexpected fallback")
        )
        scaled = bt.fit_transitions(emission, prior, options)
    with monkeypatch.context() as m:
        m.setattr(bt, "_prep_linear_em", lambda e: (None, None, False))
        log = bt.fit_transitions(emission, prior, options)
    np.testing.assert_allclose(scaled.resets, log.resets, atol=1e-9, rtol=0)
    np.testing.assert_allclose(scaled.evidence, log.evidence, atol=1e-9, rtol=0)
    assert scaled.log_prior == pytest.approx(log.log_prior, abs=1e-9)


@pytest.mark.parametrize("reverse", [False, True])
def test_counts_lost_component_retries_same_start_in_log_space(reverse, monkeypatch):
    from barcodecnv.core.numerics import boundary_transitions as bt

    # With no redraw, a previously negligible state can explain the suffix.
    # Each individual emission is representable, and the total stays positive.
    # Reversing the order puts the unsafe message in the backward sweep.
    emission = np.array([[[0.0, -270.0]] * 3 + [[-300.0, 0.0]] * 2])
    if reverse:
        emission = emission[:, ::-1].copy()
    prior = np.array([0.5, 0.5])
    initial = np.zeros(4)
    args = (initial, 1.0, 2.0, 1e-7, 1e-9, 1000)
    scaled, offsets, ok = bt._prep_linear_em(emission)
    assert ok
    _, forward_ok = bt._state_evidence_linear(scaled, offsets, prior, initial)
    assert forward_ok == reverse
    assert not bt._coordinate_fit_linear(scaled, offsets, prior, *args)[-1]
    # The original starting point must remain available for the log retry.
    np.testing.assert_array_equal(initial, np.zeros(4))

    retries = []
    log_fit = bt._coordinate_fit

    def record_retry(em, p, start, *settings):
        retries.append(start.copy())
        return log_fit(em, p, start, *settings)

    monkeypatch.setattr(bt, "_coordinate_fit", record_retry)
    bt.fit_transitions(emission, prior, SharedBoundaryOptions(), initial=initial)
    assert any(np.array_equal(start, initial) for start in retries)


def test_reset_optimizer_near_zero_pole_matches_bisection():
    from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions
    from barcodecnv.core.numerics.boundary_transitions import fit_transitions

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

    # Also verify _best_reset_buf directly against 60-step bisection on the same keep/redraw.
    keep = np.array([0.0] + [1.0] * 8)
    redraw = np.array([1.0] + [1.0 / 3.0 + 1e-8] * 8)
    alpha, beta = opts.reset_prior
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _reset_derivative(mid, keep, redraw, alpha, beta) > 0:
            lo = mid
        else:
            hi = mid
    ref = 0.5 * (lo + hi)
    assert _call_best_reset(keep, redraw, alpha, beta) == pytest.approx(ref, abs=1e-12)


def test_dual_phase_multi_segment_underflow_preserves_exact_bound_and_evidence():
    from barcodecnv.calling.boundary_evidence import DualBoundaryEvidence
    from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions
    from barcodecnv.core.numerics.boundary_phase import (
        _phase_evidence_log,
        _phase_evidence_upper_bound_log,
    )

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

    ub = float(scorer.operator_upper_bound(ops).sum())
    ub_log = float(_phase_evidence_upper_bound_log(ops, prior, pi[0]).sum())
    ev = float(scorer.evidence(cuts, opts.reset_probability).sum())
    ev_log = float(
        _phase_evidence_log(ops, prior, pi[0], np.full(3, opts.reset_probability)).sum()
    )
    fit = scorer.fit_operators(ops, opts)
    fit_score = float(fit.evidence.sum()) + fit.log_prior

    assert ub == pytest.approx(ub_log, abs=1e-11)
    assert ev == pytest.approx(ev_log, abs=1e-11)
    assert ub >= fit_score - 1e-10
    assert float(fit.evidence.sum()) == pytest.approx(-800.693147, abs=1e-4)


def test_reset_optimizer_near_one_endpoint_does_not_divide_by_zero():
    from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions
    from barcodecnv.core.numerics.boundary_transitions import fit_transitions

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


def test_deep_phase_rows_use_a_constant_cn_witness_without_fixing_the_state():
    from barcodecnv.core.numerics import boundary_phase as phase

    rng = np.random.default_rng(456)
    ops = rng.normal(size=(4, 8, 3, 2, 2))
    ops[:, :, 2] -= 1500
    # The only viable phase path switches at each block.
    ops[:, :, :, 0, 0] = ops[:, :, :, 1, 1] = -np.inf
    prior = np.array([0.2, 0.6, 0.2])
    pi = np.array([0.0, -np.inf])
    assert phase._prep_linear_ops(ops, prior, pi)[2].all()
    assert not phase._prep_linear_ops(ops, prior, pi, True)[2].any()
    options = SharedBoundaryOptions()
    fit = phase.fit_phase_transitions(ops, prior, pi, options)
    oracle = phase.fit_phase_transitions(ops, prior, pi, options, audit=True)
    np.testing.assert_allclose(fit.evidence, oracle.evidence, rtol=0, atol=1e-10)
    np.testing.assert_allclose(fit.resets, oracle.resets, rtol=0, atol=1e-10)

    # A state with zero prior cannot rescue conflicting CN requirements.
    ops[:, 0, 0] -= 1000
    ops[:, 1, 1] -= 1000
    ops[:, :, 2, 0, 1] = ops[:, :, 2, 1, 0] = 0
    assert not phase._prep_linear_ops(ops, np.array([0.2, 0.8, 0.0]), pi)[2].any()


def test_mixed_phase_rows_share_one_reset_fit(monkeypatch):
    from barcodecnv.core.numerics import boundary_phase as phase

    rng = np.random.default_rng(742)
    ops = rng.normal(size=(7, 5, 3, 2, 2))
    # Large offsets are harmless. Force conflicting strong states in two rows.
    ops += rng.uniform(-2000, -500, size=(7, 5, 1, 1, 1))
    for b in (1, 5):
        ops[b, 0, :2] -= 1000
        ops[b, 1, 2] -= 1000
    ops[2, :, :, 1, 0] = -np.inf
    original = ops.copy()
    prior = np.array([0.2, 0.6, 0.2])
    pi = np.log([0.8, 0.2])
    seed = np.array([0.2, 0.1, 0.4, 0.8])
    options = SharedBoundaryOptions()
    estimate, prepared = phase.prepare_phase_screen(ops, prior, pi)
    _, _, linear = prepared
    np.testing.assert_array_equal(linear, [True, False, True, True, True, False, True])
    np.testing.assert_allclose(
        estimate,
        phase.phase_evidence_upper_bound(ops, prior, pi).sum(),
        rtol=0,
        atol=1e-10,
    )

    with monkeypatch.context() as m:
        m.setattr(phase, "_coordinate_fit", lambda *a: pytest.fail("whole-fit replay"))
        m.setattr(phase, "_prep_linear_ops", lambda *a: pytest.fail("prepared twice"))
        mixed = phase.fit_phase_transitions(
            ops, prior, pi, options, initial=seed, prepared=prepared
        )
    audit = phase.fit_phase_transitions(
        ops, prior, pi, options, initial=seed, audit=True, prepared=prepared
    )
    monkeypatch.setattr(
        phase,
        "_prep_linear_ops",
        lambda *a: (ops, np.zeros(len(ops)), np.zeros(len(ops), dtype=bool)),
    )
    expected = phase.fit_phase_transitions(ops, prior, pi, options, initial=seed)
    np.testing.assert_array_equal(audit.resets, expected.resets)
    np.testing.assert_array_equal(audit.evidence, expected.evidence)
    np.testing.assert_array_equal(ops, original)
    np.testing.assert_allclose(mixed.resets, expected.resets, rtol=0, atol=1e-10)
    np.testing.assert_allclose(mixed.evidence, expected.evidence, rtol=0, atol=1e-10)
    assert (mixed.converged, mixed.iterations) == (
        expected.converged,
        expected.iterations,
    )


def test_mixed_phase_replays_unsafe_reset_from_original_seed(monkeypatch):
    from barcodecnv.core.numerics import boundary_phase as phase

    ops = np.random.default_rng(23).normal(size=(3, 3, 2, 2, 2))
    ops[1, 0, 0] -= 900
    seed = np.array([1e-80, 0.3])
    replayed = []
    log_fit = phase._coordinate_fit

    def record(ops, prior, pi, start, *args):
        replayed.append(start.copy())
        return log_fit(ops, prior, pi, start, *args)

    monkeypatch.setattr(phase, "_coordinate_fit", record)
    result = phase.fit_phase_transitions(
        ops,
        np.array([0.3, 0.7]),
        np.array([0.0, -np.inf]),
        SharedBoundaryOptions(),
        initial=seed,
    )
    np.testing.assert_array_equal(replayed, [[1e-80, 0.3]])
    assert np.isfinite(result.evidence).all()


def test_linear_phase_precheck_accounts_for_repeated_cn_prior_redraws():
    from barcodecnv.calling.boundary_evidence import DualBoundaryEvidence
    from barcodecnv.core.numerics.boundary_phase import (
        _phase_evidence_log,
        _prep_linear_ops,
    )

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
    assert not safe.any()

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
    from barcodecnv.prep.evidence import prepared_from_bundle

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

    opts_unpruned = SharedBoundaryOptions(
        centromeres=(),
        boundary_penalty=5.0,
        search_threads=1,
        allele_gene_units=True,
        prune_single_gene_allele_cuts=False,
    )
    opts_pruned = SharedBoundaryOptions(
        centromeres=(),
        boundary_penalty=5.0,
        search_threads=1,
        allele_gene_units=True,
        prune_single_gene_allele_cuts=True,
    )
    opts_marker_pruned = SharedBoundaryOptions(
        centromeres=(),
        boundary_penalty=5.0,
        search_threads=1,
        allele_gene_units=False,
        prune_single_gene_allele_cuts=True,
    )
    model = api.HaplotypeCNModel1(depth_family="nb")
    params = Parameters(0.3)

    unpruned = fit_shared_boundaries(
        al_prep,
        model=model,
        parameters=params,
        options=opts_unpruned,
    )
    unpruned_ic = unpruned.boundaries[unpruned.boundaries["kind"] == "inferred_change"]
    # Without LOGO pruning, G2's single-gene ASE creates cuts bracketing SNPs 6..8
    assert len(unpruned_ic) >= 2
    assert (unpruned_ic["logo_removal_gain"] <= 0.0).any()
    assert unpruned.metadata["allele_gene_guard"]["logo_status"] == "diagnostics_only"
    assert not bool(unpruned.search["logo_pruning_completed"].any())

    pruned = fit_shared_boundaries(
        al_prep,
        model=model,
        parameters=params,
        options=opts_pruned,
    )
    pruned_ic = pruned.boundaries[pruned.boundaries["kind"] == "inferred_change"]
    # Single-gene G2 cuts are pruned, while the multi-gene transition at SNP 15 survives
    assert len(pruned_ic) == 1
    assert pruned_ic.iloc[0]["gap_start"] >= int(starts[14])
    assert pruned_ic.iloc[0]["gap_end"] <= int(starts[15])
    assert pruned_ic.iloc[0]["logo_removal_gain"] > 0.0
    assert (pruned.search["move"] == "prune_single_gene").any()
    assert bool(pruned.search["logo_pruning_completed"].all())
    assert pruned.metadata["allele_gene_guard"]["logo_status"] == "active"

    # Disabling atomic gene units while keeping LOGO pruning enabled must still
    # run individual-gene LOGO pruning on marker-level search cuts.
    marker_pruned = fit_shared_boundaries(
        al_prep,
        model=model,
        parameters=params,
        options=opts_marker_pruned,
    )
    mp_ic = marker_pruned.boundaries[
        marker_pruned.boundaries["kind"] == "inferred_change"
    ]
    assert len(mp_ic) == 1
    assert mp_ic.iloc[0]["logo_removal_gain"] > 0.0
    assert (
        marker_pruned.metadata["allele_gene_guard"]["effective_allele_gene_units"]
        is False
    )
    assert (
        marker_pruned.metadata["allele_gene_guard"][
            "effective_prune_single_gene_allele_cuts"
        ]
        is True
    )


def test_iterative_logo_pruning_enforces_final_flank_invariant_and_separate_flags():
    from dataclasses import replace

    from barcodecnv.calling.shared_boundaries import (
        SharedBoundaryOptions,
        fit_shared_boundaries,
    )
    from barcodecnv.prep.evidence import prepared_from_bundle

    # 10 genes of 2 SNPs each (20 SNPs total), 4 barcodes:
    # - G0..G4: balanced 1+1 (10, 10)
    # - G5..G6: moderate 2+0 (14, 0)
    # - G7..G8: balanced 1+1 (8, 8)
    # - G9: single high-depth ASE spike 2+0 (60, 0)
    # Before pruning, cuts at G5, G7, G9 appear; G7 passes LOGO against (G7..G8)
    # while G9 fails (1-gene right flank). Once G9 is deleted, (G7..G9) is
    # dominated by G9's 2+0 spike, so G7 now fails LOGO on its expanded flank
    # and must be caught by iterative worst-first pruning.
    n_bc, n_genes, snps_per_gene = 4, 10, 2
    n_snps = n_genes * snps_per_gene
    cn = np.full((n_bc, n_snps), 2, dtype=int)
    h1 = np.full((n_bc, n_snps), 10, dtype=int)
    h2 = np.full((n_bc, n_snps), 10, dtype=int)
    h1[:, 10:14] = 14
    h2[:, 10:14] = 0
    h1[:, 14:18] = 8
    h2[:, 14:18] = 8
    h1[:, 18:20] = 60
    h2[:, 18:20] = 0

    source = dual_prepared(cn, h1, h2, exposure=[100] * n_bc)
    b = source.bundle
    starts = b.grid.start
    g_starts = np.array(
        [int(starts[snps_per_gene * (i // snps_per_gene)]) for i in range(n_snps)],
        dtype=int,
    )
    g_ends = np.array(
        [
            int(starts[snps_per_gene * (i // snps_per_gene) + snps_per_gene - 1])
            for i in range(n_snps)
        ],
        dtype=int,
    )
    al_prep = prepared_from_bundle(
        replace(
            b,
            reference_fractions=np.zeros_like(b.reference_fractions),
            gene_starts=g_starts,
            gene_ends=g_ends,
        ),
        kind="dual",
    )
    model = api.HaplotypeCNModel1(depth_family="nb")
    params = Parameters(0.3)

    unpruned = fit_shared_boundaries(
        al_prep,
        model=model,
        parameters=params,
        options=SharedBoundaryOptions(
            centromeres=(),
            boundary_penalty=5.0,
            search_threads=1,
            allele_gene_units=True,
            prune_single_gene_allele_cuts=False,
        ),
    )
    unpruned_ic = unpruned.boundaries[unpruned.boundaries["kind"] == "inferred_change"]
    assert len(unpruned_ic) >= 3

    pruned = fit_shared_boundaries(
        al_prep,
        model=model,
        parameters=params,
        options=SharedBoundaryOptions(
            centromeres=(),
            boundary_penalty=5.0,
            search_threads=1,
            allele_gene_units=True,
            prune_single_gene_allele_cuts=True,
        ),
    )
    ic = pruned.boundaries[pruned.boundaries["kind"] == "inferred_change"]
    # Every retained cut must strictly pass LOGO on its final flanks.
    assert (ic["logo_removal_gain"] > 0.0).all()
    assert bool(pruned.search["logo_pruning_completed"].all())
    assert pruned.metadata["allele_gene_guard"]["pruning_completed"] is True
    pruned_steps = pruned.search[pruned.search["move"] == "prune_single_gene"]
    assert len(pruned_steps) >= 2
    audit = pruned.metadata["stage1_allele_logo_audit"]
    assert sum(row["decision"] == "pruned" for row in audit) >= 2

    # Separate tracking of search convergence vs pruning completion when search
    # hits max_iterations before converging.
    capped = fit_shared_boundaries(
        al_prep,
        model=model,
        parameters=params,
        options=SharedBoundaryOptions(
            centromeres=(),
            boundary_penalty=5.0,
            search_threads=1,
            max_iterations=1,
            allele_gene_units=True,
            prune_single_gene_allele_cuts=True,
        ),
    )
    assert not bool(capped.search["converged"].any())
    assert bool(capped.search["logo_pruning_completed"].all())
    capped_ic = capped.boundaries[capped.boundaries["kind"] == "inferred_change"]
    assert (capped_ic["logo_removal_gain"] > 0.0).all()


def test_overlapping_genes_preserve_multigene_signal_and_explicit_no_spans_status():

    from scipy.sparse import csc_matrix

    from barcodecnv.calling.boundary_evidence import DualBoundaryEvidence
    from barcodecnv.calling.shared_boundaries import (
        SharedBoundaryOptions,
        fit_shared_boundaries,
    )
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Grid, Loci
    from barcodecnv.prep.evidence import prepared_from_bundle

    # Build 8 SNPs:
    # - Gene A [10_000, 30_000]: unique SNPs at 10_000, 15_000 (2+0)
    # - Gene B [20_000, 40_000]: unique SNPs at 35_000, 40_000 (2+0), overlapping A
    # - Gene C [60_000, 70_000]: SNPs at 60_000, 65_000 (1+1)
    # - Gene D [80_000, 90_000]: SNPs at 80_000, 85_000 (1+1)
    def _make_overlap_prep(snp_positions, *, with_spans=True):
        n_bc = 4
        pos = np.asarray(snp_positions, dtype=np.int64)
        grid = Grid(("chr1",) * len(pos), pos, pos)
        loci = Loci(np.arange(len(pos)), pos, np.linspace(0.0, 0.08, len(pos)))
        h1_mat = np.zeros((len(pos), n_bc), dtype=np.int64)
        h2_mat = np.zeros((len(pos), n_bc), dtype=np.int64)
        h1_mat[:4, :] = 25
        h2_mat[:4, :] = 0
        h1_mat[4:, :] = 12
        h2_mat[4:, :] = 12
        gene_markers = np.array([0, 2, 4, 6], dtype=np.int64)
        gene_ids = ("GeneA", "GeneB", "GeneC", "GeneD")
        g_starts = (
            np.array([10_000, 20_000, 60_000, 80_000], dtype=np.int64)
            if with_spans
            else None
        )
        g_ends = (
            np.array([30_000, 40_000, 70_000, 90_000], dtype=np.int64)
            if with_spans
            else None
        )
        bundle = CellBundle(
            grid=grid,
            loci=loci,
            gene_ids=gene_ids,
            gene_markers=gene_markers,
            reference_fractions=np.zeros(len(gene_ids)),
            cell_ids=tuple(f"c{i}" for i in range(n_bc)),
            barcode_labels=tuple(f"b{i}" for i in range(n_bc)),
            libraries=np.full(n_bc, 100.0),
            expression=csc_matrix((len(gene_ids), n_bc), dtype=np.int64),
            h1=csc_matrix(h1_mat),
            h2=csc_matrix(h2_mat),
            het=np.ones(len(pos)),
            gene_starts=g_starts,
            gene_ends=g_ends,
        )
        return prepared_from_bundle(bundle, kind="dual")

    opts = SharedBoundaryOptions(
        centromeres=(),
        boundary_penalty=5.0,
        search_threads=1,
        allele_gene_units=True,
        prune_single_gene_allele_cuts=True,
    )
    model = api.HaplotypeCNModel1(depth_family="nb")
    params = Parameters(0.3)

    # Case 1: Overlapping A & B each have unique SNPs -> genuine multi-gene cut kept.
    prep_unique = _make_overlap_prep(
        [10_000, 15_000, 35_000, 40_000, 60_000, 65_000, 80_000, 85_000]
    )
    res_unique = fit_shared_boundaries(
        prep_unique, model=model, parameters=params, options=opts
    )
    ic_unique = res_unique.boundaries[
        res_unique.boundaries["kind"] == "inferred_change"
    ]
    assert len(ic_unique) == 1
    assert ic_unique.iloc[0]["logo_removal_gain"] > 0.0

    # Verify exact numerical parity of omitted_range_operators on a sub-unit slice.
    rng = np.random.default_rng(7)
    em = rng.normal(0.0, 1.0, size=(3, 8, 4, 2))
    prior = np.array([0.15, 0.55, 0.15, 0.15])
    stay = np.full(7, 0.9)
    phase = np.log(
        np.stack([np.stack([stay, 1 - stay], -1), np.stack([1 - stay, stay], -1)], -2)
    )
    pi = np.log(np.full((8, 2), 0.5))
    u_scorer = DualBoundaryEvidence(
        em, prior, phase, pi, unit_bounds=(np.array([0, 4, 6]), np.array([4, 6, 8]))
    )
    em_zero = em.copy()
    em_zero[:, 0:2] = 0.0
    ref_scorer = DualBoundaryEvidence(em_zero, prior, phase, pi)
    np.testing.assert_allclose(
        u_scorer.omitted_range_operators((0, 1, 3), 0, 2),
        ref_scorer.operators((0, 4, 8)),
        atol=1e-12,
    )

    # Case 2: All 4 left SNPs lie inside the shared A∩B overlap [20_000, 30_000]
    # -> ambiguous overlap SNPs cannot prove two independent genes -> pruned.
    prep_ambig = _make_overlap_prep(
        [21_000, 23_000, 25_000, 28_000, 60_000, 65_000, 80_000, 85_000]
    )
    res_ambig = fit_shared_boundaries(
        prep_ambig, model=model, parameters=params, options=opts
    )
    ic_ambig = res_ambig.boundaries[res_ambig.boundaries["kind"] == "inferred_change"]
    assert len(ic_ambig) == 0
    assert any(
        row["decision"] == "pruned" and row["dominant_flank_ambiguous_snps"] == 4
        for row in res_ambig.metadata["stage1_allele_logo_audit"]
    )

    # Case 3: Legacy input without gene_starts/gene_ends -> explicit status, no silent fallback.
    prep_nospans = _make_overlap_prep(
        [10_000, 15_000, 35_000, 40_000, 60_000, 65_000, 80_000, 85_000],
        with_spans=False,
    )
    res_nospans = fit_shared_boundaries(
        prep_nospans, model=model, parameters=params, options=opts
    )
    guard = res_nospans.metadata["allele_gene_guard"]
    assert guard["logo_status"] == "unavailable_no_gene_spans"
    assert guard["effective_allele_gene_units"] is False
    assert guard["effective_prune_single_gene_allele_cuts"] is False
    ic_ns = res_nospans.boundaries[res_nospans.boundaries["kind"] == "inferred_change"]
    assert ic_ns["logo_removal_gain"].isna().all()
    assert (ic_ns["dominant_flank_gene"] == "").all()


def test_atomic_gene_unit_genomic_extent_keeps_exported_cut_outside_gene():
    from scipy.sparse import csc_matrix

    from barcodecnv.calling.shared_boundaries import (
        SharedBoundaryOptions,
        fit_shared_boundaries,
    )
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Grid, Loci
    from barcodecnv.prep.evidence import prepared_from_bundle

    # Left flank: G1 [10_000, 20_000] (SNPs 10k, 15k) + G2 [25_000, 39_000] (last SNP at 30_000!)
    # Right flank: G3 [40_000, 50_000] (first SNP at 40_000) + G4 [55_000, 65_000] (SNPs 55k, 60k)
    n_bc = 4
    pos = np.array(
        [10_000, 15_000, 25_000, 30_000, 40_000, 45_000, 55_000, 60_000], dtype=np.int64
    )
    grid = Grid(("chr1",) * len(pos), pos, pos)
    loci = Loci(np.arange(len(pos)), pos, np.linspace(0.0, 0.05, len(pos)))
    h1_mat = np.zeros((len(pos), n_bc), dtype=np.int64)
    h2_mat = np.zeros((len(pos), n_bc), dtype=np.int64)
    h1_mat[:4, :] = 25
    h2_mat[:4, :] = 0
    h1_mat[4:, :] = 12
    h2_mat[4:, :] = 12
    bundle = CellBundle(
        grid=grid,
        loci=loci,
        gene_ids=("G1", "G2", "G3", "G4"),
        gene_markers=np.array([0, 2, 4, 6], dtype=np.int64),
        reference_fractions=np.zeros(4),
        cell_ids=tuple(f"c{i}" for i in range(n_bc)),
        barcode_labels=tuple(f"b{i}" for i in range(n_bc)),
        libraries=np.full(n_bc, 100.0),
        expression=csc_matrix((4, n_bc), dtype=np.int64),
        h1=csc_matrix(h1_mat),
        h2=csc_matrix(h2_mat),
        het=np.ones(len(pos)),
        gene_starts=np.array([10_000, 25_000, 40_000, 55_000], dtype=np.int64),
        gene_ends=np.array([20_000, 39_000, 50_000, 65_000], dtype=np.int64),
    )
    prep = prepared_from_bundle(bundle, kind="dual")
    opts = SharedBoundaryOptions(
        centromeres=(),
        boundary_penalty=5.0,
        search_threads=1,
        allele_gene_units=True,
        prune_single_gene_allele_cuts=True,
    )
    res = fit_shared_boundaries(
        prep,
        model=api.HaplotypeCNModel1(depth_family="nb"),
        parameters=Parameters(0.3),
        options=opts,
    )
    ic = res.boundaries[res.boundaries["kind"] == "inferred_change"]
    assert len(ic) == 1
    row = ic.iloc[0]
    # Policy gap and exported coordinate stay strictly outside G2 (ending at 39_000) and G3 (40_000).
    assert int(row["gap_start"]) == 39_000
    assert int(row["gap_end"]) == 39_999
    assert int(row["coordinate"]) == 39_499
    # Raw SNP observation gap is preserved separately.
    assert int(row["obs_gap_start"]) == 30_000
    assert int(row["obs_gap_end"]) == 39_999
    # Profiles must also respect atomic unit spans.
    prof_at_cut = res.profiles[res.profiles["cut_index"] == 4]
    assert len(prof_at_cut) == 1
    assert int(prof_at_cut.iloc[0]["gap_start"]) == 39_000
    assert int(prof_at_cut.iloc[0]["gap_end"]) == 39_999


def _make_desert_prep(*, single_gene_per_side: bool, annotated=True, balanced=False):
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Grid, Loci
    from barcodecnv.prep.evidence import prepared_from_bundle

    n_bc = 4
    left_snps = np.linspace(100_000, 155_000, 12, dtype=np.int64)
    right_snps = np.linspace(9_800_000, 9_855_000, 12, dtype=np.int64)
    # Flat RNA genes spanning the whole 10 Mb chromosome (including across the desert)
    if single_gene_per_side:
        g_starts = np.array(
            [100_000, 1_500_000, 3_500_000, 6_500_000, 8_500_000, 9_800_000],
            dtype=np.int64,
        )
        g_ends = np.array(
            [160_000, 1_510_000, 3_510_000, 6_510_000, 8_510_000, 9_860_000],
            dtype=np.int64,
        )
    else:
        # 2 genes of 6 SNPs each on each side of the desert
        g_starts = np.array(
            [
                100_000,
                130_000,
                1_500_000,
                3_500_000,
                6_500_000,
                8_500_000,
                9_800_000,
                9_830_000,
            ],
            dtype=np.int64,
        )
        g_ends = np.array(
            [
                126_000,
                160_000,
                1_510_000,
                3_510_000,
                6_510_000,
                8_510_000,
                9_826_000,
                9_860_000,
            ],
            dtype=np.int64,
        )
    all_pos = np.sort(np.unique(np.concatenate((left_snps, right_snps, g_starts))))
    grid = Grid(("chr1",) * len(all_pos), all_pos, all_pos)
    snp_pos = np.concatenate((left_snps, right_snps))
    snp_markers = np.searchsorted(all_pos, snp_pos)
    loci = Loci(snp_markers, snp_pos, snp_pos * 1e-8)
    gene_markers = np.searchsorted(all_pos, g_starts)
    n_genes = len(g_starts)
    gene_ids = tuple(f"G{i}" for i in range(n_genes))
    # Flat diploid RNA counts
    counts = csc_matrix(np.full((n_genes, n_bc), 40, dtype=np.int64))
    # Left block: strong 2+0; Right block: balanced 1+1
    h1_mat = np.zeros((len(snp_pos), n_bc), dtype=np.int64)
    h2_mat = np.zeros((len(snp_pos), n_bc), dtype=np.int64)
    h1_mat[:12, :] = 15
    h2_mat[:12, :] = 0
    h1_mat[12:, :] = 8
    h2_mat[12:, :] = 8
    if balanced:
        h1_mat[:] = h2_mat[:] = 8
    bundle = CellBundle(
        grid=grid,
        loci=loci,
        gene_ids=gene_ids,
        gene_markers=gene_markers,
        reference_fractions=np.full(n_genes, 1.0 / n_genes),
        cell_ids=tuple(f"c{i}" for i in range(n_bc)),
        barcode_labels=tuple(f"b{i}" for i in range(n_bc)),
        libraries=np.full(n_bc, float(40 * n_genes)),
        expression=counts,
        h1=csc_matrix(h1_mat),
        h2=csc_matrix(h2_mat),
        het=np.ones(len(snp_pos)),
        gene_starts=g_starts if annotated else None,
        gene_ends=g_ends if annotated else None,
    )
    return prepared_from_bundle(bundle, kind="dual")


@pytest.mark.parametrize("annotated", [False, True])
@pytest.mark.parametrize("balanced", [False, True])
def test_desert_uses_split_gain_without_map_labels(monkeypatch, annotated, balanced):
    from barcodecnv.calling import breakpoint_merge as bm
    from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions

    collect = bm._collect_snp_desert_candidates

    def with_diffuse_posteriors(calls, minimum):
        p = calls.probabilities
        return collect(
            replace(
                calls, probabilities=np.where(np.isnan(p), np.nan, 1.0 / p.shape[-1])
            ),
            minimum,
        )

    monkeypatch.setattr(bm, "_collect_snp_desert_candidates", with_diffuse_posteriors)
    res = bm.fit_decoupled_dual_boundaries(
        _make_desert_prep(
            single_gene_per_side=False, annotated=annotated, balanced=balanced
        ),
        model=api.HaplotypeCNModel1(depth_family="nb"),
        options=SharedBoundaryOptions(
            centromeres=(), boundary_penalty=5.0, search_threads=1
        ),
    )
    (gap,) = (
        r
        for r in res.metadata["stage1_allele_logo_audit"]
        if r["source"] == "snp_desert"
    )
    assert (gap["removal_gain"] > 0) == (not balanced)
    assert gap["decision"] == ("pruned" if balanced else "kept")


def test_desert_omission_cannot_rescue_negative_full_gain(monkeypatch):
    from barcodecnv.calling import breakpoint_merge as bm
    from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions

    gains = iter([-1.0])
    monkeypatch.setattr(
        bm._DesertGuardEvaluator, "_split_gain", lambda *args: next(gains, 2.0)
    )
    res = bm.fit_decoupled_dual_boundaries(
        _make_desert_prep(single_gene_per_side=False),
        model=api.HaplotypeCNModel1(depth_family="nb"),
        options=SharedBoundaryOptions(
            centromeres=(), boundary_penalty=5.0, search_threads=1
        ),
    )
    (gap,) = (
        r
        for r in res.metadata["stage1_allele_logo_audit"]
        if r["source"] == "snp_desert"
    )
    assert gap["removal_gain"] < 0 < gap["logo_removal_gain"]
    assert gap["decision"] == "pruned"


def test_decoupled_snp_desert_rejects_single_gene_and_keeps_multigene():
    from barcodecnv.calling.breakpoint_merge import fit_decoupled_dual_boundaries
    from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions

    opts = SharedBoundaryOptions(
        centromeres=(),
        boundary_penalty=5.0,
        max_gap_bp=5_000_000,
        search_threads=1,
        allele_gene_units=True,
        prune_single_gene_allele_cuts=True,
    )
    model = api.HaplotypeCNModel1(depth_family="nb")

    # 12 SNPs in 1 gene per side across a >5 Mb desert -> 0 final joint cuts!
    res_single = fit_decoupled_dual_boundaries(
        _make_desert_prep(single_gene_per_side=True),
        model=model,
        options=opts,
    )
    ic_single = res_single.boundaries[
        res_single.boundaries["kind"] == "inferred_change"
    ]
    assert len(ic_single) == 0
    assert any(
        row["source"] == "snp_desert" and row["decision"] == "pruned"
        for row in res_single.metadata["stage1_allele_logo_audit"]
    )

    # Both SNP-bearing genes are absent from the expression matrix. Stage
    # 1b and the desert guard must still see the original individual spans.
    collapsed = _collapse_expression_rows(
        _make_desert_prep(single_gene_per_side=True), [(1, (0, 1)), (4, (4, 5))]
    )
    guarded = fit_decoupled_dual_boundaries(collapsed, model=model, options=opts)
    assert not (guarded.boundaries.kind == "inferred_change").any()
    assert any(
        row["source"] == "snp_desert"
        and row["decision"] == "pruned"
        and row["dominant_flank_gene"] in ("G0", "G5")
        for row in guarded.metadata["stage1_allele_logo_audit"]
    )

    # 2 genes of 6 SNPs each per side across the same desert -> desert cut retained!
    res_multi = fit_decoupled_dual_boundaries(
        _make_desert_prep(single_gene_per_side=False),
        model=model,
        options=opts,
    )
    ic_multi = res_multi.boundaries[res_multi.boundaries["kind"] == "inferred_change"]
    assert len(ic_multi) == 1
    assert ic_multi.iloc[0]["boundary_source"] == "snp_desert"
    assert any(
        row["source"] == "snp_desert"
        and row["decision"] == "kept"
        and row["joint_boundary_id"] == ic_multi.iloc[0]["boundary_id"]
        for row in res_multi.metadata["stage1_allele_logo_audit"]
    )


def test_decoupled_dual_preserves_stage1b_logo_audit_and_avoids_recompute(
    tmp_path, monkeypatch
):
    from scipy.sparse import csc_matrix

    from barcodecnv.calling.boundary_evidence import DualBoundaryEvidence
    from barcodecnv.calling.breakpoint_merge import fit_decoupled_dual_boundaries
    from barcodecnv.calling.shared_boundaries import (
        SharedBoundaryOptions,
        fit_shared_boundaries,
    )
    from barcodecnv.calling.shared_boundary_result import SharedBoundaryResult
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Grid, Loci
    from barcodecnv.prep.evidence import prepared_from_bundle

    # 12 genes spaced by 150 kb (2 SNPs per gene on genes 0..7; genes 8..11 RNA-only gain)
    # - G0..G1: balanced 1+1
    # - G2: single-gene ASE spike (should be pruned in Stage 1b & audited)
    # - G3..G4: balanced 1+1
    # - G5..G7: genuine multi-gene 2+0 (allele cut kept & propagated to final result)
    # - G8..G11: RNA-only dosage gain (RNA cut kept with boundary_source='rna', NaN logo)
    n_bc = 6
    n_genes = 12
    g_starts = np.array([100_000 + i * 200_000 for i in range(n_genes)], dtype=np.int64)
    g_ends = g_starts + 80_000
    snp_pos = np.array(
        [int(g_starts[g] + off) for g in range(8) for off in (10_000, 40_000)],
        dtype=np.int64,
    )
    all_pos = np.sort(np.unique(np.concatenate((g_starts, snp_pos))))
    grid = Grid(("chr1",) * len(all_pos), all_pos, all_pos)
    snp_markers = np.searchsorted(all_pos, snp_pos)
    gene_markers = np.searchsorted(all_pos, g_starts)
    loci = Loci(snp_markers, snp_pos, snp_pos * 1e-8)

    counts = np.full((n_genes, n_bc), 40, dtype=np.int64)
    # Strong RNA gain on G8..G11 in half the barcodes
    counts[8:, :3] = 120
    h1_mat = np.full((len(snp_pos), n_bc), 8, dtype=np.int64)
    h2_mat = np.full((len(snp_pos), n_bc), 8, dtype=np.int64)
    # Single-gene ASE spike in G2 (SNPs 4..5)
    h1_mat[4:6, :] = 40
    h2_mat[4:6, :] = 0
    # Multi-gene 2+0 in G5..G7 (SNPs 10..15)
    h1_mat[10:16, :] = 20
    h2_mat[10:16, :] = 0

    bundle = CellBundle(
        grid=grid,
        loci=loci,
        gene_ids=tuple(f"G{i}" for i in range(n_genes)),
        gene_markers=gene_markers,
        reference_fractions=np.full(n_genes, 40.0 / 2000.0),
        cell_ids=tuple(f"c{i}" for i in range(n_bc)),
        barcode_labels=tuple(f"b{i}" for i in range(n_bc)),
        libraries=np.full(n_bc, 2000.0),
        expression=csc_matrix(counts),
        h1=csc_matrix(h1_mat),
        h2=csc_matrix(h2_mat),
        het=np.ones(len(snp_pos)),
        gene_starts=g_starts,
        gene_ends=g_ends,
    )
    prep = prepared_from_bundle(bundle, kind="dual")
    opts = SharedBoundaryOptions(
        centromeres=(),
        boundary_penalty=5.0,
        search_threads=1,
        allele_gene_units=True,
        prune_single_gene_allele_cuts=True,
    )
    model = api.HaplotypeCNModel1(depth_family="nb")
    out_dir = tmp_path / "decoupled_calls"
    phase = object()

    def check_phase(data, **kwargs):
        from barcodecnv.calling.shared_boundaries import fit_shared_boundaries

        fixed = "fixed_cuts_by_chrom" in kwargs
        assert kwargs.pop("phase_paths", None) is (phase if fixed else None)
        assert kwargs.pop("shared_phase", None) is (phase if fixed else None)
        fit = fit_shared_boundaries(data, **kwargs)
        assert fit.metadata["options"]["focal_candidates"] == (
            32 if data.kind == "dual" and not fixed else 0
        )
        return fit

    res = fit_decoupled_dual_boundaries(
        prep,
        model=model,
        options=opts,
        out=out_dir,
        shared_phase=phase,
        phase_paths=phase,
        _fit_fn=check_phase,
    )
    assert res.metadata["stage1_allele_focal_candidates"] == 32
    assert res.metadata["stage1_allele_phase"] == "prepared_prior"

    ic = res.boundaries[res.boundaries["kind"] == "inferred_change"]
    allele_rows = ic[ic["boundary_source"].isin(["allele", "rna+allele"])]
    rna_rows = ic[ic["boundary_source"] == "rna"]
    assert len(allele_rows) == 1
    assert len(rna_rows) >= 1
    # Retained allele cut carries its Stage-1b LOGO evidence into the joint result.
    assert np.isfinite(allele_rows.iloc[0]["logo_removal_gain"])
    assert allele_rows.iloc[0]["logo_removal_gain"] > 0.0
    assert allele_rows.iloc[0]["dominant_flank_gene"] != ""
    # RNA-only cut stays explicitly distinguished (untested by allele LOGO).
    assert rna_rows["logo_removal_gain"].isna().all()
    assert (rna_rows["dominant_flank_gene"] == "").all()

    # Audit table preserves both pruned single-gene cuts and kept allele mapping.
    audit = res.metadata["stage1_allele_logo_audit"]
    kept_audit = [r for r in audit if r["decision"] == "kept"]
    pruned_audit = [r for r in audit if r["decision"] == "pruned"]
    assert len(pruned_audit) >= 1
    assert len(kept_audit) == 1
    assert kept_audit[0]["joint_boundary_id"] == allele_rows.iloc[0]["boundary_id"]

    # Saved snapshot preserves boundaries LOGO diagnostics and audit metadata.
    loaded = SharedBoundaryResult.load(out_dir)
    loaded_ic = loaded.boundaries[loaded.boundaries["kind"] == "inferred_change"]
    loaded_al = loaded_ic[loaded_ic["boundary_source"].isin(["allele", "rna+allele"])]
    assert len(loaded_al) == 1
    assert loaded_al.iloc[0]["logo_removal_gain"] == pytest.approx(
        allele_rows.iloc[0]["logo_removal_gain"]
    )
    assert len(loaded.metadata["stage1_allele_logo_audit"]) == len(audit)

    # Verify build_block_tables does not recompute cut_logo_sensitivity when all cuts pass.
    from dataclasses import replace

    h1_clean = np.full((len(snp_pos), n_bc), 8, dtype=np.int64)
    h2_clean = np.full((len(snp_pos), n_bc), 8, dtype=np.int64)
    h1_clean[10:16, :] = 20
    h2_clean[10:16, :] = 0
    clean_al = prepared_from_bundle(
        replace(
            bundle,
            reference_fractions=np.zeros(n_genes),
            h1=csc_matrix(h1_clean),
            h2=csc_matrix(h2_clean),
        ),
        kind="dual",
    )
    calls_count = 0
    orig_logo = DualBoundaryEvidence.cut_logo_sensitivity

    def spy_logo(self, *args, **kwargs):
        nonlocal calls_count
        calls_count += 1
        return orig_logo(self, *args, **kwargs)

    monkeypatch.setattr(DualBoundaryEvidence, "cut_logo_sensitivity", spy_logo)
    res_clean = fit_shared_boundaries(
        clean_al, model=model, parameters=Parameters(0.3), options=opts
    )
    assert (
        len(res_clean.boundaries[res_clean.boundaries["kind"] == "inferred_change"])
        == 1
    )
    assert calls_count == 1


def test_decoupled_stage1c_preserves_protected_gap_and_adjacent_base_cut():
    from scipy.sparse import csc_matrix

    from barcodecnv.calling.breakpoint_merge import fit_decoupled_dual_boundaries
    from barcodecnv.calling.shared_boundaries import (
        SharedBoundaryOptions,
    )
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Grid, Loci
    from barcodecnv.prep.evidence import prepared_from_bundle

    def _run_fixture(g_starts, g_ends, snp_pos):
        n_bc = 4
        n_genes = len(g_starts)
        all_pos = np.sort(np.unique(np.concatenate((g_starts, snp_pos))))
        grid = Grid(("chr1",) * len(all_pos), all_pos, all_pos)
        snp_markers = np.searchsorted(all_pos, snp_pos)
        gene_markers = np.searchsorted(all_pos, g_starts)
        loci = Loci(snp_markers, snp_pos, snp_pos * 1e-8)
        counts = np.full((n_genes, n_bc), 40, dtype=np.int64)
        h1_mat = np.zeros((len(snp_pos), n_bc), dtype=np.int64)
        h2_mat = np.zeros((len(snp_pos), n_bc), dtype=np.int64)
        mid_n = len(snp_pos) // 2
        h1_mat[:mid_n, :] = 25
        h2_mat[:mid_n, :] = 0
        h1_mat[mid_n:, :] = 12
        h2_mat[mid_n:, :] = 12
        bundle = CellBundle(
            grid=grid,
            loci=loci,
            gene_ids=tuple(f"G{i}" for i in range(n_genes)),
            gene_markers=gene_markers,
            reference_fractions=np.full(n_genes, 40.0 / 2000.0),
            cell_ids=tuple(f"c{i}" for i in range(n_bc)),
            barcode_labels=tuple(f"b{i}" for i in range(n_bc)),
            libraries=np.full(n_bc, 2000.0),
            expression=csc_matrix(counts),
            h1=csc_matrix(h1_mat),
            h2=csc_matrix(h2_mat),
            het=np.ones(len(snp_pos)),
            gene_starts=g_starts,
            gene_ends=g_ends,
        )
        prep = prepared_from_bundle(bundle, kind="dual")
        opts = SharedBoundaryOptions(
            centromeres=(),
            boundary_penalty=5.0,
            search_threads=1,
            allele_gene_units=True,
            prune_single_gene_allele_cuts=True,
        )
        return fit_decoupled_dual_boundaries(
            prep, model=api.HaplotypeCNModel1(depth_family="nb"), options=opts
        )

    # Case 1: Left gene ends at 69,000 with last SNP at 60,000; right starts at 70,000.
    # Final dual result must retain 69,499 inside [69,000, 69,999] rather than shifting
    # back to 64,999 inside the left gene.
    res_prot = _run_fixture(
        g_starts=np.array([10_000, 50_000, 70_000, 90_000], dtype=np.int64),
        g_ends=np.array([30_000, 69_000, 80_000, 100_000], dtype=np.int64),
        snp_pos=np.array(
            [10_000, 20_000, 55_000, 60_000, 70_000, 75_000, 90_000, 95_000],
            dtype=np.int64,
        ),
    )
    ic_prot = res_prot.boundaries[res_prot.boundaries["kind"] == "inferred_change"]
    assert len(ic_prot) == 1
    row = ic_prot.iloc[0]
    assert int(row["coordinate"]) == 69_499
    assert int(row["gap_start"]) == 69_000
    assert int(row["gap_end"]) == 69_999
    assert int(row["obs_gap_start"]) == 60_000
    assert int(row["obs_gap_end"]) == 69_999
    assert row["logo_status"] == "tested"
    assert row["logo_removal_gain"] > 0.0
    assert len(res_prot.segments) == 2
    assert int(res_prot.segments.iloc[0]["end"]) == 69_499
    assert int(res_prot.segments.iloc[1]["start"]) == 69_499
    left_pos = set(
        res_prot.prepared.bundle.grid.start[
            list(res_prot.segments.iloc[0]["marker_indices"])
        ]
    )
    right_pos = set(
        res_prot.prepared.bundle.grid.start[
            list(res_prot.segments.iloc[1]["marker_indices"])
        ]
    )
    assert 60_000 in left_pos and 70_000 in right_pos
    kept_audit = [
        a
        for a in res_prot.metadata["stage1_allele_logo_audit"]
        if a["decision"] == "kept"
    ]
    assert len(kept_audit) == 1
    assert kept_audit[0]["coordinate"] == 69_499
    assert kept_audit[0]["joint_coordinate"] == 69_499

    # Case 2: Adjacent 1-based SNPs at 60,000 and 60,001 -> zero-based cut at 60,000
    # must place 60,000 in the left segment and 60,001 in the right segment without shifting.
    res_adj = _run_fixture(
        g_starts=np.array([10_000, 50_000, 60_001, 90_000], dtype=np.int64),
        g_ends=np.array([30_000, 60_000, 80_000, 100_000], dtype=np.int64),
        snp_pos=np.array(
            [10_000, 20_000, 55_000, 60_000, 60_001, 75_000, 90_000, 95_000],
            dtype=np.int64,
        ),
    )
    ic_adj = res_adj.boundaries[res_adj.boundaries["kind"] == "inferred_change"]
    assert len(ic_adj) == 1
    row_a = ic_adj.iloc[0]
    assert int(row_a["coordinate"]) == 60_000
    assert int(row_a["gap_start"]) == 60_000
    assert int(row_a["gap_end"]) == 60_000
    assert row_a["logo_removal_gain"] > 0.0
    assert len(res_adj.segments) == 2
    assert int(res_adj.segments.iloc[0]["end"]) == 60_000
    assert int(res_adj.segments.iloc[1]["start"]) == 60_000
    left_pos_a = set(
        res_adj.prepared.bundle.grid.start[
            list(res_adj.segments.iloc[0]["marker_indices"])
        ]
    )
    right_pos_a = set(
        res_adj.prepared.bundle.grid.start[
            list(res_adj.segments.iloc[1]["marker_indices"])
        ]
    )
    assert 60_000 in left_pos_a and 60_000 not in right_pos_a
    assert 60_001 in right_pos_a and 60_001 not in left_pos_a
    kept_adj = [
        a
        for a in res_adj.metadata["stage1_allele_logo_audit"]
        if a["decision"] == "kept"
    ]
    assert len(kept_adj) == 1
    assert kept_adj[0]["coordinate"] == 60_000
    assert kept_adj[0]["joint_coordinate"] == 60_000


def test_local_window_shortlist_ranks_by_in_window_depth():
    from scipy.sparse import csc_matrix

    from barcodecnv.calling.boundary_evidence import (
        GeneSpan,
        select_flank_logo_candidates,
    )
    from barcodecnv.calling.shared_boundaries import (
        SharedBoundaryOptions,
        fit_shared_boundaries,
    )
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Grid, Loci
    from barcodecnv.prep.evidence import prepared_from_bundle

    # Direct unit test of select_flank_logo_candidates:
    # Three long overlapping genes with high-depth SNPs at 1-3.5 Mb whose spans
    # extend to 4.5 Mb (zero observations inside [4.05 Mb, 6.05 Mb]), plus one
    # local gene at 6.0 Mb providing 100% of the in-window observations.
    pos = np.array(
        [
            1_000_000,
            1_500_000,
            2_000_000,
            2_500_000,
            3_000_000,
            3_500_000,
            6_000_000,
            6_010_000,
        ],
        dtype=np.int64,
    )
    coords = np.column_stack((pos, pos))
    depths = np.array([200.0, 200.0, 180.0, 180.0, 160.0, 160.0, 40.0, 40.0])
    spans = (
        GeneSpan("Long1", 0, 2, 400.0, 1_000_000, 4_500_000),
        GeneSpan("Long2", 2, 4, 360.0, 1_900_000, 4_500_000),
        GeneSpan("Long3", 4, 6, 320.0, 2_900_000, 4_500_000),
        GeneSpan("LocalOnly", 6, 8, 80.0, 5_995_000, 6_020_000),
    )
    _, cands = select_flank_logo_candidates(
        spans, depths, coords, 0, len(pos), 6_049_999, side=0, local_window_bp=2_000_000
    )
    names = [g.name for g, _, _ in cands]
    assert names[0] == "Long1"  # global top-1
    assert "LocalOnly" in names  # NOT crowded out by Long1..Long3
    assert "Long2" not in names and "Long3" not in names
    local_entry = next(item for item in cands if item[0].name == "LocalOnly")
    assert local_entry[1] == pytest.approx(80.0)
    assert local_entry[2] == pytest.approx(80.0)

    # Full search + iterative LOGO pruning end-to-end reproduction:
    # - Long1..Long3 at 1.0-3.5 Mb (spans reaching 4.5 Mb): high-depth 2+0 on H1
    # - LocalOnly at 6.00-6.01 Mb: single-gene 2+0 on opposite haplotype H2
    #   (lower total depth than Long1..Long3, inside 2 Mb of 6.05 Mb)
    # - Right1, Right2 at 6.10-6.30 Mb: 2+0 on H1 (same state & phase as Long1..Long3)
    # At ~1 cM/Mb, search places a cut at ~6.05 Mb supported solely by LocalOnly.
    # Ranking local candidates by in-window depth ensures LocalOnly is tested and
    # the cut is pruned (0 final cuts), rather than crowded out by Long1..Long3.
    n_bc = 4
    snp_pos = np.array(
        [
            1_000_000,
            1_500_000,
            2_000_000,
            2_500_000,
            3_000_000,
            3_500_000,
            6_000_000,
            6_010_000,
            6_100_000,
            6_150_000,
            6_250_000,
            6_300_000,
        ],
        dtype=np.int64,
    )
    grid = Grid(("chr1",) * len(snp_pos), snp_pos, snp_pos)
    # Free phase transition across the 2.5 Mb gap before 6.0 Mb, tight linkage across 6.05 Mb.
    cm = np.array(
        [
            0.0,
            0.01,
            0.02,
            0.03,
            0.04,
            0.05,
            50.0,
            50.0001,
            50.0002,
            50.0003,
            50.0004,
            50.0005,
        ]
    )
    loci = Loci(np.arange(len(snp_pos)), snp_pos, cm)
    h1_mat = np.zeros((len(snp_pos), n_bc), dtype=np.int64)
    h2_mat = np.zeros((len(snp_pos), n_bc), dtype=np.int64)
    # Long1..Long3: high-depth 2+0 on H1
    h1_mat[0:6, :] = 40
    h2_mat[0:6, :] = 0
    # LocalOnly: single-gene opposite-phase 2+0 on H2 (lower total depth than Long1..Long3)
    h1_mat[6:8, :] = 0
    h2_mat[6:8, :] = 25
    # Right1, Right2: 2+0 on H1
    h1_mat[8:12, :] = 25
    h2_mat[8:12, :] = 0
    g_starts = np.array(
        [1_000_000, 1_900_000, 2_900_000, 5_995_000, 6_100_000, 6_250_000],
        dtype=np.int64,
    )
    g_ends = np.array(
        [4_500_000, 4_500_000, 4_500_000, 6_020_000, 6_160_000, 6_310_000],
        dtype=np.int64,
    )
    gene_markers = np.array([0, 2, 4, 6, 8, 10], dtype=np.int64)
    bundle = CellBundle(
        grid=grid,
        loci=loci,
        gene_ids=("Long1", "Long2", "Long3", "LocalOnly", "Right1", "Right2"),
        gene_markers=gene_markers,
        reference_fractions=np.zeros(6),
        cell_ids=tuple(f"c{i}" for i in range(n_bc)),
        barcode_labels=tuple(f"b{i}" for i in range(n_bc)),
        libraries=np.full(n_bc, 100.0),
        expression=csc_matrix((6, n_bc), dtype=np.int64),
        h1=csc_matrix(h1_mat),
        h2=csc_matrix(h2_mat),
        het=np.ones(len(snp_pos)),
        gene_starts=g_starts,
        gene_ends=g_ends,
    )
    prep = prepared_from_bundle(bundle, kind="dual")
    model = api.HaplotypeCNModel1(depth_family="nb")
    params = Parameters(0.3)
    # Confirm unpruned search DOES place a cut at ~6.05 Mb first.
    unpruned = fit_shared_boundaries(
        prep,
        model=model,
        parameters=params,
        options=SharedBoundaryOptions(
            centromeres=(),
            boundary_penalty=5.0,
            search_threads=1,
            allele_gene_units=True,
            prune_single_gene_allele_cuts=False,
        ),
    )
    unpruned_ic = unpruned.boundaries[unpruned.boundaries["kind"] == "inferred_change"]
    assert len(unpruned_ic) >= 1
    assert (unpruned_ic["logo_removal_gain"] <= 0.0).any()

    res = fit_shared_boundaries(
        prep,
        model=model,
        parameters=params,
        options=SharedBoundaryOptions(
            centromeres=(),
            boundary_penalty=5.0,
            search_threads=1,
            allele_gene_units=True,
            prune_single_gene_allele_cuts=True,
        ),
    )
    ic = res.boundaries[res.boundaries["kind"] == "inferred_change"]
    assert len(ic) == 0
    assert any(
        row["decision"] == "pruned" and row["dominant_flank_gene"] == "LocalOnly"
        for row in res.metadata["stage1_allele_logo_audit"]
    )


def test_single_intergenic_cluster_fails_omission_in_search_and_desert_merge():
    from scipy.sparse import csc_matrix

    from barcodecnv.calling.breakpoint_merge import fit_decoupled_dual_boundaries
    from barcodecnv.calling.shared_boundaries import (
        SharedBoundaryOptions,
        fit_shared_boundaries,
    )
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Grid, Loci
    from barcodecnv.prep.evidence import prepared_from_bundle

    # Place all informative SNPs strictly outside the only annotated gene (at 10..20 kb).
    n_bc = 4
    snp_pos = np.array(
        [100_000, 110_000, 120_000, 130_000, 200_000, 210_000, 220_000, 230_000],
        dtype=np.int64,
    )
    g_starts = np.array([10_000], dtype=np.int64)
    g_ends = np.array([20_000], dtype=np.int64)
    all_pos = np.concatenate((g_starts, snp_pos))
    grid = Grid(("chr1",) * len(all_pos), all_pos, all_pos)
    loci = Loci(np.arange(1, len(all_pos)), snp_pos, snp_pos * 1e-8)
    h1_mat = np.zeros((len(snp_pos), n_bc), dtype=np.int64)
    h2_mat = np.zeros((len(snp_pos), n_bc), dtype=np.int64)
    h1_mat[:4, :] = 25
    h2_mat[:4, :] = 0
    h1_mat[4:, :] = 12
    h2_mat[4:, :] = 12

    bundle_al = CellBundle(
        grid=grid,
        loci=loci,
        gene_ids=("FarAwayGene",),
        gene_markers=np.array([0], dtype=np.int64),
        reference_fractions=np.zeros(1),
        cell_ids=tuple(f"c{i}" for i in range(n_bc)),
        barcode_labels=tuple(f"b{i}" for i in range(n_bc)),
        libraries=np.full(n_bc, 100.0),
        expression=csc_matrix((1, n_bc), dtype=np.int64),
        h1=csc_matrix(h1_mat),
        h2=csc_matrix(h2_mat),
        het=np.ones(len(snp_pos)),
        gene_starts=g_starts,
        gene_ends=g_ends,
    )
    opts = SharedBoundaryOptions(
        centromeres=(),
        boundary_penalty=5.0,
        search_threads=1,
        allele_gene_units=True,
        prune_single_gene_allele_cuts=True,
    )
    model = api.HaplotypeCNModel1(depth_family="nb")
    res = fit_shared_boundaries(
        prepared_from_bundle(bundle_al, kind="dual"),
        model=model,
        parameters=Parameters(0.3),
        options=opts,
    )
    ic = res.boundaries[res.boundaries["kind"] == "inferred_change"]
    assert ic.empty
    assert res.metadata["options"]["focal_candidates"] == 32
    audit = res.metadata["stage1_allele_logo_audit"]
    assert len(audit) == 1
    assert audit[0]["decision"] == "pruned"
    assert audit[0]["dominant_flank_gene"].startswith("gap-chr1-")
    assert audit[0]["logo_removal_gain"] <= 0

    # Also verify cross-block SNP desert evaluated without any overlapping gene.
    left_snps = np.linspace(100_000, 155_000, 12, dtype=np.int64)
    right_snps = np.linspace(9_800_000, 9_855_000, 12, dtype=np.int64)
    d_snp_pos = np.concatenate((left_snps, right_snps))
    # Flat RNA genes strictly outside both SNP blocks
    d_g_starts = np.array([10_000, 3_000_000, 6_000_000], dtype=np.int64)
    d_g_ends = np.array([20_000, 3_010_000, 6_010_000], dtype=np.int64)
    d_all_pos = np.sort(np.unique(np.concatenate((d_g_starts, d_snp_pos))))
    d_grid = Grid(("chr1",) * len(d_all_pos), d_all_pos, d_all_pos)
    d_loci = Loci(np.searchsorted(d_all_pos, d_snp_pos), d_snp_pos, d_snp_pos * 1e-8)
    d_h1 = np.zeros((len(d_snp_pos), n_bc), dtype=np.int64)
    d_h2 = np.zeros((len(d_snp_pos), n_bc), dtype=np.int64)
    d_h1[:12, :] = 15
    d_h2[:12, :] = 0
    d_h1[12:, :] = 8
    d_h2[12:, :] = 8
    d_bundle = CellBundle(
        grid=d_grid,
        loci=d_loci,
        gene_ids=("IG0", "IG1", "IG2"),
        gene_markers=np.searchsorted(d_all_pos, d_g_starts),
        reference_fractions=np.full(3, 40.0 / 2000.0),
        cell_ids=tuple(f"c{i}" for i in range(n_bc)),
        barcode_labels=tuple(f"b{i}" for i in range(n_bc)),
        libraries=np.full(n_bc, 2000.0),
        expression=csc_matrix(np.full((3, n_bc), 40, dtype=np.int64)),
        h1=csc_matrix(d_h1),
        h2=csc_matrix(d_h2),
        het=np.ones(len(d_snp_pos)),
        gene_starts=d_g_starts,
        gene_ends=d_g_ends,
    )
    res_d = fit_decoupled_dual_boundaries(
        prepared_from_bundle(d_bundle, kind="dual"),
        model=model,
        options=SharedBoundaryOptions(
            centromeres=(),
            boundary_penalty=5.0,
            max_gap_bp=5_000_000,
            search_threads=1,
            allele_gene_units=True,
            prune_single_gene_allele_cuts=True,
        ),
    )
    ic_d = res_d.boundaries[res_d.boundaries["kind"] == "inferred_change"]
    assert ic_d.empty
    assert any(
        a["source"] == "snp_desert"
        and a["decision"] == "pruned"
        and a["logo_status"] == "tested"
        and a["dominant_flank_gene"].startswith("gap-chr1-")
        and a["logo_removal_gain"] <= 0
        for a in res_d.metadata["stage1_allele_logo_audit"]
    )


def _collapse_expression_rows(prep, clusters):
    from barcodecnv.prep.paralogs import _collapse_counts_bundle

    collapsed, members, spans = _collapse_counts_bundle(prep.counts.bundle, clusters)
    counts = replace(
        prep.counts,
        bundle=collapsed,
        provenance={
            "paralogs": {
                "counts_collapsed": True,
                "clusters": members,
                "removed_gene_spans": spans,
            }
        },
    )
    return replace(prep, counts=counts, provenance={"counts": counts.provenance})


def test_collapsed_gene_cannot_be_split_or_escape_allele_omission(tmp_path):
    from barcodecnv.calling.shared_boundary_result import prepared_fingerprint
    from barcodecnv.prep.evidence import load_prepared

    cn = np.full((6, 12), 2)
    a = np.full_like(cn, 30)
    b = a.copy()
    a[:, 6], b[:, 6] = 80, 0
    prep = dual_prepared(cn, a, b, reference=np.zeros(12), exposure=[100] * 6)
    bundle = prep.bundle
    positions = bundle.loci.position
    prep = api.prepared_from_bundle(
        replace(bundle, gene_starts=positions, gene_ends=positions), kind="dual"
    )
    collapsed = _collapse_expression_rows(prep, [(5, (5, 6))])
    missing = replace(
        collapsed, counts=replace(collapsed.counts, provenance={}), provenance={}
    )
    assert prepared_fingerprint(collapsed) != prepared_fingerprint(missing)
    assert len(collapsed.bundle.gene_ids) == 11
    assert (collapsed.bundle.h1 != prep.bundle.h1).nnz == 0
    collapsed.save(tmp_path / "prepared")
    restored = load_prepared(tmp_path / "prepared")
    assert prepared_fingerprint(restored) == prepared_fingerprint(collapsed)
    opts = SharedBoundaryOptions(centromeres=(), boundary_penalty=5, search_threads=1)
    from barcodecnv.grouping.segment_evidence import _bundle_gene_islands

    for source in (prep, collapsed, restored):
        np.testing.assert_array_equal(
            _bundle_gene_islands(source)["chr1"][0], positions
        )
        result = fit_dual(source, options=opts)
        assert not (result.boundaries.kind == "inferred_change").any()
        assert any(
            row["decision"] == "pruned"
            and row["dominant_flank_gene"] == bundle.gene_ids[6]
            for row in result.metadata["stage1_allele_logo_audit"]
        )


def test_interval_grid_matches_point_grid_gene_membership_and_handles_multi_snp_marker():
    from scipy.sparse import csc_matrix

    from barcodecnv.calling.breakpoint_merge import fit_decoupled_dual_boundaries
    from barcodecnv.calling.shared_boundaries import (
        SharedBoundaryOptions,
        _allele_marker_depths,
        _block_gene_structure,
        fit_shared_boundaries,
    )
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Grid, Loci
    from barcodecnv.prep.evidence import prepared_from_bundle

    # 6 barcodes, 12 SNPs: 11 balanced (30/30), 1 single-gene outlier (80/0) at index 6.
    # Each SNP is centred in a narrow gene [pos - 20, pos + 20]. Widening each marker
    # by +-50 bp must still assign gene membership from observed SNP positions and prune
    # both cuts around the outlier identically to point markers.
    n_bc, n_snps = 6, 12
    snp_pos = np.array([10_000 + i * 10_000 for i in range(n_snps)], dtype=np.int64)
    g_starts = snp_pos - 20
    g_ends = snp_pos + 20
    h1_mat = np.full((n_snps, n_bc), 30, dtype=np.int64)
    h2_mat = np.full((n_snps, n_bc), 30, dtype=np.int64)
    h1_mat[6, :] = 80
    h2_mat[6, :] = 0

    opts = SharedBoundaryOptions(
        centromeres=(),
        boundary_penalty=5.0,
        search_threads=1,
        allele_gene_units=True,
        prune_single_gene_allele_cuts=True,
    )
    model = api.HaplotypeCNModel1(depth_family="nb")
    params = Parameters(0.3)

    for half_width in (0, 50):
        grid = Grid(("chr1",) * n_snps, snp_pos - half_width, snp_pos + half_width)
        loci = Loci(np.arange(n_snps), snp_pos, snp_pos * 1e-8)
        bundle = CellBundle(
            grid=grid,
            loci=loci,
            gene_ids=tuple(f"G{i}" for i in range(n_snps)),
            gene_markers=np.arange(n_snps, dtype=np.int64),
            reference_fractions=np.zeros(n_snps),
            cell_ids=tuple(f"c{i}" for i in range(n_bc)),
            barcode_labels=tuple(f"b{i}" for i in range(n_bc)),
            libraries=np.full(n_bc, 100.0),
            expression=csc_matrix((n_snps, n_bc), dtype=np.int64),
            h1=csc_matrix(h1_mat),
            h2=csc_matrix(h2_mat),
            het=np.ones(n_snps),
            gene_starts=g_starts,
            gene_ends=g_ends,
        )
        res = fit_shared_boundaries(
            prepared_from_bundle(bundle, kind="dual"),
            model=model,
            parameters=params,
            options=opts,
        )
        ic = res.boundaries[res.boundaries["kind"] == "inferred_change"]
        assert len(ic) == 0
        audit = res.metadata["stage1_allele_logo_audit"]
        assert len(audit) >= 2
        assert all(
            a["decision"] == "pruned"
            and a["logo_status"] == "tested"
            and a["dominant_flank_gene"] != ""
            for a in audit
        )
        assert any(a["dominant_flank_gene"] == "G6" for a in audit)

    # Interval grid across a SNP desert with 12 SNPs in 1 gene per side (first marker's
    # interval starts 50 bp before the gene start): desert guard must still use SNP
    # coordinates and reject the single-gene desert cut.
    left_snps = np.linspace(100_000, 155_000, 12, dtype=np.int64)
    right_snps = np.linspace(9_800_000, 9_855_000, 12, dtype=np.int64)
    d_snps = np.concatenate((left_snps, right_snps))
    d_gs = np.array([100_000, 3_000_000, 6_000_000, 9_800_000], dtype=np.int64)
    d_ge = np.array([160_000, 3_010_000, 6_010_000, 9_860_000], dtype=np.int64)
    d_m_centers = np.sort(np.unique(np.concatenate((d_snps, d_gs))))
    d_grid = Grid(("chr1",) * len(d_m_centers), d_m_centers - 50, d_m_centers + 50)
    d_loci = Loci(np.searchsorted(d_m_centers, d_snps), d_snps, d_snps * 1e-8)
    d_h1 = np.zeros((len(d_snps), 4), dtype=np.int64)
    d_h2 = np.zeros((len(d_snps), 4), dtype=np.int64)
    d_h1[:12, :] = 15
    d_h1[12:, :] = 8
    d_h2[12:, :] = 8
    d_bundle = CellBundle(
        grid=d_grid,
        loci=d_loci,
        gene_ids=("GL", "GM1", "GM2", "GR"),
        gene_markers=np.searchsorted(d_m_centers, d_gs),
        reference_fractions=np.full(4, 40.0 / 2000.0),
        cell_ids=tuple(f"c{i}" for i in range(4)),
        barcode_labels=tuple(f"b{i}" for i in range(4)),
        libraries=np.full(4, 2000.0),
        expression=csc_matrix(np.full((4, 4), 40, dtype=np.int64)),
        h1=csc_matrix(d_h1),
        h2=csc_matrix(d_h2),
        het=np.ones(len(d_snps)),
        gene_starts=d_gs,
        gene_ends=d_ge,
    )
    res_d = fit_decoupled_dual_boundaries(
        prepared_from_bundle(d_bundle, kind="dual"),
        model=model,
        options=SharedBoundaryOptions(
            centromeres=(),
            boundary_penalty=5.0,
            max_gap_bp=5_000_000,
            search_threads=1,
            allele_gene_units=True,
            prune_single_gene_allele_cuts=True,
        ),
    )
    ic_d = res_d.boundaries[res_d.boundaries["kind"] == "inferred_change"]
    assert len(ic_d) == 0
    assert any(
        a["source"] == "snp_desert"
        and a["decision"] == "pruned"
        and a["logo_status"] == "tested"
        for a in res_d.metadata["stage1_allele_logo_audit"]
    )

    # Multi-SNP marker spanning two distinct genes A and B: preserve individual
    # gene memberships and flag the shared marker as ambiguous.
    m_starts = np.array([10_000, 20_000, 40_000], dtype=np.int64)
    m_ends = np.array([15_000, 35_000, 45_000], dtype=np.int64)
    m_grid = Grid(("chr1",) * 3, m_starts, m_ends)
    # Marker 0 has SNP in GeneA; Marker 1 has SNPs in BOTH GeneA and GeneB; Marker 2 in GeneB.
    m_snp_markers = np.array([0, 1, 1, 2], dtype=np.int64)
    m_snp_pos = np.array([12_000, 22_000, 32_000, 42_000], dtype=np.int64)
    m_loci = Loci(m_snp_markers, m_snp_pos, m_snp_pos * 1e-8)
    m_bundle = CellBundle(
        grid=m_grid,
        loci=m_loci,
        gene_ids=("GeneA", "GeneB"),
        gene_markers=np.array([0, 2], dtype=np.int64),
        reference_fractions=np.zeros(2),
        cell_ids=("c0", "c1"),
        barcode_labels=("b0", "b1"),
        libraries=np.array([100.0, 100.0]),
        expression=csc_matrix((2, 2), dtype=np.int64),
        h1=csc_matrix(np.full((4, 2), 10, dtype=np.int64)),
        h2=csc_matrix(np.full((4, 2), 10, dtype=np.int64)),
        het=np.ones(4),
        gene_starts=np.array([11_000, 30_000], dtype=np.int64),
        gene_ends=np.array([25_000, 44_000], dtype=np.int64),
    )
    m_data = m_bundle.prepared()
    struct = _block_gene_structure(
        AlleleGenes.from_bundle(m_bundle),
        m_data,
        np.arange(3, dtype=np.int64),
        _allele_marker_depths(m_data),
    )
    by_name = {g.name: g for g in struct["gene_memberships"]}
    assert set(by_name) == {"GeneA", "GeneB"}
    assert (by_name["GeneA"].m_lo, by_name["GeneA"].m_hi) == (0, 2)
    assert (by_name["GeneB"].m_lo, by_name["GeneB"].m_hi) == (1, 3)
    assert by_name["GeneA"].ambiguous_snps == 1
    assert by_name["GeneB"].ambiguous_snps == 1

    # A removed RNA row still connects the middle marker to the last marker.
    collapsed = _collapse_expression_rows(
        api.prepared_from_bundle(m_bundle, kind="dual"), [(0, (0, 1))]
    )
    restored = _block_gene_structure(
        AlleleGenes.from_prepared(collapsed),
        m_data,
        np.arange(3, dtype=np.int64),
        _allele_marker_depths(m_data),
    )
    assert restored["gene_memberships"] == struct["gene_memberships"]
    assert restored["unit_bounds"][0].tolist() == [0]
    assert restored["unit_bounds"][1].tolist() == [3]


def test_snp_desert_preserves_inclusive_zero_based_upper_bound_and_single_base_gap():
    from scipy.sparse import csc_matrix

    from barcodecnv.calling.breakpoint_merge import fit_decoupled_dual_boundaries
    from barcodecnv.calling.shared_boundaries import (
        SharedBoundaryOptions,
    )
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Grid, Loci
    from barcodecnv.prep.evidence import prepared_from_bundle

    def _run_desert(left_gene_end: int):
        n_bc = 4
        left_snps = np.linspace(100_000, 155_000, 12, dtype=np.int64)
        right_snps = np.linspace(10_010_000, 10_065_000, 12, dtype=np.int64)
        snp_pos = np.concatenate((left_snps, right_snps))
        # Include flat RNA genes across the SNP desert so Stage 1c evaluates one
        # continuous chromosome block while Stage 1b splits across the >5 Mb SNP desert.
        g_starts = np.array(
            [100_000, 130_000, 3_000_000, 6_500_000, 10_010_000, 10_040_000],
            dtype=np.int64,
        )
        g_ends = np.array(
            [126_000, left_gene_end, 3_010_000, 6_510_000, 10_036_000, 10_070_000],
            dtype=np.int64,
        )
        all_pos = np.sort(np.unique(np.concatenate((snp_pos, g_starts))))
        grid = Grid(("chr1",) * len(all_pos), all_pos, all_pos)
        loci = Loci(np.searchsorted(all_pos, snp_pos), snp_pos, snp_pos * 1e-8)
        h1_mat = np.zeros((len(snp_pos), n_bc), dtype=np.int64)
        h2_mat = np.zeros((len(snp_pos), n_bc), dtype=np.int64)
        h1_mat[:12, :] = 15
        h1_mat[12:, :] = 8
        h2_mat[12:, :] = 8
        n_genes = len(g_starts)
        bundle = CellBundle(
            grid=grid,
            loci=loci,
            gene_ids=("GL1", "GL2", "GM1", "GM2", "GR1", "GR2"),
            gene_markers=np.searchsorted(all_pos, g_starts),
            reference_fractions=np.full(n_genes, 40.0 / 2000.0),
            cell_ids=tuple(f"c{i}" for i in range(n_bc)),
            barcode_labels=tuple(f"b{i}" for i in range(n_bc)),
            libraries=np.full(n_bc, 2000.0),
            expression=csc_matrix(np.full((n_genes, n_bc), 40, dtype=np.int64)),
            h1=csc_matrix(h1_mat),
            h2=csc_matrix(h2_mat),
            het=np.ones(len(snp_pos)),
            gene_starts=g_starts,
            gene_ends=g_ends,
        )
        opts = SharedBoundaryOptions(
            centromeres=(),
            boundary_penalty=5.0,
            max_gap_bp=5_000_000,
            search_threads=1,
            allele_gene_units=True,
            prune_single_gene_allele_cuts=True,
        )
        return fit_decoupled_dual_boundaries(
            prepared_from_bundle(bundle, kind="dual"),
            model=api.HaplotypeCNModel1(depth_family="nb"),
            options=opts,
        )

    # Case 1: First right SNP & gene start at 10,010,000 -> upper bound is 10,009,999
    # (not 10,009,998). In Stage 1c the joint observation gap narrows gap_start to
    # GM1/GM2, while the audit retains the exact desert gap [160,000, 10,009,999].
    res_wide = _run_desert(left_gene_end=160_000)
    ic_wide = res_wide.boundaries[res_wide.boundaries["kind"] == "inferred_change"]
    assert len(ic_wide) == 1
    assert int(ic_wide.iloc[0]["gap_end"]) <= 10_009_999
    desert_audit = [
        a
        for a in res_wide.metadata["stage1_allele_logo_audit"]
        if a["source"] == "snp_desert" and a["decision"] == "kept"
    ]
    assert len(desert_audit) == 1
    assert desert_audit[0]["gap_start"] == 160_000
    assert desert_audit[0]["gap_end"] == 10_009_999

    # Case 2: Gene protection narrows the desert gap to a single valid base
    # [10,009,999, 10,009,999] -> must be retained rather than discarded.
    res_one = _run_desert(left_gene_end=10_009_999)
    ic_one = res_one.boundaries[res_one.boundaries["kind"] == "inferred_change"]
    assert len(ic_one) == 1
    row_one = ic_one.iloc[0]
    assert int(row_one["coordinate"]) == 10_009_999
    assert int(row_one["gap_start"]) == 10_009_999
    assert int(row_one["gap_end"]) == 10_009_999
    assert row_one["boundary_source"] == "snp_desert"


def test_mitochondrial_excluded_even_without_stage1_mask():
    """Mitochondrial contigs are excluded from Stage-1 blocks, segments, and events by default."""
    from scipy.sparse import csc_matrix

    from barcodecnv.calling.shared_boundaries import (
        SharedBoundaryOptions,
        fit_shared_boundaries,
    )
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Grid, Loci
    from barcodecnv.prep.evidence import prepared_from_bundle

    n_bc = 4
    chroms = ("chr1",) * 4 + ("chrMT",) * 4
    starts = np.array([10_000, 20_000, 30_000, 40_000, 1_000, 4_000, 8_000, 12_000])
    ends = starts + 500
    grid = Grid(chroms, starts, ends)
    loci = Loci(
        np.array([], dtype=np.int64),
        np.array([], dtype=np.int64),
        np.array([], dtype=float),
    )
    counts = np.full((8, n_bc), 40, dtype=np.int64)
    # Strong mitochondrial expression outlier in one barcode must not emit a chrMT CNV event.
    counts[4:, 0] = 200
    bundle = CellBundle(
        grid=grid,
        loci=loci,
        gene_ids=tuple(f"G{i}" for i in range(8)),
        gene_markers=np.arange(8, dtype=np.int64),
        reference_fractions=np.full(8, 40.0 / 2000.0),
        cell_ids=tuple(f"c{i}" for i in range(n_bc)),
        barcode_labels=tuple(f"b{i}" for i in range(n_bc)),
        libraries=np.full(n_bc, 2000.0),
        expression=csc_matrix(counts),
        h1=csc_matrix((0, n_bc), dtype=np.int64),
        h2=csc_matrix((0, n_bc), dtype=np.int64),
        het=np.array([], dtype=float),
    )
    prepared = prepared_from_bundle(bundle, kind="counts")
    res_default = fit_shared_boundaries(
        prepared,
        model=api.TotalCNModel3States(depth_family="nb"),
        options=SharedBoundaryOptions(centromeres=(), search_threads=1),
    )
    assert set(res_default.segments["chromosome"]) == {"chr1"}
    assert "chrMT" not in set(res_default.events["chromosome"])

    res_opt_in = fit_shared_boundaries(
        prepared,
        model=api.TotalCNModel3States(depth_family="nb"),
        options=SharedBoundaryOptions(
            centromeres=(), exclude_chromosomes=(), search_threads=1
        ),
    )
    assert set(res_opt_in.segments["chromosome"]) == {"chr1"}


def test_self_reference_uses_noise_only_alpha_floor_and_records_resolved(tmp_path):
    prep = with_reference(_synthetic_dual_bundle(seed=102), "self")
    out = tmp_path / "self_dual"
    res = infer(
        prep,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(search_threads=2, likelihood_threads=2),
        out=out,
    )
    resolved = res.metadata["resolved"]
    assert resolved["reference_mode_used"] == "self_input"
    assert resolved["calibration_mode_used"] == "noise_only"
    assert resolved["stage1_mode"] == "decoupled_self_ref"
    assert resolved["stage1_depth_outlier_probability_used"] == pytest.approx(0.30)
    assert resolved["layer1_depth_outlier_probability_used"] == pytest.approx(0.05)
    assert resolved["stage1_mu_used"] == pytest.approx(0.0)
    assert resolved["stage1_alpha_used"] >= 0.05 - 1e-12
    assert resolved["shared_phase_used"] is True
    assert resolved["phase_paths_used"] is False
    assert resolved["phase_model"] == "clone_shared"
    assert resolved["grouping_structure"] == "tree"
    assert (
        resolved["n_assigned"] + resolved["n_clade_placed"] + resolved["n_abstained"]
        == resolved["n_barcodes"]
    )
    assert res.calls.shared_phase is None
    assert res.calls.phase_paths is None

    saved_meta = json.loads((out / "summary.json").read_text())["metadata"]
    assert saved_meta["resolved"]["calibration_mode_used"] == "noise_only"
    assert saved_meta["resolved"][
        "stage1_depth_outlier_probability_used"
    ] == pytest.approx(0.30)
    assert saved_meta["resolved"][
        "layer1_depth_outlier_probability_used"
    ] == pytest.approx(0.05)
    assert saved_meta["resolved"]["shared_phase_used"] is True
    reloaded = api.load_result(out)
    pd.testing.assert_frame_equal(
        reloaded.phase_states_table(), res.phase_states_table()
    )
    pd.testing.assert_frame_equal(reloaded.phase_edges_table(), res.phase_edges_table())
    assert not (out / "phase_states.tsv").exists()
    assert (out / "phase_edges.tsv").exists()


def test_explicit_depth_outlier_probability_override_applies_to_both_stages():
    prep = with_reference(_synthetic_dual_bundle(seed=105), "self")
    res = infer(
        prep,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            depth_outlier_probability=0.15,
            shared_phase=False,
            search_threads=2,
            likelihood_threads=2,
        ),
    )
    resolved = res.metadata["resolved"]
    assert resolved["depth_outlier_probability_requested"] == pytest.approx(0.15)
    assert resolved["stage1_depth_outlier_probability_used"] == pytest.approx(0.15)
    assert resolved["layer1_depth_outlier_probability_used"] == pytest.approx(0.15)


def test_merge_breakpoint_coordinates_preserves_narrow_rna_focal_event():
    from types import SimpleNamespace

    import pandas as pd

    from barcodecnv.calling.breakpoint_merge import _merge_breakpoint_coordinates

    rna_calls = SimpleNamespace(
        boundaries=pd.DataFrame(
            [
                {
                    "chromosome": "chr1",
                    "coordinate": 1_000_000,
                    "kind": "inferred_change",
                },
                {
                    "chromosome": "chr1",
                    "coordinate": 1_250_000,
                    "kind": "inferred_change",
                },
                {
                    "chromosome": "chr1",
                    "coordinate": 5_100_000,
                    "kind": "inferred_change",
                },
            ]
        ),
        segments=pd.DataFrame(),
    )
    allele_calls = SimpleNamespace(
        boundaries=pd.DataFrame(
            [
                {
                    "chromosome": "chr1",
                    "coordinate": 5_000_000,
                    "kind": "inferred_change",
                },
            ]
        ),
        segments=pd.DataFrame(),
    )
    merged = _merge_breakpoint_coordinates(
        rna_calls, allele_calls, merge_window_bp=500_000
    )
    # Both ends of the 250 kb RNA-only focal event survive; only the 5.1 Mb RNA cut
    # within 500 kb of the 5.0 Mb allele cut is deduplicated cross-channel.
    assert merged["chr1"] == [1_000_000, 1_250_000, 5_000_000]

    # When an allele cut corroborates the left boundary (1.00 Mb) of a narrow
    # 250 kb focal RNA event (1.00 Mb, 1.25 Mb), one-to-one matching consumes
    # the allele cut on 1.00 Mb and preserves the opposite endpoint (1.25 Mb).
    allele_left = SimpleNamespace(
        boundaries=pd.DataFrame(
            [
                {
                    "chromosome": "chr1",
                    "coordinate": 1_000_000,
                    "kind": "inferred_change",
                },
                {
                    "chromosome": "chr1",
                    "coordinate": 5_000_000,
                    "kind": "inferred_change",
                },
            ]
        ),
        segments=pd.DataFrame(),
    )
    merged_left = _merge_breakpoint_coordinates(
        rna_calls, allele_left, merge_window_bp=500_000
    )
    assert merged_left["chr1"] == [1_000_000, 1_250_000, 5_000_000]

    # When both endpoints are corroborated by distinct allele cuts, one-to-one
    # matching collapses each pair cleanly without dropping either endpoint.
    allele_both = SimpleNamespace(
        boundaries=pd.DataFrame(
            [
                {
                    "chromosome": "chr1",
                    "coordinate": 1_000_000,
                    "kind": "inferred_change",
                },
                {
                    "chromosome": "chr1",
                    "coordinate": 1_260_000,
                    "kind": "inferred_change",
                },
            ]
        ),
        segments=pd.DataFrame(),
    )
    merged_both = _merge_breakpoint_coordinates(
        rna_calls, allele_both, merge_window_bp=500_000
    )
    assert merged_both["chr1"] == [1_000_000, 1_260_000, 5_100_000]


def test_decoupled_dual_propagates_depth_family_model_settings_and_allele_bias(
    monkeypatch,
):
    from barcodecnv.calling import shared_boundaries as sb
    from barcodecnv.calling.breakpoint_merge import fit_decoupled_dual_boundaries
    from barcodecnv.calling.model import estimate_parameters

    prep = with_reference(_synthetic_dual_bundle(seed=110), "self")
    model = HaplotypeCNModelLarge(
        baseline_ploidy=2,
        depth_family="nb",
        correlation_length_bp=15_000_000.0,
        baseline_probability=0.72,
    )
    seen_models = []
    real_fit = sb.fit_shared_boundaries

    def spy_fit(*args, **kwargs):
        seen_models.append(kwargs.get("model"))
        return real_fit(*args, **kwargs)

    calls = fit_decoupled_dual_boundaries(prep, model=model, _fit_fn=spy_fit)
    rna_model = seen_models[0]
    assert rna_model.depth_family == "nb"
    assert rna_model.correlation_length_bp == pytest.approx(15_000_000.0)
    assert rna_model.baseline_probability == pytest.approx(0.72)
    expected_bias = float(estimate_parameters(prep.bundle.prepared()).allele_logit_bias)
    assert calls.parameters.allele_logit_bias == pytest.approx(expected_bias)


def test_focal_proposals_boundary_reset_rates():
    prefix = np.zeros((2, 5, 3), dtype=float)
    prefix[:, 1:, :] = np.arange(1, 5)[None, :, None] * 0.1
    log_q = np.full((3, 3), np.log(1.0 / 3.0))
    cuts = np.array([0, 2, 4], dtype=np.int64)
    for resets in (np.array([0.0, 0.5]), np.array([1.0, 0.5]), np.array([0.0, 1.0])):
        scores = relocation_scores(prefix, cuts, 1, log_q, resets)
        assert np.all(np.isfinite(scores))


def test_shared_boundaries_concurrent_cache_lock():
    rng = np.random.default_rng(7)
    emission = rng.normal(size=(3, 12, 3))
    prior = np.array([0.2, 0.6, 0.2])
    opts = SharedBoundaryOptions(search_threads=4, learn_reset_probabilities=False)
    search = _BoundarySearch(emission, prior, opts, use_focal=False)
    candidates = [(0, i, 12) for i in range(1, 12)] * 3
    with ThreadPoolExecutor(max_workers=4) as pool:
        vals = list(pool.map(search.score, candidates))
    assert all(np.isfinite(v) for v in vals)
    assert len(search.cache) == 11


def test_decoupled_stage1a_uses_3states_and_forwards_depth_options(monkeypatch):
    """fit_decoupled_dual_boundaries uses TotalCNModel3States and forwards depth_options."""
    from _helpers import _dual_calls

    from barcodecnv.calling import breakpoint_merge as bm
    from barcodecnv.calling.depth_controls import DepthOptions
    from barcodecnv.calling.model import HaplotypeCNModel1
    from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions
    from barcodecnv.calling.total_cn import TotalCNModel3States

    dual = _dual_calls(n_barcodes=4, n_loci=12)
    seen_models = []
    seen_merge_depth = []

    orig_merge = bm._merge_breakpoint_coordinates

    def spy_merge(*args, **kwargs):
        seen_merge_depth.append(kwargs.get("depth_options"))
        return orig_merge(*args, **kwargs)

    monkeypatch.setattr(bm, "_merge_breakpoint_coordinates", spy_merge)

    from barcodecnv.calling.shared_boundaries import fit_shared_boundaries

    def spy_fit(prepared, *, model=None, **kwargs):
        seen_models.append(type(model))
        return fit_shared_boundaries(prepared, model=model, **kwargs)

    custom_depth = DepthOptions(outlier_probability=0.07)
    bm.fit_decoupled_dual_boundaries(
        dual.prepared,
        model=HaplotypeCNModel1(depth_family="nb"),
        options=SharedBoundaryOptions(centromeres=(), search_threads=1),
        depth_options=custom_depth,
        _fit_fn=spy_fit,
    )
    assert seen_models[0] is TotalCNModel3States
    assert seen_merge_depth == [custom_depth]


def test_phase_screen_confirms_rejections_and_only_prepares_once(monkeypatch):
    from barcodecnv.core.numerics import boundary_phase as phase

    rng = np.random.default_rng(413)
    prior = np.array([0.6, 0.4])
    scorer = DualBoundaryEvidence(
        rng.normal(size=(5, 8, 2, 2)),
        prior,
        np.log(np.tile([[0.97, 0.03], [0.03, 0.97]], (7, 1, 1))),
        np.log(np.full((8, 2), 0.5)),
    )
    opts = SharedBoundaryOptions()
    cuts = (0, 3, 5, 8)
    seed = np.array([0.4, 0.3])
    search = _BoundarySearch(scorer, prior, opts)
    ops = scorer.operators(cuts)
    expected = scorer.fit_operators(ops, opts, relocation_seed=seed)
    upper = scorer.operator_upper_bound(ops).sum() - 2 * opts.boundary_penalty
    calls = []
    prepare, bound = phase._prep_linear_ops, scorer.operator_upper_bound

    def track_prepare(*args):
        calls.append("prepare")
        return prepare(*args)

    def track_bound(operators):
        calls.append("log")
        return bound(operators)

    monkeypatch.setattr(phase, "_prep_linear_ops", track_prepare)
    monkeypatch.setattr(scorer, "operator_upper_bound", track_bound)
    search.score_many([(0, 2, 8)], minimum=-1e6)
    assert calls == ["log", "prepare"]
    calls.clear()
    estimate, fit, _ = search._evaluate(cuts, upper - 1, seed)
    assert calls == ["prepare"]
    assert estimate == pytest.approx(upper, abs=1e-11)
    np.testing.assert_array_equal(fit.evidence, expected.evidence)
    np.testing.assert_array_equal(fit.resets, expected.resets)

    # A pessimistic estimate must never cause pruning, even at the margin.
    monkeypatch.setattr(phase, "_screen_prepared", lambda *args: -np.inf)
    calls.clear()
    confirmed, fit, _ = search._evaluate(cuts, upper + 1e-9, seed)
    assert confirmed == upper
    assert calls == ["prepare", "log"]
    np.testing.assert_array_equal(fit.evidence, expected.evidence)
    calls.clear()
    search.score_many([cuts], minimum=upper + 1)
    assert calls == ["prepare", "log"]
    assert search.pruned == {cuts}
    assert search.bound_cache[cuts] == upper
    assert cuts not in search.transition_cache

    # Once half the bounded proposals were rejected, skip speculative scaling.
    calls.clear()
    search.score_many([(0, 1, 8), (0, 4, 8)], minimum=1e6)
    assert calls == ["log", "log"]


@pytest.mark.parametrize("dual", [False, True])
def test_boundary_batch_reuses_operators_and_scores_pruned_profiles(monkeypatch, dual):
    from collections import Counter

    e = np.random.default_rng(111).normal(size=(3, 30, 2))
    prior = np.array([0.7, 0.3])
    if dual:
        phase = np.log(np.tile([[0.97, 0.03], [0.03, 0.97]], (29, 1, 1)))
        scorer = DualBoundaryEvidence(
            np.stack([e, -e], axis=-1), prior, phase, np.log(np.full((30, 2), 0.5))
        )
    else:
        scorer = CountsBoundaryEvidence(e, prior)
    options = SharedBoundaryOptions(search_threads=4)
    search = _BoundarySearch(scorer, prior, options)
    cuts = [(0, j, 30) for j in range(1, 30)]
    original = scorer.operators
    calls = []

    def record(c):
        calls.append(c)
        return original(c)

    monkeypatch.setattr(scorer, "operators", record)
    search.score_many(cuts + cuts, minimum=-1e6)
    assert Counter(calls) == Counter(cuts)
    serial = _BoundarySearch(scorer, prior, replace(options, search_threads=1))
    serial.score_many(cuts, minimum=1e6)
    assert serial.pruned == set(cuts)
    assert not serial.cache
    serial.score_many(cuts)
    assert list(serial.cache) == list(search.cache) == cuts
    assert serial.cache == search.cache
