"""Cohort geometry, individual evidence and exact small-state calculations."""

from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix
from scipy.special import logsumexp

from barcodecnv import api
from barcodecnv.calling.depth_controls import DepthOptions, DepthWorkspace
from barcodecnv.calling.shared_boundaries import (
    SharedBoundaryOptions,
    _BoundarySearch,
    _engine,
    _prefix,
    _state_evidence,
)
from barcodecnv.calling.shared_boundary_result import (
    TABLE_COLUMNS,
    build_block_tables,
)
from barcodecnv.calling.workspaces import DepthParameters
from barcodecnv.io.data import Grid, Loci


def _event_probability(engine, emission, a, z, state, normal):
    """Exact oracle probability of a maximal constant-state run on this partition."""
    constrained = emission.copy()
    inside = constrained[a:z, state].copy()
    constrained[a:z] = -np.inf
    constrained[a:z, state] = inside
    if a:
        constrained[a - 1, state] = -np.inf
    if z < len(constrained):
        constrained[z, state] = -np.inf
    value = engine.infer(constrained, marginals=False) - normal
    return float(np.exp(min(0, value)))


def _fixed_options(**kwargs):
    kwargs.setdefault("learn_reset_probabilities", False)
    kwargs.setdefault("centromere_policy", "split")
    return SharedBoundaryOptions(**kwargs)


def prepared(cn, exposure=200, *, random_sparse=False):
    cn = np.asarray(cn)
    barcodes, n = cn.shape
    exposure = np.broadcast_to(np.asarray(exposure), (barcodes,))
    x = np.rint(cn * exposure[:, None] / 2).astype(int)
    if random_sparse:
        x[-1] = np.random.default_rng(10).poisson(cn[-1] * exposure[-1] / 2)
    positions = np.arange(1, n + 1) * 10_000
    bundle = api.CellBundle(
        Grid(("chr1",) * n, positions, positions),
        Loci([], [], []),
        tuple(f"g{i}" for i in range(n)),
        np.arange(n),
        np.full(n, 0.001),
        tuple(f"c{i}" for i in range(barcodes)),
        tuple(f"b{i}" for i in range(barcodes)),
        exposure * 1000.0,
        csc_matrix(x.T),
        csc_matrix((0, barcodes)),
        csc_matrix((0, barcodes)),
        np.array([]),
    )
    return api.prepared_from_bundle(bundle)


def fit(source, **kwargs):
    return api.fit_shared_boundaries(
        source,
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0),
        depth_options=DepthOptions(0),
        options=kwargs.pop("options", _fixed_options(centromeres=())),
        **kwargs,
    )


def enumerated(emission, prior, reset):
    reset = np.broadcast_to(np.asarray(reset), (len(emission) - 1,))
    tr = (1 - reset[:, None, None]) * np.eye(len(prior)) + reset[:, None, None] * prior
    paths = np.asarray(list(product(range(len(prior)), repeat=len(emission))))
    scores = np.array(
        [
            np.log(prior[path[0]])
            + emission[np.arange(len(path)), path].sum()
            + sum(np.log(tr[j, a, z]) for j, (a, z) in enumerate(zip(path, path[1:])))
            for path in paths
        ]
    )
    return paths, scores


def test_integrated_scores_and_event_probabilities_match_enumeration():
    rng = np.random.default_rng(32)
    e = rng.normal(size=(2, 5, 3))
    prior = np.array([0.1, 0.8, 0.1])
    cuts = np.array([0, 1, 3, 5])
    prefix = _prefix(e)
    segments = np.diff(prefix[:, cuts], axis=1)
    actual = _state_evidence(prefix, cuts, prior, 0.2)
    engine = _engine(3, prior, 0.2)
    for barcode in range(2):
        paths, scores = enumerated(segments[barcode], prior, 0.2)
        normal = logsumexp(scores)
        assert actual[barcode] == pytest.approx(normal, abs=1e-12)
        assert engine.infer(segments[barcode]).log_evidence == pytest.approx(
            normal, abs=1e-12
        )
        for a, z, state in ((0, 1, 0), (1, 2, 2), (1, 3, 0), (0, 3, 1)):
            match = (paths[:, a:z] == state).all(1)
            if a:
                match &= paths[:, a - 1] != state
            if z < 3:
                match &= paths[:, z] != state
            expected = np.exp(logsumexp(scores[match]) - normal)
            assert _event_probability(
                engine, segments[barcode], a, z, state, normal
            ) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("learn", [False, True])
def test_sparse_carrier_gets_shared_event_while_noncarrier_stays_absent(
    tmp_path, monkeypatch, learn
):
    cn = np.full((5, 30), 2.0)
    cn[:3, 8:20] = cn[4, 8:20] = 1
    source = prepared(cn, [200, 200, 200, 200, 8], random_sparse=True)
    options = _fixed_options(centromeres=(), learn_reset_probabilities=learn)
    result = fit(source, options=options)
    assert result.search.iloc[-1].cuts == (0, 8, 20, 30)
    assert result.search.iloc[-1].move == "add_pair"
    assert result.search.converged.all()
    (event,) = result.events.itertuples(index=False)
    assert event.carriers == ("b0", "b1", "b2", "b4")
    assert (event.start, event.end) == (84_999, 204_999)
    calls = result.assignments.set_index("barcode")
    assert calls.loc["b4", "status"] == "present"
    assert calls.loc["b4", "event_probability"] > 0.99
    assert calls.loc["b3", "status"] == "absent"
    # Alone it either misses the event (fixed resets) or mislocalises its
    # right endpoint (learned resets); sharing recovers the planted extent.
    emission = DepthWorkspace(
        source.bundle.prepared(), result.model, DepthOptions(0)
    ).emissions(result.parameters)
    alone = _BoundarySearch(emission[4:5], result.model.initial, options)
    assert alone.fit()[0] == ((0, 8, 19, 30) if learn else (0, 30))
    assert all(
        len(x) == 5
        for x in result.boundaries.query(
            "kind == 'inferred_change'"
        ).barcode_removal_log_bf
    )
    # Every barcode has one cell; reciprocal discovery eligibility is not a gate.
    assert len(source.bundle.cell_ids) == len(source.bundle.barcodes)
    result.save(tmp_path / "shared")

    def forbidden(*a, **k):
        pytest.fail("loading refitted the boundaries")

    monkeypatch.setattr(
        "barcodecnv.calling.shared_boundaries.fit_shared_boundaries", forbidden
    )
    loaded = api.SharedBoundaryResult.load(tmp_path / "shared")
    np.testing.assert_array_equal(loaded.probabilities, result.probabilities)
    assert loaded.metadata == result.metadata
    for name in TABLE_COLUMNS:
        pd.testing.assert_frame_equal(getattr(loaded, name), getattr(result, name))


def test_supported_private_extent_and_unrelated_internal_cut():
    cn = np.full((4, 30), 2.0)
    cn[:2, 8:20] = 1
    cn[2, 12:20] = 1
    result = fit(prepared(cn))
    assert result.search.iloc[-1].cuts == (0, 8, 12, 20, 30)
    assert set(zip(result.events.start, result.events.end, result.events.carriers)) == {
        (84_999, 204_999, ("b0", "b1")),
        (124_999, 204_999, ("b2",)),
    }
    # Same right edge is one boundary object; the long event survives the
    # internal cut used by the private shorter event.
    assert result.events.right_boundary.nunique() == 1
    assert result.events.left_boundary.nunique() == 2
    assert (
        result.assignments.groupby("barcode").status.apply(
            lambda s: (s == "present").sum()
        )
        <= 1
    ).all()


def test_observed_neutral_gap_between_repeated_events_is_retained():
    cn = np.full((3, 18), 2.0)
    cn[:2, 3:7] = cn[:2, 9:13] = 1
    result = fit(prepared(cn))
    assert result.search.iloc[-1].cuts == (0, 3, 7, 9, 13, 18)
    assert len(result.events) == 2
    assert np.all(result.probabilities[:2, 7:9, 1] > 0.99)


@pytest.mark.parametrize("whole_chromosome", [False, True])
def test_clonal_events_without_subclonal_seeds(whole_chromosome):
    cn = np.full((3, 24), 3 if whole_chromosome else 2.0)
    if not whole_chromosome:
        cn[:, 7:18] = 1
    result = fit(prepared(cn))
    (event,) = result.events.itertuples(index=False)
    assert event.sharing == "all_barcodes"
    assert event.left_censored == event.right_censored == whole_chromosome
    assert len(result.boundaries.query("kind == 'inferred_change'")) == (
        0 if whole_chromosome else 2
    )


def test_flat_barcode_addition_and_permutation_do_not_change_boundary_fit():
    y = np.full((3, 20), 2.0)
    y[:2, 4:15] = 1
    e = -20 * (y[..., None] - np.array([1, 2, 3])) ** 2
    prior = np.array([0.1, 0.8, 0.1])
    options = _fixed_options(centromeres=())
    first = _BoundarySearch(e, prior, options)
    cuts = first.fit()[0]
    extended = _BoundarySearch(
        np.concatenate([e, np.zeros_like(e[:1])]), prior, options
    )
    assert extended.fit()[0] == cuts
    assert extended.score(cuts) == pytest.approx(first.score(cuts), abs=1e-10)
    assert _BoundarySearch(e[::-1].copy(), prior, options).fit()[0] == cuts


@pytest.mark.parametrize("learn", [False, True])
def test_flat_barcode_is_unresolved_and_plateau_ranges_are_retained(learn):
    source = prepared(np.full((3, 20), 2.0))
    y = np.full((3, 20), 2.0)
    y[:2, 6:15] = 1
    e = -20 * (y[..., None] - np.array([1, 2, 3])) ** 2
    e[2] = 0
    e[:, 4:8] = 0  # No information locating the first endpoint in this span.
    model = api.TotalCNModel3States()
    search = _BoundarySearch(
        e,
        model.initial,
        _fixed_options(
            centromeres=(),
            learn_reset_probabilities=learn,
        ),
    )
    cuts, trace, converged = search.fit()
    rows, _, _ = build_block_tables(
        source.bundle.prepared(),
        model,
        np.arange(20),
        0,
        search,
        cuts,
        trace,
        converged,
    )
    assert all(
        r["status"] == "unresolved" for r in rows["assignments"] if r["barcode"] == "b2"
    )
    first = next(r for r in rows["boundaries"] if r["kind"] == "inferred_change")
    assert first["support_intervals"] == ((40_000, 89_999),)


def test_cohort_detects_event_below_single_barcode_discovery_threshold():
    cn = np.full((4, 30), 2.0)
    cn[:, 8:20] = 1
    source = prepared(cn, exposure=8)
    joint = fit(source)
    assert joint.search.iloc[-1].cuts == (0, 8, 20, 30)
    emission = DepthWorkspace(
        source.bundle.prepared(), joint.model, DepthOptions(0)
    ).emissions(joint.parameters)
    single = _BoundarySearch(
        emission[:1], joint.model.initial, _fixed_options(centromeres=())
    )
    assert single.fit()[0] == (0, 30)


def test_detailed_gain_to_gain_transition_and_chromosome_resets():
    cn = np.full((2, 18), 3.0)
    cn[:, 8:] = 4
    source = prepared(cn)
    result = api.fit_shared_boundaries(
        source,
        model=api.TotalCNModel6States(depth_family="nb"),
        parameters=DepthParameters(0),
        depth_options=DepthOptions(0),
        options=_fixed_options(centromeres=()),
    )
    assert result.search.iloc[-1].cuts == (0, 8, 18)
    assert set(result.events.copy_number) == {3, 4}
    b = source.bundle
    source = api.prepared_from_bundle(
        replace(b, grid=Grid(("chr1",) * 8 + ("chr2",) * 10, b.grid.start, b.grid.end))
    )
    result = fit(source)
    assert result.segments.block.nunique() == 2
    assert set(result.boundaries.kind) == {"assessment_limit"}


def test_zero_reference_unit_does_not_move_boundaries():
    cn = np.full((2, 20), 2.0)
    cn[:, 4:15] = 1
    source = prepared(cn)
    original = fit(source)
    b = source.bundle
    position = 85_000
    inserted = 8
    positions = np.insert(b.grid.start, inserted, position)
    modified = api.prepared_from_bundle(
        replace(
            b,
            grid=Grid(("chr1",) * 21, positions, positions),
            gene_ids=(*b.gene_ids[:inserted], "unmeasured", *b.gene_ids[inserted:]),
            gene_markers=np.arange(21),
            reference_fractions=np.insert(b.reference_fractions, inserted, 0),
            expression=csc_matrix(
                np.insert(b.expression.toarray(), inserted, 0, axis=0)
            ),
        )
    )
    result = fit(modified)
    assert not result.assessed[inserted]
    pd.testing.assert_frame_equal(result.boundaries, original.boundaries)
    pd.testing.assert_frame_equal(result.events, original.events)


def test_calibration_is_reused_once_and_input_must_be_prepared_counts(monkeypatch):
    from barcodecnv.calling.fitting import DispersionFit
    from barcodecnv.calling.workspaces import TotalCNWorkspace

    source = prepared(np.full((2, 12), 2.0))
    calls = []

    def calibrate(self, *, options):
        calls.append(self.data)
        p = DepthParameters(0.01)
        return DispersionFit(p, p, True, False, 0.0, ())

    monkeypatch.setattr(TotalCNWorkspace, "fit_parameters", calibrate)
    result = api.fit_shared_boundaries(
        source,
        model=api.TotalCNModel3States(depth_family="nb"),
        depth_options=DepthOptions(0),
    )
    assert len(calls) == 1
    assert result.metadata["calibration_scope"] == "whole_sample"
    with pytest.raises(TypeError, match="prepared counts or dual evidence"):
        api.fit_shared_boundaries(source.bundle)


def test_centromere_gap_and_unassessed_regions_are_not_breakpoints():
    source = prepared(np.ones((2, 20)))
    result = fit(
        source, options=_fixed_options(centromeres=(("chr1", 80_000, 120_000),))
    )
    assert not result.assessed[8:12].any()
    assert np.isnan(result.probabilities[:, 8:12]).all()
    assert result.segments.block.nunique() == 2
    assert set(result.boundaries.kind) == {"assessment_limit"}
    assert result.events.left_censored.all() and result.events.right_censored.all()
    b = source.bundle
    positions = b.grid.start.copy()
    positions[10:] += 10_000_000
    other = api.prepared_from_bundle(
        replace(b, grid=Grid(b.grid.chrom, positions, positions))
    )
    assert fit(other).segments.block.nunique() == 2
    restricted = fit(source, regions=(("chr1", 0, 60_000), ("chr1", 140_000, 200_000)))
    assert not restricted.assessed[6:14].any()
    assert restricted.segments.block.nunique() == 2
    assert not len(restricted.boundaries.query("kind == 'inferred_change'"))


def test_assessment_union_and_external_observations_do_not_change_fixed_parameter_fit():
    cn = np.full((2, 20), 2.0)
    cn[:, 5:10] = 1
    source = prepared(cn)
    domains = (("chr1", 0, 80_000), ("chr1", 60_000, 120_000))
    first = fit(source, regions=domains)
    second = fit(source, regions=(("chr1", 0, 120_000),))
    np.testing.assert_array_equal(first.probabilities, second.probabilities)
    b = source.bundle
    x = b.expression.toarray()
    x[15:] *= 10
    changed = api.prepared_from_bundle(replace(b, expression=csc_matrix(x)))
    np.testing.assert_array_equal(
        first.probabilities, fit(changed, regions=domains).probabilities
    )


def test_missing_reference_empty_domain_and_search_budget(tmp_path):
    source = prepared(np.ones((2, 12)))
    missing = api.prepared_from_bundle(
        replace(source.bundle, reference_fractions=np.zeros(12))
    )
    with pytest.raises(ValueError, match="reference"):
        fit(missing)
    empty = fit(source, regions=())
    assert empty.events.empty and not empty.assessed.any()
    empty.save(tmp_path / "empty")
    assert api.load_result(tmp_path / "empty").events.empty
    cn = np.full((2, 20), 2.0)
    cn[:, 4:15] = 1
    capped = fit(prepared(cn), options=_fixed_options(centromeres=(), max_iterations=1))
    assert not capped.search.converged.any()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reset_probability": 0},
        {"boundary_penalty": -1},
        {"pair_candidates": 1},
        {"max_iterations": 0},
        {"min_state_probability": 0.5},
        {"min_state_bf": 1},
        {"centromeres": (("chr1", 20, 10),)},
    ],
)
def test_options_validate(kwargs):
    with pytest.raises(ValueError):
        _fixed_options(**kwargs)


@pytest.mark.parametrize("seed", [4, 16, 40])
def test_profiled_resets_match_independent_enumeration_optimizer(seed):
    from scipy.optimize import differential_evolution

    from barcodecnv.calling.count_boundary_transitions import fit_transitions

    e = np.random.default_rng(seed).normal(0, 2, size=(4, 3, 3))
    prior = np.array([0.2, 0.6, 0.2])
    options = _fixed_options(
        learn_reset_probabilities=True,
        reset_prior=(1.2, 1.5),
        reset_tolerance=1e-9,
        reset_max_iterations=300,
    )
    actual = fit_transitions(e, prior, options)
    mode = 0.2 / 0.7

    def objective(resets):
        ll = sum(logsumexp(enumerated(v, prior, resets)[1]) for v in e)
        penalty = (
            0.2 * np.log(resets / mode) + 0.5 * np.log((1 - resets) / (1 - mode))
        ).sum()
        return -(ll + penalty)

    independent = differential_evolution(
        objective,
        [(1e-8, 1 - 1e-8)] * 2,
        seed=seed,
        tol=1e-9,
    )
    assert actual.converged
    assert actual.evidence.sum() + actual.log_prior == pytest.approx(
        -independent.fun, abs=1e-7
    )
    engine = _engine(3, prior, actual.resets)
    for b, v in enumerate(e):
        assert engine.infer(v).log_evidence == pytest.approx(
            actual.evidence[b], abs=1e-11
        )


def test_profiled_resets_remove_flat_gap_stacking_without_snapping():
    y = np.full((17, 16), 2.0)
    y[:, 8:] = 1
    e = -20 * (y[..., None] - np.array([1, 2, 3])) ** 2
    e[:, 5:11] = 0
    prior = np.array([0.1, 0.8, 0.1])
    fixed = _BoundarySearch(e, prior, _fixed_options(centromeres=()))
    assert len(fixed.fit()[0]) > 3  # Reproduce the original real-data failure.
    learned = _BoundarySearch(
        e,
        prior,
        _fixed_options(
            learn_reset_probabilities=True,
            centromeres=(),
            reset_max_iterations=300,
        ),
    )
    cuts, _, converged = learned.fit()
    assert converged and len(cuts) == 3 and 5 <= cuts[1] <= 11
    assert learned.transitions(cuts).resets[0] == pytest.approx(17 / 18, abs=1e-7)
    # With Beta(1, 2), log prior is log(1-r). Across a flat gap,
    # the composed reset preserves BOTH evidence and this prior term.
    # Extra indistinguishable cuts can therefore only pay extra penalties.
    single, stacked = (0, 7, 16), (0, 6, 8, 10, 16)
    assert learned.score(single) - learned.score(stacked) == pytest.approx(10, abs=1e-6)


def test_learned_nearby_breakpoints_for_disjoint_carriers_and_persistence(tmp_path):
    cn = np.full((6, 28), 2.0)
    cn[:3, 5:18] = 3
    cn[3:5, 5:20] = 3
    options = _fixed_options(learn_reset_probabilities=True, centromeres=())
    result = fit(prepared(cn), options=options)
    assert result.search.iloc[-1].cuts == (0, 5, 18, 20, 28)
    assert set(result.events.carriers) == {("b0", "b1", "b2"), ("b3", "b4")}
    boundaries = result.boundaries.query("kind == 'inferred_change'")
    change = np.array(boundaries.barcode_change_probability.tolist())
    assert np.all(change[0, :5] > 0.99) and change[0, 5] < 0.01
    assert np.all(change[1, :3] > 0.99) and np.all(change[1, 3:] < 0.01)
    assert np.all(change[2, 3:5] > 0.99) and np.all(change[2, :3] < 0.01)
    assert result.search.transition_fit_converged.all()
    assert result.search.all_transition_fits_converged.all()
    for row in boundaries.itertuples():
        assert sum(
            row.barcode_removal_log_bf
        ) + row.removal_log_prior_gain - 5 == pytest.approx(row.removal_gain)
    result.save(tmp_path / "learned")
    loaded = api.SharedBoundaryResult.load(tmp_path / "learned")
    for name in TABLE_COLUMNS:
        pd.testing.assert_frame_equal(getattr(loaded, name), getattr(result, name))


def test_learned_strength_flat_barcode_invariance_and_empty_partition():
    y = np.full((3, 20), 2.0)
    y[:2, 4:15] = 1
    e = -20 * (y[..., None] - np.array([1, 2, 3])) ** 2
    options = _fixed_options(learn_reset_probabilities=True, centromeres=())
    prior = np.array([0.1, 0.8, 0.1])
    first = _BoundarySearch(e, prior, options)
    cuts = first.fit()[0]
    for other in (e[::-1].copy(), np.concatenate([e, np.zeros_like(e[:1])])):
        search = _BoundarySearch(other, prior, options)
        assert search.fit()[0] == cuts
        assert search.score(cuts) == pytest.approx(first.score(cuts), abs=1e-9)
        np.testing.assert_allclose(
            search.transitions(cuts).resets, first.transitions(cuts).resets, atol=1e-8
        )
    flat = _BoundarySearch(np.zeros((3, 10, 3)), prior, options)
    assert flat.fit()[0] == (0, 10)
    assert flat.score((0, 10)) == pytest.approx(0, abs=1e-12)
    assert flat.score((0, 5, 10)) == pytest.approx(-5, abs=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"learn_reset_probabilities": "yes"},
        {"reset_prior": (0.5, 2)},
        {"reset_prior": (1, np.nan)},
        {"reset_prior": (1,)},
        {"reset_tolerance": 0},
        {"reset_score_tolerance": 0},
        {"reset_max_iterations": 0},
    ],
)
def test_learned_reset_options_validate(kwargs):
    with pytest.raises(ValueError):
        _fixed_options(**kwargs)
