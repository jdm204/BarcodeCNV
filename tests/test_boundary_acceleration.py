"""Bounds cannot discard a winning partition; threading preserves search order."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.special import logsumexp
from test_shared_boundaries import enumerate_joint, phase_priors

from barcodecnv import api
from barcodecnv.boundary_evidence import CountsBoundaryEvidence, DualBoundaryEvidence
from barcodecnv.shared_boundaries import _BoundarySearch


@pytest.mark.parametrize("hard_phase", [False, True])
def test_dual_bound_dominates_independent_path_enumeration(hard_phase):
    rng = np.random.default_rng(714)
    e = rng.normal(0, 5, (2, 4, 2, 2))
    # A weak path can recover after an emission difference larger than the
    # exponent range; the bound must retain log-space/zero-transition support.
    e[0, 0, 0] -= 1000
    e[0, 3, 1] -= 1200
    phase = np.array([[[0.8, 0.2], [0.3, 0.7]]] * 3)
    initial = np.array([0.4, 0.6])
    if hard_phase:
        phase = np.array([np.eye(2), np.eye(2)[::-1], np.eye(2)])
        initial = np.array([1.0, 0.0])
    with np.errstate(divide="ignore"):
        phase, initial = np.log(phase), np.log(initial)
    prior = np.array([0.2, 0.8])
    scorer = DualBoundaryEvidence(e, prior, phase, phase_priors(phase, initial))
    cuts = (0, 1, 3, 4)
    bound = scorer.upper_bound(cuts)
    for reset in product([0.0, 0.1, 0.5, 0.99, 1.0], repeat=2):
        for b in range(2):
            _, _, values = enumerate_joint(
                scorer.emission[b], phase, initial, prior, cuts, np.array(reset)
            )
            assert bound[b] + 1e-10 >= logsumexp(values)


def test_counts_bound_dominates_independent_cn_path_enumeration():
    rng = np.random.default_rng(901)
    scorer = CountsBoundaryEvidence(rng.normal(0, 20, (3, 4, 2)), np.array([0.1, 0.9]))
    cuts = (0, 1, 3, 4)
    emission = np.diff(scorer.prefix[:, cuts], axis=1)
    bound = scorer.upper_bound(cuts)
    for resets in product([0.0, 0.1, 0.5, 1.0], repeat=2):
        with np.errstate(divide="ignore"):
            tr = [np.log((1 - r) * np.eye(2) + r * scorer.prior) for r in resets]
        for b in range(3):
            values = [
                np.log(scorer.prior[path[0]])
                + sum(emission[b, j, k] for j, k in enumerate(path))
                + sum(tr[j][path[j], path[j + 1]] for j in range(2))
                for path in product(range(2), repeat=3)
            ]
            assert bound[b] + 1e-10 >= logsumexp(values)


class UnprunedSearch(_BoundarySearch):
    def can_improve(self, cuts, score):
        return True


@pytest.mark.parametrize("dual", [False, True])
def test_bounded_parallel_search_matches_unpruned_serial_search(dual):
    y = np.full((4, 30), 2.0)
    y[:2, 7:18] = 3
    y[2, 14:25] = 1
    rng = np.random.default_rng(221)
    emission = -5 * (y[..., None] - np.array([1, 2, 3])) ** 2
    emission += rng.normal(0, 0.2, emission.shape)
    prior = np.array([0.1, 0.8, 0.1])

    def scorer():
        if not dual:
            return CountsBoundaryEvidence(emission, prior)
        phase = np.log(np.array([[[0.8, 0.2], [0.4, 0.6]]] * 29))
        initial = np.log([0.6, 0.4])
        return DualBoundaryEvidence(
            np.repeat(emission[..., None], 2, axis=3),
            prior,
            phase,
            phase_priors(phase, initial),
        )

    options = api.SharedBoundaryOptions(centromeres=(), search_threads=1)
    serial = UnprunedSearch(scorer(), prior, options)
    parallel = _BoundarySearch(scorer(), prior, replace(options, search_threads=4))
    a, at, ac = serial.fit()
    b, bt, bc = parallel.fit()
    assert a == b and ac == bc
    assert [(r["cuts"], r["move"]) for r in at] == [(r["cuts"], r["move"]) for r in bt]
    np.testing.assert_allclose(
        [r["score"] for r in at], [r["score"] for r in bt], rtol=0, atol=1e-10
    )
    assert len(parallel.pruned) > 0
    assert len(parallel.cache) < len(serial.cache)
    # Exact profile scores remain available even for rejected search candidates.
    rejected = list(parallel.pruned)[:20]
    parallel.score_many(rejected)
    np.testing.assert_allclose(
        [parallel.score(c) for c in rejected],
        [serial.score(c) for c in rejected],
        rtol=0,
        atol=1e-10,
    )


@pytest.mark.parametrize("threads", [0, -1, True, 1.5])
def test_search_threads_requires_positive_integer(threads):
    with pytest.raises(ValueError, match="search_threads"):
        api.SharedBoundaryOptions(search_threads=threads)


@pytest.mark.parametrize("hard", [False, True])
def test_partition_bound_matches_all_reset_vertices_and_dominates_interior(hard):
    from barcodecnv.count_boundary_transitions import (
        partition_evidence_upper_bound,
        state_evidence,
        state_evidence_upper_bound,
    )

    rng = np.random.default_rng(117)
    prior = np.array([0.75, 0.15, 0.1])
    emission = rng.normal(size=(4, 6, 3)) * 2
    emission[3] = 0  # flat barcode cannot tighten the bound or add a prior charge
    if hard:
        emission[0, 2, :2] = -np.inf
        emission[0, 3, 1:] = -np.inf
        emission[1, 4, 0] = -np.inf
    bound = partition_evidence_upper_bound(emission, prior)
    vertices = np.array(
        [
            state_evidence(emission, prior, np.array(r, float))
            for r in product((0, 1), repeat=5)
        ]
    )
    np.testing.assert_allclose(bound, vertices.max(axis=0), atol=1e-11)
    for resets in rng.random((30, 5)):
        assert np.all(state_evidence(emission, prior, resets) <= bound + 1e-10)
    old = state_evidence_upper_bound(emission, prior)
    assert np.all(bound <= old + 1e-10)
    assert np.any(bound < old - 0.1)
    assert bound[3] == pytest.approx(0, abs=1e-12)


def test_partition_bound_is_exact_for_single_barcode_maximum_and_handles_offsets():
    from barcodecnv.count_boundary_transitions import (
        partition_evidence_upper_bound,
        state_evidence,
    )

    rng = np.random.default_rng(7)
    emission = rng.normal(size=(1, 4, 2))
    prior = np.array([0.7, 0.3])
    bound = partition_evidence_upper_bound(emission, prior)[0]
    grid = [
        state_evidence(emission, prior, np.array(r))[0]
        for r in product(np.linspace(0, 1, 11), repeat=3)
    ]
    assert bound == pytest.approx(max(grid), abs=1e-11)
    offset = rng.normal(size=(1, 4, 1)) * 100
    shifted = partition_evidence_upper_bound(emission + offset, prior)[0]
    assert shifted == pytest.approx(bound + offset.sum(), abs=1e-10)


def test_mixture_bound_preserves_cohort_objective_and_search_trace():
    from barcodecnv.cohort_variational import ConditionalPhaseEvidence
    from barcodecnv.count_boundary_transitions import state_evidence_upper_bound

    rng = np.random.default_rng(47)
    truth = np.full((4, 14), 1)
    truth[:2, 3:10] = 2
    emission = -5 * (truth[None, ..., None] - np.arange(3)) ** 2
    emission = np.repeat(emission, 2, axis=0) + rng.normal(0, 0.2, (2, 4, 14, 3))
    prior, constants = np.array([0.1, 0.8, 0.1]), np.array([-1.0, -2.0])
    scorer = ConditionalPhaseEvidence(emission, prior, constants)
    cuts = (0, 3, 7, 14)
    bound = scorer.upper_bound(cuts)[0]
    old = logsumexp(
        scorer.constants
        + [
            state_evidence_upper_bound(np.diff(c.prefix[:, cuts], axis=1), prior).sum()
            for c in scorer.components
        ]
    )
    assert bound <= old + 1e-10
    for resets in product((0.0, 0.2, 0.7, 1.0), repeat=2):
        assert scorer.evidence(cuts, resets)[0] <= bound + 1e-10
    options = api.SharedBoundaryOptions(search_threads=1)
    unpruned = UnprunedSearch(
        ConditionalPhaseEvidence(emission, prior, constants), prior, options
    )
    bounded = _BoundarySearch(scorer, prior, replace(options, search_threads=2))
    a, trace_a, ac = unpruned.fit()
    b, trace_b, bc = bounded.fit()
    assert a == b and ac == bc
    assert [(r["cuts"], r["move"]) for r in trace_a] == [
        (r["cuts"], r["move"]) for r in trace_b
    ]
    np.testing.assert_allclose(
        [r["score"] for r in trace_a], [r["score"] for r in trace_b], atol=1e-8, rtol=0
    )
    assert len(bounded.cache) < len(unpruned.cache)
