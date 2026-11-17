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
