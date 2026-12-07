"""Expanded allele catalogue: dosage, multiplicity-neutral priors and inference."""

from itertools import product

import numpy as np
import pytest
from scipy.special import logsumexp

from barcodecnv import HaplotypeCNModelLarge, api
from barcodecnv.calling.depth_controls import DepthOptions
from barcodecnv.calling.joint import infer_joint
from barcodecnv.calling.model import Parameters, allele_terms, depth_emissions
from barcodecnv.io.data import AlleleCounts, GeneCounts, Grid, Loci, PreparedCounts


@pytest.mark.parametrize("baseline", [2, 3])
def test_full_catalogue_has_no_orientation_or_high_cn_prior_bonus(baseline):
    model = HaplotypeCNModelLarge(baseline_ploidy=baseline)
    pairs = [(s.h1, s.h2) for s in model.states]
    assert set(pairs) == {(a, b) for a in range(7) for b in range(7 - a)}
    assert len(pairs) == len(set(pairs)) == 28
    balanced = tuple(sorted((baseline // 2, (baseline + 1) // 2)))
    neutral = np.array([tuple(sorted(p)) == balanced for p in pairs])
    prior = model.initial
    assert prior[neutral].sum() == pytest.approx(0.8)
    assert prior.sum() == pytest.approx(1)
    for cn in range(7):
        other = np.array([a + b == cn for a, b in pairs]) & ~neutral
        assert prior[other].sum() == pytest.approx(0.2 / 7)
    for i, (a, b) in enumerate(pairs):
        assert prior[i] == prior[pairs.index((b, a))]
    np.testing.assert_allclose(
        model.depth_folds, [max(a + b, 0.1) / baseline for a, b in pairs]
    )


def test_new_copy_configurations_are_recovered_from_depth_and_alleles():
    # Independent chromosomes avoid transition smoothing across these examples.
    truth = [(3, 0), (3, 1), (2, 2), (3, 2), (4, 2)]
    n = 12
    chrom = tuple(f"chr{i + 1}" for i in range(len(truth)) for _ in range(n))
    pos = np.tile(np.arange(n) * 100_000 + 1, len(truth))
    total = np.repeat([sum(p) for p in truth], n)
    major = np.repeat([a for a, _ in truth], n)
    minor = np.repeat([b for _, b in truth], n)
    ix = np.arange(len(pos))
    data = PreparedCounts(
        Grid(chrom, pos, pos),
        ("barcode",),
        GeneCounts(
            np.zeros(len(ix), int),
            ix,
            total * 100,
            np.full(len(ix), 300),
            np.ones(len(ix)),
        ),
        AlleleCounts(
            np.zeros(len(ix), int), ix, major * 100, minor * 100, np.ones(len(ix))
        ),
        Loci(ix, pos, np.tile(np.arange(n) * 0.01, len(truth))),
    )
    model = HaplotypeCNModelLarge(
        baseline_ploidy=3, depth_family="nb", allele_concentration=100
    )
    result = infer_joint(data, model, Parameters(0.001))
    for i, pair in enumerate(truth):
        states = [
            j
            for j, s in enumerate(model.states)
            if sorted((s.h1, s.h2)) == sorted(pair)
        ]
        assert (
            np.min(result.probabilities[0, i * n : (i + 1) * n][:, states].sum(1))
            > 0.95
        )
    assert np.min(result.classes[0, :n, 3]) > 0.95  # CN3 LOH at a CN3 baseline.
    assert np.min(result.classes[0, n:, 1]) > 0.95  # CN4/5/6 are gains.


def test_expanded_joint_likelihood_matches_all_two_position_paths():
    from _helpers import joint_depth_example as example

    data = example()
    model = HaplotypeCNModelLarge(baseline_ploidy=3, depth_family="nb")
    parameters = Parameters(0.2, mu=0.15)
    depth = depth_emissions(data, parameters, model)[0]
    allele = allele_terms(data, model, parameters)
    ct, pt = model.cn_transitions(data.grid)[0], model.phase_transitions(data)[0]
    scores, paths = [], []
    for a, b, z, w in product(range(28), range(28), range(2), range(2)):
        scores.append(
            np.log(model.initial[a])
            - np.log(2)
            + ct[a, b]
            + pt[z, w]
            + depth[0, a]
            + depth[1, b]
            + allele[0, a, z]
            + allele[1, b, w]
        )
        paths.append((a, b))
    weights = np.exp(scores - logsumexp(scores))
    paths = np.array(paths)
    expected = np.array(
        [[weights[paths[:, t] == k].sum() for k in range(28)] for t in range(2)]
    )
    result = infer_joint(data, model, parameters, depth_options=DepthOptions(0.0))
    assert result.log_evidence[0] == pytest.approx(logsumexp(scores), abs=1e-10)
    np.testing.assert_allclose(result.probabilities[0], expected, atol=1e-11)
    # Summaries must be catalogue-driven rather than using the old CN0/1/2/3/6 axis.
    assert result.model.copy_numbers == tuple(range(7))
    np.testing.assert_allclose(result.copy_number_probabilities.sum(-1), 1)
    assert api.HaplotypeCNModelLarge is HaplotypeCNModelLarge
