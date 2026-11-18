"""Exact regional clone comparisons with shared count/phase evidence."""

from itertools import product

import numpy as np
import pytest
from scipy.special import logsumexp

from barcodecnv.cohort_boundary import ExactCohortEvidence
from barcodecnv.cohort_region import CoupledRegionLikelihood


@pytest.mark.parametrize("eta", [None, 0.0, 0.03, 1.0])
def test_clone_state_integrals_match_explicit_root_and_genotype_enumeration(eta):
    rng = np.random.default_rng(175)
    prior = np.array([0.7, 0.2, 0.1])
    configs = np.array(list(product(range(3), repeat=3)))
    scores = rng.normal(size=27)
    likelihood = CoupledRegionLikelihood(scores, configs, prior)
    labels = np.array([7, 7, 4])
    log_weights = []
    states = []
    for a, b in product(range(3), repeat=2):
        row = np.flatnonzero(np.all(configs == [a, a, b], axis=1))[0]
        if eta is None:
            probability = prior[a] * prior[b]
        else:
            probability = sum(
                prior[root]
                * ((1 - eta) * (a == root) + eta * prior[a])
                * ((1 - eta) * (b == root) + eta * prior[b])
                for root in range(3)
            )
        with np.errstate(divide="ignore"):
            log_weights.append(scores[row] + np.log(probability))
        states.append([b, a])  # Sorted group labels are 4, 7.
    expected = logsumexp(log_weights)
    post = likelihood.infer(labels, root_divergence=eta)
    assert post.log_evidence == pytest.approx(expected, abs=1e-12)
    weights = np.exp(log_weights - expected)
    states = np.array(states)
    for group, k in product(range(2), range(3)):
        assert post.group_probabilities[group, k] == pytest.approx(
            weights[states[:, group] == k].sum(), abs=1e-12
        )


def test_root_prior_avoids_an_independent_rare_state_charge_per_clone():
    configs = np.array(list(product(range(2), repeat=2)))
    prior = np.array([0.8, 0.2])
    shared = CoupledRegionLikelihood([-100, -100, -100, 0], configs, prior)
    merged = shared.log_evidence([0, 0])
    independent_split = shared.log_evidence([0, 1])
    rooted_split = shared.log_evidence([0, 1], root_divergence=0.03)
    assert independent_split - merged == pytest.approx(np.log(0.2), abs=1e-10)
    # A residual continuity cost remains; this is not subdivision invariance.
    assert -0.05 < rooted_split - merged < 0
    distinct = CoupledRegionLikelihood([-100, 0, -100, -100], configs, prior)
    assert (
        distinct.log_evidence([0, 1], root_divergence=0.03)
        - distinct.log_evidence([0, 0])
        > 90
    )


def test_root_endpoints_and_single_clone_retain_normalized_priors():
    configs = np.array(list(product(range(2), repeat=3)))
    region = CoupledRegionLikelihood(np.zeros(8), configs, [0.8, 0.2])
    for labels in ([0, 0, 0], [0, 0, 1], [0, 1, 2]):
        for eta in (None, 0, 0.03, 1):
            assert region.log_evidence(labels, root_divergence=eta) == pytest.approx(
                0, abs=1e-12
            )
    region = CoupledRegionLikelihood(np.arange(8) * 0.3, configs, [0.8, 0.2])
    assert region.log_evidence([0, 1, 2], root_divergence=1) == pytest.approx(
        region.log_evidence([0, 1, 2]), abs=1e-12
    )
    assert region.log_evidence([0, 1, 2], root_divergence=0) == pytest.approx(
        region.log_evidence([0, 0, 0]), abs=1e-12
    )
    for eta in (0, 0.03, 1):
        assert region.log_evidence([0, 0, 0], root_divergence=eta) == pytest.approx(
            region.log_evidence([0, 0, 0]), abs=1e-12
        )


def test_shared_boundary_region_adapter_preserves_interactions():
    raw = np.array([[0.0, -2, -2, 3], [0, 2, 1, 0]])
    work = ExactCohortEvidence(raw, [0.8, 0.2], 2)
    region = work.region_likelihood(0, 2)
    np.testing.assert_allclose(region.log_likelihoods, raw.sum(0))
    assert region.log_evidence([0, 1]) == pytest.approx(
        work.evidence((0, 2), 0.1)[0], abs=1e-12
    )
    expected = logsumexp(raw.sum(0) + np.log([0.64, 0.16, 0.16, 0.04])) - logsumexp(
        raw.sum(0)[[0, 3]] + np.log([0.8, 0.2])
    )
    assert region.heterogeneity_log_bf() == pytest.approx(expected, abs=1e-12)
    assert (
        abs(region.log_likelihoods[[0, 3]].sum() - region.log_likelihoods[[1, 2]].sum())
        > 1
    )


def test_clonal_prior_is_not_repeated_for_duplicate_members():
    configs = np.array(list(product(range(2), repeat=3)))
    ll = np.array([5 * c[0] - 2 * c[1] for c in configs])  # Third barcode is flat.
    before = CoupledRegionLikelihood(
        [0, -2, 5, 3],
        np.array(list(product(range(2), repeat=2))),
        [0.8, 0.2],
    )
    after = CoupledRegionLikelihood(ll, configs, [0.8, 0.2])
    for eta in (None, 0.03):
        expected = before.log_evidence([0, 1], root_divergence=eta)
        assert after.log_evidence([0, 1, 0], root_divergence=eta) == pytest.approx(
            expected, abs=1e-12
        )
        assert after.log_evidence([0, 1, 2], root_divergence=eta) == pytest.approx(
            expected, abs=1e-12
        )


def test_regional_joint_axes_and_partition_validation():
    configs = np.array(list(product(range(2), repeat=2)))
    region = CoupledRegionLikelihood([0, 1, 2, 3], configs, [0.8, 0.2])
    for labels in ([0], [0, 1.5]):
        with pytest.raises(ValueError, match="integer group"):
            region.infer(labels)
    for eta in (-0.01, 1.01, np.nan, True):
        with pytest.raises(ValueError, match="root divergence"):
            region.infer([0, 1], root_divergence=eta)
    with pytest.raises(ValueError, match="Cartesian"):
        CoupledRegionLikelihood([0, 1, 2, 3], configs[::-1], [0.8, 0.2])


def test_impossible_clone_partition_has_zero_evidence_not_a_fake_posterior():
    configs = np.array(list(product(range(2), repeat=2)))
    region = CoupledRegionLikelihood([-np.inf, 0.0, 0.0, -np.inf], configs, [0.8, 0.2])
    assert region.log_evidence([0, 0]) == -np.inf
    assert region.heterogeneity_log_bf() == np.inf
    with pytest.raises(ValueError, match="zero probability"):
        region.infer([0, 0])
