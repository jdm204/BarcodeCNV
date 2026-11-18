"""Check partition scores, clone states and conflict diagnostics against enumeration."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from test_clone_states import grouping

from barcodecnv import api
from barcodecnv.cohort_region import CoupledRegionLikelihood
from barcodecnv.cohort_root import root_message, root_region_evidence
from barcodecnv.grouping_profile import fit


def oracle(x, prior):
    configs = np.array(list(product(range(len(prior)), repeat=len(x))))
    return CoupledRegionLikelihood(x[np.arange(len(x)), configs].sum(1), configs, prior)


@pytest.mark.parametrize("eta", [0.0, 0.03, 1.0])
def test_root_search_agrees_with_small_complete_partition_enumeration(eta):
    x = np.array([[[0.0, -11], [-2, 0]], [[0.0, -8], [-3, 0]], [[-20, 0], [-3, 0]]])
    prior = np.array([0.92, 0.08])
    options = api.CloneProfileOptions(
        root_divergence=eta, restarts=0, size_prior_weight=0
    )
    work = [oracle(x[:, r], prior) for r in range(2)]
    partitions = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2)]

    def score(z):
        return sum(w.log_evidence(z, root_divergence=eta) for w in work)

    fitted = fit(x, prior, options)
    assert fitted["score"] == pytest.approx(max(map(score, partitions)), abs=1e-10)
    assert score(fitted["z"]) == pytest.approx(fitted["score"], abs=1e-10)


@pytest.mark.parametrize("eta", [0.03, 1.0])
def test_rooted_clone_states_and_peer_conflicts_are_consistent(eta):
    sample = grouping(False)
    # Use three barcodes for exact oracle and exclude all unassigned members.
    groups = np.array([1, 1, 2, 0, 0, 0, 0, 0])
    sample = replace(
        sample, groups=groups, metadata={"method_options": {"root_divergence": eta}}
    )
    calls = sample.call_clone_states()
    x = sample.calls.assess_regions().log_likelihoods[:3].copy()
    for r in range(x.shape[1]):
        w = oracle(x[:, r], calls.state_prior)
        truth = w.infer(groups[:3], root_divergence=eta)
        np.testing.assert_allclose(
            calls.probabilities[:, r], truth.group_probabilities, atol=1e-11
        )
        split = w.log_evidence([1, 2, 3], root_divergence=eta) - truth.log_evidence
        members = calls.members_table().query(
            "group == 1 and region_id == @region",
            local_dict={"region": f"R{r + 1:03d}"},
        )
        np.testing.assert_allclose(
            members.leave_one_out_split_log_bf, split, atol=1e-10
        )
        row = calls.table().query("group == 1").iloc[r]
        assert row.log_bf_independent_vs_shared == pytest.approx(split, abs=1e-9)


def test_shared_rare_states_reduce_merge_pressure_and_quantify_subdivision_cost():
    prior = np.array([0.96, 0.04])
    rare = np.array([[-110.0, 0.0]])

    def delta(row, eta):
        two = root_message(row, prior, eta) * 2
        one = root_message(row * 2, prior, eta)
        return (
            root_region_evidence(two + np.log(prior))
            - root_region_evidence(one + np.log(prior))
        )[0]

    assert delta(rare, 1) == pytest.approx(np.log(0.04))
    expected = np.log((1 - 0.03) ** 2 + 0.03 * (2 - 0.03) * prior[1])
    assert delta(rare, 0.03) == pytest.approx(expected)
    # Splitting an otherwise strongly supported segment multiplies this residual cost.
    assert delta(rare, 0.03) - 4 * delta(rare / 4, 0.03) == pytest.approx(
        -3 * expected, abs=1e-8
    )


@pytest.mark.parametrize("eta", [0.0, 0.03, 1.0])
def test_cohort_categories_and_conditional_bfs_match_enumerated_genotypes(eta):
    from scipy.special import logsumexp

    from barcodecnv.cohort_root import category_log_masses

    ll = np.array(
        [
            [[0.0, -300, -900], [0.0, -8.0, -1]],
            [[0.0, -400, -800], [-45.0, -7.0, 0]],
            [[0.0, -900, -500], [0.0, -12.0, -4]],
        ]
    )
    prior = np.array([0.15, 0.75, 0.1])
    kernel = (1 - eta) * np.eye(3) + eta * prior
    expected = [[], [], []]
    for config in product(range(3), repeat=3):
        prior_mass = (prior * kernel[:, config].prod(1)).sum()
        if prior_mass:
            category = 2 if len(set(config)) > 1 else int(config[0] != 1)
            expected[category].append(
                np.log(prior_mass) + ll[np.arange(3), :, config].sum(0)
            )
    expected = np.column_stack(
        [logsumexp(v, axis=0) if v else np.full(2, -np.inf) for v in expected]
    )
    np.testing.assert_allclose(
        category_log_masses(ll, prior, eta, 1), expected, atol=2e-12
    )
    sample = grouping(False)
    sample = replace(sample, metadata={"method_options": {"root_divergence": eta}})
    result = sample.call_clone_states()
    report = result.cohort_table()
    np.testing.assert_allclose(report.filter(regex="^p_").sum(axis=1), 1.0, atol=1e-12)
    if eta == 0:
        assert report.log_bf_different_vs_common.isna().all()
    else:
        # Each BF is the posterior odds divided by the prior odds.
        p = category_log_masses(
            np.zeros((len(result.groups), 1, 3)), result.state_prior, eta, 1
        )[0]
        np.testing.assert_allclose(
            report.log_bf_common_altered_vs_baseline,
            np.log(report.p_common_altered / report.p_all_baseline) - (p[1] - p[0]),
            atol=1e-9,
        )
        np.testing.assert_allclose(
            report.log_bf_different_vs_common,
            np.log(
                report.p_different_genotypes
                / (report.p_common_altered + report.p_all_baseline)
            )
            - (p[2] - np.logaddexp(p[0], p[1])),
            atol=1e-9,
        )
